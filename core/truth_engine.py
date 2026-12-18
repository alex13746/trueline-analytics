import hashlib
import math
from dataclasses import dataclass
from datetime import datetime, timezone


def canonical_utc_iso(dt: datetime | str) -> str:
    """Единый канонический формат UTC (без микросекунд и расхождений naive/aware) для SHA-256."""
    if isinstance(dt, str):
        s = dt.strip()
        if s.endswith('Z'):
            s = s[:-1] + '+00:00'
        dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime('%Y-%m-%dT%H:%M:%SZ')


def compute_prediction_hash(
    prev_hash: str,
    external_match_id: int,
    portfolio: str,
    market: str,
    selection: str,
    model_prob: float,
    odds_at_signal: float,
    kickoff_iso: str,
    created_iso: str,
) -> str:
    k_norm = canonical_utc_iso(kickoff_iso)
    c_norm = canonical_utc_iso(created_iso)
    payload = (
        f"{prev_hash}|{external_match_id}|{portfolio}|{market}|{selection}|"
        f"{model_prob:.5f}|{odds_at_signal:.3f}|{k_norm}|{c_norm}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_hash_chain(records: list[dict]) -> dict:
    """
    Проверяет целостность всей цепочки прогнозов.
    records должны быть отсортированы по id ASC.
    """
    expected_prev = "GENESIS"
    broken_ids: list[int] = []
    for r in records:
        recomputed = compute_prediction_hash(
            prev_hash=r["prev_hash"],
            external_match_id=int(r["external_match_id"]),
            portfolio=str(r["portfolio"]),
            market=str(r["market"]),
            selection=str(r["selection"]),
            model_prob=float(r["model_prob"]),
            odds_at_signal=float(r["odds_at_signal"]),
            kickoff_iso=str(r["kickoff_iso"]),
            created_iso=str(r["created_iso"]),
        )
        if r["prev_hash"] != expected_prev or r["record_hash"] != recomputed:
            broken_ids.append(int(r["id"]))
        expected_prev = r["record_hash"]

    return {
        "total_records": len(records),
        "is_valid": len(broken_ids) == 0,
        "broken_ids": broken_ids,
        "head_hash": expected_prev,
    }


def _normal_sf(z: float) -> float:
    """Односторонний хвост стандартного нормального распределения P(Z >= z)."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def compute_clv_pct(odds_at_signal: float, closing_novig_odds: float | None) -> float | None:
    if not closing_novig_odds or closing_novig_odds <= 1.0:
        return None
    return round(((odds_at_signal / closing_novig_odds) - 1.0) * 100.0, 2)


@dataclass
class AuditReport:
    portfolio: str
    settled_count: int
    pending_count: int
    win_rate_pct: float
    flat_profit_units: float
    flat_yield_pct: float
    max_drawdown_units: float
    avg_odds: float
    avg_ev_pct: float
    avg_clv_pct: float | None
    brier_model: float | None
    brier_bookie: float | None
    brier_skill_score: float | None
    log_loss_model: float | None
    log_loss_bookie: float | None
    p_value: float | None
    trust_status: str  # CALIBRATING | PRELIMINARY | VERIFIED | FAILED
    calibration_buckets: list[dict]
    equity_curve: list[dict]


def evaluate_portfolio_truth(portfolio: str, rows: list[dict]) -> AuditReport:
    """
    Вычисляет научный аудит правдивости по массиву записей shadow_predictions.
    """
    pending = [r for r in rows if r.get("status") == "PENDING"]
    settled = [r for r in rows if r.get("status") in ("WON", "LOST") and r.get("outcome") is not None]

    n = len(settled)
    if n == 0:
        return AuditReport(
            portfolio=portfolio,
            settled_count=0,
            pending_count=len(pending),
            win_rate_pct=0.0,
            flat_profit_units=0.0,
            flat_yield_pct=0.0,
            max_drawdown_units=0.0,
            avg_odds=0.0,
            avg_ev_pct=0.0,
            avg_clv_pct=None,
            brier_model=None,
            brier_bookie=None,
            brier_skill_score=None,
            log_loss_model=None,
            log_loss_bookie=None,
            p_value=None,
            trust_status="CALIBRATING",
            calibration_buckets=[],
            equity_curve=[],
        )

    wins = sum(1 for r in settled if int(r["outcome"]) == 1)
    win_rate = round((wins / n) * 100.0, 2)

    pnls: list[float] = []
    curve: list[dict] = []
    cum = 0.0
    peak = 0.0
    max_dd = 0.0

    brier_m_sum = 0.0
    brier_b_sum = 0.0
    ll_m_sum = 0.0
    ll_b_sum = 0.0
    clvs: list[float] = []

    # Calibration buckets (10% width from 10% to 90%+)
    bucket_defs = [(i / 10.0, (i + 1) / 10.0) for i in range(1, 10)]
    bucket_data = {b: {"pred_sum": 0.0, "obs_sum": 0, "count": 0} for b in bucket_defs}

    eps = 1e-6
    for idx, r in enumerate(settled, start=1):
        y = int(r["outcome"])
        odds = float(r["odds_at_signal"])
        p_m = min(1.0 - eps, max(eps, float(r["model_prob"])))
        p_b = min(1.0 - eps, max(eps, float(r.get("bookie_novig_prob") or (1.0 / odds))))

        pnl = float(r["flat_pnl"]) if r.get("flat_pnl") is not None else ((odds - 1.0) if y == 1 else -1.0)
        pnls.append(pnl)
        cum += pnl
        peak = max(peak, cum)
        max_dd = max(max_dd, peak - cum)
        curve.append({"idx": idx, "cum_units": round(cum, 3), "label": r.get("match_label", f"#{idx}")})

        brier_m_sum += (p_m - y) ** 2
        brier_b_sum += (p_b - y) ** 2
        ll_m_sum += -(y * math.log(p_m) + (1 - y) * math.log(1.0 - p_m))
        ll_b_sum += -(y * math.log(p_b) + (1 - y) * math.log(1.0 - p_b))

        if r.get("clv_pct") is not None:
            clvs.append(float(r["clv_pct"]))

        for lo, hi in bucket_defs:
            if lo <= p_m < hi or (hi == 1.0 and p_m >= lo):
                bucket_data[(lo, hi)]["pred_sum"] += p_m
                bucket_data[(lo, hi)]["obs_sum"] += y
                bucket_data[(lo, hi)]["count"] += 1
                break

    flat_profit = round(sum(pnls), 3)
    flat_yield = round((flat_profit / n) * 100.0, 2)
    avg_odds = round(sum(float(r["odds_at_signal"]) for r in settled) / n, 3)
    avg_ev = round(sum(float(r.get("ev_pct") or 0.0) for r in settled) / n, 2)
    avg_clv = round(sum(clvs) / len(clvs), 2) if clvs else None

    brier_m = round(brier_m_sum / n, 5)
    brier_b = round(brier_b_sum / n, 5)
    bss = round(1.0 - (brier_m / brier_b), 4) if brier_b > 0 else 0.0
    ll_m = round(ll_m_sum / n, 5)
    ll_b = round(ll_b_sum / n, 5)

    # Односторонний t/z-тест: H0: средний PnL <= 0 (случайность)
    mean_pnl = sum(pnls) / n
    if n >= 5:
        var = sum((x - mean_pnl) ** 2 for x in pnls) / (n - 1)
        std = math.sqrt(max(var, 1e-9))
        z_stat = mean_pnl / (std / math.sqrt(n))
        p_val = round(_normal_sf(z_stat), 4)
    else:
        p_val = 1.0

    # Вердикт правдивости
    if n < 300:
        status = "CALIBRATING"
    elif n < 500:
        status = "PRELIMINARY"
    else:
        clv_ok = (avg_clv is None) or (avg_clv > 0.0)
        if flat_yield > 0.0 and p_val < 0.05 and clv_ok and brier_m <= brier_b + 0.005:
            status = "VERIFIED"
        else:
            status = "FAILED"

    cal_buckets = []
    for (lo, hi), d in bucket_data.items():
        if d["count"] > 0:
            avg_pred = round((d["pred_sum"] / d["count"]) * 100.0, 1)
            obs_rate = round((d["obs_sum"] / d["count"]) * 100.0, 1)
            cal_buckets.append({
                "range": f"{int(lo*100)}–{int(hi*100)}%",
                "count": d["count"],
                "predicted_pct": avg_pred,
                "actual_pct": obs_rate,
                "diff_pct": round(obs_rate - avg_pred, 1),
            })

    return AuditReport(
        portfolio=portfolio,
        settled_count=n,
        pending_count=len(pending),
        win_rate_pct=win_rate,
        flat_profit_units=flat_profit,
        flat_yield_pct=flat_yield,
        max_drawdown_units=round(max_dd, 3),
        avg_odds=avg_odds,
        avg_ev_pct=avg_ev,
        avg_clv_pct=avg_clv,
        brier_model=brier_m,
        brier_bookie=brier_b,
        brier_skill_score=bss,
        log_loss_model=ll_m,
        log_loss_bookie=ll_b,
        p_value=p_val,
        trust_status=status,
        calibration_buckets=cal_buckets,
        equity_curve=curve[-120:],
    )


def evaluate_outcome(
    market: str,
    selection: str,
    home_goals: int,
    away_goals: int,
    total_corners: int | None = None,
) -> int | None:
    """Возвращает 1 (WON), 0 (LOST), -1 (VOID / возврат при ничьей на DNB) или None."""
    if market == "1X2":
        if selection == "HOME":
            return 1 if home_goals > away_goals else 0
        if selection == "DRAW":
            return 1 if home_goals == away_goals else 0
        if selection == "AWAY":
            return 1 if home_goals < away_goals else 0
    elif market == "OU_2_5":
        total = home_goals + away_goals
        if selection == "OVER":
            return 1 if total >= 3 else 0
        if selection == "UNDER":
            return 1 if total <= 2 else 0
    elif market == "BTTS":
        both = home_goals >= 1 and away_goals >= 1
        if selection == "YES":
            return 1 if both else 0
        if selection == "NO":
            return 1 if not both else 0
    elif market == "DC":
        if selection == "1X":
            return 1 if home_goals >= away_goals else 0
        if selection == "12":
            return 1 if home_goals != away_goals else 0
        if selection == "X2":
            return 1 if away_goals >= home_goals else 0
    elif market == "DNB":
        if home_goals == away_goals:
            return -1  # VOID (возврат ставки при ничьей)
        if selection == "HOME":
            return 1 if home_goals > away_goals else 0
        if selection == "AWAY":
            return 1 if away_goals > home_goals else 0
    elif market == "CORNERS_95" and total_corners is not None:
        if selection == "OVER":
            return 1 if int(total_corners) >= 10 else 0
        if selection == "UNDER":
            return 1 if int(total_corners) <= 9 else 0
    return None


def build_accuracy_series(settled_rows: list[dict], rolling_window: int = 10) -> dict:
    """
    Строит хронологический ряд точности модели по сыгранным прогнозам (от старых к новым):
    - cum_winrate_pct: накопительный % прошедших прогнозов (Факт)
    - cum_expected_pct: накопительный ожидаемый % по вероятностям модели (Прогноз)
    - rolling_acc_pct: скользящая точность за последние N матчей
    - cum_brier_model / cum_brier_bookie: накопительный Brier Score
    - cum_pnl_units: накопительный PnL флэтом
    """
    ordered = sorted(
        [r for r in settled_rows if r.get("status") in ("WON", "LOST") and r.get("outcome") is not None],
        key=lambda x: (str(x.get("kickoff_at") or ""), int(x.get("id") or 0)),
    )
    n = len(ordered)
    if n == 0:
        return {
            "summary": {
                "total": 0,
                "won": 0,
                "lost": 0,
                "winrate_pct": 0.0,
                "expected_winrate_pct": 0.0,
                "flat_pnl_units": 0.0,
                "flat_yield_pct": 0.0,
                "brier_model": None,
                "brier_bookie": None,
            },
            "series": [],
        }

    wins = 0
    exp_sum = 0.0
    pnl_sum = 0.0
    bm_sum = 0.0
    bb_sum = 0.0
    recent_outcomes: list[int] = []
    series: list[dict] = []

    for idx, r in enumerate(ordered, start=1):
        y = int(r["outcome"])
        odds = float(r.get("odds_at_signal") or 1.0)
        p_m = min(0.999, max(0.001, float(r.get("model_prob") or 0.5)))
        p_b = min(0.999, max(0.001, float(r.get("bookie_novig_prob") or (1.0 / max(odds, 1.01)))))
        pnl = float(r["flat_pnl"]) if r.get("flat_pnl") is not None else ((odds - 1.0) if y == 1 else -1.0)

        wins += y
        exp_sum += p_m
        pnl_sum += pnl
        bm_sum += (p_m - y) ** 2
        bb_sum += (p_b - y) ** 2
        recent_outcomes.append(y)
        if len(recent_outcomes) > rolling_window:
            recent_outcomes.pop(0)

        series.append({
            "idx": idx,
            "label": r.get("match_label", f"#{idx}"),
            "date": r.get("kickoff_msk", ""),
            "cum_winrate_pct": round((wins / idx) * 100.0, 1),
            "cum_expected_pct": round((exp_sum / idx) * 100.0, 1),
            "rolling_acc_pct": round((sum(recent_outcomes) / len(recent_outcomes)) * 100.0, 1),
            "cum_brier_model": round(bm_sum / idx, 4),
            "cum_brier_bookie": round(bb_sum / idx, 4),
            "cum_pnl_units": round(pnl_sum, 2),
        })

    return {
        "summary": {
            "total": n,
            "won": wins,
            "lost": n - wins,
            "winrate_pct": round((wins / n) * 100.0, 1),
            "expected_winrate_pct": round((exp_sum / n) * 100.0, 1),
            "flat_pnl_units": round(pnl_sum, 2),
            "flat_yield_pct": round((pnl_sum / n) * 100.0, 2),
            "brier_model": round(bm_sum / n, 4),
            "brier_bookie": round(bb_sum / n, 4),
        },
        "series": series[-150:],
    }
