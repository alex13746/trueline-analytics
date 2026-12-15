import math
from dataclasses import dataclass
try:
    from config import settings as _settings
except Exception:
    class _FallbackSettings:
        min_ev_pct = 4.0
        min_odds = 1.35
        max_odds = 5.50
        kelly_fraction = 0.25
        max_stake_pct = 0.03
    _settings = _FallbackSettings()


@dataclass
class MatchProbabilities:
    lambda_home: float
    lambda_away: float
    p_home: float
    p_draw: float
    p_away: float
    p_over_25: float
    p_under_25: float
    p_btts_yes: float
    p_btts_no: float
    top_scores: list[tuple[str, float]]


@dataclass
class ValueOpportunity:
    market: str
    selection: str
    model_prob: float
    bookie_novig_prob: float
    fair_odds: float
    bookie_odds: float
    ev_pct: float
    kelly_stake_pct: float


def _poisson_pmf(k: int, lam: float) -> float:
    lam = max(0.05, lam)
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def _dixon_coles_tau(x: int, y: int, lam_h: float, lam_a: float, rho: float = -0.08) -> float:
    """Поправка Диксона-Коулза для низких счетов (0:0, 1:0, 0:1, 1:1)."""
    if x == 0 and y == 0:
        return max(0.01, 1.0 - lam_h * lam_a * rho)
    if x == 0 and y == 1:
        return max(0.01, 1.0 + lam_h * rho)
    if x == 1 and y == 0:
        return max(0.01, 1.0 + lam_a * rho)
    if x == 1 and y == 1:
        return max(0.01, 1.0 - rho)
    return 1.0


def remove_vig(odds_map: dict[str, float]) -> tuple[dict[str, float], float]:
    """
    Убирает букмекерскую маржу (мультипликативный метод / пропорциональная нормализация).
    Возвращает (честные вероятности рынка, маржа в %).
    """
    valid = {k: v for k, v in odds_map.items() if v and v > 1.01}
    if len(valid) < 2:
        return {}, 0.0
    implied = {k: 1.0 / v for k, v in valid.items()}
    overround = sum(implied.values())
    if overround <= 0:
        return {}, 0.0
    margin_pct = round((overround - 1.0) * 100.0, 2)
    novig = {k: p / overround for k, p in implied.items()}
    return novig, margin_pct


def estimate_expected_goals(
    home_xg: float | None,
    home_xga: float | None,
    away_xg: float | None,
    away_xga: float | None,
    home_glicko: float | None = None,
    away_glicko: float | None = None,
    league_avg_home_goals: float = 1.48,
    league_avg_away_goals: float = 1.18,
) -> tuple[float, float]:
    """
    Рассчитывает ожидаемые голы (lambda_home, lambda_away), комбинируя:
    1) Атакующую/оборонительную силу по xG/голам (65% веса).
    2) Разницу рейтингов Glicko-2 (35% корректировка силы команд).
    """
    h_att = (home_xg or league_avg_home_goals) / league_avg_home_goals
    h_def = (home_xga or league_avg_away_goals) / league_avg_away_goals
    a_att = (away_xg or league_avg_away_goals) / league_avg_away_goals
    a_def = (away_xga or league_avg_home_goals) / league_avg_home_goals

    # Умеренная регрессия к среднему лиги, чтобы защититься от выбросов
    h_att = 0.75 * h_att + 0.25 * 1.0
    h_def = 0.75 * h_def + 0.25 * 1.0
    a_att = 0.75 * a_att + 0.25 * 1.0
    a_def = 0.75 * a_def + 0.25 * 1.0

    lam_h = league_avg_home_goals * h_att * a_def
    lam_a = league_avg_away_goals * a_att * h_def

    if home_glicko is not None and away_glicko is not None:
        # Каждые +100 пунктов Glicko-2 дают ~+10% к атакующему потенциалу и -8% к пропущенным
        diff = max(-450.0, min(450.0, home_glicko - away_glicko))
        factor_h = math.exp(0.00095 * diff)
        factor_a = math.exp(-0.00095 * diff)
        lam_h = 0.70 * lam_h + 0.30 * (lam_h * factor_h)
        lam_a = 0.70 * lam_a + 0.30 * (lam_a * factor_a)

    return round(max(0.20, min(4.20, lam_h)), 4), round(max(0.15, min(3.80, lam_a)), 4)


def compute_match_probabilities(
    lambda_home: float,
    lambda_away: float,
    max_goals: int = 8,
    rho: float = -0.08,
) -> MatchProbabilities:
    matrix: dict[tuple[int, int], float] = {}
    total = 0.0
    for hg in range(max_goals + 1):
        ph = _poisson_pmf(hg, lambda_home)
        for ag in range(max_goals + 1):
            pa = _poisson_pmf(ag, lambda_away)
            tau = _dixon_coles_tau(hg, ag, lambda_home, lambda_away, rho=rho)
            p = ph * pa * tau
            matrix[(hg, ag)] = p
            total += p

    # Нормализация на 1.0
    for k in matrix:
        matrix[k] /= total

    p_home = sum(p for (h, a), p in matrix.items() if h > a)
    p_draw = sum(p for (h, a), p in matrix.items() if h == a)
    p_away = sum(p for (h, a), p in matrix.items() if h < a)
    p_over_25 = sum(p for (h, a), p in matrix.items() if (h + a) >= 3)
    p_under_25 = 1.0 - p_over_25
    p_btts_yes = sum(p for (h, a), p in matrix.items() if h >= 1 and a >= 1)
    p_btts_no = 1.0 - p_btts_yes

    top_scores = sorted(
        [(f"{h}:{a}", round(p * 100.0, 2)) for (h, a), p in matrix.items()],
        key=lambda x: x[1],
        reverse=True,
    )[:6]

    return MatchProbabilities(
        lambda_home=lambda_home,
        lambda_away=lambda_away,
        p_home=round(p_home, 5),
        p_draw=round(p_draw, 5),
        p_away=round(p_away, 5),
        p_over_25=round(p_over_25, 5),
        p_under_25=round(p_under_25, 5),
        p_btts_yes=round(p_btts_yes, 5),
        p_btts_no=round(p_btts_no, 5),
        top_scores=top_scores,
    )


def calc_kelly_stake(prob: float, decimal_odds: float, fraction: float | None = None, cap: float | None = None) -> float:
    frac = _settings.kelly_fraction if fraction is None else fraction
    max_cap = _settings.max_stake_pct if cap is None else cap
    b = decimal_odds - 1.0
    if b <= 0 or prob <= 0:
        return 0.0
    full_kelly = (prob * b - (1.0 - prob)) / b
    if full_kelly <= 0:
        return 0.0
    return round(min(max_cap, full_kelly * frac), 4)


def find_value_opportunities(
    probs: MatchProbabilities,
    market_odds: dict[str, dict[str, float]],
    min_ev_pct: float | None = None,
    min_odds: float | None = None,
    max_odds: float | None = None,
    max_margin_pct: float = 8.5,
) -> list[ValueOpportunity]:
    """
    market_odds формат:
    {
      "1X2": {"HOME": 2.10, "DRAW": 3.40, "AWAY": 3.55},
      "OU_2_5": {"OVER": 1.92, "UNDER": 1.94},
      "BTTS": {"YES": 1.80, "NO": 2.02},
    }
    """
    ev_thr = _settings.min_ev_pct if min_ev_pct is None else min_ev_pct
    lo_odds = _settings.min_odds if min_odds is None else min_odds
    hi_odds = _settings.max_odds if max_odds is None else max_odds

    model_map = {
        "1X2": {"HOME": probs.p_home, "DRAW": probs.p_draw, "AWAY": probs.p_away},
        "OU_2_5": {"OVER": probs.p_over_25, "UNDER": probs.p_under_25},
        "BTTS": {"YES": probs.p_btts_yes, "NO": probs.p_btts_no},
    }

    opportunities: list[ValueOpportunity] = []
    for market, odds_dict in market_odds.items():
        if market not in model_map:
            continue
        novig, margin_pct = remove_vig(odds_dict)
        if not novig or margin_pct > max_margin_pct:
            continue

        for sel, book_odds in odds_dict.items():
            if sel not in model_map[market] or sel not in novig:
                continue
            if book_odds < lo_odds or book_odds > hi_odds:
                continue

            m_prob = model_map[market][sel]
            ev = (m_prob * book_odds - 1.0) * 100.0
            if ev >= ev_thr:
                opportunities.append(
                    ValueOpportunity(
                        market=market,
                        selection=sel,
                        model_prob=round(m_prob, 5),
                        bookie_novig_prob=round(novig[sel], 5),
                        fair_odds=round(1.0 / max(m_prob, 1e-6), 3),
                        bookie_odds=round(book_odds, 3),
                        ev_pct=round(ev, 2),
                        kelly_stake_pct=calc_kelly_stake(m_prob, book_odds),
                    )
                )

    opportunities.sort(key=lambda x: x.ev_pct, reverse=True)
    return opportunities
