from collections import defaultdict
from dataclasses import asdict
import math
import random
from core.math_engine import (
    compute_match_probabilities,
    estimate_expected_goals,
    find_value_opportunities,
)
from core.truth_engine import compute_clv_pct, evaluate_outcome, evaluate_portfolio_truth


def run_walk_forward_backtest(
    historical_matches: list[dict],
    min_matches_per_team: int = 5,
    min_ev_pct: float = 4.0,
) -> dict:
    """
    Строгий хронологический Walk-Forward прогон БЕЗ заглядывания в будущее (Zero-Leakage).
    Каждый элемент historical_matches:
    {
      "id": int, "kickoff_at": str, "league": str,
      "home_team": str, "away_team": str,
      "home_goals": int, "away_goals": int,
      "home_xg": float | None, "away_xg": float | None,
      "odds": {"1X2": {"HOME": ..., "DRAW": ..., "AWAY": ...}, "OU_2_5": {...}, "BTTS": {...}},
      "closing_novig_odds": {"1X2:HOME": ..., ...}  # опционально
    }
    """
    ordered = sorted(historical_matches, key=lambda m: str(m.get("kickoff_at", "")))

    # Накопительная история строго ДО текущего матча
    team_home_gf: dict[str, list[float]] = defaultdict(list)
    team_home_ga: dict[str, list[float]] = defaultdict(list)
    team_away_gf: dict[str, list[float]] = defaultdict(list)
    team_away_ga: dict[str, list[float]] = defaultdict(list)
    elo: dict[str, float] = defaultdict(lambda: 1500.0)

    simulated_records: list[dict] = []
    matches_evaluated = 0

    for m in ordered:
        h = m["home_team"]
        a = m["away_team"]
        hg = int(m["home_goals"])
        ag = int(m["away_goals"])

        h_played = len(team_home_gf[h]) + len(team_away_gf[h])
        a_played = len(team_home_gf[a]) + len(team_away_gf[a])

        # 1. ПРОГНОЗ (видим ТОЛЬКО прошлые туры!)
        if h_played >= min_matches_per_team and a_played >= min_matches_per_team and m.get("odds"):
            matches_evaluated += 1
            h_xg_avg = (
                sum(team_home_gf[h][-8:]) / len(team_home_gf[h][-8:])
                if team_home_gf[h]
                else sum(team_away_gf[h][-8:]) / len(team_away_gf[h][-8:])
            )
            h_xga_avg = (
                sum(team_home_ga[h][-8:]) / len(team_home_ga[h][-8:])
                if team_home_ga[h]
                else sum(team_away_ga[h][-8:]) / len(team_away_ga[h][-8:])
            )
            a_xg_avg = (
                sum(team_away_gf[a][-8:]) / len(team_away_gf[a][-8:])
                if team_away_gf[a]
                else sum(team_home_gf[a][-8:]) / len(team_home_gf[a][-8:])
            )
            a_xga_avg = (
                sum(team_away_ga[a][-8:]) / len(team_away_ga[a][-8:])
                if team_away_ga[a]
                else sum(team_home_ga[a][-8:]) / len(team_home_ga[a][-8:])
            )

            lam_h, lam_a = estimate_expected_goals(
                home_xg=h_xg_avg,
                home_xga=h_xga_avg,
                away_xg=a_xg_avg,
                away_xga=a_xga_avg,
                home_glicko=elo[h],
                away_glicko=elo[a],
            )
            probs = compute_match_probabilities(lam_h, lam_a)
            opps = find_value_opportunities(probs, m["odds"], min_ev_pct=min_ev_pct)

            # Берём лучший сигнал на матч, чтобы избежать корреляции ставок внутри одной игры
            if opps:
                best = opps[0]
                outcome = evaluate_outcome(best.market, best.selection, hg, ag)
                if outcome is not None:
                    pnl = round((best.bookie_odds - 1.0) if outcome == 1 else -1.0, 4)
                    close_key = f"{best.market}:{best.selection}"
                    close_nv = (m.get("closing_novig_odds") or {}).get(close_key)
                    simulated_records.append({
                        "match_label": f"{h} vs {a}",
                        "market": best.market,
                        "selection": best.selection,
                        "model_prob": best.model_prob,
                        "bookie_novig_prob": best.bookie_novig_prob,
                        "odds_at_signal": best.bookie_odds,
                        "ev_pct": best.ev_pct,
                        "clv_pct": compute_clv_pct(best.bookie_odds, close_nv),
                        "status": "WON" if outcome == 1 else "LOST",
                        "outcome": outcome,
                        "flat_pnl": pnl,
                    })

        # 2. ОБНОВЛЕНИЕ СТАТИСТИКИ СТРОГО ПОСЛЕ МАТЧА
        obs_h = float(m.get("home_xg") if m.get("home_xg") is not None else hg)
        obs_a = float(m.get("away_xg") if m.get("away_xg") is not None else ag)
        team_home_gf[h].append(obs_h)
        team_home_ga[h].append(obs_a)
        team_away_gf[a].append(obs_a)
        team_away_ga[a].append(obs_h)

        # Обновление упрощённого рейтинга силы (Elo/Glicko-proxy)
        exp_h = 1.0 / (1.0 + 10.0 ** ((elo[a] - (elo[h] + 55.0)) / 400.0))
        res_h = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        k_factor = 24.0
        elo[h] += k_factor * (res_h - exp_h)
        elo[a] -= k_factor * (res_h - exp_h)

    report = evaluate_portfolio_truth("WALK_FORWARD_BACKTEST", simulated_records)
    return {
        "total_matches_input": len(ordered),
        "matches_evaluated": matches_evaluated,
        "report": asdict(report),
    }


def generate_synthetic_season(num_teams: int = 18, seed: int = 42) -> list[dict]:
    """
    Генератор реалистичного футбольного сезона (306 матчей) для самопроверки
    движка Walk-Forward без внешнего API-ключа.
    """
    rng = random.Random(seed)
    teams = [f"Club_{i:02d}" for i in range(1, num_teams + 1)]
    true_att = {t: rng.uniform(0.75, 1.38) for t in teams}
    true_def = {t: rng.uniform(0.72, 1.32) for t in teams}

    def sample_poisson(lam: float) -> int:
        L = math.exp(-lam)
        k = 0
        p = 1.0
        while p > L:
            k += 1
            p *= rng.random()
        return k - 1

    fixtures: list[tuple[str, str]] = []
    for h in teams:
        for a in teams:
            if h != a:
                fixtures.append((h, a))
    rng.shuffle(fixtures)

    matches: list[dict] = []
    for idx, (h, a) in enumerate(fixtures, start=1):
        lam_h = 1.48 * true_att[h] * true_def[a]
        lam_a = 1.18 * true_att[a] * true_def[h]
        hg = sample_poisson(lam_h)
        ag = sample_poisson(lam_a)

        # Имитация неидеальной ранней линии букмекера (шум ±7% + маржа 5%)
        true_probs = compute_match_probabilities(lam_h, lam_a)
        margin = 1.05
        noise_h = rng.uniform(0.92, 1.08)
        noise_d = rng.uniform(0.94, 1.06)
        noise_a = rng.uniform(0.92, 1.08)
        s = true_probs.p_home * noise_h + true_probs.p_draw * noise_d + true_probs.p_away * noise_a
        p_h_m = (true_probs.p_home * noise_h / s) * margin
        p_d_m = (true_probs.p_draw * noise_d / s) * margin
        p_a_m = (true_probs.p_away * noise_a / s) * margin

        noise_o = rng.uniform(0.93, 1.07)
        p_o_m = min(0.95, max(0.08, true_probs.p_over_25 * noise_o)) * margin
        p_u_m = min(0.95, max(0.08, (1.0 - p_o_m / margin))) * margin

        matches.append({
            "id": idx,
            "kickoff_at": f"2026-01-{(idx % 28) + 1:02d}T18:00:00Z",
            "league": "Synthetic Pro League",
            "home_team": h,
            "away_team": a,
            "home_goals": hg,
            "away_goals": ag,
            "home_xg": round(max(0.1, lam_h + rng.gauss(0, 0.35)), 2),
            "away_xg": round(max(0.1, lam_a + rng.gauss(0, 0.35)), 2),
            "odds": {
                "1X2": {
                    "HOME": round(1.0 / max(0.05, p_h_m), 2),
                    "DRAW": round(1.0 / max(0.05, p_d_m), 2),
                    "AWAY": round(1.0 / max(0.05, p_a_m), 2),
                },
                "OU_2_5": {
                    "OVER": round(1.0 / max(0.05, p_o_m), 2),
                    "UNDER": round(1.0 / max(0.05, p_u_m), 2),
                },
            },
            "closing_novig_odds": {
                "1X2:HOME": round(1.0 / max(0.05, true_probs.p_home), 3),
                "1X2:DRAW": round(1.0 / max(0.05, true_probs.p_draw), 3),
                "1X2:AWAY": round(1.0 / max(0.05, true_probs.p_away), 3),
                "OU_2_5:OVER": round(1.0 / max(0.05, true_probs.p_over_25), 3),
                "OU_2_5:UNDER": round(1.0 / max(0.05, true_probs.p_under_25), 3),
            },
        })
    return matches
