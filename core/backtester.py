from collections import defaultdict
from dataclasses import asdict
import math
import random
from collectors.sstats import parse_sstats_game
from core.math_engine import (
    compute_match_probabilities,
    estimate_expected_goals,
    find_value_opportunities,
)
from core.truth_engine import compute_clv_pct, evaluate_outcome, evaluate_portfolio_truth


def convert_sstats_rows_to_backtest(raw_rows: list[dict]) -> list[dict]:
    """Преобразует сырые записи SStats.net (/Games/query) во входной формат Walk-Forward бэктестера."""
    converted: list[dict] = []
    for raw in raw_rows:
        p = parse_sstats_game(raw)
        if not p:
            continue
        if p["home_goals"] is None or p["away_goals"] is None:
            continue
        odds = p.get("inline_odds") or {}
        if not odds.get("1X2"):
            continue
        converted.append({
            "id": p["external_id"],
            "kickoff_at": p["kickoff_at"].isoformat(),
            "league": f"{p['league_name']} ({p['country']})" if p["country"] else p["league_name"],
            "league_id": p["league_id"],
            "home_team": p["home_team"],
            "away_team": p["away_team"],
            "home_goals": p["home_goals"],
            "away_goals": p["away_goals"],
            "home_xg": p.get("home_xg_avg"),
            "away_xg": p.get("away_xg_avg"),
            "pre_glicko_home": p.get("home_glicko"),
            "pre_glicko_away": p.get("away_glicko"),
            "glicko_win_prob_home": p.get("glicko_win_prob_home"),
            "glicko_win_prob_away": p.get("glicko_win_prob_away"),
            "odds": odds,
        })
    return converted


def run_walk_forward_backtest(
    historical_matches: list[dict],
    min_matches_per_team: int = 5,
    min_ev_pct: float = 3.5,
    max_ev_pct: float = 15.0,
    max_odds: float = 5.5,
    source_label: str = "WALK_FORWARD_BACKTEST",
) -> dict:
    """
    Строгий хронологический Walk-Forward прогон БЕЗ заглядывания в будущее (Zero-Leakage):
    - Динамические средние голы считаются ОТДЕЛЬНО для каждой лиги только по уже сыгранным турам.
    - Байесовское сжатие по размеру выборки + ансамбль Dixon-Coles & Glicko-2 + потолок max_ev_pct.
    """
    ordered = sorted(historical_matches, key=lambda m: str(m.get("kickoff_at", "")))

    # Накопительная история строго ДО текущего матча
    team_home_gf: dict[str, list[float]] = defaultdict(list)
    team_home_ga: dict[str, list[float]] = defaultdict(list)
    team_away_gf: dict[str, list[float]] = defaultdict(list)
    team_away_ga: dict[str, list[float]] = defaultdict(list)
    league_home_goals: dict[str, list[float]] = defaultdict(list)
    league_away_goals: dict[str, list[float]] = defaultdict(list)
    elo: dict[str, float] = defaultdict(lambda: 1500.0)

    simulated_records: list[dict] = []
    by_league_records: dict[str, list[dict]] = defaultdict(list)
    matches_evaluated = 0

    for m in ordered:
        h = m["home_team"]
        a = m["away_team"]
        hg = int(m["home_goals"])
        ag = int(m["away_goals"])
        league_lbl = str(m.get("league") or "Unknown")

        h_played = len(team_home_gf[h]) + len(team_away_gf[h])
        a_played = len(team_home_gf[a]) + len(team_away_gf[a])

        # 1. ПРОГНОЗ (видим ТОЛЬКО прошлые туры!)
        if h_played >= min_matches_per_team and a_played >= min_matches_per_team and m.get("odds"):
            matches_evaluated += 1

            # Динамическое среднее голов ИМЕННО этой лиги (с байесовским сглаживанием на первых 20 играх)
            lg_h_list = league_home_goals[league_lbl]
            lg_a_list = league_away_goals[league_lbl]
            lg_n = len(lg_h_list)
            lg_avg_h = (sum(lg_h_list) + 15.0 * 1.45) / (lg_n + 15.0)
            lg_avg_a = (sum(lg_a_list) + 15.0 * 1.15) / (lg_n + 15.0)

            h_recent_gf = (team_home_gf[h] + team_away_gf[h])[-10:]
            h_recent_ga = (team_home_ga[h] + team_away_ga[h])[-10:]
            a_recent_gf = (team_away_gf[a] + team_home_gf[a])[-10:]
            a_recent_ga = (team_away_ga[a] + team_home_ga[a])[-10:]

            h_xg_avg = sum(h_recent_gf) / len(h_recent_gf) if h_recent_gf else lg_avg_h
            h_xga_avg = sum(h_recent_ga) / len(h_recent_ga) if h_recent_ga else lg_avg_a
            a_xg_avg = sum(a_recent_gf) / len(a_recent_gf) if a_recent_gf else lg_avg_a
            a_xga_avg = sum(a_recent_ga) / len(a_recent_ga) if a_recent_ga else lg_avg_h

            g_h = float(m["pre_glicko_home"]) if m.get("pre_glicko_home") is not None else elo[h]
            g_a = float(m["pre_glicko_away"]) if m.get("pre_glicko_away") is not None else elo[a]

            lam_h, lam_a = estimate_expected_goals(
                home_xg=h_xg_avg,
                home_xga=h_xga_avg,
                away_xg=a_xg_avg,
                away_xga=a_xga_avg,
                home_glicko=g_h,
                away_glicko=g_a,
                league_avg_home_goals=lg_avg_h,
                league_avg_away_goals=lg_avg_a,
                home_sample_size=h_played,
                away_sample_size=a_played,
            )
            probs = compute_match_probabilities(
                lam_h,
                lam_a,
                glicko_win_prob_home=m.get("glicko_win_prob_home"),
                glicko_win_prob_away=m.get("glicko_win_prob_away"),
            )
            opps = find_value_opportunities(
                probs, m["odds"], min_ev_pct=min_ev_pct, max_ev_pct=max_ev_pct, max_odds=max_odds
            )

            if opps:
                best = opps[0]
                outcome = evaluate_outcome(best.market, best.selection, hg, ag)
                if outcome is not None:
                    pnl = round((best.bookie_odds - 1.0) if outcome == 1 else -1.0, 4)
                    close_key = f"{best.market}:{best.selection}"
                    close_nv = (m.get("closing_novig_odds") or {}).get(close_key)
                    rec = {
                        "match_label": f"{h} vs {a}",
                        "league": league_lbl,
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
                    }
                    simulated_records.append(rec)
                    by_league_records[league_lbl].append(rec)

        # 2. ОБНОВЛЕНИЕ СТАТИСТИКИ СТРОГО ПОСЛЕ МАТЧА
        obs_h = float(m.get("home_xg") if m.get("home_xg") is not None else hg)
        obs_a = float(m.get("away_xg") if m.get("away_xg") is not None else ag)
        team_home_gf[h].append(obs_h)
        team_home_ga[h].append(obs_a)
        team_away_gf[a].append(obs_a)
        team_away_ga[a].append(obs_h)
        league_home_goals[league_lbl].append(float(hg))
        league_away_goals[league_lbl].append(float(ag))

        exp_h = 1.0 / (1.0 + 10.0 ** ((elo[a] - (elo[h] + 55.0)) / 400.0))
        res_h = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        k_factor = 22.0
        elo[h] += k_factor * (res_h - exp_h)
        elo[a] -= k_factor * (res_h - exp_h)

    report = evaluate_portfolio_truth(source_label, simulated_records)

    league_breakdown = []
    for lg, recs in sorted(by_league_records.items(), key=lambda kv: len(kv[1]), reverse=True):
        lr = evaluate_portfolio_truth(lg, recs)
        league_breakdown.append({
            "league": lg,
            "settled_count": lr.settled_count,
            "win_rate_pct": lr.win_rate_pct,
            "flat_profit_units": lr.flat_profit_units,
            "flat_yield_pct": lr.flat_yield_pct,
            "brier_model": lr.brier_model,
            "brier_bookie": lr.brier_bookie,
            "brier_skill_score": lr.brier_skill_score,
            "p_value": lr.p_value,
            "recommendation": (
                "KEEP"
                if (lr.flat_yield_pct > 0 and (lr.brier_skill_score or -1) >= -0.02 and lr.settled_count >= 25)
                else ("WATCH" if lr.settled_count < 30 else "DROP")
            ),
        })

    return {
        "source": source_label,
        "total_matches_input": len(ordered),
        "matches_evaluated": matches_evaluated,
        "report": asdict(report),
        "by_league": league_breakdown[:25],
    }


def generate_synthetic_season(num_teams: int = 18, seed: int = 42) -> list[dict]:
    """Генератор реалистичного футбольного сезона (306 матчей) для офлайн-самопроверки."""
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

        true_probs = compute_match_probabilities(lam_h, lam_a, calibration_temp=1.0)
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
