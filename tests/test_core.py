import asyncio
from datetime import datetime, timedelta, timezone
from core.security import create_session_token, decode_session_token, hash_password, verify_password
from core.backtester import generate_synthetic_season, run_walk_forward_backtest
from core.math_engine import (
    compute_match_probabilities,
    estimate_expected_goals,
    find_value_opportunities,
    remove_vig,
)
from core.truth_engine import (
    compute_clv_pct,
    compute_prediction_hash,
    evaluate_portfolio_truth,
    verify_hash_chain,
)


def test_math_engine() -> None:
    lam_h, lam_a = estimate_expected_goals(
        home_xg=1.9, home_xga=0.9, away_xg=1.1, away_xga=1.5, home_glicko=1680, away_glicko=1490
    )
    assert lam_h > lam_a
    probs = compute_match_probabilities(lam_h, lam_a)
    assert abs((probs.p_home + probs.p_draw + probs.p_away) - 1.0) < 1e-4
    assert abs((probs.p_over_25 + probs.p_under_25) - 1.0) < 1e-4
    assert abs((probs.p_btts_yes + probs.p_btts_no) - 1.0) < 1e-4

    novig, margin = remove_vig({"HOME": 1.90, "DRAW": 3.50, "AWAY": 4.20})
    assert abs(sum(novig.values()) - 1.0) < 1e-6
    assert margin > 0

    opps = find_value_opportunities(
        probs,
        {"1X2": {"HOME": 2.02, "DRAW": 3.50, "AWAY": 4.10}},
        min_ev_pct=4.0,
    )
    assert len(opps) >= 1 and opps[0].selection == "HOME" and opps[0].ev_pct >= 4.0


def test_truth_hash_chain_and_tamper_detection() -> None:
    now = datetime.now(timezone.utc)
    ko = (now + timedelta(hours=3)).isoformat()
    cr = now.isoformat()

    h1 = compute_prediction_hash("GENESIS", 101, "SHADOW_A", "1X2", "HOME", 0.58, 1.95, ko, cr)
    h2 = compute_prediction_hash(h1, 102, "SHADOW_A", "OU_2_5", "OVER", 0.61, 1.85, ko, cr)

    records = [
        {
            "id": 1, "external_match_id": 101, "portfolio": "SHADOW_A", "market": "1X2",
            "selection": "HOME", "model_prob": 0.58, "odds_at_signal": 1.95,
            "kickoff_iso": ko, "created_iso": cr, "prev_hash": "GENESIS", "record_hash": h1,
        },
        {
            "id": 2, "external_match_id": 102, "portfolio": "SHADOW_A", "market": "OU_2_5",
            "selection": "OVER", "model_prob": 0.61, "odds_at_signal": 1.85,
            "kickoff_iso": ko, "created_iso": cr, "prev_hash": h1, "record_hash": h2,
        },
    ]
    assert verify_hash_chain(records)["is_valid"] is True

    # Имитация подделки коэффициента задним числом
    tampered = [dict(r) for r in records]
    tampered[0]["odds_at_signal"] = 2.25
    res = verify_hash_chain(tampered)
    assert res["is_valid"] is False and 1 in res["broken_ids"]


def test_walk_forward_backtest() -> None:
    season = generate_synthetic_season(num_teams=18, seed=42)
    out = run_walk_forward_backtest(season, min_matches_per_team=5, min_ev_pct=4.0)
    assert out["total_matches_input"] == 306
    assert out["matches_evaluated"] > 200
    rep = out["report"]
    assert rep["settled_count"] > 50
    assert rep["brier_model"] is not None and rep["brier_bookie"] is not None
    assert rep["p_value"] is not None
    assert len(rep["calibration_buckets"]) >= 2


def test_auth_and_clv() -> None:
    pw_hash = hash_password("Secret123!")
    assert verify_password("Secret123!", pw_hash) is True
    assert verify_password("WrongPass", pw_hash) is False
    tok = create_session_token(1, "admin@trueline.local", "ADMIN", "test-secret")
    dec = decode_session_token(tok, "test-secret")
    assert dec is not None and dec["role"] == "ADMIN"
    assert compute_clv_pct(2.10, 2.00) == 5.0




def test_sstats_query_parser() -> None:
    from collectors.sstats import parse_sstats_game
    sample = {
        "Id": 998877,
        "Date": "2026-12-16T19:45:00Z",
        "LeagueId": 39,
        "LeagueName": "Premier League",
        "CountryName": "England",
        "Year": 2026,
        "Status": 0,
        "HomeTeamId": 10,
        "HomeTeamName": "Arsenal",
        "AwayTeamId": 20,
        "AwayTeamName": "Liverpool",
        "Winner1": 2.25,
        "WinnerX": 3.40,
        "Winner2": 3.10,
        "GlickoRatingHome": 1710.0,
        "GlickoRatingAway": 1695.0,
        "GlickoXgHome": 1.65,
        "GlickoXgAway": 1.42,
    }
    parsed = parse_sstats_game(sample)
    assert parsed is not None
    assert parsed["external_id"] == 998877
    assert parsed["home_team"] == "Arsenal"
    assert parsed["home_glicko"] == 1710.0
    assert parsed["inline_odds"]["1X2"]["HOME"] == 2.25




def test_form_engine_splits_and_streaks() -> None:
    from core.form_engine import build_team_split_stats
    games = [
        {"kickoff_at": "2026-10-01T18:00:00Z", "home_team": "Arsenal", "away_team": "Everton", "home_goals": 2, "away_goals": 1},
        {"kickoff_at": "2026-10-08T18:00:00Z", "home_team": "Arsenal", "away_team": "Wolves", "home_goals": 3, "away_goals": 1},
        {"kickoff_at": "2026-10-15T18:00:00Z", "home_team": "Chelsea", "away_team": "Arsenal", "home_goals": 1, "away_goals": 2},
    ]
    splits = build_team_split_stats(games)
    ars = splits["arsenal"]
    assert ars.matches_all == 3 and ars.matches_home == 2 and ars.matches_away == 1
    assert ars.ppg_all == 3.0 and ars.ppg_home == 3.0 and ars.ppg_away == 3.0
    assert ars.btts_pct_all == 100.0 and ars.over25_pct_all == 100.0
    assert ars.form_last5 == ["W", "W", "W"]
    assert any("побед подряд" in s for s in ars.streaks)
    assert any("ОЗ" in s for s in ars.streaks)


def test_sstats_backtest_converter_and_by_league() -> None:
    from core.backtester import convert_sstats_rows_to_backtest
    raw_rows = [
        {
            "Id": i,
            "Date": f"2025-09-{(i % 25) + 1:02d}T16:00:00Z",
            "LeagueId": 39,
            "LeagueName": "Premier League",
            "CountryName": "England",
            "Year": 2025,
            "Status": 8,
            "HomeTeamId": 1,
            "HomeTeamName": "TeamA" if i % 2 == 0 else "TeamB",
            "AwayTeamId": 2,
            "AwayTeamName": "TeamB" if i % 2 == 0 else "TeamA",
            "ScoreHomeFT": 2,
            "ScoreAwayFT": 1,
            "Winner1": 2.15,
            "WinnerX": 3.40,
            "Winner2": 3.30,
            "GlickoRatingHome": 1650.0,
            "GlickoRatingAway": 1520.0,
        }
        for i in range(1, 16)
    ]
    conv = convert_sstats_rows_to_backtest(raw_rows)
    assert len(conv) == 15
    res = run_walk_forward_backtest(conv, min_matches_per_team=3, min_ev_pct=1.0, source_label="SSTATS_TEST")
    assert res["matches_evaluated"] > 0
    assert isinstance(res["by_league"], list)




def test_v21_calibration_and_noise_cap() -> None:
    lam_h, lam_a = estimate_expected_goals(
        home_xg=2.1, home_xga=0.8, away_xg=1.0, away_xga=1.6,
        home_glicko=1720, away_glicko=1480,
        league_avg_home_goals=1.35, league_avg_away_goals=1.05,
        home_sample_size=6, away_sample_size=6,
    )
    probs = compute_match_probabilities(
        lam_h, lam_a, glicko_win_prob_home=0.62, glicko_win_prob_away=0.16
    )
    assert abs((probs.p_home + probs.p_draw + probs.p_away) - 1.0) < 1e-4
    # Фейковый «супервалуй» (+40% EV) должен быть отфильтрован потолком max_ev_pct=15.0
    fake_opps = find_value_opportunities(
        probs,
        {"1X2": {"HOME": 2.90, "DRAW": 3.50, "AWAY": 2.80}},
        min_ev_pct=3.5,
        max_ev_pct=15.0,
    )
    assert all(3.5 <= o.ev_pct <= 15.0 for o in fake_opps)




def test_utc_normalization() -> None:
    naive = datetime(2026, 12, 16, 18, 0, 0)
    aware = datetime(2026, 12, 16, 17, 0, 0, tzinfo=timezone.utc)
    norm = naive.replace(tzinfo=timezone.utc) if naive.tzinfo is None else naive.astimezone(timezone.utc)
    assert (norm - aware).total_seconds() == 3600.0




def test_hash_stability_naive_vs_aware() -> None:
    h_aware = compute_prediction_hash(
        "GENESIS", 555, "SHADOW_A", "1X2", "HOME", 0.55, 2.05,
        "2026-12-16T18:00:00.123456+00:00", "2026-12-16T12:00:00.654321+00:00"
    )
    h_naive = compute_prediction_hash(
        "GENESIS", 555, "SHADOW_A", "1X2", "HOME", 0.55, 2.05,
        "2026-12-16T18:00:00", "2026-12-16T12:00:00"
    )
    assert h_aware == h_naive




def test_sports_news_classifier_and_matcher() -> None:
    from collectors.sports_news import classify_news_item, text_mentions_team

    cat, score = classify_news_item("Arsenal striker ruled out with hamstring injury", "Will miss two weeks")
    assert cat == "injury" and score < 0

    cat_ru, _ = classify_news_item("Главный тренер Спартака отправлен в отставку", "")
    assert cat_ru == "coach"

    cat_noise, _ = classify_news_item("Transfer rumour: Arsenal linked with new midfielder", "Gossip column")
    assert cat_noise is None

    assert text_mentions_team("Man Utd suffer huge injury blow ahead of derby", "Manchester United") is True
    assert text_mentions_team("Нападающий Барселоны пропустит матч из-за травмы", "Barcelona") is True
    assert text_mentions_team("Chelsea goalkeeper doubt for weekend", "Arsenal") is False




def test_build_accuracy_series() -> None:
    from core.truth_engine import build_accuracy_series
    rows = [
        {"id": 1, "match_label": "A vs B", "kickoff_at": "2026-12-10T18:00:00Z", "kickoff_msk": "10.12", "model_prob": 0.55, "bookie_novig_prob": 0.50, "odds_at_signal": 2.00, "status": "WON", "outcome": 1, "flat_pnl": 1.0},
        {"id": 2, "match_label": "C vs D", "kickoff_at": "2026-12-11T18:00:00Z", "kickoff_msk": "11.12", "model_prob": 0.45, "bookie_novig_prob": 0.42, "odds_at_signal": 2.30, "status": "LOST", "outcome": 0, "flat_pnl": -1.0},
        {"id": 3, "match_label": "E vs F", "kickoff_at": "2026-12-12T18:00:00Z", "kickoff_msk": "12.12", "model_prob": 0.60, "bookie_novig_prob": 0.55, "odds_at_signal": 1.85, "status": "WON", "outcome": 1, "flat_pnl": 0.85},
    ]
    res = build_accuracy_series(rows)
    assert res["summary"]["total"] == 3
    assert res["summary"]["won"] == 2
    assert res["summary"]["winrate_pct"] == 66.7
    assert res["summary"]["flat_pnl_units"] == 0.85
    assert len(res["series"]) == 3
    assert res["series"][-1]["cum_winrate_pct"] == 66.7


if __name__ == "__main__":
    test_build_accuracy_series()
    test_sports_news_classifier_and_matcher()
    test_hash_stability_naive_vs_aware()
    test_utc_normalization()
    test_v21_calibration_and_noise_cap()
    test_form_engine_splits_and_streaks()
    test_sstats_backtest_converter_and_by_league()
    test_sstats_query_parser()
    test_math_engine()
    test_truth_hash_chain_and_tamper_detection()
    test_walk_forward_backtest()
    test_auth_and_clv()
    print("ALL CORE TESTS PASSED!")
