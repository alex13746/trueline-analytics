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




def test_form_engine_dedupe_and_team_ids() -> None:
    from core.form_engine import build_team_split_maps
    games = [
        {"external_id": 1, "league_id": 39, "kickoff_at": "2026-09-01T18:00:00Z", "home_team_id": 10, "home_team": "Arsenal FC", "away_team_id": 20, "away_team": "Everton", "home_goals": 2, "away_goals": 0},
        # Дубликат того же матча (external_id=1) с чуть другим написанием имени
        {"external_id": 1, "league_id": 39, "kickoff_at": "2026-09-01T18:00:00Z", "home_team_id": 10, "home_team": "Arsenal", "away_team_id": 20, "away_team": "Everton", "home_goals": 2, "away_goals": 0},
        {"external_id": 2, "league_id": 39, "kickoff_at": "2026-09-08T18:00:00Z", "home_team_id": 30, "home_team": "Chelsea", "away_team_id": 10, "away_team": "Arsenal", "home_goals": 1, "away_goals": 3},
    ]
    by_name, by_id, lg_avgs = build_team_split_maps(games)
    assert by_id[10].matches_all == 2  # не должно задвоиться!
    assert by_id[10].ppg_all == 3.0
    assert 39 in lg_avgs
    assert lg_avgs[39][0] > 0 and lg_avgs[39][1] > 0




def test_bzzoiro_v3_pipeline_and_math() -> None:
    from collectors.bzzoiro import (
        BZZOIRO_ID_OFFSET,
        compute_injury_impact,
        decode_bzzoiro_external_id,
        encode_bzzoiro_external_id,
        extract_team_motivation,
        parse_bzzoiro_consensus_odds_rows,
        parse_bzzoiro_event,
        parse_bzzoiro_form_to_split,
    )
    from core.math_engine import estimate_expected_goals_v3, evaluate_polymarket_alignment

    # 1) External ID encoding without SStats collisions
    enc = encode_bzzoiro_external_id(223510)
    assert enc == BZZOIRO_ID_OFFSET + 223510
    assert decode_bzzoiro_external_id(enc) == 223510

    # 2) Event parser
    ev = parse_bzzoiro_event({
        "id": 223510,
        "league_id": 1,
        "league_name": "Premier League",
        "country": "England",
        "home_team_id": 18,
        "home_team": "Arsenal",
        "away_team_id": 8,
        "away_team": "West Ham United",
        "event_date": "2026-12-20T15:00:00+00:00",
        "status": "upcoming",
        "derby": True,
        "neutral_ground": False,
        "weather": {"code": 3, "description": "rain", "temperature_c": 7},
        "home_coach": {"id": 10, "name": "M. Arteta", "tactical_profile": "attacking", "defensive_line": "high"},
    })
    assert ev is not None and ev["provider"] == "bzzoiro" and ev["derby"] is True and ev["weather"]["code"] == 3

    # 3) Form direction reversal (Bzzoiro most-recent-first -> UI oldest-to-newest)
    sp = parse_bzzoiro_form_to_split({
        "overall": {"matches": 10, "goals_for": 22, "goals_against": 9, "points_per_match": 2.2, "form": "WWWDL"},
        "home": {"matches": 5, "goals_for": 13, "goals_against": 4, "points_per_match": 2.6, "form": "WWWWD"},
        "vs_stronger": {"matches": 4, "points_per_match": 1.5},
    }, is_home=True)
    assert sp["form5"] == ["L", "D", "W", "W", "W"]
    assert any("побед подряд" in s for s in sp["streaks"])

    # 4) Injury impact
    inj = compute_injury_impact([
        {"id": 1, "name": "Star Forward", "position": "F", "availability": "injured", "injury_type": "Knee", "market_value_eur": 80_000_000, "apps_365d": 35},
        {"id": 2, "name": "Midfielder", "position": "M", "availability": "available", "market_value_eur": 50_000_000, "apps_365d": 30},
        {"id": 3, "name": "Defender", "position": "D", "availability": "available", "market_value_eur": 40_000_000, "apps_365d": 30},
    ], team_name="Arsenal")
    assert 0.88 <= inj["att_mult"] < 1.0 and inj["missing_count"] == 1

    # 5) Math v3 (ratings + rain + injuries)
    lam_h, lam_a, factors = estimate_expected_goals_v3(
        home_rating={"attack": 1.25, "defence": 0.65, "goals_for": 1.80, "goals_against": 0.85, "global_rating": 2050, "effective_matches": 40},
        away_rating={"attack": 0.95, "defence": 1.15, "goals_for": 1.25, "goals_against": 1.55, "global_rating": 1720, "effective_matches": 35},
        home_form=sp,
        home_injury=inj,
        weather_code=3,
        neutral_ground=False,
    )
    assert lam_h > lam_a and len(factors) >= 2

    # 6) Consensus odds + opening/closing CLV parser
    parsed_odds = parse_bzzoiro_consensus_odds_rows([
        {"event_id": 223510, "market": "1x2", "outcome": "HOME", "decimal_odds": 1.65, "opening_decimal_odds": 1.80, "closing_decimal_odds": 1.60, "bookmaker_count": 14},
        {"event_id": 223510, "market": "1x2", "outcome": "DRAW", "decimal_odds": 3.90, "opening_decimal_odds": 3.70, "closing_decimal_odds": 4.00, "bookmaker_count": 14},
        {"event_id": 223510, "market": "1x2", "outcome": "AWAY", "decimal_odds": 5.20, "opening_decimal_odds": 4.80, "closing_decimal_odds": 5.40, "bookmaker_count": 14},
    ])
    assert parsed_odds[223510]["odds"]["1X2"]["HOME"] == 1.65
    assert parsed_odds[223510]["closing"]["1X2"]["HOME"] == 1.60
    assert parsed_odds[223510]["drop_pct"]["1X2:HOME"] > 0

    # 7) Polymarket alignment & season motivation
    pm_al = evaluate_polymarket_alignment("1X2", "HOME", 0.62, 0.56, {
        "markets": {"1x2": {"home": 0.60, "draw": 0.22, "away": 0.18}},
        "liquidity": {"volume_24hr": 18000, "open_interest": 40000},
    })
    assert pm_al is not None and pm_al["agrees"] is True

    mot = extract_team_motivation({
        "available": True,
        "zones": [{"key": "cl", "type": "qualification"}, {"key": "rel", "type": "relegation"}],
        "teams": [{"team_id": 18, "exp_position": 1.5, "exp_points": 80.3, "p_first": 0.68, "zones": {"cl": 0.97, "rel": 0.0}, "remaining": 20}],
    }, 18)
    assert mot is not None and mot["title_pct"] == 68.0 and mot["qual_pct"] == 97.0




def test_bzzoiro_stage2_match_center_and_standings() -> None:
    from collectors.bzzoiro import (
        clean_shotmap,
        normalize_momentum,
        normalize_player_stats_rows,
        normalize_standings_payload,
        parse_bzzoiro_event,
        parse_standings_to_team_form,
    )

    # 1) Real Bzzoiro keys (is_local_derby, is_neutral_ground, travel_distance_km, venue_id)
    ev = parse_bzzoiro_event({
        "id": 654414,
        "league_id": 68,
        "home_team_id": 718,
        "home_team": "Thailand",
        "away_team_id": 2249,
        "away_team": "Indonesia",
        "event_date": "2026-12-20T15:00:00+00:00",
        "status": "upcoming",
        "is_local_derby": True,
        "is_neutral_ground": True,
        "travel_distance_km": 2300.5,
        "venue_id": 531,
    })
    assert ev is not None
    assert ev["derby"] is True
    assert ev["neutral_ground"] is True
    assert ev["travel_distance"] == 2300.5
    assert ev["venue"] is not None and ev["venue"]["id"] == 531

    # 2) Shotmap cleaning: drop shootouts + dedupe (home, min, player_id)
    shots = clean_shotmap([
        {"player_id": 10, "home": True, "min": 23, "type": "goal", "sit": "assisted", "pos": {"x": 88.2, "y": 44.1}, "xg": 0.34, "xgot": 0.61, "xg_estimated": False},
        # Duplicate row for same player/minute/side
        {"player_id": 10, "home": True, "min": 23, "type": "goal", "sit": "open-play", "pos": {"x": 88.0, "y": 44.0}, "xg": 0.30, "xg_estimated": False},
        # Shootout attempt must be excluded
        {"player_id": 11, "home": False, "min": 121, "type": "goal", "sit": "shootout", "pos": {"x": 89.0, "y": 50.0}, "xg": None},
        {"player_id": 22, "home": False, "min": 67, "type": "save", "sit": "corner", "pos": {"x": 91.5, "y": 52.0}, "xg": 0.18, "xg_estimated": True},
    ])
    assert len(shots) == 2
    assert shots[0]["type"] == "goal" and shots[1]["type"] == "save"

    # 3) Momentum normalization (unbounded v)
    mom = normalize_momentum([
        {"m": 1, "v": 15},
        {"m": 45.5, "v": -215},
        {"m": 88, "v": 315},
    ])
    assert mom["max_abs"] == 315.0 and len(mom["points"]) == 3

    # 4) Player BSD ratings: filter minutes_played > 0 and sort desc
    ps = normalize_player_stats_rows([
        {"player_id": 1, "player_name": "Unused Sub", "team_id": 18, "minutes_played": 0, "rating": None, "bsd_rating": None},
        {"player_id": 2, "player_name": "Star FW", "team_id": 18, "position": "F", "minutes_played": 90, "bsd_rating": 8.4, "goals": 2, "bsd_rating_breakdown": {"attacking": 1.2}},
        {"player_id": 3, "player_name": "Mid", "team_id": 18, "position": "M", "minutes_played": 78, "bsd_rating": 7.1, "goals": 0},
        {"player_id": 4, "player_name": "Away GK", "team_id": 8, "position": "G", "minutes_played": 90, "bsd_rating": 7.6},
    ], home_team_id=18, away_team_id=8)
    assert len(ps["home"]) == 2 and ps["home"][0]["name"] == "Star FW"
    assert len(ps["away"]) == 1 and ps["away"][0]["bsd_rating"] == 7.6

    # 5) Standings normalization & form backfill
    st_payload = {
        "standings": [
            {"position": 1, "team_id": 18, "team_name": "Arsenal", "played": 15, "won": 11, "drawn": 3, "lost": 1, "goals_for": 33, "goals_against": 11, "points": 36, "form": "WWDWW", "live": True, "zone": {"key": "cl", "label": "Champions League", "type": "qualification"}},
            {"position": 20, "team_id": 99, "team_name": "Bottom FC", "played": 15, "won": 2, "drawn": 3, "lost": 10, "goals_for": 10, "goals_against": 30, "points": 9, "form": "LLDLL", "zone": {"key": "rel", "label": "Relegation", "type": "relegation"}},
        ],
        "zones": [{"key": "cl", "label": "Champions League", "type": "qualification", "from": 1, "to": 4}],
    }
    norm_st = normalize_standings_payload(st_payload)
    assert norm_st["is_grouped"] is False and len(norm_st["tables"][0]["rows"]) == 2
    assert norm_st["tables"][0]["rows"][0]["live"] is True
    assert norm_st["tables"][0]["rows"][0]["ppg"] == 2.4

    tf = parse_standings_to_team_form(st_payload)
    assert tf[18]["ppg_all"] == 2.4 and tf[18]["form5"] == ["W", "W", "D", "W", "W"]




def test_stage3_multiyear_fixtures_and_player_log() -> None:
    from collectors.bzzoiro import aggregate_player_match_log, build_split_from_team_fixtures

    # 1) Multi-year finished fixtures fallback across 2024-2026
    fixtures = [
        {"id": 1001, "league_id": 10, "home_team_id": 176, "home_team": "Sparta Rotterdam", "away_team_id": 170, "away_team": "Fortuna", "event_date": "2024-11-01T18:00:00Z", "status": "finished", "home_score": 2, "away_score": 1},
        {"id": 1002, "league_id": 10, "home_team_id": 180, "home_team": "AZ", "away_team_id": 176, "away_team": "Sparta Rotterdam", "event_date": "2025-04-12T18:00:00Z", "status": "finished", "home_score": 1, "away_score": 1},
        {"id": 1003, "league_id": 10, "home_team_id": 176, "home_team": "Sparta Rotterdam", "away_team_id": 171, "away_team": "NEC", "event_date": "2025-09-20T18:00:00Z", "status": "finished", "home_score": 3, "away_score": 0},
        {"id": 1004, "league_id": 10, "home_team_id": 142, "home_team": "Utrecht", "away_team_id": 176, "away_team": "Sparta Rotterdam", "event_date": "2026-02-14T18:00:00Z", "status": "finished", "home_score": 0, "away_score": 2},
        {"id": 1005, "league_id": 10, "home_team_id": 176, "home_team": "Sparta Rotterdam", "away_team_id": 174, "away_team": "Heerenveen", "event_date": "2026-10-03T18:00:00Z", "status": "finished", "home_score": 2, "away_score": 2},
    ]
    sp = build_split_from_team_fixtures(176, fixtures, is_home=False)
    assert sp["matches_all"] == 5
    assert sp["matches_away"] == 2
    assert sp["ppg_all"] == 2.2
    assert sp["history_years"] == [2024, 2025, 2026]
    assert sp["form5"] == ["W", "D", "W", "W", "D"]

    # 2) Player match-log aggregator (ignores 0-minute unused subs)
    agg = aggregate_player_match_log([
        {"event_id": 1, "event_date": "2026-12-01T18:00:00Z", "minutes_played": 0, "goals": 0, "bsd_rating": None},
        {"event_id": 2, "event_date": "2026-12-05T18:00:00Z", "minutes_played": 90, "goals": 2, "assists": 1, "total_shots": 5, "expected_goals": 1.12, "bsd_rating": 8.6},
        {"event_id": 3, "event_date": "2026-12-12T18:00:00Z", "minutes_played": 82, "goals": 0, "assists": 1, "total_shots": 3, "expected_goals": 0.48, "bsd_rating": 7.4},
    ])
    assert agg["totals"]["matches"] == 2
    assert agg["totals"]["goals"] == 2 and agg["totals"]["assists"] == 2
    assert agg["totals"]["avg_bsd_rating"] == 8.0
    assert len(agg["matches"]) == 2




def test_russian_football_bridge_v33() -> None:
    from collectors.ru_bridge import (
        build_russian_standings_and_projections,
        match_russian_team_to_bzz,
        rank_search_teams,
        translate_russian_query,
    )

    # 1) Cyrillic -> Latin search mapping & transliteration
    assert translate_russian_query("Зенит") == "Zenit"
    assert translate_russian_query("Спартак") == "Spartak Moscow"
    assert translate_russian_query("ЦСКА") == "CSKA Moscow"
    assert translate_russian_query("Глушенков") == "glushenkov"
    assert translate_russian_query("Haaland") == "Haaland"

    # 2) Senior club ranking (Zenit 1331 Russia > Zenit-2 8070)
    ranked = rank_search_teams([
        {"id": 8070, "name": "Zenit-2 St. Petersburg", "country": ""},
        {"id": 8072, "name": "Zenit St. Petersburg U20", "country": ""},
        {"id": 1331, "name": "Zenit St. Petersburg", "country": "Russia"},
    ], prefer_russia=True)
    assert ranked[0]["id"] == 1331

    # 3) SStats <-> Bzzoiro Russian club matching
    bzz_ru = [
        {"id": 8070, "name": "Zenit-2 St. Petersburg"},
        {"id": 1331, "name": "Zenit St. Petersburg"},
        {"id": 1329, "name": "CSKA Moscow"},
        {"id": 2385, "name": "Dynamo Moscow"},
        {"id": 2335, "name": "Dinamo Makhachkala"},
        {"id": 2344, "name": "Akron Togliatti"},
    ]
    assert match_russian_team_to_bzz("Zenit", bzz_ru) == 1331
    assert match_russian_team_to_bzz("PFC CSKA Moscow", bzz_ru) == 1329
    assert match_russian_team_to_bzz("Dinamo Makhachkala", bzz_ru) == 2335
    assert match_russian_team_to_bzz("Akron", bzz_ru) == 2344

    # 4) RPL Standings & Monte Carlo Projections
    clubs = ["Zenit", "Krasnodar", "Spartak Moscow", "CSKA Moscow", "Dynamo Moscow", "Lokomotiv Moscow"]
    fin_games = []
    gid = 1
    for i, h in enumerate(clubs):
        for j, a in enumerate(clubs):
            if i != j and (i + j) % 2 == 0:
                hg = 2 if i < j else 1
                ag = 0 if i < j else 1
                fin_games.append({
                    "external_id": gid,
                    "kickoff_at": f"2026-09-{(gid % 25) + 1:02d}T16:00:00Z",
                    "home_team_id": i + 1, "home_team": h,
                    "away_team_id": j + 1, "away_team": a,
                    "home_goals": hg, "away_goals": ag,
                    "home_glicko": 1700 - i * 30, "away_glicko": 1700 - j * 30,
                })
                gid += 1

    st, proj, s_lbl = build_russian_standings_and_projections(
        league_id=235,
        finished_games=fin_games,
        upcoming_games=[],
        bzz_ru_teams=bzz_ru,
        img_url_fn=lambda t, tid: f"https://img/{t}/{tid}/" if tid else None,
        n_sims=300,
    )
    assert s_lbl == "2026/27"
    assert len(st["tables"][0]["rows"]) == 6
    assert st["tables"][0]["rows"][0]["team_name"] == "Zenit"
    assert st["tables"][0]["rows"][0]["team_id"] == 1331
    assert proj is not None and proj["available"] is True and len(proj["teams"]) == 6




def test_footbolno_open_data_v34() -> None:
    from collectors.footbolno import (
        parse_footbolno_league_json,
        parse_footbolno_leagues,
        parse_footbolno_matches_csv,
        pick_featured_russian_leagues,
    )
    from collectors.ru_bridge import (
        _rpl_zones,
        _zone_for_pos,
        compute_multiyear_ru_team_stats,
        match_russian_team_to_bzz,
    )

    # 1) Leagues directory & featured Russian leagues picker
    lgs = parse_footbolno_leagues({
        "leagues": [
            {"id": 235, "name": "Российская Премьер-Лига", "country": "Россия", "matches_count": 2500},
            {"id": 236, "name": "Первая лига (ФНЛ)", "country": "Россия", "matches_count": 3100},
            {"id": 300, "name": "Кубок России", "country": "Россия", "matches_count": 900},
            {"id": 501, "name": "Медиалига", "country": "Россия", "matches_count": 240},
            {"id": 39, "name": "Английская Премьер-Лига", "country": "Англия", "matches_count": 4000},
        ]
    })
    ru_lgs = [x for x in lgs if x["is_russian"]]
    assert len(ru_lgs) == 4
    feat = pick_featured_russian_leagues(ru_lgs)
    assert feat[0]["id"] == 235 and any(x["id"] == 236 for x in feat)

    # 2) CSV matches parser (all documented columns + Moscow time + penalties + attendance)
    sample_csv = (
        "match_id,league_id,league,season,date_utc,date_msk,time_confirmed,round,home_id,away_id,home,away,home_goals,away_goals,home_pens,away_pens,status,venue,city,venue_ru,city_ru,attendance\n"
        "m1,235,РПЛ,2026/27,2026-08-10T16:30:00Z,2026-08-10 19:30,1,4,t1,t2,Зенит,Спартак,2,1,,,finished,Gazprom Arena,SPB,Газпром Арена,Санкт-Петербург,48500\n"
        "m2,235,РПЛ,2026/27,2026-08-17T14:00:00Z,2026-08-17 17:00,1,5,t2,t3,Спартак,ЦСКА,1,1,4,3,finished,Lukoil Arena,MSK,Лукойл Арена,Москва,39200\n"
        "m3,235,РПЛ,2026/27,2027-03-01T14:00:00Z,2027-03-01 17:00,1,19,t1,t3,Зенит,ЦСКА,,,,,scheduled,Gazprom Arena,SPB,Газпром Арена,Санкт-Петербург,\n"
    )
    matches = parse_footbolno_matches_csv(sample_csv, league_id_default=235)
    assert len(matches) == 3
    assert matches[0]["status"] == "FINISHED" and matches[0]["attendance"] == 48500 and matches[0]["venue"] == "Газпром Арена"
    assert matches[1]["home_pens"] == 4 and matches[1]["away_pens"] == 3
    assert matches[2]["status"] == "SCHEDULED"

    # 3) Multi-year Russian team stats aggregation (Cyrillic -> normalized Latin key)
    my_stats = compute_multiyear_ru_team_stats(matches)
    assert "zenit" in my_stats and my_stats["zenit"]["ppg_all"] == 3.0
    assert "spartak moscow" in my_stats and my_stats["spartak moscow"]["matches_all"] == 2

    # 4) League JSON (Standings + Top Scorers) + Cyrillic team matching to Bzzoiro crests
    bzz_ru = [
        {"id": 1331, "name": "Zenit St. Petersburg"},
        {"id": 1329, "name": "CSKA Moscow"},
    ]
    assert match_russian_team_to_bzz("Зенит", bzz_ru) == 1331
    assert match_russian_team_to_bzz("ЦСКА", bzz_ru) == 1329

    lg_parsed = parse_footbolno_league_json(
        payload={
            "name": "РПЛ",
            "season": "2026/27",
            "updated": "2026-12-18T12:00:00Z",
            "standings": [
                {"position": 1, "team": "Зенит", "played": 17, "won": 12, "drawn": 3, "lost": 2, "goals_for": 36, "goals_against": 12, "points": 39, "form": "ВВНВВ"},
            ],
            "scorers": [
                {"rank": 1, "player": "Максим Глушенков", "team": "Зенит", "goals": 13, "penalties": 2, "matches": 15},
            ],
        },
        league_id=235,
        bzz_ru_teams=bzz_ru,
        match_team_fn=match_russian_team_to_bzz,
        img_url_fn=lambda t, tid: f"https://img/{t}/{tid}/" if tid else None,
        zones_fn=_rpl_zones,
        zone_for_pos_fn=_zone_for_pos,
    )
    assert lg_parsed["standings"] is not None
    assert lg_parsed["standings"]["tables"][0]["rows"][0]["team_id"] == 1331
    assert lg_parsed["standings"]["tables"][0]["rows"][0]["form"] == ["W", "W", "D", "W", "W"]
    assert len(lg_parsed["top_scorers"]) == 1 and lg_parsed["top_scorers"][0]["value"] == "13 (2 пен.)"


if __name__ == "__main__":
    test_footbolno_open_data_v34()
    test_russian_football_bridge_v33()
    test_stage3_multiyear_fixtures_and_player_log()
    test_bzzoiro_stage2_match_center_and_standings()
    test_bzzoiro_v3_pipeline_and_math()
    test_form_engine_dedupe_and_team_ids()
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
