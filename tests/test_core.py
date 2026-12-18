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




def test_v35_analytics_powerups() -> None:
    from collectors.bzzoiro import (
        analyze_two_legged_tie,
        compute_confirmed_lineup_delta,
        compute_fatigue_index,
        summarize_referee_profile,
    )
    from collectors.clubelo import blend_elo_ensemble, match_clubelo_rating, parse_clubelo_csv
    from collectors.football_data import parse_football_data_csv
    from collectors.open_meteo import compute_weather_xg_adjustment
    from collectors.sharp_odds import evaluate_sharp_vs_soft
    from core.math_engine import estimate_expected_goals_v3

    # 1) Open-Meteo wind + rain + frost adjustment
    w_mult, w_notes = compute_weather_xg_adjustment({"temp_c": -6.0, "wind_ms": 13.5, "precip_mm": 3.0, "wmo_code": 63})
    assert 0.85 <= w_mult < 0.90 and len(w_notes) == 3

    # 2) ClubElo CSV parser + matcher + 3-rating ensemble
    ce_csv = "Rank,Club,Country,Level,Elo,From,To\n1,Bayern,GER,1,2045.3,2026-12-18,2026-12-18\n2,Arsenal,ENG,1,2030.1,2026-12-18,2026-12-18\n"
    ce_map = parse_clubelo_csv(ce_csv)
    assert match_clubelo_rating("FC Bayern München", ce_map)["elo"] == 2045.3
    assert match_clubelo_rating("Arsenal", ce_map)["elo"] == 2030.1
    ens = blend_elo_ensemble(2060.0, 2030.0, 1700.0)
    assert ens is not None and 1900 < ens < 2060

    # 3) Fatigue Index (congested schedule + long flight)
    ko = datetime(2026, 12, 20, 18, 0, tzinfo=timezone.utc)
    fat = compute_fatigue_index([
        {"event_date": "2026-12-18T18:00:00Z"},
        {"event_date": "2026-12-14T18:00:00Z"},
        {"event_date": "2026-12-11T18:00:00Z"},
        {"event_date": "2026-12-08T18:00:00Z"},
    ], ko, travel_distance_km=2800.0)
    assert fat is not None and fat["label"] == "Перегруз" and fat["xg_mult"] < 0.95

    # 4) Two-legged tie context
    tl = analyze_two_legged_tie(
        {"id": 500, "league_id": 2, "home_team_id": 20, "home_team": "Real Madrid", "away_team_id": 10, "away_team": "Arsenal", "event_date": "2026-04-08T19:00:00Z", "status": "finished", "home_score": 3, "away_score": 0},
        home_team_id=10, away_team_id=20,
    )
    assert tl is not None and tl["agg_home_diff"] == -3 and tl["home_mult"] > 1.0

    # 5) Strict referee summary
    rp = summarize_referee_profile({"id": 77, "name": "M. Oliver", "avg_yellow_cards": 5.1, "avg_red_cards": 0.28, "matches_total": 120})
    assert rp is not None and rp["is_strict"] is True

    # 6) Confirmed lineup missing-star delta
    lu = {
        "lineup_status": "confirmed",
        "lineups": {"home": {"startXI": [{"player_id": i, "name": f"P{i}"} for i in range(2, 13)]}},
    }
    squad = [
        {"id": 1, "name": "Star Striker", "position": "F", "market_value_eur": 120_000_000, "apps_365d": 40},
        *[{"id": i, "name": f"P{i}", "position": "M", "market_value_eur": 30_000_000, "apps_365d": 30} for i in range(2, 12)],
    ]
    delta = compute_confirmed_lineup_delta(lu, squad, "home", "Arsenal")
    assert delta is not None and "Star Striker" in delta["missing_stars"] and delta["att_mult"] < 1.0

    # 7) Math engine v3.5 integration (Open-Meteo + ClubElo + Fatigue + Two-Leg + Referee)
    lh, la, fl = estimate_expected_goals_v3(
        home_rating={"attack": 1.2, "defence": 0.7, "goals_for": 1.75, "goals_against": 0.9, "global_rating": 2040, "effective_matches": 40},
        away_rating={"attack": 1.0, "defence": 1.1, "goals_for": 1.30, "goals_against": 1.4, "global_rating": 1800, "effective_matches": 35},
        open_meteo_weather={"temp_c": 4.0, "wind_ms": 11.5, "precip_mm": 2.5},
        home_clubelo=2030.0,
        away_clubelo=1790.0,
        away_fatigue=fat,
        two_leg_context=tl,
        referee_profile=rp,
    )
    assert lh > 0.25 and la > 0.20 and len(fl) >= 4

    # 8) Football-Data.co.uk Pinnacle Closing Line parser
    fd_csv = (
        "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,B365H,B365D,B365A,AvgH,AvgD,AvgA,PSCH,PSCD,PSCA,Avg>2.5,Avg<2.5,PC>2.5,PC<2.5\n"
        "E0,16/08/2025,15:00,Arsenal,Wolves,2,0,1.25,6.00,11.00,1.24,6.10,11.50,1.22,6.50,13.00,1.60,2.30,1.58,2.45\n"
    )
    fd_rows = parse_football_data_csv(fd_csv, "E0")
    assert len(fd_rows) == 1 and "1X2:HOME" in fd_rows[0]["closing_novig_odds"] and "OU_2_5:OVER" in fd_rows[0]["closing_novig_odds"]

    # 9) Sharp vs Soft detector
    sh = evaluate_sharp_vs_soft("1X2", "HOME", 2.15, {"1X2": {"HOME": 1.92, "DRAW": 3.55, "AWAY": 4.30}})
    assert sh is not None and sh["sharp_agrees"] is True and sh["sharp_edge_pct"] > 5.0




def test_v36_global_and_stage2_features() -> None:
    from collectors.bzzoiro import (
        normalize_average_positions,
        normalize_heatmaps,
        parse_bzzoiro_consensus_odds_rows,
    )
    from collectors.football_data import FD_DIVISIONS, FD_EURO_DIVISIONS, FD_WORLD_DIVISIONS, parse_football_data_csv
    from collectors.open_meteo import fallback_coords_for_country
    from core.math_engine import compute_extended_and_combo_markets

    # 1) Open-Meteo global country fallback coordinates
    assert fallback_coords_for_country("Brazil") is not None
    assert fallback_coords_for_country("Japan") is not None
    assert fallback_coords_for_country("Russia") is not None

    # 2) Football-Data.co.uk all 38 divisions (22 Europe + 16 World /new/)
    assert len(FD_EURO_DIVISIONS) == 22
    assert len(FD_WORLD_DIVISIONS) == 16
    assert len(FD_DIVISIONS) == 38 and "RUS" in FD_WORLD_DIVISIONS and "BRA" in FD_WORLD_DIVISIONS

    world_csv = (
        "Country,League,Season,Date,Time,Home,Away,HG,AG,Res,PH,PD,PA,AvgH,AvgD,AvgA,PSCH,PSCD,PSCA\n"
        "Russia,Premier League,2024/2025,20/07/2024,17:30,Zenit,Krasnodar,2,1,H,1.70,3.80,5.00,1.72,3.75,4.90,1.65,3.95,5.30\n"
        "Russia,Premier League,2022/2023,20/07/2022,17:30,Zenit,Spartak,3,0,H,1.60,4.00,5.50,1.62,3.90,5.40,1.58,4.10,5.60\n"
    )
    rus_2425 = parse_football_data_csv(world_csv, div_code="RUS", season_filter="2425")
    assert len(rus_2425) == 1 and rus_2425[0]["home_team"] == "Zenit"
    assert "1X2:HOME" in rus_2425[0]["closing_novig_odds"]

    # 3) Extended odds (DC + DNB) & Combo/Corners markets
    ext_odds = parse_bzzoiro_consensus_odds_rows([
        {"event_id": 100, "market": "double_chance", "outcome": "1X", "decimal_odds": 1.32, "opening_decimal_odds": 1.35},
        {"event_id": 100, "market": "double_chance", "outcome": "12", "decimal_odds": 1.28, "opening_decimal_odds": 1.28},
        {"event_id": 100, "market": "double_chance", "outcome": "X2", "decimal_odds": 2.15, "opening_decimal_odds": 2.10},
        {"event_id": 100, "market": "draw_no_bet", "outcome": "HOME", "decimal_odds": 1.48, "opening_decimal_odds": 1.50},
        {"event_id": 100, "market": "draw_no_bet", "outcome": "AWAY", "decimal_odds": 2.85, "opening_decimal_odds": 2.80},
    ])
    assert ext_odds[100]["odds"]["DC"]["1X"] == 1.32
    assert ext_odds[100]["odds"]["DNB"]["HOME"] == 1.48

    combos = compute_extended_and_combo_markets(
        1.85, 1.15,
        market_odds=ext_odds[100]["odds"],
        bzz_prediction={"markets": {"corners": {"prob_over_85": 68.0, "prob_over_95": 55.5, "prob_over_105": 43.2}}},
    )
    assert len(combos["extended"]) == 5 and combos["extended"][0]["bookie_odds"] == 1.32
    assert len(combos["combos"]) == 10
    assert len(combos["corners"]) == 3 and combos["corners"][0]["prob_pct"] == 68.0

    # 4) Average positions & touch heatmaps normalization
    avg_p = normalize_average_positions({
        "home": [{"player_id": 1, "name": "B. Saka", "pos": "F", "x": 68.4, "y": 22.1, "n": 54}],
        "away": [{"player_id": 2, "name": "M. Salah", "pos": "F", "x": 71.0, "y": 80.5, "n": 49}],
    })
    assert len(avg_p["home"]) == 1 and avg_p["home"][0]["name"] == "B. Saka"

    hms = normalize_heatmaps(
        [{"player_id": 1, "team_id": 18, "minutes_played": 90, "points": [{"x": 70.1, "y": 20.5}, {"x": 75.2, "y": 25.0}]}],
        name_by_pid={1: "B. Saka"}, home_team_id=18, away_team_id=8,
    )
    assert len(hms) == 1 and hms[0]["name"] == "B. Saka" and hms[0]["side"] == "home" and hms[0]["touches"] == 2




def test_v37_bzzoiro_reserves_complete() -> None:
    from collectors.bzzoiro import (
        extract_corners_prob_over_95,
        extract_total_corners_from_stats,
        normalize_event_metadata,
        normalize_market_value_history,
        normalize_social_items,
        parse_bzzoiro_consensus_odds_rows,
    )
    from core.math_engine import compute_match_probabilities, find_value_opportunities
    from core.truth_engine import evaluate_outcome

    # 1) Total Corners 9.5 parsing + filtering out non-9.5 lines
    parsed_odds = parse_bzzoiro_consensus_odds_rows([
        {"event_id": 500, "market": "total_corners", "outcome": "over", "line": 9.5, "decimal_odds": 2.05, "opening_decimal_odds": 2.10},
        {"event_id": 500, "market": "total_corners", "outcome": "under", "line": 9.5, "decimal_odds": 1.80, "opening_decimal_odds": 1.78},
        {"event_id": 500, "market": "total_corners", "outcome": "over", "line": 8.5, "decimal_odds": 1.55},
        {"event_id": 500, "market": "double_chance", "outcome": "1X", "decimal_odds": 1.42},
        {"event_id": 500, "market": "double_chance", "outcome": "12", "decimal_odds": 1.32},
        {"event_id": 500, "market": "double_chance", "outcome": "X2", "decimal_odds": 2.10},
        {"event_id": 500, "market": "draw_no_bet", "outcome": "HOME", "decimal_odds": 1.65},
        {"event_id": 500, "market": "draw_no_bet", "outcome": "AWAY", "decimal_odds": 2.35},
    ])
    assert parsed_odds[500]["odds"]["CORNERS_95"]["OVER"] == 2.05
    assert parsed_odds[500]["odds"]["CORNERS_95"]["UNDER"] == 1.80
    assert parsed_odds[500]["odds"]["DC"]["1X"] == 1.42
    assert parsed_odds[500]["odds"]["DNB"]["HOME"] == 1.65

    # 2) Corners prob extractor + extended value search (DC, DNB, CORNERS_95)
    c95_p = extract_corners_prob_over_95({"markets": {"corners": {"prob_over_95": 54.0}}})
    assert c95_p == 0.54
    probs = compute_match_probabilities(1.9, 1.0)
    opps = find_value_opportunities(
        probs,
        parsed_odds[500]["odds"],
        min_ev_pct=2.0,
        max_ev_pct=30.0,
        bzz_corners_prob_over_95=c95_p,
    )
    mk_found = {o.market for o in opps}
    assert "CORNERS_95" in mk_found or "DC" in mk_found or "DNB" in mk_found

    # 3) Settlement for DC, DNB (including VOID=-1 on draw) & CORNERS_95
    assert evaluate_outcome("DC", "1X", 1, 1) == 1
    assert evaluate_outcome("DC", "12", 1, 1) == 0
    assert evaluate_outcome("DC", "X2", 0, 2) == 1
    assert evaluate_outcome("DNB", "HOME", 1, 1) == -1  # VOID
    assert evaluate_outcome("DNB", "HOME", 2, 1) == 1
    assert evaluate_outcome("DNB", "AWAY", 2, 1) == 0
    assert evaluate_outcome("CORNERS_95", "OVER", 1, 0, total_corners=10) == 1
    assert evaluate_outcome("CORNERS_95", "UNDER", 1, 0, total_corners=9) == 1
    assert extract_total_corners_from_stats({"home_stats": {"corner_kicks": 6}, "away_stats": {"corner_kicks": 5}}) == 11

    # 4) Metadata, Market Value history & Social normalizers
    meta = normalize_event_metadata({
        "kit_colours": {"home": {"primary": "#ef4444", "secondary": "#ffffff"}, "away": {"primary": "#1d4ed8"}},
        "fun_facts": ["Home team won 5 of last 6 meetings."],
        "preview": "Tight clash expected.",
    })
    assert meta is not None and meta["home_kit"]["primary"] == "#ef4444" and len(meta["fun_facts"]) == 1

    mv = normalize_market_value_history([
        {"date": "2026-06-01", "market_value_eur": 85_000_000, "team_name": "Arsenal"},
        {"date": "2024-06-01", "market_value_eur": 50_000_000, "team_name": "Arsenal"},
    ])
    assert len(mv) == 2 and mv[0]["date"] == "2024-06-01" and mv[1]["value_eur"] == 85_000_000

    soc = normalize_social_items([{"type": "video", "title": "Highlights", "url": "https://youtu.be/abc", "source": "Official"}])
    assert len(soc) == 1 and soc[0]["url"] == "https://youtu.be/abc"




def test_v38_analytics_and_product_features() -> None:
    from core.analytics_engine import (
        build_player_radar_summary,
        build_team_radar_summary,
        compute_justice_table,
        simulate_virtual_club_match,
    )
    from core.math_engine import compute_extended_and_combo_markets

    # 1) xPoints / Justice Table — detects overperforming & underperforming teams
    standings = {
        "is_grouped": False,
        "tables": [{
            "name": "",
            "rows": [
                {"position": 1, "team_id": 10, "team_name": "Lucky FC", "played": 15, "points": 36, "gf": 20, "ga": 18},
                {"position": 2, "team_id": 20, "team_name": "Unlucky Utd", "played": 15, "points": 18, "gf": 30, "ga": 14},
                {"position": 3, "team_id": 30, "team_name": "Balanced SC", "played": 15, "points": 22, "gf": 21, "ga": 20},
            ],
        }],
    }
    ratings = {
        10: {"goals_for": 1.25, "goals_against": 1.25},
        20: {"goals_for": 2.05, "goals_against": 0.90},
        30: {"goals_for": 1.40, "goals_against": 1.30},
    }
    jt = compute_justice_table(standings, ratings_by_team=ratings)
    assert jt["available"] is True and len(jt["rows"]) == 3
    assert jt["rows"][0]["team_name"] == "Unlucky Utd"
    assert jt["most_undervalued"]["team_name"] == "Unlucky Utd" and jt["most_undervalued"]["status"] == "UNDERVALUED"
    assert jt["most_overvalued"]["team_name"] == "Lucky FC" and jt["most_overvalued"]["status"] == "OVERVALUED"

    # 2) Club vs Club 6-axis Radar + Virtual Match Simulation
    c1 = build_team_radar_summary(
        1, {"name": "Arsenal", "country": "England"},
        {"goals_for": 2.1, "goals_against": 0.85, "global_rating": 2030, "global_rank": 3, "attack": 1.35, "defence": 0.65, "effective_matches": 40},
        {"overall": {"points_per_match": 2.3}, "home": {"points_per_match": 2.6}, "away": {"points_per_match": 2.0}},
        {"score": 25, "days_rest": 6.0, "matches_14d": 2, "label": "Норма", "xg_mult": 1.0},
        [{"market_value_eur": 90_000_000, "availability": "available"}],
        clubelo_val=2020.0,
    )
    c2 = build_team_radar_summary(
        2, {"name": "Midtable FC", "country": "England"},
        {"goals_for": 1.1, "goals_against": 1.55, "global_rating": 1620, "global_rank": 85, "attack": 0.90, "defence": 1.15, "effective_matches": 38},
        {"overall": {"points_per_match": 1.1}, "home": {"points_per_match": 1.3}, "away": {"points_per_match": 0.9}},
        {"score": 78, "days_rest": 2.5, "matches_14d": 5, "label": "Перегруз", "xg_mult": 0.935},
        [{"market_value_eur": 20_000_000, "availability": "injured"}],
        clubelo_val=1610.0,
    )
    assert len(c1["axes"]) == 6 and len(c2["axes"]) == 6
    assert c1["axes"][0]["score"] > c2["axes"][0]["score"]
    sim = simulate_virtual_club_match(c1, c2, neutral_ground=True)
    assert sim["p_club1_pct"] > sim["p_club2_pct"] and len(sim["top_scores"]) >= 3

    # 3) Player vs Player 6-axis Radar
    p_rad = build_player_radar_summary(
        101,
        {"name": "E. Haaland", "specific_position": "ST", "market_value_eur": 180_000_000, "current_team": {"id": 10, "name": "Man City"}},
        {"totals": {"matches": 10, "minutes": 880, "goals": 11, "assists": 2, "shots": 42, "xg": 9.4, "xa": 1.8, "avg_bsd_rating": 7.9}, "matches": []},
    )
    assert len(p_rad["axes"]) == 6 and p_rad["metrics"]["g_per_90"] > 1.0

    # 4) Extended Totals, Handicaps, 1st Half & 5x5 Scoreline Heatmap Matrix
    ext = compute_extended_and_combo_markets(1.9, 1.05)
    assert len(ext["totals_handicaps"]) == 15
    assert len(ext["score_matrix"]) == 5 and all(len(row) == 5 for row in ext["score_matrix"])
    assert sum(sum(row) for row in ext["score_matrix"]) > 85.0




def test_v39_full_russian_localization() -> None:
    from collectors.ru_bridge import translate_russian_query
    from core.i18n_ru import (
        expand_league_search_terms,
        localize_api_payload,
        localize_commentary_text,
        localize_country,
        localize_incident,
        localize_injury,
        localize_league,
        localize_person_name,
        localize_position,
        localize_shot_body,
        localize_shot_situation,
        localize_tactic,
        localize_team,
        localize_transfer_type,
        localize_zone_label,
    )

    # 1) Clubs, leagues & countries
    assert localize_team("FC Bayern München") == "Бавария"
    assert localize_team("Manchester City") == "Манчестер Сити"
    assert localize_team("Tottenham Hotspur") == "Тоттенхэм"
    assert localize_team("Willem II Tilburg") == "Виллем II"
    assert localize_team("SV 07 Elversberg") == "Эльферсберг"
    assert localize_team("Zenit St. Petersburg") == "Зенит"
    assert localize_country("England") == "Англия"
    assert localize_league("Premier League", "England") == "АПЛ (Премьер-лига)"
    assert localize_league("Liga Portugal Betclic", "Portugal") == "Примейра-лига"

    # 2) Play-by-play commentary translation
    c1 = localize_commentary_text(
        "Goal! Arsenal 2, Liverpool 1. Bukayo Saka (Arsenal) left footed shot from the centre of the box to the bottom left corner. Assisted by Martin Odegaard."
    )
    assert "ГОЛ!" in c1 and "Арсенал 2:1 Ливерпуль" in c1 and "Букайо Сака" in c1 and "левой ногой" in c1 and "Голевая передача: Мартин Эдегор" in c1

    c2 = localize_commentary_text("Corner, Arsenal. Conceded by Virgil van Dijk.")
    assert "Угловой: Арсенал" in c2 and "Вирджил ван Дейк" in c2

    # 3) Incidents, injuries, tactics, positions, transfers, shotmap & zones
    inc = localize_incident({"type": "card", "player": "Declan Rice", "reason": "Unsportsmanlike conduct"})
    assert inc["player"] == "Деклан Райс" and inc["reason"] == "Неспортивное поведение"
    assert localize_injury("Hamstring Injury (до 2027-01-10)") == "Травма задней поверхности бедра (до 2027-01-10)"
    assert localize_transfer_type("Loan") == "Аренда"
    assert localize_transfer_type("End of loan") == "Возврат из аренды"
    assert localize_position("CAM") == "АПЗ" and localize_position("GK") == "ВРТ"
    assert localize_tactic("counter_attacking") == "Контратакующий"
    assert localize_zone_label("Champions League qualification") == "Квалификация Лиги чемпионов"
    assert localize_shot_situation("fast-break") == "контратака"
    assert localize_shot_body("left-foot") == "левой ногой"
    assert localize_person_name("M. Arteta") == "М. Артета"

    # 4) Recursive API payload localizer preserves internal codes & SHA-256 hashes
    sample_payload = {
        "matches": [
            {
                "id": 1,
                "status": "SCHEDULED",
                "provider": "bzzoiro",
                "country": "England",
                "league": "Premier League",
                "home_team": "Arsenal",
                "away_team": "Liverpool FC",
                "best_signal": {"market": "1X2", "selection": "HOME", "odds": 2.1},
                "record_hash": "abcdef123456",
            }
        ],
        "commentary": [{"minute": 12, "text": "VAR Decision: Goal Cancelled."}],
        "incidents": [{"type": "card", "card_type": "red", "player": "Declan Rice", "reason": "Violent conduct"}],
        "best_xi": {"formation": "4-3-3", "players": [{"name": "Bukayo Saka", "team_name": "Arsenal", "position": "F"}]},
    }
    loc = localize_api_payload(sample_payload)
    m0 = loc["matches"][0]
    assert m0["home_team"] == "Арсенал" and m0["away_team"] == "Ливерпуль"
    assert m0["country"] == "Англия" and m0["league"] == "АПЛ (Премьер-лига)"
    assert m0["status"] == "SCHEDULED" and m0["best_signal"]["market"] == "1X2" and m0["record_hash"] == "abcdef123456"
    assert loc["commentary"][0]["text"] == "Решение VAR: гол отменён."
    assert loc["incidents"][0]["card_type"] == "red" and loc["incidents"][0]["reason"] == "Агрессивное поведение"
    assert loc["best_xi"]["players"][0]["position"] == "F" and loc["best_xi"]["players"][0]["name"] == "Букайо Сака"

    # 5) Russian reverse search for clubs, stars & leagues
    assert translate_russian_query("Бавария") in ("bayern", "Bayern")
    assert translate_russian_query("Холанн") == "erling haaland" or "haaland" in translate_russian_query("Холанн")
    assert "premier league" in expand_league_search_terms("АПЛ")
    assert "serie a" in expand_league_search_terms("Серия А")




def test_v40_free_portal_no_ai_and_sanitizer() -> None:
    from collectors.bzzoiro import bzzoiro_img_url
    from core.i18n_ru import localize_api_payload, sanitize_media_url, sanitize_public_text

    # 1) Media URLs must use local proxy /api/media/... without exposing upstream domain
    u1 = bzzoiro_img_url("team", 18, transparent=True)
    assert u1 == "/api/media/team/18?bg=1" and "bzzoiro" not in u1
    u2 = bzzoiro_img_url("player", 55, transparent=True, sor=True)
    assert u2 == "/api/media/player/55?sor=1&bg=1"

    # 2) Old DB media URLs are sanitized automatically
    assert sanitize_media_url("https://sports.bzzoiro.com/img/team/18/?bg=transparent") == "/api/media/team/18?bg=1"
    assert sanitize_media_url("https://sports.bzzoiro.com/img/player/9/?sor=true&bg=transparent") == "/api/media/player/9?sor=1&bg=1"

    # 3) Public text sanitizer hides upstream APIs & AI Scout, keeps CC BY 4.0 credits intact
    s1 = sanitize_public_text("Модель v3 (Bzzoiro ratings): EV +5% | Polymarket 62% | Pinnacle 1.95 | AI-Scout: OK")
    assert "bzzoiro" not in s1.lower() and "polymarket" not in s1.lower() and "pinnacle" not in s1.lower() and "ai-scout" not in s1.lower()

    s2 = sanitize_public_text("Источник: footbolno.ru (CC BY 4.0) и Open-Meteo")
    assert "footbolno.ru" in s2 and "Open-Meteo" in s2

    # 4) Recursive payload localizer masks provider & rewrites legacy logos
    payload = {
        "provider": "bzzoiro",
        "matches": [{
            "provider": "sstats",
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "home_logo": "https://sports.bzzoiro.com/img/team/18/?bg=transparent",
            "reasoning": "Bzzoiro + SStats + ClubElo",
        }],
    }
    clean = localize_api_payload(payload)
    assert clean["provider"] == "open"
    assert clean["matches"][0]["provider"] == "open"
    assert clean["matches"][0]["home_logo"] == "/api/media/team/18?bg=1"
    assert "bzzoiro" not in clean["matches"][0]["reasoning"].lower()
    assert "sstats" not in clean["matches"][0]["reasoning"].lower()


if __name__ == "__main__":
    test_v40_free_portal_no_ai_and_sanitizer()
    test_v39_full_russian_localization()
    test_v38_analytics_and_product_features()
    test_v37_bzzoiro_reserves_complete()
    test_v36_global_and_stage2_features()
    test_v35_analytics_powerups()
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
