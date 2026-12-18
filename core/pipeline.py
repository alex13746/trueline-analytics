import json
from datetime import datetime, timedelta, timezone
import aiohttp
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession
from collectors.bzzoiro import (
    BzzoiroClient,
    analyze_two_legged_tie,
    compute_confirmed_lineup_delta,
    compute_fatigue_index,
    extract_corners_prob_over_95,
    extract_total_corners_from_stats,
    summarize_referee_profile,
    build_split_from_team_fixtures,
    bzzoiro_img_url,
    compute_injury_impact,
    decode_bzzoiro_external_id,
    extract_team_motivation,
    parse_bzzoiro_consensus_odds_rows,
    parse_bzzoiro_event,
    parse_bzzoiro_event_odds_payload,
    parse_bzzoiro_form_to_split,
    parse_standings_to_team_form,
)
from collectors.clubelo import ClubEloClient, blend_elo_ensemble, match_clubelo_rating
from collectors.footbolno import FootbolnoClient, pick_featured_russian_leagues
from collectors.open_meteo import OpenMeteoClient
from collectors.sharp_odds import SharpOddsClient, _norm_t as _sharp_norm, evaluate_sharp_vs_soft
from collectors.ru_bridge import (
    _norm_club,
    compute_multiyear_ru_team_stats,
    has_cyrillic,
    match_russian_team_to_bzz,
    translate_russian_query,
)
from collectors.sports_news import find_match_news, sync_sports_news_to_db
from collectors.sstats import SStatsClient, parse_sstats_game
from config import settings
from core.ai_scout import AIScout
from core.auth import get_shadow_top_leagues_only
from core.form_engine import build_team_split_maps
from core.math_engine import (
    compute_match_probabilities,
    estimate_expected_goals,
    estimate_expected_goals_v3,
    evaluate_polymarket_alignment,
    find_value_opportunities,
    remove_vig,
)
from core.notary import TelegramNotary
from core.truth_engine import compute_clv_pct, compute_prediction_hash, evaluate_outcome
from db.models import Match, OddsSnapshot, ShadowPrediction

NOISY_MATCH_TOKENS = ("u18", "u19", "u20", "u21", "u23", "youth", "reserve", "friendly", "women", "(w)")


def _is_noisy_match(league_name: str, home_team: str, away_team: str) -> bool:
    blob = f"{league_name} {home_team} {away_team}".lower()
    return any(tok in blob for tok in NOISY_MATCH_TOKENS)


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def build_extra_ai_context(model_data: dict) -> str:
    """Формирует компактную сводку контекста v3 (погода, тактика, мотивация, Polymarket, факторы) для AI Scout."""
    parts: list[str] = []
    if model_data.get("derby"):
        parts.append("ДЕРБИ")
    if model_data.get("neutral_ground"):
        parts.append("Нейтральное поле")
    weather = model_data.get("weather") or {}
    if weather.get("description"):
        t = f", {weather['temp_c']}°C" if weather.get("temp_c") is not None else ""
        parts.append(f"Погода: {weather['description']}{t}")
    for side, lbl in (("home_coach", "Тренер Д"), ("away_coach", "Тренер Г")):
        c = model_data.get(side) or {}
        if c.get("name"):
            prof = c.get("tactical_profile") or ""
            dline = c.get("defensive_line") or ""
            parts.append(f"{lbl}: {c['name']} ({prof} {dline})".strip())
    mot = model_data.get("motivation") or {}
    for side, lbl in (("home", "Мотивация Д"), ("away", "Мотивация Г")):
        m = mot.get(side) or {}
        if m:
            parts.append(
                f"{lbl}: титул {m.get('title_pct',0)}%, еврокубки {m.get('qual_pct',0)}%, вылет {m.get('relegation_pct',0)}%"
            )
    pm = model_data.get("polymarket") or {}
    m1 = (pm.get("markets") or {}).get("1x2") or {}
    if m1:
        vol = (pm.get("liquidity") or {}).get("volume_24hr") or 0
        parts.append(
            f"Polymarket 1X2: {round(float(m1.get('home',0))*100,1)}%/{round(float(m1.get('draw',0))*100,1)}%/{round(float(m1.get('away',0))*100,1)}% (объём 24ч ${vol:.0f})"
        )
    if weather.get("wind_ms") is not None:
        parts.append(f"Ветер: {weather['wind_ms']} м/с")
    fat = model_data.get("fatigue") or {}
    for side, lbl in (("home", "Усталость Д"), ("away", "Усталость Г")):
        f = fat.get(side) or {}
        if f.get("label"):
            parts.append(f"{lbl}: {f['label']} ({f.get('days_rest')}д отдыха, {f.get('matches_14d')} игр/14д)")
    ref = model_data.get("referee_profile") or {}
    if ref.get("name"):
        parts.append(f"Судья: {ref['name']} (ЖК {ref.get('avg_yellow')}, КК {ref.get('avg_red')}{' — СТРОГИЙ' if ref.get('is_strict') else ''})")
    tleg = model_data.get("two_leg") or {}
    if tleg.get("note"):
        parts.append(tleg["note"])
    la = model_data.get("lineup_alert") or {}
    if la.get("summary"):
        parts.append(f"Офиц. составы: {la['summary']}")
    factors = model_data.get("factors") or []
    if factors:
        parts.append("Поправки модели: " + "; ".join(factors[:5]))
    return " | ".join(parts)[:850]


class AnalyticsPipeline:
    """Единый фоновый конвейер v3.0: Bzzoiro API v2 (основной) + SStats.net (резерв/архив)."""

    def __init__(self, session: aiohttp.ClientSession):
        self.http = session
        self.bzz = BzzoiroClient(session)
        self.sstats = SStatsClient(session)
        self.footbolno = FootbolnoClient(session)
        self.meteo = OpenMeteoClient(session)
        self.clubelo = ClubEloClient(session)
        self.sharp = SharpOddsClient(session, settings.the_odds_api_key, settings.oddspapi_api_key)
        self.scout = AIScout()
        self.notary = TelegramNotary()

    async def sync_sports_news(self, db: AsyncSession) -> dict:
        return await sync_sports_news_to_db(self.http, db)

    async def sync_upcoming_matches(self, db: AsyncSession) -> dict:
        if settings.active_provider() == "bzzoiro":
            res = await self._sync_upcoming_matches_bzzoiro(db)
            if res.get("raw_received", 0) > 0:
                return res
            # Резервный фолбэк на SStats, если Bzzoiro временно недоступен
            if settings.sstats_api_key:
                fb = await self._sync_upcoming_matches_sstats(db)
                fb["fallback_from"] = "bzzoiro"
                return fb
            return res
        return await self._sync_upcoming_matches_sstats(db)

    async def sync_odds_and_generate_predictions(self, db: AsyncSession, max_ext_odds_calls: int = 8) -> dict:
        if settings.active_provider() == "bzzoiro":
            r_bzz = await self._sync_odds_and_predictions_bzzoiro(db, max_ext_odds_calls=max_ext_odds_calls)
            r_ru = await self._sync_odds_and_predictions_sstats(db, max_ext_odds_calls=3, only_ru=True)
            r_bzz["ru_predictions_created"] = r_ru.get("predictions_created", 0)
            return r_bzz
        return await self._sync_odds_and_predictions_sstats(db, max_ext_odds_calls=max_ext_odds_calls)

    async def settle_finished_matches(self, db: AsyncSession) -> dict:
        res_bzz = 0
        res_sstats = 0
        if settings.bzzoiro_api_key.strip():
            r = await self._settle_finished_bzzoiro(db)
            res_bzz = r.get("settled_predictions", 0)
        r2 = await self._settle_finished_sstats(db)
        res_sstats = r2.get("settled_predictions", 0)
        return {"settled_predictions": res_bzz + res_sstats, "bzzoiro": res_bzz, "sstats": res_sstats}

    # =====================================================================
    # BZZOIRO API v2 PIPELINE (v3.0 PRIMARY)
    # =====================================================================
    async def _sync_upcoming_matches_bzzoiro(self, db: AsyncSession) -> dict:
        cfg = settings.load_leagues_config()
        resolved = await self.bzz.resolve_top_leagues(cfg)
        top_ids = set(resolved.get("top_ids") or [])
        leagues_by_id = resolved.get("by_id") or {}

        now = datetime.now(timezone.utc)
        d_from = now.strftime("%Y-%m-%d")
        d_to_top = (now + timedelta(days=5)).strftime("%Y-%m-%d")
        d_to_all = (now + timedelta(days=2)).strftime("%Y-%m-%d")

        # 1. Глобальная таблица рейтингов силы (attack, defence, goals_for/against, global Elo, effective_matches)
        ratings_list = await self.bzz.get_all_ratings(max_pages=6)
        clubelo_map = await self.clubelo.get_daily_ratings()
        pinnacle_map = await self.sharp.fetch_pinnacle_map(max_leagues=8) if (settings.the_odds_api_key.strip() or settings.oddspapi_api_key.strip()) else {}
        ratings_by_team: dict[int, dict] = {}
        for r in ratings_list:
            t_obj = r.get("team") if isinstance(r.get("team"), dict) else {}
            tid = _safe_int(t_obj.get("id") or r.get("team_id"))
            if tid:
                ratings_by_team[tid] = r

        # 2. Предстоящие матчи на 48ч (все лиги) + отдельно по Топ-лигам на 5 дней
        raw_events = await self.bzz.get_events(date_from=d_from, date_to=d_to_all, status="upcoming", limit=200, max_pages=2)
        seen_ids = {_safe_int(e.get("id")) for e in raw_events}
        for lid in list(top_ids)[:11]:
            lg_events = await self.bzz.get_events(
                date_from=d_from, date_to=d_to_top, league_id=lid, status="upcoming", limit=40, max_pages=1
            )
            for ev in lg_events:
                eid = _safe_int(ev.get("id"))
                if eid and eid not in seen_ids:
                    raw_events.append(ev)
                    seen_ids.add(eid)

        # 3. Пакетные консенсусные коэффициенты (1X2, OU_2_5, BTTS) с opening_decimal_odds и movement
        odds_rows: list[dict] = []
        for mk in ("1x2", "over_under_25", "btts", "double_chance", "draw_no_bet", "total_corners"):
            rows = await self.bzz.get_odds_feed(market=mk, is_live=False, limit=200, max_pages=2)
            odds_rows.extend(rows)
        odds_by_event = parse_bzzoiro_consensus_odds_rows(odds_rows)

        # Сортируем так, чтобы Топ-лиги обогащались первыми (формой, составом/травмами, Polymarket, проекциями)
        parsed_list = []
        for raw in raw_events:
            p = parse_bzzoiro_event(raw, leagues_by_id=leagues_by_id)
            if not p or p["status"] == "POSTPONED":
                continue
            if _is_noisy_match(p["league_name"], p["home_team"], p["away_team"]):
                continue
            parsed_list.append(p)

        parsed_list.sort(key=lambda x: (0 if x["league_id"] in top_ids else 1, x["kickoff_at"]))

        # 3b. Подтягиваем таблицы Топ-лиг (1 запрос на лигу, кэш 10 мин), чтобы заполнить PPG и Форму (5)
        #     сразу для ВСЕХ 40+ матчей Топ-лиг в Скринере, а не только для первых 14.
        standings_form_by_team: dict[int, dict] = {}
        for lid in list(top_ids)[:11]:
            st_raw = await self.bzz.get_league_standings(lid)
            if st_raw:
                standings_form_by_team.update(parse_standings_to_team_form(st_raw))

        synced = 0
        enriched_deep = 0
        history_backfilled_teams = 0
        full_data_cnt = 0
        low_data_cnt = 0
        projections_cache: dict[int, dict | None] = {}
        team_history_cache: dict[tuple[int, bool], dict] = {}

        # 3c. Пакетная мировая погода Open-Meteo (ветер/осадки/температура) сразу на ВСЕ 220 матчей мира за 2-4 запроса!
        weather_items = []
        venue_coords_cache: dict[int, tuple[float | None, float | None, str]] = {}
        for idx_p, p_w in enumerate(parsed_list[:220]):
            v_inf = p_w.get("venue") or {}
            v_lat, v_lon, v_city = None, None, str(v_inf.get("city") or "")
            vid = v_inf.get("id")
            # Для первых 35 матчей с venue_id подтягиваем точные координаты стадиона (кэш 7 дней!)
            if vid and len(venue_coords_cache) < 35:
                if vid not in venue_coords_cache:
                    vd = await self.bzz.get_venue_detail(int(vid))
                    if isinstance(vd, dict):
                        venue_coords_cache[vid] = (
                            _safe_float(vd.get("latitude") or vd.get("lat")),
                            _safe_float(vd.get("longitude") or vd.get("lng") or vd.get("lon")),
                            str(vd.get("city") or ""),
                        )
                        if vd.get("name") and not v_inf.get("name"):
                            v_inf["name"] = vd["name"]
                            v_inf["city"] = str(vd.get("city") or "")
                            p_w["venue"] = v_inf
                    else:
                        venue_coords_cache[vid] = (None, None, "")
                v_lat, v_lon, vc2 = venue_coords_cache[vid]
                v_city = v_city or vc2
            weather_items.append({
                "key": p_w["bzz_event_id"],
                "kickoff_utc": p_w["kickoff_at"],
                "lat": v_lat,
                "lon": v_lon,
                "city": v_city,
                "country": p_w.get("country") or "",
            })
        batch_weather_map = await self.meteo.get_kickoff_weather_batch(weather_items, chunk_size=35)

        for p in parsed_list[:220]:
            bzz_id = p["bzz_event_id"]
            h_tid = p["home_team_id"]
            a_tid = p["away_team_id"]
            lid = p["league_id"]
            is_top = lid in top_ids

            res = await db.execute(select(Match).where(Match.external_id == p["external_id"]))
            match = res.scalar_one_or_none()
            if not match:
                match = Match(
                    external_id=p["external_id"],
                    provider="bzzoiro",
                    league_id=lid,
                    league_name=p["league_name"],
                    country=p["country"],
                    season=p["season"],
                    home_team_id=h_tid,
                    home_team=p["home_team"],
                    away_team_id=a_tid,
                    away_team=p["away_team"],
                    kickoff_at=p["kickoff_at"],
                    status=p["status"],
                    referee=p["referee"],
                    home_goals=p["home_goals"],
                    away_goals=p["away_goals"],
                )
                db.add(match)
                await db.flush()
            else:
                match.provider = "bzzoiro"
                match.league_id = lid
                match.league_name = p["league_name"]
                match.country = p["country"]
                match.status = p["status"]
                match.kickoff_at = p["kickoff_at"]
                match.home_goals = p["home_goals"]
                match.away_goals = p["away_goals"]
                if p["referee"]:
                    match.referee = p["referee"]

            existing_model = json.loads(match.model_json or "{}")
            hr = ratings_by_team.get(h_tid)
            ar = ratings_by_team.get(a_tid)

            if hr and hr.get("global_rating") is not None:
                match.home_glicko = _safe_float(hr.get("global_rating"))
            if ar and ar.get("global_rating") is not None:
                match.away_glicko = _safe_float(ar.get("global_rating"))

            # Глубокое обогащение для Топ-лиг (лимит 14 матчей за цикл — кэш 30м-2ч делает повторные циклы мгновенными)
            home_split = (existing_model.get("splits") or {}).get("home") or {}
            away_split = (existing_model.get("splits") or {}).get("away") or {}
            home_inj_imp = (existing_model.get("injury_impact") or {}).get("home") or {}
            away_inj_imp = (existing_model.get("injury_impact") or {}).get("away") or {}
            polymarket_data = existing_model.get("polymarket")
            motivation_data = existing_model.get("motivation") or {}
            home_fatigue = (existing_model.get("fatigue") or {}).get("home")
            away_fatigue = (existing_model.get("fatigue") or {}).get("away")
            ref_profile = existing_model.get("referee_profile")
            two_leg_ctx = existing_model.get("two_leg")
            open_meteo_w = batch_weather_map.get(bzz_id) or existing_model.get("open_meteo")

            # ClubElo ансамбль (0 лишних HTTP-запросов, из ежедневной кэшированной таблицы)
            ce_h_rec = match_clubelo_rating(p["home_team"], clubelo_map)
            ce_a_rec = match_clubelo_rating(p["away_team"], clubelo_map)
            ce_h = ce_h_rec["elo"] if ce_h_rec else None
            ce_a = ce_a_rec["elo"] if ce_a_rec else None
            ens_h = blend_elo_ensemble((hr or {}).get("global_rating"), ce_h, None)
            ens_a = blend_elo_ensemble((ar or {}).get("global_rating"), ce_a, None)
            if ens_h is not None:
                match.home_glicko = ens_h
            if ens_a is not None:
                match.away_glicko = ens_a

            sharp_pinnacle = pinnacle_map.get((_sharp_norm(p["home_team"]), _sharp_norm(p["away_team"]))) if pinnacle_map else existing_model.get("sharp_pinnacle")

            # Вспомогательная догрузка многолетней истории команды (прошлые сезоны + все турниры)
            async def _ensure_multiyear_split(tid: int, is_home_side: bool, cur_split: dict, cur_rating: dict | None) -> dict:
                nonlocal history_backfilled_teams
                if tid <= 0:
                    return cur_split
                c_key = (tid, is_home_side)
                if c_key in team_history_cache:
                    return team_history_cache[c_key]

                sp = dict(cur_split or {})
                # Подмешиваем таблицу текущей лиги, если пусто
                if not sp.get("matches_all") and tid in standings_form_by_team:
                    sp = dict(standings_form_by_team[tid])

                eff_m = int(round(float((cur_rating or {}).get("effective_matches") or 0)))
                glob_m = int((cur_rating or {}).get("global_matches") or 0)
                need_more = (int(sp.get("matches_all") or 0) < 5) or (not sp.get("form5"))

                # Загружаем многолетнюю форму без ограничения по 1 лиге (берёт прошлые сезоны и дивизионы)
                if need_more and history_backfilled_teams < 45:
                    history_backfilled_teams += 1
                    f_raw = await self.bzz.get_team_form(tid, last=25, league_id=None)
                    if f_raw:
                        sp_multi = parse_bzzoiro_form_to_split(f_raw, is_home=is_home_side)
                        if int(sp_multi.get("matches_all") or 0) > int(sp.get("matches_all") or 0) or not sp.get("form5"):
                            sp = sp_multi

                    # Если даже /form/ вернул < 5 матчей — поднимаем архив завершённых матчей за прошлые годы
                    if int(sp.get("matches_all") or 0) < 5:
                        fx_raw = await self.bzz.get_team_fixtures(tid, status="finished", limit=30)
                        sp_fx = build_split_from_team_fixtures(tid, fx_raw, is_home=is_home_side)
                        if int(sp_fx.get("matches_all") or 0) > int(sp.get("matches_all") or 0):
                            sp = sp_fx

                # Если есть многолетний рейтинг (global_matches / effective_matches), фиксируем глубину истории
                if eff_m > 0 or glob_m > 0:
                    sp["effective_matches"] = eff_m
                    sp["global_matches"] = glob_m
                team_history_cache[c_key] = sp
                return sp

            if is_top and enriched_deep < 18:
                enriched_deep += 1
                if h_tid > 0:
                    hf_raw = await self.bzz.get_team_form(h_tid, last=20, league_id=lid if lid > 0 else None)
                    if hf_raw:
                        home_split = parse_bzzoiro_form_to_split(hf_raw, is_home=True)
                    h_sq = await self.bzz.get_team_squad(h_tid, played_within_days=90)
                    home_inj_imp = compute_injury_impact(h_sq, team_name=p["home_team"])
                if a_tid > 0:
                    af_raw = await self.bzz.get_team_form(a_tid, last=20, league_id=lid if lid > 0 else None)
                    if af_raw:
                        away_split = parse_bzzoiro_form_to_split(af_raw, is_home=False)
                    a_sq = await self.bzz.get_team_squad(a_tid, played_within_days=90)
                    away_inj_imp = compute_injury_impact(a_sq, team_name=p["away_team"])

                pm_res = await self.bzz.get_event_polymarket(bzz_id)
                if pm_res:
                    polymarket_data = pm_res

                if lid > 0:
                    if lid not in projections_cache:
                        projections_cache[lid] = await self.bzz.get_league_projections(lid)
                    proj = projections_cache.get(lid)
                    if proj:
                        motivation_data = {
                            "home": extract_team_motivation(proj, h_tid),
                            "away": extract_team_motivation(proj, a_tid),
                        }

                combined_inj = (home_inj_imp.get("injuries") or []) + (away_inj_imp.get("injuries") or [])
                if combined_inj:
                    match.injuries_json = json.dumps(combined_inj[:20], ensure_ascii=False)

                # Индекс усталости (отдых / игры за 14д / перелёт)
                if h_tid > 0:
                    h_fin_fx = await self.bzz.get_team_fixtures(h_tid, status="finished", limit=8)
                    home_fatigue = compute_fatigue_index(h_fin_fx, p["kickoff_at"], travel_distance_km=0.0)
                if a_tid > 0:
                    a_fin_fx = await self.bzz.get_team_fixtures(a_tid, status="finished", limit=8)
                    away_fatigue = compute_fatigue_index(a_fin_fx, p["kickoff_at"], travel_distance_km=p.get("travel_distance"))

                # Профиль судьи (если назначен)
                if p.get("referee_id") and not ref_profile:
                    ref_raw = await self.bzz.get_referee_detail(int(p["referee_id"]))
                    ref_profile = summarize_referee_profile(ref_raw)
                    if ref_profile and not match.referee:
                        match.referee = ref_profile["name"]

                # Контекст ответного матча (previous_leg_event_id)
                if p.get("previous_leg_event_id") and not two_leg_ctx:
                    prev_raw = await self.bzz.get_event_detail(int(p["previous_leg_event_id"]))
                    two_leg_ctx = analyze_two_legged_tie(prev_raw, h_tid, a_tid)

                # Погода и ветер Open-Meteo по координатам стадиона или городу
                if not open_meteo_w:
                    v_info = p.get("venue") or {}
                    v_lat, v_lon, v_city = None, None, v_info.get("city") or ""
                    if v_info.get("id"):
                        v_det = await self.bzz.get_venue_detail(int(v_info["id"]))
                        if isinstance(v_det, dict):
                            v_lat = _safe_float(v_det.get("latitude") or v_det.get("lat"))
                            v_lon = _safe_float(v_det.get("longitude") or v_det.get("lng") or v_det.get("lon"))
                            v_city = v_city or str(v_det.get("city") or "")
                            if v_det.get("name") and not v_info.get("name"):
                                v_info["name"] = v_det["name"]
                                v_info["city"] = v_city
                                p["venue"] = v_info
                    if (v_lat is not None and v_lon is not None) or v_city:
                        open_meteo_w = await self.meteo.get_kickoff_weather(
                            p["kickoff_at"], lat=v_lat, lon=v_lon, city=v_city
                        )

            # Многолетняя догрузка для ЛЮБОЙ команды (включая новичков лиг и все лиги мира)
            home_split = await _ensure_multiyear_split(h_tid, True, home_split, hr)
            away_split = await _ensure_multiyear_split(a_tid, False, away_split, ar)

            # Заполняем поля БД из сплитов и рейтингов
            if home_split:
                match.home_ppg_all = home_split.get("ppg_all")
                if home_split.get("ppg_home") is not None:
                    match.home_ppg_home = home_split.get("ppg_home")
                if home_split.get("btts_home") is not None or home_split.get("btts_all") is not None:
                    match.home_btts_pct = home_split.get("btts_home") if home_split.get("btts_home") is not None else home_split.get("btts_all")
                if home_split.get("over25_home") is not None or home_split.get("over25_all") is not None:
                    match.home_over25_pct = home_split.get("over25_home") if home_split.get("over25_home") is not None else home_split.get("over25_all")
            if away_split:
                match.away_ppg_all = away_split.get("ppg_all")
                if away_split.get("ppg_away") is not None:
                    match.away_ppg_away = away_split.get("ppg_away")
                if away_split.get("btts_away") is not None or away_split.get("btts_all") is not None:
                    match.away_btts_pct = away_split.get("btts_away") if away_split.get("btts_away") is not None else away_split.get("btts_all")
                if away_split.get("over25_away") is not None or away_split.get("over25_all") is not None:
                    match.away_over25_pct = away_split.get("over25_away") if away_split.get("over25_away") is not None else away_split.get("over25_all")

            h_eff_cnt = int(round(float((hr or {}).get("effective_matches") or 0)))
            a_eff_cnt = int(round(float((ar or {}).get("effective_matches") or 0)))
            h_glob_cnt = min(100, int((hr or {}).get("global_matches") or 0))
            a_glob_cnt = min(100, int((ar or {}).get("global_matches") or 0))
            match.home_matches_played = max(int(home_split.get("matches_all") or 0), h_eff_cnt, h_glob_cnt)
            match.away_matches_played = max(int(away_split.get("matches_all") or 0), a_eff_cnt, a_glob_cnt)

            if match.home_matches_played >= 5 and match.away_matches_played >= 5:
                full_data_cnt += 1
            else:
                low_data_cnt += 1

            # Кэфы: объединяем пакетные + уже сохранённые
            ev_odds_pack = odds_by_event.get(bzz_id) or {}
            merged_odds = dict(existing_model.get("odds") or {})
            for mk, sels in (ev_odds_pack.get("odds") or {}).items():
                merged_odds[mk] = sels

            # Если для Топ-матча пакетные кэфы не пришли, делаем быстрый запрос /events/{id}/odds/
            if is_top and not merged_odds.get("1X2") and enriched_deep <= 14:
                single_odds = await self.bzz.get_event_odds(bzz_id)
                for mk, sels in parse_bzzoiro_event_odds_payload(single_odds).items():
                    merged_odds[mk] = sels

            weather_code = (p.get("weather") or {}).get("code")
            lam_h, lam_a, factors = estimate_expected_goals_v3(
                home_rating=hr,
                away_rating=ar,
                home_form=home_split,
                away_form=away_split,
                home_injury=home_inj_imp,
                away_injury=away_inj_imp,
                weather_code=weather_code,
                neutral_ground=bool(p.get("neutral_ground")),
                open_meteo_weather=open_meteo_w,
                home_clubelo=ce_h,
                away_clubelo=ce_a,
                home_fatigue=home_fatigue,
                away_fatigue=away_fatigue,
                two_leg_context=two_leg_ctx,
                referee_profile=ref_profile,
            )
            match.home_xg_avg = lam_h
            match.away_xg_avg = lam_a

            rho_val = -0.11 if p.get("derby") else -0.09
            probs = compute_match_probabilities(lam_h, lam_a, rho=rho_val)
            if p.get("derby"):
                factors.append("Дерби (повышенный вес низовых счетов)")

            match.model_json = json.dumps(
                {
                    "provider": "bzzoiro",
                    "bzz_event_id": bzz_id,
                    "bzz_league_id": lid,
                    "bzz_home_team_id": h_tid,
                    "bzz_away_team_id": a_tid,
                    "logos": {
                        "home": bzzoiro_img_url("team", h_tid),
                        "away": bzzoiro_img_url("team", a_tid),
                        "league": bzzoiro_img_url("league", lid),
                        "venue": bzzoiro_img_url("venue", (p.get("venue") or {}).get("id"), transparent=False),
                    },
                    "lambda_home": probs.lambda_home,
                    "lambda_away": probs.lambda_away,
                    "p_home": probs.p_home,
                    "p_draw": probs.p_draw,
                    "p_away": probs.p_away,
                    "p_over_25": probs.p_over_25,
                    "p_btts_yes": probs.p_btts_yes,
                    "top_scores": probs.top_scores,
                    "odds": merged_odds,
                    "odds_opening": ev_odds_pack.get("opening") or existing_model.get("odds_opening") or {},
                    "odds_drop_pct": ev_odds_pack.get("drop_pct") or existing_model.get("odds_drop_pct") or {},
                    "bookmaker_count": ev_odds_pack.get("bookmaker_count") or existing_model.get("bookmaker_count") or 0,
                    "ratings": {
                        "home": {
                            "attack": (hr or {}).get("attack"),
                            "defence": (hr or {}).get("defence"),
                            "rating": (hr or {}).get("rating"),
                            "rank_in_league": (hr or {}).get("rank_in_league"),
                            "global_rating": (hr or {}).get("global_rating"),
                            "global_rank": (hr or {}).get("global_rank"),
                            "effective_matches": (hr or {}).get("effective_matches"),
                        } if hr else None,
                        "away": {
                            "attack": (ar or {}).get("attack"),
                            "defence": (ar or {}).get("defence"),
                            "rating": (ar or {}).get("rating"),
                            "rank_in_league": (ar or {}).get("rank_in_league"),
                            "global_rating": (ar or {}).get("global_rating"),
                            "global_rank": (ar or {}).get("global_rank"),
                            "effective_matches": (ar or {}).get("effective_matches"),
                        } if ar else None,
                    },
                    "splits": {"home": home_split, "away": away_split},
                    "injury_impact": {
                        "home": {k: v for k, v in home_inj_imp.items() if k != "injuries"} if home_inj_imp else {},
                        "away": {k: v for k, v in away_inj_imp.items() if k != "injuries"} if away_inj_imp else {},
                    },
                    "polymarket": polymarket_data,
                    "motivation": motivation_data,
                    "weather": open_meteo_w or p.get("weather") or existing_model.get("weather"),
                    "open_meteo": open_meteo_w or existing_model.get("open_meteo"),
                    "venue": p.get("venue") or existing_model.get("venue"),
                    "referee_id": p.get("referee_id") or existing_model.get("referee_id"),
                    "referee_profile": ref_profile or existing_model.get("referee_profile"),
                    "fatigue": {"home": home_fatigue, "away": away_fatigue},
                    "two_leg": two_leg_ctx or existing_model.get("two_leg"),
                    "clubelo": {"home": ce_h, "away": ce_a, "ensemble_home": ens_h, "ensemble_away": ens_a},
                    "sharp_pinnacle": sharp_pinnacle,
                    "lineup_alert": existing_model.get("lineup_alert"),
                    "confirmed_lineup_checked": bool(existing_model.get("confirmed_lineup_checked")),
                    "home_coach": p.get("home_coach") or existing_model.get("home_coach"),
                    "away_coach": p.get("away_coach") or existing_model.get("away_coach"),
                    "derby": bool(p.get("derby")),
                    "neutral_ground": bool(p.get("neutral_ground")),
                    "travel_distance": p.get("travel_distance"),
                    "factors": factors,
                    "bzz_benchmark": existing_model.get("bzz_benchmark"),
                    "lineups": existing_model.get("lineups"),
                },
                ensure_ascii=False,
            )
            synced += 1

        await db.commit()
        ru_res = await self._sync_russian_matches_hybrid(db)
        return {
            "provider": "bzzoiro",
            "top_leagues_resolved": len(top_ids),
            "ratings_loaded": len(ratings_by_team),
            "raw_received": len(raw_events),
            "synced_matches": synced + ru_res.get("synced_matches", 0),
            "ru_synced_matches": ru_res.get("synced_matches", 0),
            "deep_enriched_top": enriched_deep,
            "world_weather_loaded": len(batch_weather_map),
            "history_backfilled_teams": history_backfilled_teams,
            "full_data_both_teams": full_data_cnt + ru_res.get("full_data_both_teams", 0),
            "low_data_matches": low_data_cnt,
        }

    async def _sync_russian_matches_hybrid(self, db: AsyncSession) -> dict:
        """
        Гибридный модуль для российского футбола (РПЛ / ФНЛ / Кубок):
        - Матчи, Glicko-2, xG, кэфы и история сезона берутся из SStats.net (т.к. в Bzzoiro нет лиг РФ).
        - Эмблемы клубов и bzz_team_id (для профилей, составов, лазарета и трансферов) привязываются из Bzzoiro (country_code=RU).
        """
        try:
            ru_leagues = await self.sstats.resolve_russian_leagues()
            ru_league_ids = [int(x["id"]) for x in ru_leagues]
            bzz_ru_teams = await self.bzz.get_russian_teams() if settings.bzzoiro_api_key.strip() else []

            # 1. Дополнительно подтягиваем многолетние CSV footbolno.ru (с 2016 года, без лимитов)
            fb_ru_leagues = await self.footbolno.get_russian_leagues()
            fb_featured = pick_featured_russian_leagues(fb_ru_leagues)
            fb_all_matches: list[dict] = []
            for flg in fb_featured[:3]:
                fb_all_matches.extend(await self.footbolno.get_league_matches(int(flg["id"])))
            fb_multiyear = compute_multiyear_ru_team_stats(fb_all_matches, window_games=30)

            # 2. Загружаем расписание и кэфы РФ из SStats.net (если есть)
            fin_all: list[dict] = []
            up_all: list[dict] = []
            for lid in ru_league_ids[:3]:
                f_raw, u_raw = await self.sstats.fetch_russian_league_bundle(lid, days_back=240, days_ahead=150)
                fin_all.extend(p for r in f_raw if (p := parse_sstats_game(r)))
                up_all.extend(p for r in u_raw if (p := parse_sstats_game(r)))

            # 3. Если SStats не вернул предстоящих туров (или ФНЛ/Кубка), добираем из footbolno.ru
            if not up_all and fb_all_matches:
                now_utc = datetime.now(timezone.utc)
                horizon_utc = now_utc + timedelta(days=150)
                for fm in fb_all_matches:
                    if fm["status"] == "SCHEDULED" and now_utc - timedelta(hours=3) <= fm["kickoff_at"] <= horizon_utc:
                        up_all.append({
                            "external_id": fm["external_id"],
                            "league_id": fm["league_id"],
                            "league_name": fm["league_name"],
                            "country": "Russia",
                            "season": 2026,
                            "home_team_id": 0,
                            "home_team": fm["home_team"],
                            "away_team_id": 0,
                            "away_team": fm["away_team"],
                            "kickoff_at": fm["kickoff_at"],
                            "status": "SCHEDULED",
                            "referee": "",
                            "home_goals": None,
                            "away_goals": None,
                            "inline_odds": {},
                            "venue_fb": fm.get("venue") or "",
                            "city_fb": fm.get("city") or "",
                        })

            if not up_all:
                return {"synced_matches": 0, "full_data_both_teams": 0, "footbolno_history_games": len(fb_all_matches)}

            split_by_name, split_by_id, league_avgs = build_team_split_maps(fin_all)

            synced = 0
            full_both = 0
            for parsed in up_all[:60]:
                inline_odds = parsed.pop("inline_odds", {})
                glicko_h = parsed.pop("home_glicko", None)
                glicko_a = parsed.pop("away_glicko", None)
                xg_h = parsed.pop("home_xg_avg", None)
                xg_a = parsed.pop("away_xg_avg", None)
                g_wp_h = parsed.pop("glicko_win_prob_home", None)
                g_wp_a = parsed.pop("glicko_win_prob_away", None)
                venue_fb = parsed.pop("venue_fb", "")
                city_fb = parsed.pop("city_fb", "")

                res = await db.execute(select(Match).where(Match.external_id == parsed["external_id"]))
                match = res.scalar_one_or_none()
                if not match:
                    match = Match(**parsed, provider="sstats_ru")
                    db.add(match)
                    await db.flush()
                else:
                    match.provider = "sstats_ru"
                    match.status = parsed["status"]
                    match.kickoff_at = parsed["kickoff_at"]
                    match.home_goals = parsed["home_goals"]
                    match.away_goals = parsed["away_goals"]
                    if parsed["referee"]:
                        match.referee = parsed["referee"]

                if glicko_h is not None:
                    match.home_glicko = glicko_h
                if glicko_a is not None:
                    match.away_glicko = glicko_a
                if xg_h is not None:
                    match.home_xg_avg = xg_h
                if xg_a is not None:
                    match.away_xg_avg = xg_a

                hs = split_by_id.get(int(match.home_team_id or 0)) or split_by_name.get(match.home_team.strip().lower())
                as_ = split_by_id.get(int(match.away_team_id or 0)) or split_by_name.get(match.away_team.strip().lower())
                if hs:
                    match.home_ppg_all = hs.ppg_all
                    match.home_ppg_home = hs.ppg_home
                    match.home_btts_pct = hs.btts_pct_home if hs.btts_pct_home is not None else hs.btts_pct_all
                    match.home_over25_pct = hs.over25_pct_home if hs.over25_pct_home is not None else hs.over25_pct_all
                    match.home_matches_played = hs.matches_all
                    if xg_h is None:
                        match.home_xg_avg = hs.gf_home if hs.gf_home is not None else hs.gf_all
                    match.home_xga_avg = hs.ga_home if hs.ga_home is not None else hs.ga_all
                if as_:
                    match.away_ppg_all = as_.ppg_all
                    match.away_ppg_away = as_.ppg_away
                    match.away_btts_pct = as_.btts_pct_away if as_.btts_pct_away is not None else as_.btts_pct_all
                    match.away_over25_pct = as_.over25_pct_away if as_.over25_pct_away is not None else as_.over25_pct_all
                    match.away_matches_played = as_.matches_all
                    if xg_a is None:
                        match.away_xg_avg = as_.gf_away if as_.gf_away is not None else as_.gf_all
                    match.away_xga_avg = as_.ga_away if as_.ga_away is not None else as_.ga_all

                # Дообогащаем многолетней историей footbolno.ru (с 2016 года), чтобы не было "Мало данных"
                def _fb_lookup(tname: str) -> dict | None:
                    lat = translate_russian_query(tname) if has_cyrillic(tname) else tname
                    return fb_multiyear.get(_norm_club(lat))

                fb_h = _fb_lookup(match.home_team)
                fb_a = _fb_lookup(match.away_team)
                if fb_h:
                    if (match.home_matches_played or 0) < 5:
                        match.home_ppg_all = match.home_ppg_all or fb_h.get("ppg_all")
                        match.home_ppg_home = match.home_ppg_home or fb_h.get("ppg_home")
                        match.home_xg_avg = match.home_xg_avg or fb_h.get("gf_home") or fb_h.get("gf_all")
                        match.home_xga_avg = match.home_xga_avg or fb_h.get("ga_home") or fb_h.get("ga_all")
                        match.home_btts_pct = match.home_btts_pct or fb_h.get("btts_home") or fb_h.get("btts_all")
                        match.home_over25_pct = match.home_over25_pct or fb_h.get("over25_home") or fb_h.get("over25_all")
                    match.home_matches_played = max(match.home_matches_played or 0, int(fb_h.get("matches_all") or 0))
                if fb_a:
                    if (match.away_matches_played or 0) < 5:
                        match.away_ppg_all = match.away_ppg_all or fb_a.get("ppg_all")
                        match.away_ppg_away = match.away_ppg_away or fb_a.get("ppg_away")
                        match.away_xg_avg = match.away_xg_avg or fb_a.get("gf_away") or fb_a.get("gf_all")
                        match.away_xga_avg = match.away_xga_avg or fb_a.get("ga_away") or fb_a.get("ga_all")
                        match.away_btts_pct = match.away_btts_pct or fb_a.get("btts_away") or fb_a.get("btts_all")
                        match.away_over25_pct = match.away_over25_pct or fb_a.get("over25_away") or fb_a.get("over25_all")
                    match.away_matches_played = max(match.away_matches_played or 0, int(fb_a.get("matches_all") or 0))

                if (match.home_matches_played or 0) >= 5 and (match.away_matches_played or 0) >= 5:
                    full_both += 1

                existing_model = json.loads(match.model_json or "{}")
                merged_odds = existing_model.get("odds") or {}
                if inline_odds.get("1X2"):
                    merged_odds["1X2"] = inline_odds["1X2"]

                lg_avg_h, lg_avg_a = league_avgs.get(int(match.league_id or 0), (1.45, 1.12))
                lam_h, lam_a = estimate_expected_goals(
                    home_xg=match.home_xg_avg,
                    home_xga=match.home_xga_avg,
                    away_xg=match.away_xg_avg,
                    away_xga=match.away_xga_avg,
                    home_glicko=match.home_glicko,
                    away_glicko=match.away_glicko,
                    league_avg_home_goals=lg_avg_h,
                    league_avg_away_goals=lg_avg_a,
                    home_sample_size=max(1, match.home_matches_played or 0),
                    away_sample_size=max(1, match.away_matches_played or 0),
                )
                probs = compute_match_probabilities(
                    lam_h, lam_a,
                    glicko_win_prob_home=g_wp_h,
                    glicko_win_prob_away=g_wp_a,
                )

                bzz_h_id = match_russian_team_to_bzz(match.home_team, bzz_ru_teams)
                bzz_a_id = match_russian_team_to_bzz(match.away_team, bzz_ru_teams)

                split_payload = {
                    "home": {
                        "matches_all": hs.matches_all if hs else 0,
                        "matches_home": hs.matches_home if hs else 0,
                        "ppg_all": hs.ppg_all if hs else None,
                        "ppg_home": hs.ppg_home if hs else None,
                        "gf_home": hs.gf_home if hs else None,
                        "ga_home": hs.ga_home if hs else None,
                        "btts_home": hs.btts_pct_home if hs else None,
                        "over25_home": hs.over25_pct_home if hs else None,
                        "btts_all": hs.btts_pct_all if hs else None,
                        "over25_all": hs.over25_pct_all if hs else None,
                        "form5": (hs.form_last5 if (hs and hs.form_last5) else (fb_h.get("form5", []) if fb_h else [])),
                        "form_home5": (hs.form_home5 if (hs and hs.form_home5) else (fb_h.get("form_home5", []) if fb_h else [])),
                        "streaks": hs.streaks if hs else [],
                    },
                    "away": {
                        "matches_all": as_.matches_all if as_ else 0,
                        "matches_away": as_.matches_away if as_ else 0,
                        "ppg_all": as_.ppg_all if as_ else None,
                        "ppg_away": as_.ppg_away if as_ else None,
                        "gf_away": as_.gf_away if as_ else None,
                        "ga_away": as_.ga_away if as_ else None,
                        "btts_away": as_.btts_pct_away if as_ else None,
                        "over25_away": as_.over25_pct_away if as_ else None,
                        "btts_all": as_.btts_pct_all if as_ else None,
                        "over25_all": as_.over25_pct_all if as_ else None,
                        "form5": (as_.form_last5 if (as_ and as_.form_last5) else (fb_a.get("form5", []) if fb_a else [])),
                        "form_away5": (as_.form_away5 if (as_ and as_.form_away5) else (fb_a.get("form_away5", []) if fb_a else [])),
                        "streaks": as_.streaks if as_ else [],
                    },
                }

                match.model_json = json.dumps(
                    {
                        "provider": "sstats_ru",
                        "is_russian": True,
                        "venue": ({"name": venue_fb, "city": city_fb} if venue_fb else existing_model.get("venue")),
                        "weather": (
                            await self.meteo.get_kickoff_weather(match.kickoff_at, city=city_fb)
                            if (city_fb and synced < 10 and not existing_model.get("weather"))
                            else existing_model.get("weather")
                        ),
                        "footbolno_history_games": {"home": (fb_h or {}).get("matches_total_since_2016", 0), "away": (fb_a or {}).get("matches_total_since_2016", 0)},
                        "bzz_home_team_id": bzz_h_id,
                        "bzz_away_team_id": bzz_a_id,
                        "logos": {
                            "home": bzzoiro_img_url("team", bzz_h_id),
                            "away": bzzoiro_img_url("team", bzz_a_id),
                            "league": None,
                        },
                        "lambda_home": probs.lambda_home,
                        "lambda_away": probs.lambda_away,
                        "p_home": probs.p_home,
                        "p_draw": probs.p_draw,
                        "p_away": probs.p_away,
                        "p_over_25": probs.p_over_25,
                        "p_btts_yes": probs.p_btts_yes,
                        "top_scores": probs.top_scores,
                        "odds": merged_odds,
                        "glicko_win_prob_home": g_wp_h,
                        "glicko_win_prob_away": g_wp_a,
                        "league_avg_home_goals": lg_avg_h,
                        "league_avg_away_goals": lg_avg_a,
                        "splits": split_payload,
                    },
                    ensure_ascii=False,
                )
                synced += 1

            await db.commit()
            return {"synced_matches": synced, "full_data_both_teams": full_both}
        except Exception:
            return {"synced_matches": 0, "full_data_both_teams": 0}

    async def _sync_odds_and_predictions_bzzoiro(self, db: AsyncSession, max_ext_odds_calls: int = 8) -> dict:
        now = datetime.now(timezone.utc)
        horizon = now + timedelta(hours=48)
        cfg = settings.load_leagues_config()
        resolved = await self.bzz.resolve_top_leagues(cfg)
        verified_bzz_ids = set(resolved.get("verified_ids") or [])

        res = await db.execute(
            select(Match)
            .where(
                Match.provider == "bzzoiro",
                Match.status == "SCHEDULED",
                Match.kickoff_at >= now,
                Match.kickoff_at <= horizon,
            )
            .order_by(Match.kickoff_at.asc())
            .limit(120)
        )
        matches = res.scalars().all()
        if not matches:
            return {"provider": "bzzoiro", "snapshots_saved": 0, "predictions_created": 0}

        # Обновляем пакетные кэфы с opening/movement
        odds_rows: list[dict] = []
        for mk in ("1x2", "over_under_25", "btts", "double_chance", "draw_no_bet", "total_corners"):
            odds_rows.extend(await self.bzz.get_odds_feed(market=mk, is_live=False, limit=200, max_pages=2))
        odds_by_event = parse_bzzoiro_consensus_odds_rows(odds_rows)

        snapshots_saved = 0
        predictions_created = 0
        ext_calls = 0

        for m in matches:
            model_data = json.loads(m.model_json or "{}")
            bzz_id = int(model_data.get("bzz_event_id") or decode_bzzoiro_external_id(m.external_id))
            odds_map = dict(model_data.get("odds") or {})
            ev_pack = odds_by_event.get(bzz_id) or {}
            for mk, sels in (ev_pack.get("odds") or {}).items():
                odds_map[mk] = sels

            if ext_calls < max_ext_odds_calls and len(odds_map) < 2:
                single = await self.bzz.get_event_odds(bzz_id)
                ext_calls += 1
                for mk, sels in parse_bzzoiro_event_odds_payload(single).items():
                    odds_map[mk] = sels

            if not odds_map:
                continue

            is_closing_window = (_as_utc(m.kickoff_at) - now).total_seconds() <= 900
            for market, sels in odds_map.items():
                for sel, val in sels.items():
                    db.add(
                        OddsSnapshot(
                            match_id=m.id,
                            bookmaker="bzzoiro_consensus",
                            market=market,
                            selection=sel,
                            odds=val,
                            is_closing=is_closing_window,
                        )
                    )
                    snapshots_saved += 1
            await db.flush()

            lam_h = float(model_data.get("lambda_home") or m.home_xg_avg or 1.45)
            lam_a = float(model_data.get("lambda_away") or m.away_xg_avg or 1.15)
            rho_val = -0.11 if model_data.get("derby") else -0.09
            probs = compute_match_probabilities(lam_h, lam_a, rho=rho_val)
            c95_prob = extract_corners_prob_over_95(model_data.get('bzz_benchmark'))
            opps = find_value_opportunities(probs, odds_map, bzz_corners_prob_over_95=c95_prob)

            model_data["odds"] = odds_map
            if ev_pack.get("opening"):
                model_data["odds_opening"] = ev_pack["opening"]
            if ev_pack.get("drop_pct"):
                model_data["odds_drop_pct"] = ev_pack["drop_pct"]
            m.model_json = json.dumps(model_data, ensure_ascii=False)

            if is_closing_window:
                await self._update_closing_lines(db, m.id, odds_map)
                continue

            if not opps:
                continue

            best = opps[0]
            drop_map = model_data.get("odds_drop_pct") or {}
            key_str = f"{best.market}:{best.selection}"
            if key_str in drop_map:
                steam_drop = float(drop_map[key_str])
            else:
                steam_drop = await self._calc_steam_drop_pct(db, m.id, best.market, best.selection, best.bookie_odds)

            pm_align = evaluate_polymarket_alignment(
                best.market, best.selection, best.model_prob, best.bookie_novig_prob, model_data.get("polymarket")
            )
            pm_note = ""
            if pm_align:
                pm_note = (
                    f" | Polymarket {pm_align['pm_prob_pct']}% ({'✓ согласен' if pm_align['agrees'] else 'нейтр.'})"
                )
            sh_align = evaluate_sharp_vs_soft(best.market, best.selection, best.bookie_odds, model_data.get("sharp_pinnacle"))
            if sh_align:
                sh_lbl = '✓ Sharp' if sh_align['sharp_agrees'] else f"{sh_align['sharp_edge_pct']:+.1f}%"
                pm_note += f" | Pinnacle {sh_align['pinnacle_odds']} ({sh_lbl})"

            # 1) SHADOW_A: Математика v3 (0 токенов)
            created_a = await self._record_shadow_prediction(
                db=db,
                match=m,
                portfolio="SHADOW_A",
                opp=best,
                steam_drop=steam_drop,
                ai_verdict="N/A",
                reasoning=f"Модель v3 (Bzzoiro ratings/травмы/погода): честный {best.fair_odds} vs БК {best.bookie_odds} (EV +{best.ev_pct}%){pm_note}",
                verified_league_ids_override=verified_bzz_ids,
            )
            if created_a:
                predictions_created += 1

            # 2) SHADOW_B: Математика v3 + Линия / Polymarket
            if steam_drop >= -2.5:
                created_b = await self._record_shadow_prediction(
                    db=db,
                    match=m,
                    portfolio="SHADOW_B",
                    opp=best,
                    steam_drop=steam_drop,
                    ai_verdict="N/A",
                    reasoning=f"Математика v3 + линия ({steam_drop:+.1f}%): EV +{best.ev_pct}%{pm_note}",
                    verified_league_ids_override=verified_bzz_ids,
                )
                if created_b:
                    predictions_created += 1

            # 3) SHADOW_C: Математика v3 + Линия + AI Scout (составы + мотивация + погода + Polymarket + RSS)
            if self.scout.enabled and steam_drop >= -2.5:
                exists_c = await self._prediction_exists(db, m.id, "SHADOW_C", best.market, best.selection)
                if not exists_c:
                    injuries = json.loads(m.injuries_json or "[]")
                    match_news = await find_match_news(db, m.home_team, m.away_team, hours_back=72, limit=5)
                    news_lines = [f"[{n['category']}|{n['source']}] {n['title']}" for n in match_news]
                    extra_ctx = build_extra_ai_context(model_data)

                    ai_res = await self.scout.review_signal(
                        match_label=f"{m.home_team} — {m.away_team}",
                        league=m.league_name,
                        market=best.market,
                        selection=best.selection,
                        model_prob=best.model_prob,
                        odds=best.bookie_odds,
                        ev_pct=best.ev_pct,
                        steam_drop_pct=steam_drop,
                        injuries=injuries,
                        recent_news=news_lines,
                        extra_context=extra_ctx,
                        db=db,
                        purpose="shadow_c",
                    )
                    if ai_res["verdict"] == "BET":
                        created_c = await self._record_shadow_prediction(
                            db=db,
                            match=m,
                            portfolio="SHADOW_C",
                            opp=best,
                            steam_drop=steam_drop,
                            ai_verdict="BET",
                            reasoning=f"AI-Scout v3: {ai_res['reasoning']}",
                            verified_league_ids_override=verified_bzz_ids,
                        )
                        if created_c:
                            predictions_created += 1

        await db.commit()
        lu_alerts = await self.check_confirmed_lineups_and_recalc(db)
        return {
            "provider": "bzzoiro",
            "snapshots_saved": snapshots_saved,
            "predictions_created": predictions_created,
            "confirmed_lineup_recalcs": lu_alerts,
        }

    async def check_confirmed_lineups_and_recalc(self, db: AsyncSession) -> int:
        """
        За 15–75 минут до стартового свистка проверяет выход официальных составов (confirmed XI).
        Если ключевые игроки основы остались вне старта — пересчитывает λ и EV% и отправляет алерт в Telegram.
        """
        now = datetime.now(timezone.utc)
        win_start = now + timedelta(minutes=10)
        win_end = now + timedelta(minutes=75)

        res = await db.execute(
            select(Match)
            .where(
                Match.provider == "bzzoiro",
                Match.status == "SCHEDULED",
                Match.kickoff_at >= win_start,
                Match.kickoff_at <= win_end,
            )
            .order_by(Match.kickoff_at.asc())
            .limit(15)
        )
        matches = res.scalars().all()
        recalcs = 0

        for m in matches:
            md = json.loads(m.model_json or "{}")
            if md.get("confirmed_lineup_checked"):
                continue
            bzz_id = int(md.get("bzz_event_id") or decode_bzzoiro_external_id(m.external_id))
            lu = await self.bzz.get_event_lineups(bzz_id)
            if not isinstance(lu, dict) or lu.get("lineup_status") != "confirmed":
                continue

            md["lineups"] = lu
            md["confirmed_lineup_checked"] = True

            h_sq = await self.bzz.get_team_squad(m.home_team_id, played_within_days=90) if m.home_team_id else []
            a_sq = await self.bzz.get_team_squad(m.away_team_id, played_within_days=90) if m.away_team_id else []
            h_delta = compute_confirmed_lineup_delta(lu, h_sq, "home", m.home_team)
            a_delta = compute_confirmed_lineup_delta(lu, a_sq, "away", m.away_team)

            if h_delta or a_delta:
                ratings_blk = md.get("ratings") or {}
                splits_blk = md.get("splits") or {}
                fat_blk = md.get("fatigue") or {}
                ce_blk = md.get("clubelo") or {}

                lam_h, lam_a, factors = estimate_expected_goals_v3(
                    home_rating=ratings_blk.get("home"),
                    away_rating=ratings_blk.get("away"),
                    home_form=splits_blk.get("home"),
                    away_form=splits_blk.get("away"),
                    home_injury=h_delta,
                    away_injury=a_delta,
                    neutral_ground=bool(md.get("neutral_ground")),
                    open_meteo_weather=md.get("open_meteo") or md.get("weather"),
                    home_clubelo=ce_blk.get("home"),
                    away_clubelo=ce_blk.get("away"),
                    home_fatigue=fat_blk.get("home"),
                    away_fatigue=fat_blk.get("away"),
                    two_leg_context=md.get("two_leg"),
                    referee_profile=md.get("referee_profile"),
                )
                rho_val = -0.11 if md.get("derby") else -0.09
                probs = compute_match_probabilities(lam_h, lam_a, rho=rho_val)
                md.update({
                    "lambda_home": probs.lambda_home,
                    "lambda_away": probs.lambda_away,
                    "p_home": probs.p_home,
                    "p_draw": probs.p_draw,
                    "p_away": probs.p_away,
                    "p_over_25": probs.p_over_25,
                    "p_btts_yes": probs.p_btts_yes,
                    "top_scores": probs.top_scores,
                    "factors": factors,
                })
                m.home_xg_avg = lam_h
                m.away_xg_avg = lam_a

                parts = []
                if h_delta and h_delta["missing_stars"]:
                    parts.append(f"{m.home_team} без: {', '.join(h_delta['missing_stars'][:3])}")
                if a_delta and a_delta["missing_stars"]:
                    parts.append(f"{m.away_team} без: {', '.join(a_delta['missing_stars'][:3])}")
                summary_txt = " | ".join(parts) if parts else "Оптимальные стартовые составы"

                opps = find_value_opportunities(probs, md.get("odds") or {}, bzz_corners_prob_over_95=extract_corners_prob_over_95(md.get("bzz_benchmark")))
                sig_txt = ""
                if opps:
                    b0 = opps[0]
                    sig_txt = f"Актуальный сигнал: {b0.market}:{b0.selection} @{b0.bookie_odds} (EV +{b0.ev_pct}%)"

                md["lineup_alert"] = {
                    "checked_at": now.strftime("%H:%M UTC"),
                    "summary": summary_txt,
                    "signal": sig_txt,
                    "home_missing": (h_delta or {}).get("missing_stars") or [],
                    "away_missing": (a_delta or {}).get("missing_stars") or [],
                }
                if parts or opps:
                    ko_msk = (_as_utc(m.kickoff_at) + timedelta(hours=3)).strftime("%d.%m %H:%M МСК")
                    await self.notary.publish_lineup_alert(
                        session=self.http,
                        match_label=f"{m.home_team} — {m.away_team}",
                        league=m.league_name,
                        kickoff_msk=ko_msk,
                        summary_text=summary_txt,
                        best_signal_text=sig_txt,
                    )
                recalcs += 1

            m.model_json = json.dumps(md, ensure_ascii=False)

        if recalcs > 0:
            await db.commit()
        return recalcs

    async def _settle_finished_bzzoiro(self, db: AsyncSession) -> dict:
        res = await db.execute(
            select(ShadowPrediction).where(
                ShadowPrediction.provider == "bzzoiro",
                ShadowPrediction.status == "PENDING",
            )
        )
        pending = res.scalars().all()
        if not pending:
            return {"settled_predictions": 0}

        now = datetime.now(timezone.utc)
        settled_cnt = 0
        checked_matches: dict[int, Match] = {}

        for pred in pending:
            if pred.match_id not in checked_matches:
                m_res = await db.execute(select(Match).where(Match.id == pred.match_id))
                m = m_res.scalar_one_or_none()
                if not m:
                    continue
                checked_matches[pred.match_id] = m

                if m.status != "FINISHED" and _as_utc(m.kickoff_at) < now - timedelta(hours=2, minutes=10):
                    bzz_id = decode_bzzoiro_external_id(m.external_id)
                    detail = await self.bzz.get_event_detail(bzz_id)
                    if detail:
                        parsed = parse_bzzoiro_event(detail)
                        if parsed and parsed["status"] == "FINISHED" and parsed["home_goals"] is not None:
                            m.status = "FINISHED"
                            m.home_goals = parsed["home_goals"]
                            m.away_goals = parsed["away_goals"]

                            # Автоматически подтягиваем closing_decimal_odds для честного CLV%
                            cls_rows = await self.bzz.get_odds_feed(event_id=bzz_id, is_live=False, limit=100, max_pages=1)
                            cls_pack = (parse_bzzoiro_consensus_odds_rows(cls_rows).get(bzz_id) or {}).get("closing") or {}
                            if cls_pack:
                                await self._update_closing_lines(db, m.id, cls_pack)

            match = checked_matches.get(pred.match_id)
            if not match:
                continue
            if match.status == "FINISHED" and match.home_goals is not None and match.away_goals is not None:
                tot_corners = None
                if pred.market == "CORNERS_95":
                    bzz_id_c = decode_bzzoiro_external_id(match.external_id)
                    st_c = await self.bzz.get_event_stats(bzz_id_c, is_live=False)
                    tot_corners = extract_total_corners_from_stats(st_c)
                outcome = evaluate_outcome(
                    pred.market, pred.selection, match.home_goals, match.away_goals, total_corners=tot_corners
                )
                if outcome == -1:
                    pred.outcome = None
                    pred.status = "VOID"
                    pred.flat_pnl = 0.0
                    pred.settled_at = now
                    settled_cnt += 1
                    continue
                if outcome is not None:
                    pred.outcome = outcome
                    pred.status = "WON" if outcome == 1 else "LOST"
                    pred.flat_pnl = round((pred.odds_at_signal - 1.0) if outcome == 1 else -1.0, 4)
                    settled_cnt += 1

        await db.commit()
        return {"settled_predictions": settled_cnt}

    # =====================================================================
    # SSTATS.NET PIPELINE (FALLBACK & LEGACY)
    # =====================================================================
    async def _sync_upcoming_matches_sstats(self, db: AsyncSession) -> dict:
        cfg = settings.load_leagues_config()
        filter_by_leagues = bool(cfg.get("filter_by_leagues", False))
        enabled_leagues = [l for l in cfg.get("leagues", []) if l.get("enabled")]
        allowed_names = {str(l.get("name", "")).strip().lower() for l in enabled_leagues}

        top_ids = [int(x) for x in (cfg.get("top_leagues_ids") or [39, 140, 135, 78, 61, 2, 3, 235, 88, 94, 40])]
        verified_ids = [int(x) for x in (cfg.get("shadow_verified_league_ids") or [])]
        priority_league_ids = sorted(set(top_ids) | set(verified_ids))

        now = datetime.now(timezone.utc)
        from_dt = (now - timedelta(hours=3)).strftime("%Y-%m-%d %H:%M:%S")
        to_dt = (now + timedelta(days=2)).strftime("%Y-%m-%d %H:%M:%S")

        source_used = "POST /Games/query (Top+Global)"
        top_upcoming_raw = await self.sstats.fetch_upcoming_games_for_leagues(
            priority_league_ids, days_ahead=7, limit=300
        )
        global_upcoming_raw = await self.sstats.query_games(
            condition=f"Date >= '{from_dt}' AND Date <= '{to_dt}'",
            order="Date ASC",
            limit=250,
        )
        raw_by_ext: dict[int, dict] = {}
        for row in (top_upcoming_raw + global_upcoming_raw):
            p_tmp = parse_sstats_game(row)
            if p_tmp:
                raw_by_ext[p_tmp["external_id"]] = row
        raw_games = list(raw_by_ext.values())

        if not raw_games:
            source_used = "GET /Games/list"
            raw_games = await self.sstats.get_games_list(upcoming=True, limit=150)

        history_raw = await self.sstats.fetch_finished_games_for_leagues(
            priority_league_ids, days_back=365, max_records=3000
        )
        recent_finished = [p for raw in history_raw if (p := parse_sstats_game(raw))]
        split_by_name, split_by_id, league_avgs = build_team_split_maps(recent_finished)

        missing_team_ids: list[int] = []
        parsed_upcoming = [p for raw in raw_games if (p := parse_sstats_game(raw))]
        parsed_upcoming.sort(key=lambda p: (0 if int(p.get("league_id") or 0) in priority_league_ids else 1, p["kickoff_at"]))
        for p in parsed_upcoming:
            for tid, tname in ((p.get("home_team_id") or 0, p["home_team"]), (p.get("away_team_id") or 0, p["away_team"])):
                if tid <= 0:
                    continue
                st = split_by_id.get(int(tid)) or split_by_name.get(tname.strip().lower())
                if not st or st.matches_all < 5:
                    missing_team_ids.append(int(tid))

        extra_team_rows = []
        if missing_team_ids:
            extra_team_rows = await self.sstats.fetch_finished_games_for_teams(
                missing_team_ids, days_back=730, batch_size=50, max_batches=3
            )
            if extra_team_rows:
                recent_finished.extend([p for raw in extra_team_rows if (p := parse_sstats_game(raw))])
                split_by_name, split_by_id, league_avgs = build_team_split_maps(recent_finished)

        synced = 0
        enriched_splits = 0
        enriched_both = 0
        low_data_cnt = 0
        skipped_by_league = 0

        for raw in raw_games:
            parsed = parse_sstats_game(raw)
            if not parsed:
                continue

            if filter_by_leagues and allowed_names:
                if parsed["league_name"].strip().lower() not in allowed_names:
                    skipped_by_league += 1
                    continue

            inline_odds = parsed.pop("inline_odds", {})
            glicko_h = parsed.pop("home_glicko", None)
            glicko_a = parsed.pop("away_glicko", None)
            xg_h = parsed.pop("home_xg_avg", None)
            xg_a = parsed.pop("away_xg_avg", None)
            g_wp_h = parsed.pop("glicko_win_prob_home", None)
            g_wp_a = parsed.pop("glicko_win_prob_away", None)

            res = await db.execute(select(Match).where(Match.external_id == parsed["external_id"]))
            match = res.scalar_one_or_none()
            if not match:
                match = Match(**parsed, provider="sstats")
                db.add(match)
                await db.flush()
            else:
                match.status = parsed["status"]
                match.kickoff_at = parsed["kickoff_at"]
                match.home_goals = parsed["home_goals"]
                match.away_goals = parsed["away_goals"]
                if parsed["referee"]:
                    match.referee = parsed["referee"]

            if glicko_h is not None:
                match.home_glicko = glicko_h
            if glicko_a is not None:
                match.away_glicko = glicko_a
            if xg_h is not None:
                match.home_xg_avg = xg_h
            if xg_a is not None:
                match.away_xg_avg = xg_a

            hs = split_by_id.get(int(match.home_team_id or 0)) or split_by_name.get(match.home_team.strip().lower())
            as_ = split_by_id.get(int(match.away_team_id or 0)) or split_by_name.get(match.away_team.strip().lower())
            if hs:
                match.home_ppg_all = hs.ppg_all
                match.home_ppg_home = hs.ppg_home
                match.home_btts_pct = hs.btts_pct_home if hs.btts_pct_home is not None else hs.btts_pct_all
                match.home_over25_pct = hs.over25_pct_home if hs.over25_pct_home is not None else hs.over25_pct_all
                match.home_matches_played = hs.matches_all
                if xg_h is None:
                    match.home_xg_avg = hs.gf_home if hs.gf_home is not None else hs.gf_all
                match.home_xga_avg = hs.ga_home if hs.ga_home is not None else hs.ga_all
                enriched_splits += 1
            if as_:
                match.away_ppg_all = as_.ppg_all
                match.away_ppg_away = as_.ppg_away
                match.away_btts_pct = as_.btts_pct_away if as_.btts_pct_away is not None else as_.btts_pct_all
                match.away_over25_pct = as_.over25_pct_away if as_.over25_pct_away is not None else as_.over25_pct_all
                match.away_matches_played = as_.matches_all
                if xg_a is None:
                    match.away_xg_avg = as_.gf_away if as_.gf_away is not None else as_.gf_all
                match.away_xga_avg = as_.ga_away if as_.ga_away is not None else as_.ga_all

            if (match.home_matches_played or 0) >= 5 and (match.away_matches_played or 0) >= 5:
                enriched_both += 1
            else:
                low_data_cnt += 1

            if match.status == "SCHEDULED" and match.home_glicko is None and synced < 5:
                glicko = await self.sstats.get_game_glicko(match.external_id)
                if isinstance(glicko, dict):
                    match.home_glicko = _safe_float(glicko.get("homeRating") or glicko.get("homeGlicko"))
                    match.away_glicko = _safe_float(glicko.get("awayRating") or glicko.get("awayGlicko"))
                    if match.home_xg_avg is None:
                        match.home_xg_avg = _safe_float(glicko.get("homeXg") or glicko.get("homeExpectedGoals"))
                    if match.away_xg_avg is None:
                        match.away_xg_avg = _safe_float(glicko.get("awayXg") or glicko.get("awayExpectedGoals"))

            existing_model = json.loads(match.model_json or "{}")
            merged_odds = existing_model.get("odds") or {}
            if inline_odds.get("1X2"):
                merged_odds["1X2"] = inline_odds["1X2"]

            lg_avg_h, lg_avg_a = league_avgs.get(int(match.league_id or 0), (1.48, 1.18))
            lam_h, lam_a = estimate_expected_goals(
                home_xg=match.home_xg_avg,
                home_xga=match.home_xga_avg,
                away_xg=match.away_xg_avg,
                away_xga=match.away_xga_avg,
                home_glicko=match.home_glicko,
                away_glicko=match.away_glicko,
                league_avg_home_goals=lg_avg_h,
                league_avg_away_goals=lg_avg_a,
                home_sample_size=max(1, match.home_matches_played or 0),
                away_sample_size=max(1, match.away_matches_played or 0),
            )
            probs = compute_match_probabilities(
                lam_h,
                lam_a,
                glicko_win_prob_home=g_wp_h,
                glicko_win_prob_away=g_wp_a,
            )

            split_payload = {
                "home": {
                    "matches_all": hs.matches_all if hs else 0,
                    "matches_home": hs.matches_home if hs else 0,
                    "ppg_all": hs.ppg_all if hs else None,
                    "ppg_home": hs.ppg_home if hs else None,
                    "gf_home": hs.gf_home if hs else None,
                    "ga_home": hs.ga_home if hs else None,
                    "btts_home": hs.btts_pct_home if hs else None,
                    "over25_home": hs.over25_pct_home if hs else None,
                    "btts_all": hs.btts_pct_all if hs else None,
                    "over25_all": hs.over25_pct_all if hs else None,
                    "form5": hs.form_last5 if hs else [],
                    "form_home5": hs.form_home5 if hs else [],
                    "streaks": hs.streaks if hs else [],
                },
                "away": {
                    "matches_all": as_.matches_all if as_ else 0,
                    "matches_away": as_.matches_away if as_ else 0,
                    "ppg_all": as_.ppg_all if as_ else None,
                    "ppg_away": as_.ppg_away if as_ else None,
                    "gf_away": as_.gf_away if as_ else None,
                    "ga_away": as_.ga_away if as_ else None,
                    "btts_away": as_.btts_pct_away if as_ else None,
                    "over25_away": as_.over25_pct_away if as_ else None,
                    "btts_all": as_.btts_pct_all if as_ else None,
                    "over25_all": as_.over25_pct_all if as_ else None,
                    "form5": as_.form_last5 if as_ else [],
                    "form_away5": as_.form_away5 if as_ else [],
                    "streaks": as_.streaks if as_ else [],
                },
            }

            match.model_json = json.dumps(
                {
                    "provider": "sstats",
                    "lambda_home": probs.lambda_home,
                    "lambda_away": probs.lambda_away,
                    "p_home": probs.p_home,
                    "p_draw": probs.p_draw,
                    "p_away": probs.p_away,
                    "p_over_25": probs.p_over_25,
                    "p_btts_yes": probs.p_btts_yes,
                    "top_scores": probs.top_scores,
                    "odds": merged_odds,
                    "glicko_win_prob_home": g_wp_h,
                    "glicko_win_prob_away": g_wp_a,
                    "league_avg_home_goals": lg_avg_h,
                    "league_avg_away_goals": lg_avg_a,
                    "splits": split_payload,
                },
                ensure_ascii=False,
            )
            synced += 1

        await db.commit()
        return {
            "provider": "sstats",
            "source": source_used,
            "raw_received": len(raw_games),
            "synced_matches": synced,
            "recent_finished_loaded": len(recent_finished),
            "extra_team_history_loaded": len(extra_team_rows),
            "enriched_matches": enriched_splits,
            "full_data_both_teams": enriched_both,
            "low_data_matches": low_data_cnt,
            "skipped_by_league": skipped_by_league,
        }

    async def _sync_odds_and_predictions_sstats(self, db: AsyncSession, max_ext_odds_calls: int = 8, only_ru: bool = False) -> dict:
        now = datetime.now(timezone.utc)
        horizon = now + timedelta(hours=48)

        prov_filter = Match.provider == "sstats_ru" if only_ru else Match.provider.in_(["sstats", "sstats_ru"])
        res = await db.execute(
            select(Match)
            .where(
                prov_filter,
                Match.status == "SCHEDULED",
                Match.kickoff_at >= now,
                Match.kickoff_at <= horizon,
            )
            .order_by(Match.kickoff_at.asc())
            .limit(120)
        )
        matches = res.scalars().all()
        snapshots_saved = 0
        predictions_created = 0
        ext_calls_done = 0

        for m in matches:
            existing_model = json.loads(m.model_json or "{}")
            odds_map = dict(existing_model.get("odds") or {})

            if ext_calls_done < max_ext_odds_calls and (len(odds_map) < 2 or (_as_utc(m.kickoff_at) - now).total_seconds() <= 900):
                ext_odds = await self.sstats.get_game_odds(m.external_id)
                ext_calls_done += 1
                for mk, sels in ext_odds.items():
                    odds_map[mk] = sels

            if not odds_map:
                continue

            is_closing_window = (_as_utc(m.kickoff_at) - now).total_seconds() <= 900
            for market, sels in odds_map.items():
                for sel, val in sels.items():
                    db.add(
                        OddsSnapshot(
                            match_id=m.id,
                            bookmaker="sstats_avg",
                            market=market,
                            selection=sel,
                            odds=val,
                            is_closing=is_closing_window,
                        )
                    )
                    snapshots_saved += 1

            await db.flush()

            lam_h, lam_a = estimate_expected_goals(
                home_xg=m.home_xg_avg,
                home_xga=m.home_xga_avg,
                away_xg=m.away_xg_avg,
                away_xga=m.away_xga_avg,
                home_glicko=m.home_glicko,
                away_glicko=m.away_glicko,
                league_avg_home_goals=float(existing_model.get("league_avg_home_goals") or 1.48),
                league_avg_away_goals=float(existing_model.get("league_avg_away_goals") or 1.18),
                home_sample_size=max(1, m.home_matches_played or 0),
                away_sample_size=max(1, m.away_matches_played or 0),
            )
            probs = compute_match_probabilities(
                lam_h,
                lam_a,
                glicko_win_prob_home=existing_model.get("glicko_win_prob_home"),
                glicko_win_prob_away=existing_model.get("glicko_win_prob_away"),
            )
            opps = find_value_opportunities(probs, odds_map)
            existing_model.update({
                "lambda_home": probs.lambda_home,
                "lambda_away": probs.lambda_away,
                "p_home": probs.p_home,
                "p_draw": probs.p_draw,
                "p_away": probs.p_away,
                "p_over_25": probs.p_over_25,
                "p_btts_yes": probs.p_btts_yes,
                "top_scores": probs.top_scores,
                "odds": odds_map,
            })
            m.model_json = json.dumps(existing_model, ensure_ascii=False)

            if is_closing_window:
                await self._update_closing_lines(db, m.id, odds_map)
                continue

            if not opps:
                continue

            best = opps[0]
            steam_drop = await self._calc_steam_drop_pct(db, m.id, best.market, best.selection, best.bookie_odds)

            created_a = await self._record_shadow_prediction(
                db=db, match=m, portfolio="SHADOW_A", opp=best, steam_drop=steam_drop, ai_verdict="N/A",
                reasoning=f"Пуассон/xG/Glicko-2: честный кэф {best.fair_odds} vs БК {best.bookie_odds} (EV +{best.ev_pct}%)",
            )
            if created_a:
                predictions_created += 1

            if steam_drop >= -2.5:
                created_b = await self._record_shadow_prediction(
                    db=db, match=m, portfolio="SHADOW_B", opp=best, steam_drop=steam_drop, ai_verdict="N/A",
                    reasoning=f"Математика + тренд линии ({steam_drop:+.1f}%): EV +{best.ev_pct}%",
                )
                if created_b:
                    predictions_created += 1

            if self.scout.enabled and steam_drop >= -2.5:
                exists_c = await self._prediction_exists(db, m.id, "SHADOW_C", best.market, best.selection)
                if not exists_c:
                    injuries = await self.sstats.get_game_injuries(m.external_id)
                    if injuries:
                        m.injuries_json = json.dumps(injuries[:15], ensure_ascii=False)
                    match_news = await find_match_news(db, m.home_team, m.away_team, hours_back=72, limit=5)
                    news_lines = [f"[{n['category']}|{n['source']}] {n['title']}" for n in match_news]
                    ai_res = await self.scout.review_signal(
                        match_label=f"{m.home_team} — {m.away_team}",
                        league=m.league_name,
                        market=best.market,
                        selection=best.selection,
                        model_prob=best.model_prob,
                        odds=best.bookie_odds,
                        ev_pct=best.ev_pct,
                        steam_drop_pct=steam_drop,
                        injuries=injuries,
                        recent_news=news_lines,
                        db=db,
                        purpose="shadow_c",
                    )
                    if ai_res["verdict"] == "BET":
                        created_c = await self._record_shadow_prediction(
                            db=db, match=m, portfolio="SHADOW_C", opp=best, steam_drop=steam_drop,
                            ai_verdict="BET", reasoning=f"AI-Scout: {ai_res['reasoning']}",
                        )
                        if created_c:
                            predictions_created += 1

        await db.commit()
        return {"provider": "sstats", "snapshots_saved": snapshots_saved, "predictions_created": predictions_created}

    async def _settle_finished_sstats(self, db: AsyncSession) -> dict:
        res = await db.execute(
            select(ShadowPrediction).where(
                ShadowPrediction.provider.in_(["sstats", "sstats_ru"]),
                ShadowPrediction.status == "PENDING",
            )
        )
        pending = res.scalars().all()
        if not pending:
            return {"settled_predictions": 0}
        settled_cnt = 0
        now = datetime.now(timezone.utc)

        overdue_matches: dict[int, Match] = {}
        for pred in pending:
            if pred.match_id in overdue_matches:
                continue
            m_res = await db.execute(select(Match).where(Match.id == pred.match_id))
            m = m_res.scalar_one_or_none()
            if m and m.status != "FINISHED" and _as_utc(m.kickoff_at) < now - timedelta(hours=2, minutes=15):
                overdue_matches[m.id] = m

        if overdue_matches:
            ext_ids = [str(m.external_id) for m in overdue_matches.values()]
            batch_rows = await self.sstats.query_games(
                condition=f"Id IN ({', '.join(ext_ids[:80])})",
                order="Date ASC",
                limit=100,
            )
            by_ext = {}
            for raw in batch_rows:
                parsed = parse_sstats_game(raw)
                if parsed:
                    by_ext[parsed["external_id"]] = parsed
            for m in overdue_matches.values():
                p = by_ext.get(m.external_id)
                if p and p["status"] == "FINISHED" and p["home_goals"] is not None:
                    m.status = "FINISHED"
                    m.home_goals = p["home_goals"]
                    m.away_goals = p["away_goals"]

        for pred in pending:
            m_res = await db.execute(select(Match).where(Match.id == pred.match_id))
            match = m_res.scalar_one_or_none()
            if not match:
                continue

            if match.status != "FINISHED" and _as_utc(match.kickoff_at) < now - timedelta(hours=2, minutes=30):
                detail = await self.sstats.get_game_details(match.external_id)
                if detail:
                    parsed = parse_sstats_game(detail)
                    if parsed and parsed["status"] == "FINISHED":
                        match.status = "FINISHED"
                        match.home_goals = parsed["home_goals"]
                        match.away_goals = parsed["away_goals"]

            if match.status == "FINISHED" and match.home_goals is not None and match.away_goals is not None:
                outcome = evaluate_outcome(pred.market, pred.selection, match.home_goals, match.away_goals)
                if outcome is not None:
                    pred.outcome = outcome
                    pred.status = "WON" if outcome == 1 else "LOST"
                    pred.flat_pnl = round((pred.odds_at_signal - 1.0) if outcome == 1 else -1.0, 4)
                    settled_cnt += 1

        await db.commit()
        return {"settled_predictions": settled_cnt}

    # =====================================================================
    # SHARED HELPERS
    # =====================================================================
    async def _calc_steam_drop_pct(
        self, db: AsyncSession, match_id: int, market: str, selection: str, current_odds: float
    ) -> float:
        res = await db.execute(
            select(OddsSnapshot)
            .where(
                OddsSnapshot.match_id == match_id,
                OddsSnapshot.market == market,
                OddsSnapshot.selection == selection,
            )
            .order_by(OddsSnapshot.captured_at.asc())
            .limit(1)
        )
        first = res.scalar_one_or_none()
        if not first or first.odds <= 1.0:
            return 0.0
        return round(((first.odds - current_odds) / first.odds) * 100.0, 2)

    async def _update_closing_lines(
        self, db: AsyncSession, match_id: int, odds_map: dict[str, dict[str, float]]
    ) -> None:
        res = await db.execute(
            select(ShadowPrediction).where(
                ShadowPrediction.match_id == match_id,
                ShadowPrediction.status == "PENDING",
            )
        )
        preds = res.scalars().all()
        for p in preds:
            m_odds = odds_map.get(p.market)
            if not m_odds or p.selection not in m_odds:
                continue
            novig, _ = remove_vig(m_odds)
            if p.selection not in novig:
                continue
            close_raw = m_odds[p.selection]
            close_nv_odds = round(1.0 / max(novig[p.selection], 1e-6), 4)
            p.closing_odds = close_raw
            p.closing_novig_odds = close_nv_odds
            p.clv_pct = compute_clv_pct(p.odds_at_signal, close_nv_odds)

    async def _prediction_exists(
        self, db: AsyncSession, match_id: int, portfolio: str, market: str, selection: str
    ) -> bool:
        res = await db.execute(
            select(ShadowPrediction.id).where(
                ShadowPrediction.match_id == match_id,
                ShadowPrediction.portfolio == portfolio,
                ShadowPrediction.market == market,
                ShadowPrediction.selection == selection,
            )
        )
        return res.scalar_one_or_none() is not None

    async def _record_shadow_prediction(
        self,
        db: AsyncSession,
        match: Match,
        portfolio: str,
        opp,
        steam_drop: float,
        ai_verdict: str,
        reasoning: str,
        verified_league_ids_override: set[int] | None = None,
    ) -> bool:
        if await self._prediction_exists(db, match.id, portfolio, opp.market, opp.selection):
            return False

        now = datetime.now(timezone.utc).replace(microsecond=0)
        if now >= _as_utc(match.kickoff_at):
            return False
        if _is_noisy_match(match.league_name, match.home_team, match.away_team):
            return False
        if await get_shadow_top_leagues_only(db):
            if verified_league_ids_override is not None:
                verified_ids = verified_league_ids_override
            else:
                cfg = settings.load_leagues_config()
                verified_ids = {int(x) for x in (cfg.get("shadow_verified_league_ids") or [])}
            if verified_ids and int(match.league_id) not in verified_ids:
                return False

        last_res = await db.execute(
            select(ShadowPrediction.record_hash).order_by(desc(ShadowPrediction.id)).limit(1)
        )
        prev_hash = last_res.scalar_one_or_none() or "GENESIS"

        kickoff_iso = _as_utc(match.kickoff_at).isoformat()
        created_iso = now.isoformat()
        rec_hash = compute_prediction_hash(
            prev_hash=prev_hash,
            external_match_id=match.external_id,
            portfolio=portfolio,
            market=opp.market,
            selection=opp.selection,
            model_prob=opp.model_prob,
            odds_at_signal=opp.bookie_odds,
            kickoff_iso=kickoff_iso,
            created_iso=created_iso,
        )

        match_label = f"{match.home_team} — {match.away_team}"
        notary_id = await self.notary.publish_prediction(
            session=self.http,
            portfolio=portfolio,
            match_label=match_label,
            league=match.league_name,
            market=opp.market,
            selection=opp.selection,
            model_prob=opp.model_prob,
            odds=opp.bookie_odds,
            ev_pct=opp.ev_pct,
            kickoff_utc=kickoff_iso[:16].replace("T", " "),
            record_hash=rec_hash,
        )

        db.add(
            ShadowPrediction(
                match_id=match.id,
                external_match_id=match.external_id,
                provider=match.provider or "sstats",
                league_name=match.league_name,
                match_label=match_label,
                kickoff_at=match.kickoff_at,
                portfolio=portfolio,
                market=opp.market,
                selection=opp.selection,
                model_prob=opp.model_prob,
                bookie_novig_prob=opp.bookie_novig_prob,
                odds_at_signal=opp.bookie_odds,
                ev_pct=opp.ev_pct,
                kelly_stake_pct=opp.kelly_stake_pct,
                steam_drop_pct=steam_drop,
                ai_verdict=ai_verdict,
                reasoning=reasoning,
                created_at=now,
                prev_hash=prev_hash,
                record_hash=rec_hash,
                notary_message_id=notary_id,
            )
        )
        await db.flush()
        return True


def _safe_float(val) -> float | None:
    try:
        return float(val) if val is not None else None
    except (TypeError, ValueError):
        return None


def _safe_int(val) -> int | None:
    try:
        return int(val) if val is not None else None
    except (TypeError, ValueError):
        return None
