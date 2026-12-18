import asyncio
from collections import defaultdict
import csv
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import time
import aiohttp
from fastapi import Depends, FastAPI, Form, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel
from sqlalchemy import and_, desc, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from collectors.bzzoiro import (
    BzzoiroClient,
    analyze_two_legged_tie,
    compute_fatigue_index,
    extract_corners_prob_over_95,
    normalize_event_metadata,
    normalize_market_value_history,
    normalize_social_items,
    summarize_referee_profile,
    aggregate_player_match_log,
    bzzoiro_img_url,
    clean_shotmap,
    decode_bzzoiro_external_id,
    encode_bzzoiro_external_id,
    normalize_average_positions,
    normalize_heatmaps,
    normalize_momentum,
    normalize_player_stats_rows,
    normalize_standings_payload,
    parse_bzzoiro_event,
    parse_bzzoiro_event_odds_payload,
)
from collectors.sports_news import SportsNewsCollector, find_match_news
from collectors.clubelo import ClubEloClient, match_clubelo_rating
from collectors.football_data import FootballDataClient
from collectors.open_meteo import OpenMeteoClient
from collectors.sharp_odds import SharpOddsClient, evaluate_sharp_vs_soft
from collectors.footbolno import (
    FOOTBOLNO_SOURCE_URL,
    FootbolnoClient,
    parse_footbolno_league_json,
    pick_featured_russian_leagues,
)
from collectors.ru_bridge import (
    _rpl_zones,
    _zone_for_pos,
    build_russian_standings_and_projections,
    has_cyrillic,
    match_russian_team_to_bzz,
    rank_search_teams,
    translate_russian_query,
)
from collectors.sstats import SStatsClient, parse_sstats_game
from config import settings
from core.ai_scout import AIScout
from core.auth import (
    COOKIE_NAME,
    create_invite,
    create_session_token,
    decode_session_token,
    get_access_mode,
    get_shadow_top_leagues_only,
    hash_password,
    set_access_mode,
    set_shadow_top_leagues_only,
    verify_password,
)
from core.i18n_ru import (
    expand_league_search_terms,
    localize_api_payload,
    localize_league,
    localize_team,
)
from core.backtester import (
    convert_sstats_rows_to_backtest,
    generate_synthetic_season,
    run_walk_forward_backtest,
)
from core.math_engine import (
    compute_extended_and_combo_markets,
    compute_match_probabilities,
    estimate_expected_goals,
    evaluate_polymarket_alignment,
    find_value_opportunities,
    remove_vig,
)
from core.pipeline import AnalyticsPipeline, build_extra_ai_context
from core.truth_engine import build_accuracy_series, canonical_utc_iso, evaluate_portfolio_truth, verify_hash_chain
from db.models import InviteCode, Match, OddsSnapshot, ShadowPrediction, User
from db.session import get_db

TEMPLATES_DIR = Path(__file__).parent / "templates"

MSK_TZ = timezone(timedelta(hours=3))


def to_msk_str(dt: datetime | None, fmt: str = "%d.%m %H:%M") -> str:
    if not dt:
        return "—"
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(MSK_TZ).strftime(fmt)


def get_current_user_payload(request: Request) -> dict | None:
    return decode_session_token(request.cookies.get(COOKIE_NAME))


def require_user(request: Request) -> dict:
    user = get_current_user_payload(request)
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Требуется авторизация")
    return user


def require_admin(request: Request) -> dict:
    user = require_user(request)
    if user.get("role") != "ADMIN":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Доступно только администратору")
    return user


class AccessModePayload(BaseModel):
    mode: str


class InvitePayload(BaseModel):
    role: str = "BETA"
    max_uses: int = 1


class ShadowFilterPayload(BaseModel):
    top_leagues_only: bool


def create_app() -> FastAPI:
    app = FastAPI(title="TrueLine Analytics", version="3.9.0")

    @app.middleware("http")
    async def russian_localization_middleware(request: Request, call_next):
        """
        Автоматически переводит все отображаемые поля JSON-ответов /api/* на русский язык
        (клубы, лиги, страны, поминутная трансляция, инциденты, травмы, тактика, трансферы, зоны).
        Не изменяет БД, внутренние коды (status/market/selection) и подписи SHA-256.
        """
        response = await call_next(request)
        path = request.url.path
        ctype = response.headers.get("content-type", "")
        if (
            path.startswith("/api/")
            and not path.startswith("/api/admin/")
            and path != "/api/me"
            and response.status_code == 200
            and "application/json" in ctype.lower()
        ):
            chunks = []
            async for chunk in response.body_iterator:
                chunks.append(chunk)
            raw_body = b"".join(chunks)
            try:
                parsed = json.loads(raw_body.decode("utf-8"))
                localized = localize_api_payload(parsed)
                new_headers = {
                    k: v for k, v in response.headers.items()
                    if k.lower() not in ("content-length", "content-type")
                }
                return JSONResponse(content=localized, status_code=response.status_code, headers=new_headers)
            except Exception:
                from starlette.responses import Response
                return Response(
                    content=raw_body,
                    status_code=response.status_code,
                    headers=dict(response.headers),
                    media_type=response.media_type,
                )
        return response

    # ---------------- Pages & Auth ----------------
    @app.get("/", response_class=HTMLResponse)
    async def root_page(request: Request, db: AsyncSession = Depends(get_db)):
        user = get_current_user_payload(request)
        mode = await get_access_mode(db)
        if not user:
            tpl = (TEMPLATES_DIR / "closed_beta.html").read_text(encoding="utf-8")
            return HTMLResponse(tpl.replace("{{ACCESS_MODE}}", mode))
        return HTMLResponse((TEMPLATES_DIR / "dashboard.html").read_text(encoding="utf-8"))

    @app.post("/auth/login")
    async def login(
        email: str = Form(...),
        password: str = Form(...),
        db: AsyncSession = Depends(get_db),
    ):
        res = await db.execute(select(User).where(User.email == email.strip().lower()))
        user = res.scalar_one_or_none()
        if not user or not user.is_active or not verify_password(password, user.password_hash):
            raise HTTPException(status_code=401, detail="Неверный email или пароль")
        token = create_session_token(user.id, user.email, user.role)
        resp = RedirectResponse(url="/", status_code=303)
        resp.set_cookie(COOKIE_NAME, token, httponly=True, samesite="lax", max_age=60 * 60 * 24 * 7)
        return resp

    @app.post("/auth/register")
    async def register(
        email: str = Form(...),
        password: str = Form(...),
        invite_code: str = Form(""),
        db: AsyncSession = Depends(get_db),
    ):
        clean_email = email.strip().lower()
        if len(password) < 6:
            raise HTTPException(status_code=400, detail="Пароль должен быть не короче 6 символов")

        mode = await get_access_mode(db)
        role = "FREE"
        inv_obj: InviteCode | None = None

        if mode == "CLOSED_BETA":
            if not invite_code.strip():
                raise HTTPException(status_code=403, detail="Идёт закрытое тестирование: требуется инвайт-код")
            res = await db.execute(
                select(InviteCode).where(InviteCode.code == invite_code.strip().upper(), InviteCode.is_active.is_(True))
            )
            inv_obj = res.scalar_one_or_none()
            if not inv_obj or inv_obj.uses_count >= inv_obj.max_uses:
                raise HTTPException(status_code=403, detail="Инвайт-код недействителен или исчерпан")
            role = inv_obj.role_granted

        exists = await db.execute(select(User).where(User.email == clean_email))
        if exists.scalar_one_or_none():
            raise HTTPException(status_code=400, detail="Пользователь с таким email уже существует")

        user = User(email=clean_email, password_hash=hash_password(password), role=role, is_active=True)
        db.add(user)
        if inv_obj:
            inv_obj.uses_count += 1
        await db.commit()
        await db.refresh(user)

        token = create_session_token(user.id, user.email, user.role)
        resp = RedirectResponse(url="/", status_code=303)
        resp.set_cookie(COOKIE_NAME, token, httponly=True, samesite="lax", max_age=60 * 60 * 24 * 7)
        return resp

    @app.post("/auth/logout")
    async def logout():
        resp = RedirectResponse(url="/", status_code=303)
        resp.delete_cookie(COOKIE_NAME)
        return resp

    @app.get("/api/me")
    async def api_me(user: dict = Depends(require_user), db: AsyncSession = Depends(get_db)):
        scout = AIScout()
        tokens_used = await scout.get_today_tokens_used(db)
        return {
            "user": user,
            "access_mode": await get_access_mode(db),
            "shadow_top_leagues_only": await get_shadow_top_leagues_only(db),
            "active_provider": settings.active_provider(),
            "llm_tokens_today": tokens_used,
            "llm_tokens_limit": settings.llm_max_tokens_day,
        }


    # ---------------- Live Match Center (Bzzoiro API v2) ----------------
    @app.get("/api/live")
    async def api_live_matches(
        only_top: bool = Query(False),
        _: dict = Depends(require_user),
        db: AsyncSession = Depends(get_db),
    ):
        now = datetime.now(timezone.utc)
        now_msk = to_msk_str(now, "%d.%m.%Y %H:%M МСК")
        if not settings.bzzoiro_api_key.strip():
            return {
                "provider": "sstats",
                "server_time_msk": now_msk,
                "count": 0,
                "top_count": 0,
                "matches": [],
                "next_upcoming": [],
            }

        async with aiohttp.ClientSession() as http:
            bzz = BzzoiroClient(http)
            resolved = await bzz.resolve_top_leagues(settings.load_leagues_config())
            leagues_by_id = resolved.get("by_id") or {}
            top_ids = set(resolved.get("top_ids") or [])
            raw_live = await bzz.get_live_events()

        live_rows = []
        ext_ids = []
        for raw in raw_live:
            p = parse_bzzoiro_event(raw, leagues_by_id=leagues_by_id)
            if not p:
                continue
            ext_ids.append(p["external_id"])
            h_sc = p["home_goals"] if p["home_goals"] is not None else 0
            a_sc = p["away_goals"] if p["away_goals"] is not None else 0
            et = p.get("extra_time_score")
            pen = p.get("penalty_shootout")
            score_extra = ""
            if isinstance(et, dict) and et.get("home") is not None and et.get("away") is not None:
                h_tot = h_sc + int(et["home"])
                a_tot = a_sc + int(et["away"])
                score_display = f"{h_tot}:{a_tot}"
                score_extra = "ДВ"
            else:
                score_display = f"{h_sc}:{a_sc}"
            if isinstance(pen, dict) and pen.get("home") is not None and pen.get("away") is not None:
                score_extra = f"пен. {pen['home']}:{pen['away']}"

            live_rows.append({
                "bzz_event_id": p["bzz_event_id"],
                "external_id": p["external_id"],
                "match_id": None,
                "league_id": p["league_id"],
                "is_top": p["league_id"] in top_ids,
                "league": p["league_name"],
                "country": p["country"],
                "league_logo": bzzoiro_img_url("league", p["league_id"]),
                "home_team": p["home_team"],
                "away_team": p["away_team"],
                "home_logo": bzzoiro_img_url("team", p["home_team_id"]),
                "away_logo": bzzoiro_img_url("team", p["away_team_id"]),
                "score": score_display,
                "score_extra": score_extra,
                "minute": p.get("current_minute"),
                "period": p.get("period") or "",
            })

        if ext_ids:
            m_res = await db.execute(select(Match.id, Match.external_id).where(Match.external_id.in_(ext_ids)))
            id_map = {ext: mid for mid, ext in m_res.all()}
            for r in live_rows:
                r["match_id"] = id_map.get(r["external_id"])

        live_rows.sort(key=lambda x: (0 if x["is_top"] else 1, x["league"], x["home_team"]))
        top_cnt = sum(1 for r in live_rows if r["is_top"])
        filtered = [r for r in live_rows if r["is_top"]] if only_top else live_rows

        # Ближайшие 8 матчей Топ-лиг (показываются на вкладке Live, чтобы экран не пустовал в межматчевые часы)
        up_q = (
            select(Match)
            .where(
                Match.provider == "bzzoiro",
                Match.kickoff_at >= now,
                Match.league_id.in_(list(top_ids)) if top_ids else True,
            )
            .order_by(Match.kickoff_at.asc())
            .limit(8)
        )
        up_rows = (await db.execute(up_q)).scalars().all()
        next_upcoming = []
        for um in up_rows:
            md = json.loads(um.model_json or "{}")
            logos = md.get("logos") or {}
            ko = um.kickoff_at if um.kickoff_at.tzinfo else um.kickoff_at.replace(tzinfo=timezone.utc)
            mins_left = max(0, int((ko - now).total_seconds() // 60))
            next_upcoming.append({
                "match_id": um.id,
                "bzz_event_id": int(md.get("bzz_event_id") or decode_bzzoiro_external_id(um.external_id)),
                "league": um.league_name,
                "country": um.country,
                "league_logo": logos.get("league") or bzzoiro_img_url("league", um.league_id),
                "home_team": um.home_team,
                "away_team": um.away_team,
                "home_logo": logos.get("home") or bzzoiro_img_url("team", um.home_team_id),
                "away_logo": logos.get("away") or bzzoiro_img_url("team", um.away_team_id),
                "kickoff_msk": to_msk_str(um.kickoff_at, "%d.%m %H:%M МСК"),
                "mins_left": mins_left,
            })

        return {
            "provider": "bzzoiro",
            "server_time_msk": now_msk,
            "count": len(live_rows),
            "top_count": top_cnt,
            "matches": filtered[:60],
            "next_upcoming": next_upcoming,
        }

    # ---------------- Stage 2: League Hub (Standings, Projections, Top Players, Best XI, Fixtures) ----------------
    @app.get("/api/leagues/list")
    async def api_leagues_list(_: dict = Depends(require_user)):
        if not settings.bzzoiro_api_key.strip():
            return {"provider": "sstats", "top_leagues": [], "all_leagues": []}

        async with aiohttp.ClientSession() as http:
            bzz = BzzoiroClient(http)
            resolved = await bzz.resolve_top_leagues(settings.load_leagues_config())
            all_lgs = await bzz.get_leagues(is_women=False, max_pages=5)

        top_ids = resolved.get("top_ids") or []
        by_id = resolved.get("by_id") or {}
        top_leagues = []
        for lid in top_ids:
            lg = by_id.get(lid) or {"id": lid, "name": f"League #{lid}", "country": ""}
            top_leagues.append({
                "id": lid,
                "name": str(lg.get("name") or f"League #{lid}"),
                "country": str(lg.get("country") or ""),
                "logo": bzzoiro_img_url("league", lid),
            })

        all_formatted = [
            {
                "id": int(lg["id"]),
                "name": str(lg.get("name") or ""),
                "country": str(lg.get("country") or ""),
                "logo": bzzoiro_img_url("league", int(lg["id"])),
            }
            for lg in all_lgs
            if lg.get("id") and not lg.get("is_women")
        ]
        all_formatted.sort(key=lambda x: (x["country"], x["name"]))
        # Добавляем российские турниры из открытой базы footbolno.ru (203 турнира РФ, CC BY 4.0) с фолбэком на SStats
        async with aiohttp.ClientSession() as http_ru:
            fb = FootbolnoClient(http_ru)
            fb_ru = await fb.get_russian_leagues()
            if fb_ru:
                featured_ru = pick_featured_russian_leagues(fb_ru)
                ru_all_formatted = [
                    {
                        "id": -int(rl["id"]),
                        "name": rl["name"],
                        "country": rl.get("category") or "Россия",
                        "matches_count": rl.get("matches_count") or 0,
                        "is_russian": True,
                    }
                    for rl in fb_ru
                ]
            else:
                ss_ru = await SStatsClient(http_ru).resolve_russian_leagues()
                featured_ru = ss_ru
                ru_all_formatted = [
                    {"id": -int(rl["id"]), "name": rl["name"], "country": "Россия", "matches_count": 0, "is_russian": True}
                    for rl in ss_ru
                ]

        ru_pills = [
            {
                "id": -int(rl["id"]),
                "name": f"🇷🇺 {rl['name']}",
                "country": "Россия",
                "logo": None,
                "is_russian": True,
            }
            for rl in featured_ru
        ]
        top_leagues_full = ru_pills + top_leagues
        return {
            "provider": "bzzoiro",
            "top_leagues": top_leagues_full,
            "russian_leagues": ru_all_formatted[:250],
            "all_leagues": all_formatted[:300],
        }

    @app.get("/api/leagues/{league_id}/top/{stat}")
    async def api_league_top_stat(
        league_id: int,
        stat: str,
        season_id: int | None = Query(None),
        limit: int = Query(20, ge=5, le=50),
        _: dict = Depends(require_user),
    ):
        if not settings.bzzoiro_api_key.strip():
            raise HTTPException(status_code=400, detail="Требуется BZZOIRO_API_KEY")
        async with aiohttp.ClientSession() as http:
            bzz = BzzoiroClient(http)
            rows = await bzz.get_league_top(league_id, stat=stat, season_id=season_id, limit=limit)
        formatted = []
        for idx, r in enumerate(rows, start=1):
            if not isinstance(r, dict):
                continue
            pid = r.get("player_id") or (r.get("player") or {}).get("id") if isinstance(r.get("player"), dict) else r.get("player_id")
            tid = r.get("team_id") or (r.get("team") or {}).get("id") if isinstance(r.get("team"), dict) else r.get("team_id")
            formatted.append({
                "rank": r.get("rank") or idx,
                "player_id": pid,
                "player_name": r.get("player_name") or ((r.get("player") or {}).get("name") if isinstance(r.get("player"), dict) else None) or "Игрок",
                "photo": bzzoiro_img_url("player", pid, transparent=True, sor=True),
                "position": r.get("position") or "",
                "team_id": tid,
                "team_name": r.get("team_name") or ((r.get("team") or {}).get("name") if isinstance(r.get("team"), dict) else None) or "",
                "team_logo": bzzoiro_img_url("team", tid),
                "value": r.get("value") if r.get("value") is not None else r.get("total"),
                "matches": r.get("matches") or r.get("appearances") or 0,
            })
        return {"league_id": league_id, "stat": stat, "players": formatted}

    @app.get("/api/leagues/{league_id}/hub")
    async def api_league_hub(
        league_id: int,
        top_stat: str = Query("scorers"),
        _: dict = Depends(require_user),
        db: AsyncSession = Depends(get_db),
    ):
        # Виртуальные отрицательные ID — российские турниры (Footbolno.ru CC BY 4.0 + SStats + Bzzoiro эмблемы/профили)
        if league_id < 0:
            ru_lid = abs(int(league_id))
            async with aiohttp.ClientSession() as http:
                fb = FootbolnoClient(http)
                ss = SStatsClient(http)
                bzz = BzzoiroClient(http)
                fb_json, fb_matches, fb_all_ru, bzz_ru_teams = await asyncio.gather(
                    fb.get_league_json(ru_lid),
                    fb.get_league_matches(ru_lid),
                    fb.get_russian_leagues(),
                    bzz.get_russian_teams() if settings.bzzoiro_api_key.strip() else asyncio.sleep(0, result=[]),
                )

                fb_parsed = parse_footbolno_league_json(
                    payload=fb_json,
                    league_id=ru_lid,
                    bzz_ru_teams=bzz_ru_teams or [],
                    match_team_fn=match_russian_team_to_bzz,
                    img_url_fn=bzzoiro_img_url,
                    zones_fn=_rpl_zones,
                    zone_for_pos_fn=_zone_for_pos,
                )

                # Если footbolno.ru не отдал матчи по этому ID — пробуем SStats.net как резерв
                fin_parsed = [m for m in fb_matches if m["status"] == "FINISHED"]
                up_parsed = [m for m in fb_matches if m["status"] in ("SCHEDULED", "LIVE")]
                source_tag = "footbolno.ru + Bzzoiro"

                if not fin_parsed and not up_parsed and ru_lid in (235, 236, 237):
                    fin_raw, up_raw = await ss.fetch_russian_league_bundle(ru_lid, days_back=240, days_ahead=150)
                    fin_parsed = [p for r in fin_raw if (p := parse_sstats_game(r))]
                    up_parsed = [p for r in up_raw if (p := parse_sstats_game(r))]
                    source_tag = "SStats + Bzzoiro"

            # Строим таблицу по матчам + 2 000 симуляций сезона
            calc_standings, proj_norm, season_lbl = build_russian_standings_and_projections(
                league_id=ru_lid,
                finished_games=fin_parsed,
                upcoming_games=up_parsed,
                bzz_ru_teams=bzz_ru_teams or [],
                img_url_fn=bzzoiro_img_url,
                n_sims=2000,
            )

            # Предпочитаем официальную таблицу из footbolno.ru/data/league/{id}.json (если есть),
            # дополняя её формой последних 5 игр из calc_standings
            standings_norm = fb_parsed["standings"] or calc_standings
            if fb_parsed["standings"] and calc_standings.get("tables"):
                form_by_name = {
                    str(r.get("team_name", "")).strip().lower(): r.get("form") or []
                    for r in (calc_standings["tables"][0].get("rows") or [])
                }
                for tbl in standings_norm.get("tables") or []:
                    for r in tbl.get("rows") or []:
                        if not r.get("form"):
                            r["form"] = form_by_name.get(str(r.get("team_name", "")).strip().lower(), [])

            lg_meta = next((x for x in (fb_all_ru or []) if int(x["id"]) == ru_lid), None)
            lg_title = fb_parsed["league_name"] or (lg_meta["name"] if lg_meta else f"Турнир РФ #{ru_lid}")
            season_title = fb_parsed["season"] or f"Сезон {season_lbl}"

            # Сопоставляем с локальными матчами БД (если они есть в Скринере с кэфами)
            up_sorted = sorted(up_parsed, key=lambda x: x["kickoff_at"])
            fin_sorted = sorted(fin_parsed, key=lambda x: x["kickoff_at"])
            ext_ids = [p["external_id"] for p in (up_sorted[:24] + fin_sorted[-24:])]
            local_map: dict[int, int] = {}
            if ext_ids:
                m_res = await db.execute(select(Match.id, Match.external_id).where(Match.external_id.in_(ext_ids)))
                local_map = {ext: mid for mid, ext in m_res.all()}

            def _fmt_ru_ev(pe: dict) -> dict:
                bh = match_russian_team_to_bzz(pe["home_team"], bzz_ru_teams or [])
                ba = match_russian_team_to_bzz(pe["away_team"], bzz_ru_teams or [])
                rd = str(pe.get("round") or "").strip()
                rd_lbl = f"Тур {rd}" if (rd and rd.isdigit()) else rd
                meta_parts = []
                if pe.get("venue"):
                    meta_parts.append(pe["venue"])
                if pe.get("city") and pe["city"] not in (pe.get("venue") or ""):
                    meta_parts.append(pe["city"])
                if pe.get("attendance"):
                    meta_parts.append(f"👥 {int(pe['attendance']):,}".replace(",", " "))
                if pe.get("home_pens") is not None and pe.get("away_pens") is not None:
                    meta_parts.append(f"пен. {pe['home_pens']}:{pe['away_pens']}")
                return {
                    "bzz_event_id": None,
                    "match_id": local_map.get(pe["external_id"]),
                    "kickoff_msk": to_msk_str(pe["kickoff_at"], "%d.%m.%Y %H:%M"),
                    "status": pe["status"],
                    "round": rd_lbl,
                    "extra_meta": " · ".join(meta_parts),
                    "home_team": pe["home_team"],
                    "away_team": pe["away_team"],
                    "home_logo": bzzoiro_img_url("team", bh),
                    "away_logo": bzzoiro_img_url("team", ba),
                    "home_goals": pe["home_goals"],
                    "away_goals": pe["away_goals"],
                }

            return {
                "league": {
                    "id": league_id,
                    "name": f"🇷🇺 {lg_title}",
                    "country": f"Россия ({source_tag})",
                    "logo": None,
                    "is_russian": True,
                    "total_history_matches": len(fb_matches),
                    "updated": fb_parsed["updated"],
                    "source_url": FOOTBOLNO_SOURCE_URL,
                },
                "season": {
                    "id": ru_lid,
                    "name": season_title,
                    "year": 2026,
                    "stages": [],
                },
                "standings": standings_norm,
                "justice_table": compute_justice_table(standings_norm, finished_matches=fin_parsed),
                "projections": proj_norm,
                "top_stat": "scorers",
                "top_players": fb_parsed["top_scorers"],
                "best_xi": None,
                "upcoming": [_fmt_ru_ev(p) for p in up_sorted[:24]],
                "recent_results": [_fmt_ru_ev(p) for p in reversed(fin_sorted[-24:])],
            }

        if not settings.bzzoiro_api_key.strip():
            raise HTTPException(status_code=400, detail="Для раздела «Турниры и лиги» нужен BZZOIRO_API_KEY")

        async with aiohttp.ClientSession() as http:
            bzz = BzzoiroClient(http)
            lg_detail, season = await asyncio.gather(
                bzz.get_league_detail(league_id),
                bzz.get_league_current_season(league_id),
            )
            season_id = int(season["id"]) if isinstance(season, dict) and season.get("id") else None

            now_utc = datetime.now(timezone.utc)
            today_str = now_utc.strftime("%Y-%m-%d")

            tasks = [
                bzz.get_league_standings(league_id, season_id=season_id),
                bzz.get_league_projections(league_id),
                bzz.get_league_top(league_id, stat=top_stat, season_id=season_id, limit=20),
                bzz.get_league_bestxi(league_id, season_id) if season_id else asyncio.sleep(0, result=None),
                bzz.get_events(league_id=league_id, season_id=season_id, status="upcoming", date_from=today_str, limit=24, max_pages=1),
                bzz.get_events(league_id=league_id, season_id=season_id, status="finished", limit=24, max_pages=1),
                bzz.get_ratings(league_id=league_id, limit=80),
            ]
            standings_raw, projections_raw, top_raw, bestxi_raw, up_raw, fin_raw, lg_ratings_raw = await asyncio.gather(*tasks)

        # Нормализация турнирной таблицы
        standings_norm = normalize_standings_payload(standings_raw)

        # Нормализация прогнозов сезона (10 000 симуляций)
        proj_norm = None
        if isinstance(projections_raw, dict) and projections_raw.get("available"):
            zones_leg = projections_raw.get("zones") or []
            z_by_key = {str(z.get("key")): z for z in zones_leg if isinstance(z, dict)}
            p_teams = []
            for t in (projections_raw.get("teams") or []):
                tid = t.get("team_id")
                zp = t.get("zones") or {}
                qual_p = 0.0
                rel_p = 0.0
                for zk, val in zp.items():
                    zt = str((z_by_key.get(str(zk)) or {}).get("type") or "")
                    v = float(val or 0.0)
                    if zt in ("qualification", "promotion"):
                        qual_p = max(qual_p, v)
                    elif zt == "relegation":
                        rel_p = max(rel_p, v)
                p_teams.append({
                    "team_id": tid,
                    "team_name": t.get("team_name") or "",
                    "logo": bzzoiro_img_url("team", tid),
                    "played": t.get("played") or 0,
                    "points": t.get("points") or 0,
                    "remaining": t.get("remaining") or 0,
                    "exp_points": round(float(t.get("exp_points") or 0.0), 1),
                    "exp_position": round(float(t.get("exp_position") or 0.0), 1),
                    "title_pct": round(float(t.get("p_first") or 0.0) * 100.0, 1),
                    "qual_pct": round(qual_p * 100.0, 1),
                    "relegation_pct": round(rel_p * 100.0, 1),
                })
            proj_norm = {
                "available": True,
                "n_sims": projections_raw.get("n_sims") or 10000,
                "remaining": projections_raw.get("remaining") or 0,
                "computed_at": projections_raw.get("computed_at") or "",
                "zones": zones_leg,
                "teams": p_teams,
            }

        # Нормализация лидеров
        top_players = []
        for idx, r in enumerate(top_raw or [], start=1):
            if not isinstance(r, dict):
                continue
            pid = r.get("player_id")
            tid = r.get("team_id")
            top_players.append({
                "rank": r.get("rank") or idx,
                "player_id": pid,
                "player_name": r.get("player_name") or "Игрок",
                "photo": bzzoiro_img_url("player", pid, transparent=True, sor=True),
                "position": r.get("position") or "",
                "team_id": tid,
                "team_name": r.get("team_name") or "",
                "team_logo": bzzoiro_img_url("team", tid),
                "value": r.get("value") if r.get("value") is not None else r.get("total"),
                "matches": r.get("matches") or 0,
            })

        # Нормализация Best XI
        best_xi_norm = None
        if isinstance(bestxi_raw, dict):
            raw_pl = bestxi_raw.get("players") or bestxi_raw.get("best_xi") or bestxi_raw.get("lineup") or []
            if isinstance(raw_pl, list) and raw_pl:
                xi_list = []
                for pl in raw_pl:
                    if not isinstance(pl, dict):
                        continue
                    p_obj = pl.get("player") if isinstance(pl.get("player"), dict) else {}
                    t_obj = pl.get("team") if isinstance(pl.get("team"), dict) else {}
                    pid = pl.get("player_id") or p_obj.get("id")
                    tid = pl.get("team_id") or t_obj.get("id")
                    xi_list.append({
                        "player_id": pid,
                        "name": pl.get("player_name") or p_obj.get("name") or pl.get("name") or "Игрок",
                        "photo": bzzoiro_img_url("player", pid, transparent=True, sor=True),
                        "team_name": pl.get("team_name") or t_obj.get("name") or "",
                        "team_logo": bzzoiro_img_url("team", tid),
                        "position": str(pl.get("position") or p_obj.get("position") or "M").upper()[:1],
                        "rating": pl.get("rating") or pl.get("avg_rating") or pl.get("bsd_rating"),
                        "x": pl.get("x"),
                        "y": pl.get("y"),
                    })
                best_xi_norm = {
                    "formation": bestxi_raw.get("formation") or "",
                    "players": xi_list[:11],
                }

        # Сопоставляем события с локальной БД (чтобы при клике открывался прогноз + матч-центр)
        all_ev_parsed = []
        ext_ids = []
        for raw_ev in (up_raw or []) + (fin_raw or []):
            pe = parse_bzzoiro_event(raw_ev)
            if pe:
                all_ev_parsed.append(pe)
                ext_ids.append(pe["external_id"])

        local_id_map: dict[int, int] = {}
        if ext_ids:
            m_res = await db.execute(select(Match.id, Match.external_id).where(Match.external_id.in_(ext_ids)))
            local_id_map = {ext: mid for mid, ext in m_res.all()}

        def _fmt_ev(pe: dict) -> dict:
            return {
                "bzz_event_id": pe["bzz_event_id"],
                "match_id": local_id_map.get(pe["external_id"]),
                "kickoff_msk": to_msk_str(pe["kickoff_at"], "%d.%m %H:%M"),
                "status": pe["status"],
                "round": pe.get("round_name") or (f"Тур {pe['round_number']}" if pe.get("round_number") else ""),
                "home_team": pe["home_team"],
                "away_team": pe["away_team"],
                "home_logo": bzzoiro_img_url("team", pe["home_team_id"]),
                "away_logo": bzzoiro_img_url("team", pe["away_team_id"]),
                "home_goals": pe["home_goals"],
                "away_goals": pe["away_goals"],
            }

        fin_parsed_bzz = [p for r in (fin_raw or []) if (p := parse_bzzoiro_event(r))]
        upcoming_list = [_fmt_ev(p) for p in [parse_bzzoiro_event(r) for r in (up_raw or [])] if p]
        finished_list = [_fmt_ev(p) for p in fin_parsed_bzz]
        finished_list.reverse()  # Новые результаты сверху

        rat_by_tid: dict[int, dict] = {}
        for r_item in (lg_ratings_raw or []):
            if not isinstance(r_item, dict):
                continue
            t_obj = r_item.get("team") if isinstance(r_item.get("team"), dict) else {}
            rtid = r_item.get("team_id") or t_obj.get("id")
            if rtid:
                rat_by_tid[int(rtid)] = r_item

        justice_norm = compute_justice_table(
            standings_norm,
            ratings_by_team=rat_by_tid,
            finished_matches=fin_parsed_bzz,
        )

        return {
            "league": {
                "id": league_id,
                "name": str((lg_detail or {}).get("name") or f"League #{league_id}"),
                "country": str((lg_detail or {}).get("country") or ""),
                "logo": bzzoiro_img_url("league", league_id),
            },
            "season": {
                "id": season_id,
                "name": str((season or {}).get("name") or ""),
                "year": (season or {}).get("year"),
                "stages": (season or {}).get("stages") or [],
            } if season else None,
            "standings": standings_norm,
            "justice_table": justice_norm,
            "projections": proj_norm,
            "top_stat": top_stat,
            "top_players": top_players,
            "best_xi": best_xi_norm,
            "upcoming": upcoming_list[:24],
            "recent_results": finished_list[:24],
        }

    # ---------------- Stage 2: Deep Match Center (Shotmap, Momentum, xG Timeline, Incidents, Commentary, H2H, BSD Rating) ----------------
    async def _build_bzzoiro_match_center(bzz_event_id: int, home_team_id: int = 0, away_team_id: int = 0, is_live: bool = False) -> dict:
        if not settings.bzzoiro_api_key.strip():
            return {"available": {}, "has_any": False, "message": "Требуется BZZOIRO_API_KEY"}

        async with aiohttp.ClientSession() as http:
            bzz = BzzoiroClient(http)
            avail_raw = await bzz.get_event_availability(bzz_event_id)
            avail = (avail_raw.get("available") if isinstance(avail_raw, dict) and isinstance(avail_raw.get("available"), dict) else None) or {}

            # Если /availability/ ответил — спрашиваем только реально доступные ресурсы; если нет — пробуем базовые
            def _want(key: str) -> bool:
                return True if not avail else bool(avail.get(key))

            want_stats = _want("stats") or _want("shotmap") or _want("momentum") or _want("xg") or _want("average_positions")
            stats_raw, inc_raw, comm_raw, h2h_raw, pstats_raw, lineups_raw, heatmaps_raw, videos_raw = await asyncio.gather(
                bzz.get_event_stats(bzz_event_id, is_live=is_live) if want_stats else asyncio.sleep(0, result=None),
                bzz.get_event_incidents(bzz_event_id, is_live=is_live) if _want("incidents") else asyncio.sleep(0, result=[]),
                bzz.get_event_commentary(bzz_event_id, order="desc", is_live=is_live),
                bzz.get_event_h2h(bzz_event_id),
                bzz.get_event_player_stats(bzz_event_id, is_live=is_live) if _want("player_stats") else asyncio.sleep(0, result=[]),
                bzz.get_event_lineups(bzz_event_id) if _want("lineups") else asyncio.sleep(0, result=None),
                bzz.get_event_heatmaps(bzz_event_id) if (not is_live and _want("player_stats")) else asyncio.sleep(0, result=[]),
                bzz.get_event_social(bzz_event_id, media_type="video"),
            )

        # Командная статистика (без подмены null нулями!)
        team_stats = None
        shotmap = []
        momentum = {"max_abs": 100.0, "points": []}
        xg_timeline = []
        avg_positions = {"home": [], "away": []}
        xg_estimated_root = None

        if isinstance(stats_raw, dict):
            xg_estimated_root = stats_raw.get("xg_estimated")
            st_bag = stats_raw.get("stats") if isinstance(stats_raw.get("stats"), dict) else {}
            if st_bag.get("home") or st_bag.get("away"):
                team_stats = {
                    "home": st_bag.get("home") or {},
                    "away": st_bag.get("away") or {},
                }
            shotmap = clean_shotmap(stats_raw.get("shotmap"))
            momentum = normalize_momentum(stats_raw.get("momentum"))
            avg_positions = normalize_average_positions(stats_raw.get("average_positions"))
            raw_xgt = stats_raw.get("xg_per_minute")
            if isinstance(raw_xgt, list):
                xg_timeline = [
                    {
                        "m": pt.get("m"),
                        "cum_home": pt.get("cum_home"),
                        "cum_away": pt.get("cum_away"),
                        "estimated": pt.get("estimated"),
                    }
                    for pt in raw_xgt
                    if isinstance(pt, dict) and pt.get("m") is not None
                ]

        # Подтягиваем имена игроков в shotmap из player_stats, если они пустые
        p_norm = normalize_player_stats_rows(pstats_raw, home_team_id=home_team_id, away_team_id=away_team_id)
        name_by_pid = {}
        for grp in (p_norm["home"], p_norm["away"], p_norm["other"]):
            for pr in grp:
                if pr.get("player_id") and pr.get("name"):
                    name_by_pid[pr["player_id"]] = pr["name"]
        for sh in shotmap:
            if not sh.get("player_name") and sh.get("player_id") in name_by_pid:
                sh["player_name"] = name_by_pid[sh["player_id"]]

        # H2H — добавляем логотипы и чистые даты по МСК, не превращаем null-счёты в 0:0
        h2h_norm = None
        if isinstance(h2h_raw, dict) and (h2h_raw.get("total_matches") or h2h_raw.get("recent_matches")):
            rec_list = []
            for rm in (h2h_raw.get("recent_matches") or [])[:12]:
                if not isinstance(rm, dict):
                    continue
                hs = rm.get("home_score")
                as_ = rm.get("away_score")
                sc_str = f"{hs}:{as_}" if (hs is not None and as_ is not None) else "— : —"
                rec_list.append({
                    "event_id": rm.get("event_id"),
                    "date": str(rm.get("date") or "")[:10],
                    "home": rm.get("home") or "",
                    "away": rm.get("away") or "",
                    "home_team_id": rm.get("home_team_id"),
                    "away_team_id": rm.get("away_team_id"),
                    "home_logo": bzzoiro_img_url("team", rm.get("home_team_id")),
                    "away_logo": bzzoiro_img_url("team", rm.get("away_team_id")),
                    "score": sc_str,
                })
            h2h_norm = {
                "total_matches": h2h_raw.get("total_matches") or len(rec_list),
                "home_wins": h2h_raw.get("home_wins") or 0,
                "draws": h2h_raw.get("draws") or 0,
                "away_wins": h2h_raw.get("away_wins") or 0,
                "home_goals": h2h_raw.get("home_goals") or 0,
                "away_goals": h2h_raw.get("away_goals") or 0,
                "avg_total_goals": h2h_raw.get("avg_total_goals"),
                "recent_matches": rec_list,
            }

        commentary_lines = []
        if isinstance(comm_raw, dict) and isinstance(comm_raw.get("commentary"), list):
            commentary_lines = comm_raw["commentary"][:80]

        incidents_list = [i for i in (inc_raw or []) if isinstance(i, dict)][:80]

        heatmaps_norm = normalize_heatmaps(
            heatmaps_raw,
            name_by_pid=name_by_pid,
            home_team_id=home_team_id,
            away_team_id=away_team_id,
        )
        videos_norm = []
        for v in (videos_raw or [])[:8]:
            if not isinstance(v, dict):
                continue
            v_url = v.get("url") or v.get("video_url") or v.get("link") or v.get("embed_url")
            if not v_url:
                continue
            videos_norm.append({
                "title": str(v.get("title") or v.get("text") or "Видеообзор матча")[:120],
                "url": str(v_url),
                "source": str(v.get("source") or v.get("author") or v.get("account_name") or "Video"),
                "thumbnail": v.get("thumbnail") or v.get("thumbnail_url") or v.get("image"),
            })

        has_any = bool(
            team_stats or shotmap or momentum["points"] or avg_positions["home"] or heatmaps_norm
            or incidents_list or commentary_lines or h2h_norm or p_norm["home"] or p_norm["away"] or p_norm["other"]
        )
        return {
            "bzz_event_id": bzz_event_id,
            "available": avail,
            "has_any": has_any,
            "xg_estimated": xg_estimated_root,
            "team_stats": team_stats,
            "shotmap": shotmap,
            "momentum": momentum,
            "xg_timeline": xg_timeline,
            "average_positions": avg_positions,
            "heatmaps": heatmaps_norm,
            "incidents": incidents_list,
            "commentary": commentary_lines,
            "h2h": h2h_norm,
            "player_stats": p_norm,
            "lineups": lineups_raw,
            "videos": videos_norm,
        }

    @app.get("/api/matches/{match_id}/center")
    async def api_match_center_by_local_id(
        match_id: int,
        _: dict = Depends(require_user),
        db: AsyncSession = Depends(get_db),
    ):
        res = await db.execute(select(Match).where(Match.id == match_id))
        m = res.scalar_one_or_none()
        if not m:
            raise HTTPException(status_code=404, detail="Матч не найден")
        if m.provider != "bzzoiro":
            return {"has_any": False, "message": "Расширенный матч-центр (Shotmap, Momentum, BSD Rating) доступен для матчей Bzzoiro API v2."}
        md = json.loads(m.model_json or "{}")
        bzz_id = int(md.get("bzz_event_id") or decode_bzzoiro_external_id(m.external_id))
        return await _build_bzzoiro_match_center(
            bzz_id,
            home_team_id=m.home_team_id or 0,
            away_team_id=m.away_team_id or 0,
            is_live=(m.status == "LIVE"),
        )

    @app.get("/api/bzz/events/{bzz_event_id}/center")
    async def api_match_center_by_bzz_id(
        bzz_event_id: int,
        home_team_id: int = Query(0),
        away_team_id: int = Query(0),
        is_live: bool = Query(False),
        _: dict = Depends(require_user),
    ):
        return await _build_bzzoiro_match_center(
            bzz_event_id, home_team_id=home_team_id, away_team_id=away_team_id, is_live=is_live
        )

    @app.get("/api/bzz/events/{bzz_event_id}/overview")
    async def api_bzz_event_overview(
        bzz_event_id: int,
        user: dict = Depends(require_user),
        db: AsyncSession = Depends(get_db),
    ):
        """Открывает карточку любого матча Bzzoiro (из Live или из вкладки Лиги), даже если его нет в локальной БД."""
        ext_id = encode_bzzoiro_external_id(bzz_event_id)
        local_m = (await db.execute(select(Match).where(Match.external_id == ext_id))).scalar_one_or_none()
        if local_m:
            return await api_match_detail(local_m.id, _=user, db=db)

        if not settings.bzzoiro_api_key.strip():
            raise HTTPException(status_code=400, detail="Требуется BZZOIRO_API_KEY")

        async with aiohttp.ClientSession() as http:
            bzz = BzzoiroClient(http)
            resolved = await bzz.resolve_top_leagues(settings.load_leagues_config())
            det, odds_raw, pm_raw, pred_raw, lu_raw, bc_ru, vids_raw, meta_raw = await asyncio.gather(
                bzz.get_event_detail(bzz_event_id),
                bzz.get_event_odds(bzz_event_id),
                bzz.get_event_polymarket(bzz_event_id),
                bzz.get_event_prediction(bzz_event_id),
                bzz.get_event_lineups(bzz_event_id),
                bzz.get_event_broadcasts(bzz_event_id, country_code="RU"),
                bzz.get_event_social(bzz_event_id, media_type="video"),
                bzz.get_event_metadata(bzz_event_id),
            )
            bc_list = bc_ru if bc_ru else (await bzz.get_event_broadcasts(bzz_event_id, country_code=None))[:8]
        if not det:
            raise HTTPException(status_code=404, detail="Событие не найдено в Bzzoiro API")

        p = parse_bzzoiro_event(det, leagues_by_id=resolved.get("by_id") or {})
        if not p:
            raise HTTPException(status_code=404, detail="Не удалось разобрать событие Bzzoiro")

        odds_map = parse_bzzoiro_event_odds_payload(odds_raw)
        bzz_mk = ((pred_raw or {}).get("markets") or {}) if isinstance(pred_raw, dict) else {}
        xg_blk = bzz_mk.get("expected_goals") or {}
        lam_h = float(xg_blk.get("home") or 1.45)
        lam_a = float(xg_blk.get("away") or 1.15)
        probs = compute_match_probabilities(lam_h, lam_a)

        model_probs_map = {
            "1X2": {"HOME": probs.p_home, "DRAW": probs.p_draw, "AWAY": probs.p_away},
            "OU_2_5": {"OVER": probs.p_over_25, "UNDER": probs.p_under_25},
            "BTTS": {"YES": probs.p_btts_yes, "NO": probs.p_btts_no},
        }
        bzz_ref_map = {
            "1X2": {
                "HOME": (bzz_mk.get("match_result") or {}).get("prob_home"),
                "DRAW": (bzz_mk.get("match_result") or {}).get("prob_draw"),
                "AWAY": (bzz_mk.get("match_result") or {}).get("prob_away"),
            },
            "OU_2_5": {
                "OVER": (bzz_mk.get("over_under") or {}).get("prob_over_25"),
                "UNDER": (round(100.0 - float((bzz_mk.get("over_under") or {}).get("prob_over_25")), 1)
                          if (bzz_mk.get("over_under") or {}).get("prob_over_25") is not None else None),
            },
            "BTTS": {
                "YES": (bzz_mk.get("btts") or {}).get("prob_yes"),
                "NO": (round(100.0 - float((bzz_mk.get("btts") or {}).get("prob_yes")), 1)
                       if (bzz_mk.get("btts") or {}).get("prob_yes") is not None else None),
            },
        }
        markets_table = []
        for mk, sels in model_probs_map.items():
            mk_odds = odds_map.get(mk) or {}
            novig, margin = remove_vig(mk_odds) if mk_odds else ({}, 0.0)
            for sel, mp in sels.items():
                bk_odds = mk_odds.get(sel)
                fair = round(1.0 / max(mp, 1e-6), 2)
                ev = round((mp * bk_odds - 1.0) * 100.0, 2) if bk_odds else None
                pm_al = evaluate_polymarket_alignment(mk, sel, mp, novig.get(sel, mp), pm_raw)
                bp = (bzz_ref_map.get(mk) or {}).get(sel)
                markets_table.append({
                    "market": mk,
                    "selection": sel,
                    "model_prob_pct": round(mp * 100.0, 1),
                    "bookie_novig_pct": round(novig[sel] * 100.0, 1) if sel in novig else None,
                    "polymarket_pct": pm_al["pm_prob_pct"] if pm_al else None,
                    "polymarket_agrees": pm_al["agrees"] if pm_al else False,
                    "bzz_benchmark_pct": round(float(bp), 1) if bp is not None else None,
                    "fair_odds": fair,
                    "bookie_odds": bk_odds,
                    "margin_pct": margin if bk_odds else None,
                    "ev_pct": ev,
                })

        match_news = await find_match_news(db, p["home_team"], p["away_team"], hours_back=72, limit=6)
        logos_obj = {
            "home": bzzoiro_img_url("team", p["home_team_id"]),
            "away": bzzoiro_img_url("team", p["away_team_id"]),
            "league": bzzoiro_img_url("league", p["league_id"]),
        }
        return {
            "match": {
                "id": None,
                "bzz_event_id": bzz_event_id,
                "external_id": ext_id,
                "provider": "bzzoiro",
                "logos": logos_obj,
                "home_team_id": p["home_team_id"],
                "away_team_id": p["away_team_id"],
                "league": p["league_name"],
                "country": p["country"],
                "kickoff_at": p["kickoff_at"].isoformat(),
                "kickoff_msk": to_msk_str(p["kickoff_at"], "%d.%m.%Y %H:%M МСК"),
                "home_matches_played": 10,
                "away_matches_played": 10,
                "low_data": False,
                "status": p["status"],
                "referee": p["referee"],
                "home_team": p["home_team"],
                "away_team": p["away_team"],
                "home_goals": p["home_goals"],
                "away_goals": p["away_goals"],
                "home_glicko": None,
                "away_glicko": None,
                "lambda_home": probs.lambda_home,
                "lambda_away": probs.lambda_away,
            },
            "splits": {"home": {}, "away": {}},
            "markets": markets_table,
            "extended_markets": compute_extended_and_combo_markets(
                probs.lambda_home, probs.lambda_away, rho=(-0.11 if p.get("derby") else -0.09),
                market_odds=odds_map, bzz_prediction=pred_raw,
            ),
            "top_scores": probs.top_scores,
            "odds_history": [],
            "injuries": [],
            "news": match_news,
            "predictions": [],
            "context": {
                "weather": p.get("weather"),
                "venue": p.get("venue"),
                "home_coach": p.get("home_coach"),
                "away_coach": p.get("away_coach"),
                "derby": bool(p.get("derby")),
                "neutral_ground": bool(p.get("neutral_ground")),
                "travel_distance": p.get("travel_distance"),
                "factors": [],
                "injury_impact": {},
                "motivation": {},
                "ratings": {},
                "polymarket_volume": ((pm_raw or {}).get("liquidity") or {}).get("volume_24hr") if isinstance(pm_raw, dict) else None,
                "lineups": lu_raw,
                "broadcasts": [
                    {
                        "name": str(b.get("channel_name") or b.get("name") or (b.get("channel") or {}).get("name") or "ТВ-канал"),
                        "country": str(b.get("country_code") or b.get("country") or ("RU" if bc_ru else "")),
                    }
                    for b in (bc_list or [])[:8] if isinstance(b, dict)
                ],
                "metadata": normalize_event_metadata(meta_raw),
                "videos": [
                    {
                        "title": str(v.get("title") or v.get("text") or "Видеообзор")[:120],
                        "url": str(v.get("url") or v.get("video_url") or v.get("link") or ""),
                        "source": str(v.get("source") or v.get("author") or "Video"),
                    }
                    for v in (vids_raw or [])[:6] if isinstance(v, dict) and (v.get("url") or v.get("video_url") or v.get("link"))
                ],
            },
        }


    # ---------------- Stage 3: Global Search, Team / Player / Manager Profiles & Transfers Hub ----------------


    # ---------------- v3.8: Comparison Center (Club vs Club & Player vs Player Radar) ----------------
    @app.get("/api/compare/teams")
    async def api_compare_teams(
        t1: int = Query(..., ge=1),
        t2: int = Query(..., ge=1),
        neutral: bool = Query(True),
        _: dict = Depends(require_user),
    ):
        if not settings.bzzoiro_api_key.strip():
            raise HTTPException(status_code=400, detail="Для сравнения клубов требуется BZZOIRO_API_KEY")

        async with aiohttp.ClientSession() as http:
            bzz = BzzoiroClient(http)
            ce = ClubEloClient(http)
            (
                det1, rat1, form1, sq1, fin1,
                det2, rat2, form2, sq2, fin2,
                ce_map,
            ) = await asyncio.gather(
                bzz.get_team_detail(t1),
                bzz.get_ratings(team_id=t1, limit=2),
                bzz.get_team_form(t1, last=20, league_id=None),
                bzz.get_team_squad(t1, played_within_days=90),
                bzz.get_team_fixtures(t1, status="finished", limit=10),
                bzz.get_team_detail(t2),
                bzz.get_ratings(team_id=t2, limit=2),
                bzz.get_team_form(t2, last=20, league_id=None),
                bzz.get_team_squad(t2, played_within_days=90),
                bzz.get_team_fixtures(t2, status="finished", limit=10),
                ce.get_daily_ratings(),
            )

        now_utc = datetime.now(timezone.utc)
        fat1 = compute_fatigue_index(fin1, now_utc)
        fat2 = compute_fatigue_index(fin2, now_utc)

        n1 = str((det1 or {}).get("name") or ((rat1[0].get("team") or {}).get("name") if rat1 else "") or "")
        n2 = str((det2 or {}).get("name") or ((rat2[0].get("team") or {}).get("name") if rat2 else "") or "")
        ce1 = (match_clubelo_rating(n1, ce_map) or {}).get("elo") if n1 else None
        ce2 = (match_clubelo_rating(n2, ce_map) or {}).get("elo") if n2 else None

        c1 = build_team_radar_summary(
            team_id=t1, det=det1, rating=(rat1[0] if rat1 else None), form=form1,
            fatigue=fat1, squad=sq1, clubelo_val=ce1, logo_url=bzzoiro_img_url("team", t1),
        )
        c2 = build_team_radar_summary(
            team_id=t2, det=det2, rating=(rat2[0] if rat2 else None), form=form2,
            fatigue=fat2, squad=sq2, clubelo_val=ce2, logo_url=bzzoiro_img_url("team", t2),
        )
        sim = simulate_virtual_club_match(c1, c2, neutral_ground=neutral)

        for obj in (c1, c2):
            obj.pop("_rating_raw", None)
            obj.pop("_fatigue_raw", None)

        return {"mode": "teams", "left": c1, "right": c2, "virtual_match": sim}

    @app.get("/api/compare/players")
    async def api_compare_players(
        p1: int = Query(..., ge=1),
        p2: int = Query(..., ge=1),
        _: dict = Depends(require_user),
    ):
        if not settings.bzzoiro_api_key.strip():
            raise HTTPException(status_code=400, detail="Для сравнения игроков требуется BZZOIRO_API_KEY")

        async with aiohttp.ClientSession() as http:
            bzz = BzzoiroClient(http)
            bio1, st1, bio2, st2 = await asyncio.gather(
                bzz.get_player_detail(p1),
                bzz.get_player_stats(p1, limit=25),
                bzz.get_player_detail(p2),
                bzz.get_player_stats(p2, limit=25),
            )
        if not bio1 or not bio2:
            raise HTTPException(status_code=404, detail="Один из выбранных игроков не найден в Bzzoiro API")

        agg1 = aggregate_player_match_log(st1)
        agg2 = aggregate_player_match_log(st2)
        t1_id = bio1.get("team_id") or ((bio1.get("current_team") or {}).get("id") if isinstance(bio1.get("current_team"), dict) else None)
        t2_id = bio2.get("team_id") or ((bio2.get("current_team") or {}).get("id") if isinstance(bio2.get("current_team"), dict) else None)

        left = build_player_radar_summary(
            player_id=p1, bio=bio1, agg_stats=agg1,
            photo_url=bzzoiro_img_url("player", p1, transparent=True, sor=True),
            team_logo=bzzoiro_img_url("team", t1_id),
        )
        right = build_player_radar_summary(
            player_id=p2, bio=bio2, agg_stats=agg2,
            photo_url=bzzoiro_img_url("player", p2, transparent=True, sor=True),
            team_logo=bzzoiro_img_url("team", t2_id),
        )
        return {"mode": "players", "left": left, "right": right}

    # ---------------- v3.7: TV Schedule (/broadcasts/) & Fixture Change Feed (/fixtures/changes/) ----------------
    @app.get("/api/tv/schedule")
    async def api_tv_schedule(
        country_code: str = Query("RU"),
        limit: int = Query(80, ge=10, le=150),
        _: dict = Depends(require_user),
        db: AsyncSession = Depends(get_db),
    ):
        if not settings.bzzoiro_api_key.strip():
            return {"country_code": country_code, "items": []}

        cc = country_code.strip().upper()
        cc_param = None if cc in ("", "ALL") else cc

        async with aiohttp.ClientSession() as http:
            bzz = BzzoiroClient(http)
            raw_rows = await bzz.get_broadcasts_schedule(country_code=cc_param, limit=limit)

        grouped: dict[int, dict] = {}
        ext_ids: list[int] = []
        for r in (raw_rows or []):
            if not isinstance(r, dict):
                continue
            ev = r.get("event") if isinstance(r.get("event"), dict) else {}
            eid = r.get("event_id") or ev.get("id")
            if not eid:
                continue
            eid_i = int(eid)
            ch_obj = r.get("channel") if isinstance(r.get("channel"), dict) else {}
            ch_name = str(r.get("channel_name") or ch_obj.get("name") or r.get("name") or "ТВ-канал").strip()
            ch_cc = str(r.get("country_code") or ch_obj.get("country_code") or cc_param or "").strip().upper()

            if eid_i not in grouped:
                ko_raw = r.get("event_date") or ev.get("event_date") or r.get("kickoff_at") or ""
                dt_msk = ""
                if ko_raw:
                    try:
                        dt_obj = datetime.fromisoformat(str(ko_raw).replace("Z", "+00:00"))
                        dt_msk = to_msk_str(dt_obj, "%d.%m %H:%M")
                    except Exception:
                        dt_msk = str(ko_raw)[:16]
                h_obj = ev.get("home_team") if isinstance(ev.get("home_team"), dict) else {}
                a_obj = ev.get("away_team") if isinstance(ev.get("away_team"), dict) else {}
                lg_obj = ev.get("league") if isinstance(ev.get("league"), dict) else {}
                h_id = r.get("home_team_id") or ev.get("home_team_id") or h_obj.get("id")
                a_id = r.get("away_team_id") or ev.get("away_team_id") or a_obj.get("id")
                grouped[eid_i] = {
                    "bzz_event_id": eid_i,
                    "kickoff_raw": str(ko_raw),
                    "kickoff_msk": dt_msk,
                    "league": str(r.get("league_name") or ev.get("league_name") or lg_obj.get("name") or ""),
                    "home_team_id": h_id,
                    "away_team_id": a_id,
                    "home_team": str(r.get("home_team") or ev.get("home_team") or h_obj.get("name") or "Хозяева"),
                    "away_team": str(r.get("away_team") or ev.get("away_team") or a_obj.get("name") or "Гости"),
                    "home_logo": bzzoiro_img_url("team", h_id),
                    "away_logo": bzzoiro_img_url("team", a_id),
                    "channels": [],
                }
                ext_ids.append(encode_bzzoiro_external_id(eid_i))

            lbl = f"{ch_name} ({ch_cc})" if (ch_cc and not cc_param) else ch_name
            if lbl not in grouped[eid_i]["channels"]:
                grouped[eid_i]["channels"].append(lbl)

        local_map: dict[int, int] = {}
        if ext_ids:
            m_res = await db.execute(select(Match.id, Match.external_id).where(Match.external_id.in_(ext_ids)))
            local_map = {ext: mid for mid, ext in m_res.all()}

        items = []
        for eid_i, row in grouped.items():
            row["match_id"] = local_map.get(encode_bzzoiro_external_id(eid_i))
            items.append(row)
        items.sort(key=lambda x: x["kickoff_raw"])
        return {"country_code": cc, "count": len(items), "items": items[:80]}

    @app.get("/api/fixtures/changes")
    async def api_fixture_changes(
        since_hours: int = Query(48, ge=1, le=168),
        change_type: str = Query(""),
        _: dict = Depends(require_user),
        db: AsyncSession = Depends(get_db),
    ):
        if not settings.bzzoiro_api_key.strip():
            return {"count": 0, "changes": []}

        ch_param = change_type.strip() or None
        async with aiohttp.ClientSession() as http:
            bzz = BzzoiroClient(http)
            raw = await bzz.get_fixture_changes(since_hours=since_hours, change=ch_param, limit=100)

        raw_changes = raw.get("changes") or []
        ext_ids = [
            encode_bzzoiro_external_id(int(c["event_id"]))
            for c in raw_changes
            if isinstance(c, dict) and c.get("event_id")
        ]
        local_map: dict[int, int] = {}
        if ext_ids:
            m_res = await db.execute(select(Match.id, Match.external_id).where(Match.external_id.in_(ext_ids)))
            local_map = {ext: mid for mid, ext in m_res.all()}

        type_ru = {
            "kickoff": "Перенос времени",
            "status": "Смена статуса",
            "venue": "Смена стадиона",
            "broadcast_added": "Добавлена ТВ-трансляция",
        }
        items = []
        for c in raw_changes[:100]:
            if not isinstance(c, dict):
                continue
            eid = c.get("event_id")
            ch_code = str(c.get("change") or "").strip().lower()
            changed_at = str(c.get("changed_at") or "")
            changed_msk = changed_at[:16].replace("T", " ")
            try:
                changed_msk = to_msk_str(datetime.fromisoformat(changed_at.replace("Z", "+00:00")), "%d.%m %H:%M")
            except Exception:
                pass
            ev_dt = str(c.get("event_date") or "")
            ev_msk = ev_dt[:16].replace("T", " ")
            try:
                ev_msk = to_msk_str(datetime.fromisoformat(ev_dt.replace("Z", "+00:00")), "%d.%m %H:%M")
            except Exception:
                pass

            old_v = c.get("old_value") or c.get("previous") or c.get("from")
            new_v = c.get("new_value") or c.get("current") or c.get("to") or c.get("channel_name") or c.get("venue_name")
            details = f"{old_v} → {new_v}" if (old_v and new_v) else (str(new_v) if new_v else "")
            items.append({
                "bzz_event_id": int(eid) if eid else None,
                "match_id": local_map.get(encode_bzzoiro_external_id(int(eid))) if eid else None,
                "change": ch_code,
                "change_label": type_ru.get(ch_code, ch_code or "Изменение"),
                "changed_msk": changed_msk,
                "kickoff_msk": ev_msk,
                "league": str(c.get("league_name") or ""),
                "home_team": str(c.get("home_team") or ""),
                "away_team": str(c.get("away_team") or ""),
                "details": details,
            })
        return {"count": len(items), "since": raw.get("since"), "changes": items}

    @app.get("/api/search")
    async def api_global_search(
        q: str = Query(..., min_length=2, max_length=80),
        _: dict = Depends(require_user),
    ):
        query_str = q.strip()
        if len(query_str) < 2 or not settings.bzzoiro_api_key.strip():
            return {"query": query_str, "teams": [], "players": [], "managers": []}

        is_ru_query = has_cyrillic(query_str)
        api_q = translate_russian_query(query_str)

        async with aiohttp.ClientSession() as http:
            bzz = BzzoiroClient(http)
            teams_raw, players_raw, managers_raw = await asyncio.gather(
                bzz.search_teams(api_q, limit=15),
                bzz.search_players(api_q, limit=10),
                bzz.search_managers(api_q, limit=6),
            )

        teams = [
            {
                "id": int(t["id"]),
                "name": str(t.get("name") or ""),
                "country": str(t.get("country") or ""),
                "logo": bzzoiro_img_url("team", int(t["id"])),
            }
            for t in (teams_raw or [])
            if isinstance(t, dict) and t.get("id")
        ]
        teams = rank_search_teams(teams, prefer_russia=is_ru_query)[:8]
        players = [
            {
                "id": int(p["id"]),
                "name": str(p.get("name") or ""),
                "position": str(p.get("specific_position") or p.get("position") or ""),
                "nationality": str(p.get("nationality_code") or p.get("nationality") or ""),
                "team_id": p.get("team_id") or ((p.get("current_team") or {}).get("id") if isinstance(p.get("current_team"), dict) else None),
                "team_name": str(((p.get("current_team") or {}).get("name") if isinstance(p.get("current_team"), dict) else p.get("team_name")) or ""),
                "photo": bzzoiro_img_url("player", int(p["id"]), transparent=True, sor=True),
            }
            for p in (players_raw or [])
            if isinstance(p, dict) and p.get("id")
        ]
        managers = [
            {
                "id": int(m["id"]),
                "name": str(m.get("name") or ""),
                "tactical_profile": str(m.get("tactical_profile") or ""),
                "team_name": str(((m.get("current_team") or {}).get("name") if isinstance(m.get("current_team"), dict) else "") or ""),
                "photo": bzzoiro_img_url("manager", int(m["id"]), transparent=False),
            }
            for m in (managers_raw or [])
            if isinstance(m, dict) and m.get("id")
        ]
        return {"query": query_str, "teams": teams, "players": players, "managers": managers}

    @app.get("/api/teams/{team_id}/profile")
    async def api_team_profile(
        team_id: int,
        _: dict = Depends(require_user),
        db: AsyncSession = Depends(get_db),
    ):
        if not settings.bzzoiro_api_key.strip():
            raise HTTPException(status_code=400, detail="Для профиля клуба требуется BZZOIRO_API_KEY")

        async with aiohttp.ClientSession() as http:
            bzz = BzzoiroClient(http)
            det, ratings_rows, form_raw, squad_raw, up_raw, fin_raw, ledger_raw, routes_raw, t_pstats_raw, t_social_raw = await asyncio.gather(
                bzz.get_team_detail(team_id),
                bzz.get_ratings(team_id=team_id, limit=5),
                bzz.get_team_form(team_id, last=20, league_id=None),
                bzz.get_team_squad(team_id, played_within_days=90),
                bzz.get_team_fixtures(team_id, status="upcoming", limit=8),
                bzz.get_team_fixtures(team_id, status="finished", limit=12),
                bzz.get_transfer_ledger(team_id=team_id),
                bzz.get_transfer_routes(team_id=team_id, min_moves=2, limit=12),
                bzz.get_team_player_stats(team_id),
                bzz.get_team_social(team_id),
            )
            # Если фильтр 90 дней пуст (межсезонье), берём более широкое окно 365 дней
            if not squad_raw:
                squad_raw = await bzz.get_team_squad(team_id, played_within_days=365)

            coach_obj = (det or {}).get("current_coach") or (det or {}).get("coach")
            coach_id = coach_obj.get("id") if isinstance(coach_obj, dict) else None
            coach_effect = None
            if coach_id:
                spells = await bzz.get_manager_career(int(coach_id), window=10)
                if spells and isinstance(spells[0], dict):
                    coach_effect = spells[0].get("appointment_effect")
            v_obj_tmp = (det or {}).get("venue") if isinstance((det or {}).get("venue"), dict) else {}
            v_id_tmp = v_obj_tmp.get("id") or (det or {}).get("venue_id")
            venue_comps_raw = await bzz.get_venue_competitions(int(v_id_tmp)) if v_id_tmp else []

        if not det and not ratings_rows and not squad_raw:
            raise HTTPException(status_code=404, detail="Профиль клуба не найден в Bzzoiro API")

        det = det or {}
        rat = ratings_rows[0] if ratings_rows else None
        venue = det.get("venue") if isinstance(det.get("venue"), dict) else {}
        venue_id = venue.get("id") or det.get("venue_id")

        squad_norm = []
        pos_order = {"G": 0, "D": 1, "M": 2, "F": 3}
        for pl in (squad_raw or []):
            if not isinstance(pl, dict):
                continue
            pid = pl.get("id") or pl.get("player_id")
            if not pid:
                continue
            pos = str(pl.get("position") or "").upper()[:1]
            squad_norm.append({
                "id": int(pid),
                "name": str(pl.get("name") or pl.get("player_name") or "Игрок"),
                "photo": bzzoiro_img_url("player", int(pid), transparent=True, sor=True),
                "position": pos,
                "specific_position": str(pl.get("specific_position") or pos),
                "shirt_number": pl.get("shirt_number") or pl.get("number"),
                "nationality": str(pl.get("nationality_code") or pl.get("nationality") or ""),
                "market_value_eur": pl.get("market_value_eur"),
                "apps_365d": pl.get("apps_365d") or 0,
                "availability": str(pl.get("availability") or "available").lower(),
                "injury_type": str(pl.get("injury_type") or ""),
                "injury_expected_return": pl.get("injury_expected_return"),
            })
        squad_norm.sort(key=lambda x: (pos_order.get(x["position"], 9), -(x["market_value_eur"] or 0), -(x["apps_365d"] or 0)))

        # Сопоставляем матчи с локальной БД
        parsed_up = [p for r in (up_raw or []) if (p := parse_bzzoiro_event(r))]
        parsed_fin = [p for r in (fin_raw or []) if (p := parse_bzzoiro_event(r))]
        ext_ids = [p["external_id"] for p in (parsed_up + parsed_fin)]
        local_map = {}
        if ext_ids:
            m_res = await db.execute(select(Match.id, Match.external_id).where(Match.external_id.in_(ext_ids)))
            local_map = {ext: mid for mid, ext in m_res.all()}

        def _fmt_fx(pe: dict) -> dict:
            return {
                "bzz_event_id": pe["bzz_event_id"],
                "match_id": local_map.get(pe["external_id"]),
                "kickoff_msk": to_msk_str(pe["kickoff_at"], "%d.%m.%Y %H:%M"),
                "league": pe["league_name"],
                "home_team_id": pe["home_team_id"],
                "away_team_id": pe["away_team_id"],
                "home_team": pe["home_team"],
                "away_team": pe["away_team"],
                "home_logo": bzzoiro_img_url("team", pe["home_team_id"]),
                "away_logo": bzzoiro_img_url("team", pe["away_team_id"]),
                "home_goals": pe["home_goals"],
                "away_goals": pe["away_goals"],
                "status": pe["status"],
            }

        ledger_obj = None
        if isinstance(ledger_raw, dict):
            ledger_obj = ledger_raw.get("club") or (ledger_raw.get("clubs")[0] if isinstance(ledger_raw.get("clubs"), list) and ledger_raw["clubs"] else ledger_raw)
        elif isinstance(ledger_raw, list) and ledger_raw:
            ledger_obj = ledger_raw[0]

        t_name = str(det.get("name") or ((rat.get("team") or {}).get("name") if isinstance(rat, dict) else None) or f"Club #{team_id}")
        return {
            "team": {
                "id": team_id,
                "name": t_name,
                "country": str(det.get("country") or ""),
                "country_code": str(det.get("country_code") or ""),
                "logo": bzzoiro_img_url("team", team_id),
                "venue": {
                    "id": venue_id,
                    "name": str(venue.get("name") or det.get("venue_name") or ""),
                    "city": str(venue.get("city") or ""),
                    "capacity": venue.get("capacity"),
                    "photo": bzzoiro_img_url("venue", venue_id, transparent=False),
                } if (venue or venue_id) else None,
                "coach": {
                    "id": coach_id,
                    "name": str(coach_obj.get("name") or ""),
                    "since": coach_obj.get("since"),
                    "photo": bzzoiro_img_url("manager", coach_id, transparent=False),
                    "appointment_effect": coach_effect,
                } if isinstance(coach_obj, dict) and coach_obj.get("name") else None,
            },
            "rating": rat,
            "form": form_raw,
            "fatigue": compute_fatigue_index(fin_raw, datetime.now(timezone.utc)),
            "squad": squad_norm[:40],
            "upcoming": [_fmt_fx(p) for p in parsed_up[:8]],
            "recent": [_fmt_fx(p) for p in parsed_fin[:12]],
            "venue_competitions": [
                str(vc.get("name") or vc.get("league_name") or ((vc.get("league") or {}).get("name") if isinstance(vc.get("league"), dict) else "") if isinstance(vc, dict) else vc)
                for vc in (venue_comps_raw or [])[:8] if vc
            ],
            "season_player_stats": sorted(
                [
                    {
                        "player_id": ps.get("player_id") or ((ps.get("player") or {}).get("id") if isinstance(ps.get("player"), dict) else None),
                        "name": str(ps.get("player_name") or ((ps.get("player") or {}).get("name") if isinstance(ps.get("player"), dict) else None) or ps.get("name") or "Игрок"),
                        "photo": bzzoiro_img_url("player", ps.get("player_id") or ((ps.get("player") or {}).get("id") if isinstance(ps.get("player"), dict) else None), transparent=True, sor=True),
                        "position": str(ps.get("specific_position") or ps.get("position") or ""),
                        "matches": ps.get("matches") or ps.get("appearances") or 0,
                        "minutes": ps.get("minutes_played") or ps.get("minutes") or 0,
                        "goals": ps.get("goals") or 0,
                        "assists": ps.get("assists") or ps.get("goal_assist") or 0,
                        "xg": round(float(ps.get("expected_goals") or ps.get("xg") or 0), 2),
                        "avg_bsd": round(float(ps.get("avg_bsd_rating") or ps.get("bsd_rating") or ps.get("avg_rating")), 2) if (ps.get("avg_bsd_rating") or ps.get("bsd_rating") or ps.get("avg_rating")) else None,
                    }
                    for ps in (t_pstats_raw or []) if isinstance(ps, dict)
                ],
                key=lambda x: (-(x["goals"] or 0), -(x["assists"] or 0), -(x["minutes"] or 0)),
            )[:25],
            "social": normalize_social_items(t_social_raw, limit=6),
            "transfer_ledger": ledger_obj,
            "transfer_routes": [
                {
                    "partner_id": (
                        (r.get("to_team_id") if r.get("from_team_id") == team_id else r.get("from_team_id"))
                        or r.get("partner_team_id")
                        or ((r.get("partner_team") or {}).get("id") if isinstance(r.get("partner_team"), dict) else None)
                    ),
                    "partner_name": str(
                        (r.get("to_team_name") if r.get("from_team_id") == team_id else r.get("from_team_name"))
                        or r.get("partner_team_name")
                        or ((r.get("partner_team") or {}).get("name") if isinstance(r.get("partner_team"), dict) else None)
                        or f"{r.get('from_team_name', '')} ↔ {r.get('to_team_name', '')}".strip(" ↔")
                    ),
                    "moves": r.get("moves") or r.get("count") or 0,
                    "loans": r.get("loans") or 0,
                    "fees_eur": r.get("fees_eur") or r.get("total_fees_eur") or 0,
                    "players": [
                        (p.get("name") if isinstance(p, dict) else str(p))
                        for p in (r.get("players") or [])[:5]
                    ],
                }
                for r in (routes_raw or [])[:10] if isinstance(r, dict)
            ],
        }

    @app.get("/api/players/{player_id}/profile")
    async def api_player_profile(
        player_id: int,
        _: dict = Depends(require_user),
    ):
        if not settings.bzzoiro_api_key.strip():
            raise HTTPException(status_code=400, detail="Для профиля игрока требуется BZZOIRO_API_KEY")

        async with aiohttp.ClientSession() as http:
            bzz = BzzoiroClient(http)
            bio, stats_raw, career_raw, transfers_raw, nat_raw, mv_raw, p_social_raw = await asyncio.gather(
                bzz.get_player_detail(player_id),
                bzz.get_player_stats(player_id, limit=25),
                bzz.get_player_career(player_id),
                bzz.get_player_transfers(player_id),
                bzz.get_player_national_team(player_id),
                bzz.get_player_market_value(player_id),
                bzz.get_player_social(player_id),
            )
        if not bio:
            raise HTTPException(status_code=404, detail="Профиль игрока не найден в Bzzoiro API")

        cur_team = bio.get("current_team") if isinstance(bio.get("current_team"), dict) else {}
        tid = bio.get("team_id") or cur_team.get("id")
        agg = aggregate_player_match_log(stats_raw)

        return {
            "player": {
                "id": player_id,
                "name": str(bio.get("name") or f"Player #{player_id}"),
                "photo": bzzoiro_img_url("player", player_id, transparent=True, sor=True),
                "position": str(bio.get("position") or ""),
                "specific_position": str(bio.get("specific_position") or bio.get("position") or ""),
                "positions_detailed": bio.get("positions_detailed") or [],
                "date_of_birth": bio.get("date_of_birth"),
                "height_cm": bio.get("height") or bio.get("height_cm"),
                "preferred_foot": bio.get("preferred_foot"),
                "shirt_number": bio.get("shirt_number") or bio.get("number"),
                "nationality": str(bio.get("nationality") or bio.get("nationality_code") or ""),
                "market_value_eur": bio.get("market_value_eur"),
                "contract_until": bio.get("contract_until") or bio.get("contract_expires"),
                "team_id": tid,
                "team_name": str(cur_team.get("name") or bio.get("team_name") or ""),
                "team_logo": bzzoiro_img_url("team", tid),
            },
            "stats_summary": agg["totals"],
            "match_log": agg["matches"],
            "career": (career_raw or [])[:15],
            "transfers": (transfers_raw or [])[:15],
            "national_team": nat_raw,
            "market_value_history": normalize_market_value_history(mv_raw),
            "social": normalize_social_items(p_social_raw, limit=6),
        }

    @app.get("/api/managers/{manager_id}/profile")
    async def api_manager_profile(
        manager_id: int,
        _: dict = Depends(require_user),
    ):
        if not settings.bzzoiro_api_key.strip():
            raise HTTPException(status_code=400, detail="Для профиля тренера требуется BZZOIRO_API_KEY")

        async with aiohttp.ClientSession() as http:
            bzz = BzzoiroClient(http)
            det, career_raw, m_matches_raw, m_social_raw = await asyncio.gather(
                bzz.get_manager_detail(manager_id),
                bzz.get_manager_career(manager_id, window=10),
                bzz.get_manager_matches(manager_id, limit=15),
                bzz.get_manager_social(manager_id),
            )
        if not det:
            raise HTTPException(status_code=404, detail="Профиль тренера не найден в Bzzoiro API")

        cur_t = det.get("current_team") if isinstance(det.get("current_team"), dict) else {}
        tid = det.get("current_team_id") or cur_t.get("id")
        return {
            "manager": {
                "id": manager_id,
                "name": str(det.get("name") or f"Manager #{manager_id}"),
                "photo": bzzoiro_img_url("manager", manager_id, transparent=False),
                "nationality": str(det.get("nationality") or det.get("nationality_code") or ""),
                "team_id": tid,
                "team_name": str(cur_t.get("name") or ""),
                "team_logo": bzzoiro_img_url("team", tid),
                "tactical_profile": det.get("tactical_profile"),
                "team_style": det.get("team_style"),
                "preferred_formation": det.get("preferred_formation"),
                "pressing_intensity": det.get("pressing_intensity"),
                "defensive_line": det.get("defensive_line"),
                "discipline": det.get("discipline"),
                "matches_total": det.get("matches_total"),
                "win_pct": det.get("win_pct"),
                "avg_goals_scored": det.get("avg_goals_scored"),
                "avg_goals_conceded": det.get("avg_goals_conceded"),
                "tactical_styles": (det.get("tactical_styles") or [])[:6],
            },
            "career": (career_raw or [])[:12],
            "recent_matches": [
                {
                    "bzz_event_id": p["bzz_event_id"],
                    "kickoff_msk": to_msk_str(p["kickoff_at"], "%d.%m.%Y"),
                    "league": p["league_name"],
                    "home_team": p["home_team"],
                    "away_team": p["away_team"],
                    "home_goals": p["home_goals"],
                    "away_goals": p["away_goals"],
                }
                for raw_m in (m_matches_raw or [])[:15]
                if (p := parse_bzzoiro_event(raw_m))
            ],
            "social": normalize_social_items(m_social_raw, limit=5),
        }


    @app.get("/api/referees/{referee_id}/profile")
    async def api_referee_profile(
        referee_id: int,
        _: dict = Depends(require_user),
    ):
        if not settings.bzzoiro_api_key.strip():
            raise HTTPException(status_code=400, detail="Для профиля судьи требуется BZZOIRO_API_KEY")
        async with aiohttp.ClientSession() as http:
            bzz = BzzoiroClient(http)
            ref_raw, ref_matches_raw = await asyncio.gather(
                bzz.get_referee_detail(referee_id),
                bzz.get_referee_matches(referee_id, limit=15),
            )
        prof = summarize_referee_profile(ref_raw)
        if not prof:
            raise HTTPException(status_code=404, detail="Профиль судьи не найден в Bzzoiro API")
        recent_matches = []
        for rm in (ref_matches_raw or [])[:15]:
            pe = parse_bzzoiro_event(rm)
            if not pe:
                continue
            recent_matches.append({
                "bzz_event_id": pe["bzz_event_id"],
                "kickoff_msk": to_msk_str(pe["kickoff_at"], "%d.%m.%Y"),
                "league": pe["league_name"],
                "home_team": pe["home_team"],
                "away_team": pe["away_team"],
                "home_goals": pe["home_goals"],
                "away_goals": pe["away_goals"],
                "yellow_cards": rm.get("yellow_cards") or rm.get("total_yellow_cards"),
                "red_cards": rm.get("red_cards") or rm.get("total_red_cards"),
            })
        return {"referee": prof, "recent_matches": recent_matches, "raw": ref_raw}

    @app.get("/api/transfers/feed")
    async def api_transfers_feed(
        league_id: int | None = Query(None),
        country_ru: bool = Query(False),
        has_fee: bool = Query(False),
        min_fee: int = Query(0, ge=0),
        limit: int = Query(40, ge=10, le=80),
        _: dict = Depends(require_user),
    ):
        if not settings.bzzoiro_api_key.strip():
            return {"transfers": []}

        async with aiohttp.ClientSession() as http:
            bzz = BzzoiroClient(http)
            if country_ru:
                ru_teams = await bzz.get_russian_teams()
                key_clubs = [
                    "Zenit", "Spartak Moscow", "CSKA Moscow", "Krasnodar",
                    "Dynamo Moscow", "Lokomotiv Moscow", "Rostov", "Rubin Kazan",
                    "Akhmat Grozny", "Krylya Sovetov", "Baltika", "Akron",
                ]
                ru_ids: list[int] = []
                for kc in key_clubs:
                    bid = match_russian_team_to_bzz(kc, ru_teams)
                    if bid and bid not in ru_ids:
                        ru_ids.append(bid)
                chunks = await asyncio.gather(*[
                    bzz.get_transfers_feed(
                        team_id=tid,
                        has_fee=True if has_fee else None,
                        min_fee=min_fee if min_fee > 0 else None,
                        limit=12,
                    )
                    for tid in ru_ids[:10]
                ])
                seen_tr: set[tuple] = set()
                rows = []
                for ch in chunks:
                    for tr in (ch or []):
                        if not isinstance(tr, dict):
                            continue
                        sig = (
                            tr.get("id")
                            or (tr.get("player_id"), str(tr.get("date") or "")[:10], tr.get("to_team_id"))
                        )
                        if sig in seen_tr:
                            continue
                        seen_tr.add(sig)
                        rows.append(tr)
                rows.sort(key=lambda x: str(x.get("date") or x.get("transfer_date") or ""), reverse=True)
                rows = rows[:limit]
            else:
                rows = await bzz.get_transfers_feed(
                    league_id=league_id,
                    has_fee=True if has_fee else None,
                    min_fee=min_fee if min_fee > 0 else None,
                    limit=limit,
                )

        out = []
        for tr in (rows or []):
            if not isinstance(tr, dict):
                continue
            p_obj = tr.get("player") if isinstance(tr.get("player"), dict) else {}
            ft_obj = tr.get("from_team") if isinstance(tr.get("from_team"), dict) else {}
            tt_obj = tr.get("to_team") if isinstance(tr.get("to_team"), dict) else {}
            pid = tr.get("player_id") or p_obj.get("id")
            fid = tr.get("from_team_id") or ft_obj.get("id")
            tid = tr.get("to_team_id") or tt_obj.get("id")
            out.append({
                "date": str(tr.get("date") or tr.get("transfer_date") or "")[:10],
                "player_id": pid,
                "player_name": str(tr.get("player_name") or p_obj.get("name") or "Игрок"),
                "player_photo": bzzoiro_img_url("player", pid, transparent=True, sor=True),
                "from_team_id": fid,
                "from_team": str(tr.get("from_team_name") or ft_obj.get("name") or "Свободный агент"),
                "from_logo": bzzoiro_img_url("team", fid),
                "to_team_id": tid,
                "to_team": str(tr.get("to_team_name") or tt_obj.get("name") or "—"),
                "to_logo": bzzoiro_img_url("team", tid),
                "transfer_type": str(tr.get("transfer_type") or tr.get("type") or ""),
                "fee_eur": tr.get("fee_eur") if tr.get("fee_eur") is not None else tr.get("fee"),
            })
        return {"count": len(out), "transfers": out}

    @app.get("/api/transfers/ledger")
    async def api_transfers_ledger(
        league_id: int = Query(...),
        _: dict = Depends(require_user),
    ):
        if not settings.bzzoiro_api_key.strip():
            return {"clubs": []}
        async with aiohttp.ClientSession() as http:
            bzz = BzzoiroClient(http)
            raw = await bzz.get_transfer_ledger(league_id=league_id)

        clubs_raw = []
        if isinstance(raw, dict):
            clubs_raw = raw.get("clubs") or raw.get("results") or raw.get("teams") or []
        elif isinstance(raw, list):
            clubs_raw = raw

        clubs = []
        for c in clubs_raw:
            if not isinstance(c, dict):
                continue
            t_obj = c.get("team") if isinstance(c.get("team"), dict) else {}
            tid = c.get("team_id") or t_obj.get("id")
            clubs.append({
                "team_id": tid,
                "team_name": str(c.get("team_name") or t_obj.get("name") or f"Club #{tid or '?'}"),
                "logo": bzzoiro_img_url("team", tid),
                "gross_spend_eur": c.get("gross_spend_eur"),
                "gross_income_eur": c.get("gross_income_eur"),
                "net_spend_eur": c.get("net_spend_eur"),
                "squad_size": c.get("squad_size"),
                "turnover_pct": c.get("turnover_pct"),
                "loan_dependency_pct": c.get("loan_dependency_pct"),
                "incoming": c.get("incoming") or {},
                "outgoing": c.get("outgoing") or {},
            })
        clubs.sort(key=lambda x: float(x.get("gross_spend_eur") or 0), reverse=True)
        return {"league_id": league_id, "clubs": clubs}

    # ---------------- Screener (BIKBOT + FootyStats + 4SCORE) ----------------
    @app.get("/api/screener")
    async def api_screener(
        hours: int = Query(48, ge=1, le=168),
        league_group: str = Query("top"),  # top | verified | all
        split_mode: str = Query("home_away"),  # home_away | all
        preset: str = Query("all"),  # all | value | high_btts | high_over25 | home_edge | ppg_edge | streaks
        min_ev: float = Query(0.0),
        league: str = Query(""),
        _: dict = Depends(require_user),
        db: AsyncSession = Depends(get_db),
    ):
        now = datetime.now(timezone.utc)
        end_dt = now + timedelta(hours=hours)
        active_prov = settings.active_provider()

        # Если активен Bzzoiro и в БД уже есть матчи Bzzoiro — показываем именно их (без дублей со старыми SStats)
        prov_to_use = active_prov
        if active_prov == "bzzoiro":
            chk = await db.execute(
                select(Match.id).where(Match.provider == "bzzoiro", Match.kickoff_at >= now - timedelta(hours=2)).limit(1)
            )
            if chk.scalar_one_or_none() is None:
                prov_to_use = "sstats"

        cfg = settings.load_leagues_config()
        lg_grp = (league_group or "top").strip().lower()
        winter_break_extended = False

        if lg_grp == "ru":
            # Для РФ сначала смотрим выбранное окно; если зимняя пауза (0 матчей), расширяем до 150 дней вперёд
            q_near = select(Match.id).where(
                Match.provider == "sstats_ru",
                Match.kickoff_at >= now - timedelta(hours=2),
                Match.kickoff_at <= end_dt,
            ).limit(1)
            if (await db.execute(q_near)).scalar_one_or_none() is None:
                end_dt = now + timedelta(days=150)
                winter_break_extended = True
            q = select(Match).where(
                Match.provider == "sstats_ru",
                Match.kickoff_at >= now - timedelta(hours=2),
                Match.kickoff_at <= end_dt,
            )
        elif lg_grp in ("top", "verified"):
            if prov_to_use == "bzzoiro":
                async with aiohttp.ClientSession() as http:
                    bzz = BzzoiroClient(http)
                    resolved = await bzz.resolve_top_leagues(cfg)
                ids_filter = resolved.get("verified_ids") if lg_grp == "verified" else resolved.get("top_ids")
                bzz_cond = and_(Match.provider == "bzzoiro", Match.league_id.in_(ids_filter)) if ids_filter else (Match.provider == "bzzoiro")
                q = select(Match).where(
                    or_(bzz_cond, Match.provider == "sstats_ru"),
                    Match.kickoff_at >= now - timedelta(hours=2),
                    Match.kickoff_at <= end_dt,
                )
            else:
                q = select(Match).where(
                    Match.provider.in_(["sstats", "sstats_ru"]),
                    Match.kickoff_at >= now - timedelta(hours=2),
                    Match.kickoff_at <= end_dt,
                )
                if lg_grp == "top":
                    top_ids = [int(x) for x in (cfg.get("top_leagues_ids") or [39, 140, 135, 78, 61, 2, 3, 235, 88, 94, 40])]
                    q = q.where(Match.league_id.in_(top_ids))
                else:
                    ver_ids = [int(x) for x in (cfg.get("shadow_verified_league_ids") or [39, 135, 140, 61, 2, 3, 88, 94, 40, 235])]
                    q = q.where(Match.league_id.in_(ver_ids))
        else:
            q = select(Match).where(
                Match.provider.in_([prov_to_use, "sstats_ru"]),
                Match.kickoff_at >= now - timedelta(hours=2),
                Match.kickoff_at <= end_dt,
            )

        if league.strip():
            lg_terms = expand_league_search_terms(league.strip())
            q = q.where(or_(*[Match.league_name.ilike(f"%{t}%") for t in lg_terms]))
        q = q.order_by(Match.kickoff_at.asc()).limit(250)

        res = await db.execute(q)
        matches = res.scalars().all()
        rows = []

        for m in matches:
            model_data = json.loads(m.model_json or "{}")
            odds_map = model_data.get("odds") or {}
            splits = model_data.get("splits") or {}
            h_sp = splits.get("home") or {}
            a_sp = splits.get("away") or {}

            lam_h = model_data.get("lambda_home")
            lam_a = model_data.get("lambda_away")
            if lam_h is None or lam_a is None:
                lam_h, lam_a = estimate_expected_goals(
                    m.home_xg_avg, m.home_xga_avg, m.away_xg_avg, m.away_xga_avg, m.home_glicko, m.away_glicko
                )
            probs = compute_match_probabilities(lam_h, lam_a)

            c95_prob_scr = extract_corners_prob_over_95(model_data.get('bzz_benchmark'))
            opps = find_value_opportunities(probs, odds_map, min_ev_pct=-5.0, bzz_corners_prob_over_95=c95_prob_scr) if odds_map else []
            best_opp = opps[0] if opps else None
            best_ev = best_opp.ev_pct if best_opp else 0.0

            if split_mode == "home_away":
                h_ppg = m.home_ppg_home if m.home_ppg_home is not None else m.home_ppg_all
                a_ppg = m.away_ppg_away if m.away_ppg_away is not None else m.away_ppg_all
                h_form = h_sp.get("form_home5") or h_sp.get("form5") or []
                a_form = a_sp.get("form_away5") or a_sp.get("form5") or []
            else:
                h_ppg = m.home_ppg_all
                a_ppg = m.away_ppg_all
                h_form = h_sp.get("form5") or []
                a_form = a_sp.get("form5") or []

            streaks = []
            for st in (h_sp.get("streaks") or [])[:2]:
                streaks.append(f"Д: {st}")
            for st in (a_sp.get("streaks") or [])[:2]:
                streaks.append(f"Г: {st}")

            # Пресеты
            if preset == "value" and best_ev < max(min_ev, settings.min_ev_pct):
                continue
            if preset == "high_btts" and probs.p_btts_yes < 0.58:
                continue
            if preset == "high_over25" and probs.p_over_25 < 0.58:
                continue
            if preset == "home_edge" and probs.p_home < 0.55:
                continue
            if preset == "ppg_edge":
                if h_ppg is None or a_ppg is None or (h_ppg - a_ppg) < 0.6:
                    continue
            if preset == "streaks" and not streaks:
                continue
            if preset == "polymarket" and not model_data.get("polymarket"):
                continue
            if preset == "derby" and not model_data.get("derby"):
                continue
            if min_ev > 0 and best_ev < min_ev:
                continue

            rows.append({
                "id": m.id,
                "external_id": m.external_id,
                "provider": m.provider or "sstats",
                "home_logo": (model_data.get("logos") or {}).get("home") or (bzzoiro_img_url("team", m.home_team_id) if m.provider == "bzzoiro" else None),
                "away_logo": (model_data.get("logos") or {}).get("away") or (bzzoiro_img_url("team", m.away_team_id) if m.provider == "bzzoiro" else None),
                "league_logo": (model_data.get("logos") or {}).get("league") or (bzzoiro_img_url("league", m.league_id) if m.provider == "bzzoiro" else None),
                "derby": bool(model_data.get("derby")),
                "has_polymarket": bool(model_data.get("polymarket")),
                "sharp_agrees": bool(
                    best_opp and model_data.get("sharp_pinnacle")
                    and (evaluate_sharp_vs_soft(best_opp.market, best_opp.selection, best_opp.bookie_odds, model_data.get("sharp_pinnacle")) or {}).get("sharp_agrees")
                ),
                "weather_short": (
                    f"{(model_data.get('weather') or {}).get('temp_c')}°C"
                    + (f" · {(model_data.get('weather') or {}).get('wind_ms')}м/с" if (model_data.get("weather") or {}).get("wind_ms") is not None else "")
                    if (model_data.get("weather") or {}).get("temp_c") is not None else None
                ),
                "confirmed_lineup": bool(model_data.get("confirmed_lineup_checked")),
                "fatigue_alert": (
                    "Устал Д" if (((model_data.get("fatigue") or {}).get("home") or {}).get("score") or 0) >= 55
                    else ("Устал Г" if (((model_data.get("fatigue") or {}).get("away") or {}).get("score") or 0) >= 55 else None)
                ),
                "league": m.league_name,
                "country": m.country,
                "kickoff_at": m.kickoff_at.isoformat(),
                "kickoff_msk": to_msk_str(m.kickoff_at, "%d.%m %H:%M"),
                "home_matches_played": m.home_matches_played or 0,
                "away_matches_played": m.away_matches_played or 0,
                "low_data": (m.home_matches_played or 0) < 5 or (m.away_matches_played or 0) < 5,
                "status": m.status,
                "home_team_id": m.home_team_id,
                "away_team_id": m.away_team_id,
                "bzz_home_team_id": model_data.get("bzz_home_team_id") or (m.home_team_id if m.provider == "bzzoiro" else None),
                "bzz_away_team_id": model_data.get("bzz_away_team_id") or (m.away_team_id if m.provider == "bzzoiro" else None),
                "bzz_home_team_id": model_data.get("bzz_home_team_id") or (m.home_team_id if m.provider == "bzzoiro" else None),
                "bzz_away_team_id": model_data.get("bzz_away_team_id") or (m.away_team_id if m.provider == "bzzoiro" else None),
                "home_team": m.home_team,
                "away_team": m.away_team,
                "referee": m.referee,
                "home_ppg": h_ppg,
                "away_ppg": a_ppg,
                "home_form": h_form,
                "away_form": a_form,
                "streaks": streaks,
                "home_glicko": m.home_glicko,
                "away_glicko": m.away_glicko,
                "lambda_home": probs.lambda_home,
                "lambda_away": probs.lambda_away,
                "p_home": round(probs.p_home * 100, 1),
                "p_draw": round(probs.p_draw * 100, 1),
                "p_away": round(probs.p_away * 100, 1),
                "p_over_25": round(probs.p_over_25 * 100, 1),
                "p_btts_yes": round(probs.p_btts_yes * 100, 1),
                "best_signal": (
                    {
                        "market": best_opp.market,
                        "selection": best_opp.selection,
                        "odds": best_opp.bookie_odds,
                        "fair_odds": best_opp.fair_odds,
                        "ev_pct": best_opp.ev_pct,
                        "kelly_pct": round(best_opp.kelly_stake_pct * 100, 2),
                    }
                    if best_opp
                    else None
                ),
                "injuries_count": len(json.loads(m.injuries_json or "[]")),
            })

        return {"count": len(rows), "winter_break_extended": winter_break_extended, "matches": rows}

    # ---------------- Match Deep Dive Card + Odds Movement Graph + On-Demand AI ----------------
    @app.get("/api/matches/{match_id}")
    async def api_match_detail(
        match_id: int,
        _: dict = Depends(require_user),
        db: AsyncSession = Depends(get_db),
    ):
        res = await db.execute(select(Match).where(Match.id == match_id))
        m = res.scalar_one_or_none()
        if not m:
            raise HTTPException(status_code=404, detail="Матч не найден")

        model_data = json.loads(m.model_json or "{}")
        odds_map = model_data.get("odds") or {}
        splits = model_data.get("splits") or {"home": {}, "away": {}}

        lam_h = model_data.get("lambda_home")
        lam_a = model_data.get("lambda_away")
        if lam_h is None or lam_a is None:
            lam_h, lam_a = estimate_expected_goals(
                m.home_xg_avg, m.home_xga_avg, m.away_xg_avg, m.away_xga_avg, m.home_glicko, m.away_glicko
            )
        probs = compute_match_probabilities(lam_h, lam_a)

        # Полная таблица рынков (Вероятность модели vs Честный кэф vs Кэф БК vs EV%)
        model_probs_map = {
            "1X2": {"HOME": probs.p_home, "DRAW": probs.p_draw, "AWAY": probs.p_away},
            "OU_2_5": {"OVER": probs.p_over_25, "UNDER": probs.p_under_25},
            "BTTS": {"YES": probs.p_btts_yes, "NO": probs.p_btts_no},
        }
        # Предварительно подтягиваем эталонные вероятности Bzzoiro (dc-blend-v1) и Polymarket
        pm_data = model_data.get("polymarket")
        bzz_mk = ((model_data.get("bzz_benchmark") or {}).get("markets") or {})
        bzz_ref_map = {
            "1X2": {
                "HOME": (bzz_mk.get("match_result") or {}).get("prob_home"),
                "DRAW": (bzz_mk.get("match_result") or {}).get("prob_draw"),
                "AWAY": (bzz_mk.get("match_result") or {}).get("prob_away"),
            },
            "OU_2_5": {
                "OVER": (bzz_mk.get("over_under") or {}).get("prob_over_25"),
                "UNDER": (round(100.0 - float((bzz_mk.get("over_under") or {}).get("prob_over_25")), 1)
                          if (bzz_mk.get("over_under") or {}).get("prob_over_25") is not None else None),
            },
            "BTTS": {
                "YES": (bzz_mk.get("btts") or {}).get("prob_yes"),
                "NO": (round(100.0 - float((bzz_mk.get("btts") or {}).get("prob_yes")), 1)
                       if (bzz_mk.get("btts") or {}).get("prob_yes") is not None else None),
            },
        }

        markets_table = []
        for mk, sels in model_probs_map.items():
            mk_odds = odds_map.get(mk) or {}
            novig, margin = remove_vig(mk_odds) if mk_odds else ({}, 0.0)
            for sel, mp in sels.items():
                bk_odds = mk_odds.get(sel)
                fair = round(1.0 / max(mp, 1e-6), 2)
                ev = round((mp * bk_odds - 1.0) * 100.0, 2) if bk_odds else None
                pm_al = evaluate_polymarket_alignment(mk, sel, mp, novig.get(sel, mp), pm_data)
                bzz_p = (bzz_ref_map.get(mk) or {}).get(sel)
                markets_table.append({
                    "market": mk,
                    "selection": sel,
                    "model_prob_pct": round(mp * 100.0, 1),
                    "bookie_novig_pct": round(novig[sel] * 100.0, 1) if sel in novig else None,
                    "polymarket_pct": pm_al["pm_prob_pct"] if pm_al else None,
                    "polymarket_agrees": pm_al["agrees"] if pm_al else False,
                    "bzz_benchmark_pct": round(float(bzz_p), 1) if bzz_p is not None else None,
                    "fair_odds": fair,
                    "bookie_odds": bk_odds,
                    "margin_pct": margin if bk_odds else None,
                    "ev_pct": ev,
                })

        # История коэффициентов (прогрузы)
        snap_res = await db.execute(
            select(OddsSnapshot)
            .where(OddsSnapshot.match_id == m.id)
            .order_by(OddsSnapshot.captured_at.asc())
            .limit(400)
        )
        snaps = snap_res.scalars().all()
        series_map: dict[str, list[dict]] = defaultdict(list)
        for s in snaps:
            key = f"{s.market}:{s.selection}"
            series_map[key].append({
                "ts": to_msk_str(s.captured_at, "%d.%m %H:%M"),
                "odds": s.odds,
            })

        odds_history = []
        for key, pts in series_map.items():
            if not pts:
                continue
            first_o = pts[0]["odds"]
            last_o = pts[-1]["odds"]
            drop_pct = round(((first_o - last_o) / first_o) * 100.0, 2) if first_o > 0 else 0.0
            odds_history.append({
                "key": key,
                "open_odds": first_o,
                "current_odds": last_o,
                "drop_pct": drop_pct,
                "points": pts[-30:],
            })

        # Подтягиваем травмы + для Bzzoiro дообогащаем составы, Polymarket, эталон dc-blend и детали матча
        injuries = json.loads(m.injuries_json or "[]")
        if (m.provider == "bzzoiro") and settings.bzzoiro_api_key.strip():
            bzz_id = int(model_data.get("bzz_event_id") or decode_bzzoiro_external_id(m.external_id))
            dirty_model = False
            async with aiohttp.ClientSession() as http:
                bzz = BzzoiroClient(http)
                if not model_data.get("weather") or not model_data.get("home_coach") or not model_data.get("referee_id"):
                    det = await bzz.get_event_detail(bzz_id)
                    if det:
                        p_det = parse_bzzoiro_event(det)
                        if p_det:
                            for k in ("weather", "venue", "home_coach", "away_coach", "derby", "neutral_ground", "travel_distance", "referee_id", "previous_leg_event_id"):
                                if p_det.get(k) is not None:
                                    model_data[k] = p_det[k]
                            if p_det.get("referee") and not m.referee:
                                m.referee = p_det["referee"]
                            dirty_model = True
                # Ленивая догрузка профиля судьи и ответного матча
                if model_data.get("referee_id") and not model_data.get("referee_profile"):
                    r_raw = await bzz.get_referee_detail(int(model_data["referee_id"]))
                    r_prof = summarize_referee_profile(r_raw)
                    if r_prof:
                        model_data["referee_profile"] = r_prof
                        dirty_model = True
                if model_data.get("previous_leg_event_id") and not model_data.get("two_leg"):
                    prev_d = await bzz.get_event_detail(int(model_data["previous_leg_event_id"]))
                    tl_ctx = analyze_two_legged_tie(prev_d, m.home_team_id, m.away_team_id)
                    if tl_ctx:
                        model_data["two_leg"] = tl_ctx
                        dirty_model = True
                # Ленивая догрузка точной погоды + ветра из Open-Meteo
                if not model_data.get("open_meteo"):
                    v_info = model_data.get("venue") or {}
                    v_lat, v_lon, v_city = None, None, v_info.get("city") or ""
                    if v_info.get("id"):
                        v_det = await bzz.get_venue_detail(int(v_info["id"]))
                        if isinstance(v_det, dict):
                            v_lat = v_det.get("latitude") or v_det.get("lat")
                            v_lon = v_det.get("longitude") or v_det.get("lng") or v_det.get("lon")
                            v_city = v_city or str(v_det.get("city") or "")
                            if v_det.get("name") and not v_info.get("name"):
                                v_info["name"] = v_det["name"]
                                v_info["city"] = v_city
                                model_data["venue"] = v_info
                    if (v_lat is not None and v_lon is not None) or v_city:
                        om = await OpenMeteoClient(http).get_kickoff_weather(
                            m.kickoff_at,
                            lat=float(v_lat) if v_lat is not None else None,
                            lon=float(v_lon) if v_lon is not None else None,
                            city=v_city,
                        )
                        if om:
                            model_data["open_meteo"] = om
                            model_data["weather"] = om
                            dirty_model = True
                # Ленивая догрузка ТВ-трансляций (РФ + мир) и видеообзоров
                if model_data.get("broadcasts") is None:
                    bc_ru = await bzz.get_event_broadcasts(bzz_id, country_code="RU")
                    bc_use = bc_ru if bc_ru else (await bzz.get_event_broadcasts(bzz_id, country_code=None))[:8]
                    model_data["broadcasts"] = [
                        {
                            "name": str(b.get("channel_name") or b.get("name") or (b.get("channel") or {}).get("name") or "ТВ-канал"),
                            "country": str(b.get("country_code") or b.get("country") or ("RU" if bc_ru else "")),
                        }
                        for b in (bc_use or [])[:8] if isinstance(b, dict)
                    ]
                    dirty_model = True
                if model_data.get("videos") is None:
                    vids = await bzz.get_event_social(bzz_id, media_type="video")
                    model_data["videos"] = [
                        {
                            "title": str(v.get("title") or v.get("text") or "Видеообзор")[:120],
                            "url": str(v.get("url") or v.get("video_url") or v.get("link") or ""),
                            "source": str(v.get("source") or v.get("author") or "Video"),
                        }
                        for v in (vids or [])[:6] if isinstance(v, dict) and (v.get("url") or v.get("video_url") or v.get("link"))
                    ]
                    dirty_model = True
                if model_data.get("metadata") is None:
                    meta_raw_m = await bzz.get_event_metadata(bzz_id)
                    model_data["metadata"] = normalize_event_metadata(meta_raw_m) or {}
                    dirty_model = True
                if model_data.get("polymarket") is None:
                    pm = await bzz.get_event_polymarket(bzz_id)
                    if pm:
                        model_data["polymarket"] = pm
                        dirty_model = True
                if model_data.get("bzz_benchmark") is None:
                    pred_bzz = await bzz.get_event_prediction(bzz_id)
                    if pred_bzz and isinstance(pred_bzz.get("markets"), dict):
                        model_data["bzz_benchmark"] = pred_bzz
                        dirty_model = True
                if model_data.get("lineups") is None:
                    lu = await bzz.get_event_lineups(bzz_id)
                    if lu:
                        model_data["lineups"] = lu
                        dirty_model = True
                        # Извлекаем unavailable_players в травмы, если ещё пусто
                        unavail = lu.get("unavailable_players")
                        if not injuries and isinstance(unavail, dict):
                            tmp_inj = []
                            for side_key, tname in (("home", m.home_team), ("away", m.away_team)):
                                for up in (unavail.get(side_key) or [])[:8]:
                                    if isinstance(up, dict):
                                        tmp_inj.append({
                                            "player": up.get("name") or up.get("player_name") or "Игрок",
                                            "team": tname,
                                            "reason": up.get("reason") or up.get("type") or "недоступен",
                                        })
                            if tmp_inj:
                                injuries = tmp_inj
                                m.injuries_json = json.dumps(injuries, ensure_ascii=False)
            if dirty_model:
                m.model_json = json.dumps(model_data, ensure_ascii=False)
                await db.commit()
        elif not injuries and m.status == "SCHEDULED":
            async with aiohttp.ClientSession() as http:
                client = SStatsClient(http)
                fetched_inj = await client.get_game_injuries(m.external_id)
                if fetched_inj:
                    injuries = fetched_inj[:15]
                    m.injuries_json = json.dumps(injuries, ensure_ascii=False)
                    await db.commit()

        pred_res = await db.execute(
            select(ShadowPrediction).where(ShadowPrediction.match_id == m.id).order_by(ShadowPrediction.id.asc())
        )
        preds = [
            {
                "portfolio": p.portfolio,
                "market": p.market,
                "selection": p.selection,
                "odds": p.odds_at_signal,
                "ev_pct": p.ev_pct,
                "clv_pct": p.clv_pct,
                "status": p.status,
                "reasoning": p.reasoning,
                "hash_short": p.record_hash[:12],
            }
            for p in pred_res.scalars().all()
        ]

        match_news = await find_match_news(db, m.home_team, m.away_team, hours_back=72, limit=6)

        # Обновляем колонки Polymarket и эталона Bzzoiro, если они только что догрузились
        pm_data_now = model_data.get("polymarket")
        bzz_mk_now = ((model_data.get("bzz_benchmark") or {}).get("markets") or {})
        bzz_ref_now = {
            "1X2": {
                "HOME": (bzz_mk_now.get("match_result") or {}).get("prob_home"),
                "DRAW": (bzz_mk_now.get("match_result") or {}).get("prob_draw"),
                "AWAY": (bzz_mk_now.get("match_result") or {}).get("prob_away"),
            },
            "OU_2_5": {
                "OVER": (bzz_mk_now.get("over_under") or {}).get("prob_over_25"),
                "UNDER": (round(100.0 - float((bzz_mk_now.get("over_under") or {}).get("prob_over_25")), 1)
                          if (bzz_mk_now.get("over_under") or {}).get("prob_over_25") is not None else None),
            },
            "BTTS": {
                "YES": (bzz_mk_now.get("btts") or {}).get("prob_yes"),
                "NO": (round(100.0 - float((bzz_mk_now.get("btts") or {}).get("prob_yes")), 1)
                       if (bzz_mk_now.get("btts") or {}).get("prob_yes") is not None else None),
            },
        }
        for row in markets_table:
            if row["polymarket_pct"] is None and pm_data_now:
                nv_p = (row["bookie_novig_pct"] / 100.0) if row["bookie_novig_pct"] else (row["model_prob_pct"] / 100.0)
                pm_al = evaluate_polymarket_alignment(row["market"], row["selection"], row["model_prob_pct"] / 100.0, nv_p, pm_data_now)
                if pm_al:
                    row["polymarket_pct"] = pm_al["pm_prob_pct"]
                    row["polymarket_agrees"] = pm_al["agrees"]
            if row["bzz_benchmark_pct"] is None:
                bp = (bzz_ref_now.get(row["market"]) or {}).get(row["selection"])
                if bp is not None:
                    row["bzz_benchmark_pct"] = round(float(bp), 1)
            if row.get("bookie_odds") and model_data.get("sharp_pinnacle"):
                sh = evaluate_sharp_vs_soft(row["market"], row["selection"], row["bookie_odds"], model_data["sharp_pinnacle"])
                if sh:
                    row["pinnacle_odds"] = sh["pinnacle_odds"]
                    row["sharp_agrees"] = sh["sharp_agrees"]

        logos_obj = model_data.get("logos") or (
            {
                "home": bzzoiro_img_url("team", m.home_team_id),
                "away": bzzoiro_img_url("team", m.away_team_id),
                "league": bzzoiro_img_url("league", m.league_id),
            }
            if m.provider == "bzzoiro"
            else {}
        )

        return {
            "match": {
                "id": m.id,
                "bzz_event_id": (int(model_data.get("bzz_event_id") or decode_bzzoiro_external_id(m.external_id)) if m.provider == "bzzoiro" else None),
                "external_id": m.external_id,
                "provider": m.provider or "sstats",
                "logos": logos_obj,
                "home_team_id": m.home_team_id,
                "away_team_id": m.away_team_id,
                "bzz_home_team_id": model_data.get("bzz_home_team_id") or (m.home_team_id if m.provider == "bzzoiro" else None),
                "bzz_away_team_id": model_data.get("bzz_away_team_id") or (m.away_team_id if m.provider == "bzzoiro" else None),
                "bzz_home_team_id": model_data.get("bzz_home_team_id") or (m.home_team_id if m.provider == "bzzoiro" else None),
                "bzz_away_team_id": model_data.get("bzz_away_team_id") or (m.away_team_id if m.provider == "bzzoiro" else None),
                "home_logo": (model_data.get("logos") or {}).get("home") or (bzzoiro_img_url("team", m.home_team_id) if m.provider == "bzzoiro" else None),
                "away_logo": (model_data.get("logos") or {}).get("away") or (bzzoiro_img_url("team", m.away_team_id) if m.provider == "bzzoiro" else None),
                "league_logo": (model_data.get("logos") or {}).get("league") or (bzzoiro_img_url("league", m.league_id) if m.provider == "bzzoiro" else None),
                "derby": bool(model_data.get("derby")),
                "has_polymarket": bool(model_data.get("polymarket")),
                "league": m.league_name,
                "country": m.country,
                "kickoff_at": m.kickoff_at.isoformat(),
                "kickoff_msk": to_msk_str(m.kickoff_at, "%d.%m.%Y %H:%M МСК"),
                "home_matches_played": m.home_matches_played or 0,
                "away_matches_played": m.away_matches_played or 0,
                "low_data": (m.home_matches_played or 0) < 5 or (m.away_matches_played or 0) < 5,
                "status": m.status,
                "referee": m.referee,
                "home_team_id": m.home_team_id,
                "away_team_id": m.away_team_id,
                "bzz_home_team_id": model_data.get("bzz_home_team_id") or (m.home_team_id if m.provider == "bzzoiro" else None),
                "bzz_away_team_id": model_data.get("bzz_away_team_id") or (m.away_team_id if m.provider == "bzzoiro" else None),
                "bzz_home_team_id": model_data.get("bzz_home_team_id") or (m.home_team_id if m.provider == "bzzoiro" else None),
                "bzz_away_team_id": model_data.get("bzz_away_team_id") or (m.away_team_id if m.provider == "bzzoiro" else None),
                "home_team": m.home_team,
                "away_team": m.away_team,
                "home_goals": m.home_goals,
                "away_goals": m.away_goals,
                "home_glicko": m.home_glicko,
                "away_glicko": m.away_glicko,
                "lambda_home": probs.lambda_home,
                "lambda_away": probs.lambda_away,
            },
            "splits": splits,
            "markets": markets_table,
            "extended_markets": compute_extended_and_combo_markets(
                probs.lambda_home,
                probs.lambda_away,
                rho=(-0.11 if model_data.get("derby") else -0.09),
                market_odds=odds_map,
                bzz_prediction=model_data.get("bzz_benchmark"),
            ),
            "top_scores": probs.top_scores,
            "odds_history": odds_history,
            "injuries": injuries,
            "news": match_news,
            "predictions": preds,
            "context": {
                "weather": model_data.get("weather"),
                "venue": model_data.get("venue"),
                "home_coach": model_data.get("home_coach"),
                "away_coach": model_data.get("away_coach"),
                "derby": bool(model_data.get("derby")),
                "neutral_ground": bool(model_data.get("neutral_ground")),
                "travel_distance": model_data.get("travel_distance"),
                "factors": model_data.get("factors") or [],
                "injury_impact": model_data.get("injury_impact") or {},
                "motivation": model_data.get("motivation") or {},
                "ratings": model_data.get("ratings") or {},
                "polymarket_volume": ((model_data.get("polymarket") or {}).get("liquidity") or {}).get("volume_24hr"),
                "lineups": model_data.get("lineups"),
                "referee_profile": model_data.get("referee_profile"),
                "fatigue": model_data.get("fatigue") or {},
                "two_leg": model_data.get("two_leg"),
                "clubelo": model_data.get("clubelo") or {},
                "sharp_pinnacle": model_data.get("sharp_pinnacle"),
                "lineup_alert": model_data.get("lineup_alert"),
                "broadcasts": model_data.get("broadcasts") or [],
                "videos": model_data.get("videos") or [],
                "metadata": model_data.get("metadata") or None,
            },
        }

    @app.post("/api/matches/{match_id}/ai-review")
    async def api_match_ai_review(
        match_id: int,
        _: dict = Depends(require_user),
        db: AsyncSession = Depends(get_db),
    ):
        res = await db.execute(select(Match).where(Match.id == match_id))
        m = res.scalar_one_or_none()
        if not m:
            raise HTTPException(status_code=404, detail="Матч не найден")

        model_data = json.loads(m.model_json or "{}")
        odds_map = model_data.get("odds") or {}
        lam_h = model_data.get("lambda_home") or 1.4
        lam_a = model_data.get("lambda_away") or 1.1
        probs = compute_match_probabilities(lam_h, lam_a)
        c95_prob_ai = extract_corners_prob_over_95(model_data.get('bzz_benchmark'))
        opps = find_value_opportunities(probs, odds_map, min_ev_pct=-10.0, bzz_corners_prob_over_95=c95_prob_ai) if odds_map else []

        if opps:
            best = opps[0]
            mk, sel, m_prob, bk_odds, ev = best.market, best.selection, best.model_prob, best.bookie_odds, best.ev_pct
        else:
            mk, sel, m_prob, bk_odds, ev = "1X2", "HOME", probs.p_home, round(1.0 / max(probs.p_home, 0.05), 2), 0.0

        injuries = json.loads(m.injuries_json or "[]")
        match_news = await find_match_news(db, m.home_team, m.away_team, hours_back=72, limit=5)
        news_lines = [f"[{n['category']}|{n['source']}] {n['title']}" for n in match_news]
        scout = AIScout()
        review = await scout.review_signal(
            match_label=f"{m.home_team} — {m.away_team}",
            league=m.league_name,
            market=mk,
            selection=sel,
            model_prob=m_prob,
            odds=bk_odds,
            ev_pct=ev,
            steam_drop_pct=0.0,
            injuries=injuries,
            recent_news=news_lines,
            extra_context=build_extra_ai_context(model_data),
            db=db,
            purpose="manual_review",
            force_allow=True,
        )
        await db.commit()
        return {"market": f"{mk}:{sel}", "odds": bk_odds, "ev_pct": ev, "review": review}

    @app.get("/api/screener/export.csv")
    async def export_matchlist_csv(
        hours: int = Query(48, ge=1, le=168),
        league_group: str = Query("top"),
        _: dict = Depends(require_user),
        db: AsyncSession = Depends(get_db),
    ):
        data = await api_screener(hours=hours, league_group=league_group, split_mode="home_away", preset="all", min_ev=0.0, league="", _=_, db=db)
        buf = io.StringIO()
        writer = csv.writer(buf, delimiter=";")
        writer.writerow([
            "Старт (МСК)", "Лига", "Хозяева", "Гости", "Очки/игра Д", "Очки/игра Г", "Ожид. голы Д", "Ожид. голы Г",
            "П1%", "Х%", "П2%", "ТБ 2.5%", "Обе забьют%", "Серии", "Сигнал", "Кэф БК", "Честный кэф", "Перевес EV%"
        ])
        for m in data["matches"]:
            sig = m["best_signal"] or {}
            writer.writerow([
                m["kickoff_msk"] + " МСК",
                localize_league(m["league"], m.get("country", "")),
                localize_team(m["home_team"]),
                localize_team(m["away_team"]),
                m["home_ppg"] if m["home_ppg"] is not None else "",
                m["away_ppg"] if m["away_ppg"] is not None else "",
                m["lambda_home"],
                m["lambda_away"],
                m["p_home"],
                m["p_draw"],
                m["p_away"],
                m["p_over_25"],
                m["p_btts_yes"],
                " | ".join(m.get("streaks") or []),
                f"{sig.get('market', '')}:{sig.get('selection', '')}" if sig else "",
                sig.get("odds", ""),
                sig.get("fair_odds", ""),
                sig.get("ev_pct", ""),
            ])
        buf.seek(0)
        return StreamingResponse(
            iter([buf.getvalue().encode("utf-8-sig")]),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=trueline_matchlist.csv"},
        )

    # ---------------- Steam / Dropping Odds Radar ----------------
    @app.get("/api/radar/steam")
    async def api_steam_radar(_: dict = Depends(require_user), db: AsyncSession = Depends(get_db)):
        res = await db.execute(
            select(ShadowPrediction)
            .where(ShadowPrediction.status == "PENDING")
            .order_by(desc(ShadowPrediction.ev_pct))
            .limit(80)
        )
        preds = res.scalars().all()
        return {
            "signals": [
                {
                    "id": p.id,
                    "match_id": p.match_id,
                    "portfolio": p.portfolio,
                    "league": p.league_name,
                    "match_label": p.match_label,
                    "kickoff_at": p.kickoff_at.isoformat(),
                    "kickoff_msk": to_msk_str(p.kickoff_at, "%d.%m %H:%M"),
                    "market": p.market,
                    "selection": p.selection,
                    "model_prob_pct": round(p.model_prob * 100, 1),
                    "odds": p.odds_at_signal,
                    "ev_pct": p.ev_pct,
                    "steam_drop_pct": p.steam_drop_pct,
                    "kelly_pct": round(p.kelly_stake_pct * 100, 2),
                    "ai_verdict": p.ai_verdict,
                    "reasoning": p.reasoning,
                    "hash_short": p.record_hash[:12],
                    "notary_id": p.notary_message_id,
                }
                for p in preds
            ]
        }


    # ---------------- Played Match Cards (Prediction vs Reality + Accuracy Graph) ----------------
    @app.get("/api/played-cards")
    async def api_played_cards(
        portfolio: str = Query("SHADOW_A"),  # SHADOW_A | SHADOW_B | SHADOW_C | ALL
        result_filter: str = Query("ALL"),   # ALL | WON | LOST
        league: str = Query(""),
        limit: int = Query(100, ge=10, le=300),
        _: dict = Depends(require_user),
        db: AsyncSession = Depends(get_db),
    ):
        q = (
            select(ShadowPrediction, Match)
            .join(Match, ShadowPrediction.match_id == Match.id)
            .where(ShadowPrediction.status.in_(["WON", "LOST"]))
        )
        pf = (portfolio or "SHADOW_A").strip().upper()
        if pf in ("SHADOW_A", "SHADOW_B", "SHADOW_C"):
            q = q.where(ShadowPrediction.portfolio == pf)

        rf = (result_filter or "ALL").strip().upper()
        if rf in ("WON", "LOST"):
            q = q.where(ShadowPrediction.status == rf)

        if league.strip():
            lg_terms = expand_league_search_terms(league.strip())
            q = q.where(or_(*[ShadowPrediction.league_name.ilike(f"%{t}%") for t in lg_terms]))

        q = q.order_by(desc(ShadowPrediction.kickoff_at), desc(ShadowPrediction.id)).limit(limit)
        res = await db.execute(q)
        rows = res.all()

        cards = []
        for pred, m in rows:
            model_data = json.loads(m.model_json or "{}")
            top_scores = model_data.get("top_scores") or []
            top_score = top_scores[0] if top_scores else None

            hg = m.home_goals
            ag = m.away_goals
            if hg is not None and ag is not None:
                score_str = f"{hg}:{ag}"
                actual_1x2 = "П1 (Хозяева)" if hg > ag else ("Х (Ничья)" if hg == ag else "П2 (Гости)")
                total_goals = hg + ag
                actual_over25 = total_goals >= 3
                actual_btts = hg >= 1 and ag >= 1
            else:
                score_str = "— : —"
                actual_1x2 = "—"
                total_goals = None
                actual_over25 = None
                actual_btts = None

            cards.append({
                "id": pred.id,
                "match_id": m.id,
                "portfolio": pred.portfolio,
                "league": m.league_name,
                "country": m.country,
                "kickoff_at": pred.kickoff_at.isoformat(),
                "kickoff_msk": to_msk_str(pred.kickoff_at, "%d.%m.%Y %H:%M"),
                "home_team_id": m.home_team_id,
                "away_team_id": m.away_team_id,
                "bzz_home_team_id": model_data.get("bzz_home_team_id") or (m.home_team_id if m.provider == "bzzoiro" else None),
                "bzz_away_team_id": model_data.get("bzz_away_team_id") or (m.away_team_id if m.provider == "bzzoiro" else None),
                "bzz_home_team_id": model_data.get("bzz_home_team_id") or (m.home_team_id if m.provider == "bzzoiro" else None),
                "bzz_away_team_id": model_data.get("bzz_away_team_id") or (m.away_team_id if m.provider == "bzzoiro" else None),
                "home_team": m.home_team,
                "away_team": m.away_team,
                "match_label": pred.match_label,
                "provider": pred.provider or "sstats",
                "home_logo": (model_data.get("logos") or {}).get("home") or (bzzoiro_img_url("team", m.home_team_id) if m.provider == "bzzoiro" else None),
                "away_logo": (model_data.get("logos") or {}).get("away") or (bzzoiro_img_url("team", m.away_team_id) if m.provider == "bzzoiro" else None),
                "league_logo": (model_data.get("logos") or {}).get("league") or (bzzoiro_img_url("league", m.league_id) if m.provider == "bzzoiro" else None),
                # Прогноз
                "market": pred.market,
                "selection": pred.selection,
                "odds_at_signal": pred.odds_at_signal,
                "model_prob": pred.model_prob,
                "model_prob_pct": round(pred.model_prob * 100.0, 1),
                "bookie_novig_prob": pred.bookie_novig_prob,
                "ev_pct": pred.ev_pct,
                "clv_pct": pred.clv_pct,
                "lambda_home": model_data.get("lambda_home"),
                "lambda_away": model_data.get("lambda_away"),
                "top_predicted_score": f"{top_score[0]} ({top_score[1]}%)" if top_score else None,
                "ai_verdict": pred.ai_verdict,
                "reasoning": pred.reasoning,
                # Реальность
                "home_goals": hg,
                "away_goals": ag,
                "score_str": score_str,
                "actual_1x2": actual_1x2,
                "total_goals": total_goals,
                "actual_over25": actual_over25,
                "actual_btts": actual_btts,
                # Итог
                "status": pred.status,
                "outcome": pred.outcome,
                "flat_pnl": pred.flat_pnl,
                "hash_short": pred.record_hash[:12],
            })

        # Для графика точности берём всю выборку без фильтра WON/LOST (если выбран WON/LOST, график всё равно честный по стратегии)
        q_chart = (
            select(ShadowPrediction)
            .where(ShadowPrediction.status.in_(["WON", "LOST"]))
        )
        if pf in ("SHADOW_A", "SHADOW_B", "SHADOW_C"):
            q_chart = q_chart.where(ShadowPrediction.portfolio == pf)
        if league.strip():
            lg_terms = expand_league_search_terms(league.strip())
            q_chart = q_chart.where(or_(*[ShadowPrediction.league_name.ilike(f"%{t}%") for t in lg_terms]))
        q_chart = q_chart.order_by(ShadowPrediction.kickoff_at.asc(), ShadowPrediction.id.asc())
        chart_rows = (await db.execute(q_chart)).scalars().all()

        chart_input = [
            {
                "id": p.id,
                "match_label": p.match_label,
                "kickoff_at": p.kickoff_at.isoformat(),
                "kickoff_msk": to_msk_str(p.kickoff_at, "%d.%m"),
                "model_prob": p.model_prob,
                "bookie_novig_prob": p.bookie_novig_prob,
                "odds_at_signal": p.odds_at_signal,
                "status": p.status,
                "outcome": p.outcome,
                "flat_pnl": p.flat_pnl,
            }
            for p in chart_rows
        ]
        accuracy_data = build_accuracy_series(chart_input, rolling_window=10)

        return {
            "portfolio": pf,
            "summary": accuracy_data["summary"],
            "series": accuracy_data["series"],
            "cards": cards,
        }

    # ---------------- Proof-of-Truth Lab (Live Audit + Real SStats Walk-Forward) ----------------
    @app.get("/api/truth/audit")
    async def api_truth_audit(_: dict = Depends(require_user), db: AsyncSession = Depends(get_db)):
        res = await db.execute(select(ShadowPrediction).order_by(ShadowPrediction.id.asc()))
        all_preds = res.scalars().all()

        serialized = [
            {
                "id": p.id,
                "match_id": p.match_id,
                "external_match_id": p.external_match_id,
                "portfolio": p.portfolio,
                "league_name": p.league_name,
                "match_label": p.match_label,
                "market": p.market,
                "selection": p.selection,
                "model_prob": p.model_prob,
                "bookie_novig_prob": p.bookie_novig_prob,
                "odds_at_signal": p.odds_at_signal,
                "ev_pct": p.ev_pct,
                "clv_pct": p.clv_pct,
                "status": p.status,
                "outcome": p.outcome,
                "flat_pnl": p.flat_pnl,
                "kickoff_iso": canonical_utc_iso(p.kickoff_at),
                "created_iso": canonical_utc_iso(p.created_at),
                "prev_hash": p.prev_hash,
                "record_hash": p.record_hash,
            }
            for p in all_preds
        ]

        chain_check = verify_hash_chain(serialized)
        portfolios = {}
        for pname in ("SHADOW_A", "SHADOW_B", "SHADOW_C"):
            subset = [r for r in serialized if r["portfolio"] == pname]
            portfolios[pname] = asdict(evaluate_portfolio_truth(pname, subset))

        recent_ledger = list(reversed(serialized[-40:]))
        return {
            "chain_integrity": chain_check,
            "portfolios": portfolios,
            "recent_ledger": recent_ledger,
        }

    @app.post("/api/truth/backtest/demo")
    async def api_run_demo_backtest(
        min_ev: float = Query(4.0, ge=0.0, le=25.0),
        _: dict = Depends(require_user),
    ):
        season = generate_synthetic_season(num_teams=18, seed=42)
        return run_walk_forward_backtest(
            season, min_matches_per_team=5, min_ev_pct=min_ev, source_label="SYNTHETIC_DEMO"
        )

    @app.post("/api/truth/backtest/sstats")
    async def api_run_sstats_backtest(
        year: int = Query(2024, ge=2020, le=2026),
        league_scope: str = Query("TOP5"),  # TOP5 | TOP10 | ALL | numeric league_id
        min_ev: float = Query(3.5, ge=0.0, le=25.0),
        max_ev: float = Query(15.0, ge=5.0, le=50.0),
        max_odds: float = Query(5.5, ge=1.5, le=15.0),
        min_matches: int = Query(5, ge=2, le=15),
        max_records: int = Query(2000, ge=100, le=3000),
        _: dict = Depends(require_user),
    ):
        scope = (league_scope or "TOP5").strip().upper()
        league_ids: list[int] | None = None
        league_id: int | None = None

        if scope == "TOP5":
            league_ids = [39, 140, 135, 78, 61]
        elif scope == "TOP4_NOBL":
            league_ids = [39, 140, 135, 61]
        elif scope == "TOP10":
            league_ids = [39, 140, 135, 78, 61, 235, 88, 94, 40, 2]
        elif scope.isdigit() and int(scope) > 0:
            league_id = int(scope)

        async with aiohttp.ClientSession() as http:
            client = SStatsClient(http)
            raw_rows = await client.fetch_historical_season(
                year=year,
                league_id=league_id,
                league_ids=league_ids,
                max_records=max_records,
            )

        hist_matches = convert_sstats_rows_to_backtest(raw_rows)
        if not hist_matches:
            raise HTTPException(
                status_code=404,
                detail=f"SStats.net не вернул завершённых матчей с кэфами за {year} (scope={scope})",
            )

        label = f"SSTATS_{year}_{scope}"
        return run_walk_forward_backtest(
            hist_matches,
            min_matches_per_team=min_matches,
            min_ev_pct=min_ev,
            max_ev_pct=max_ev,
            max_odds=max_odds,
            source_label=label,
        )


    @app.post("/api/truth/backtest/football-data")
    async def api_run_football_data_backtest(
        season: str = Query("2425"),   # 2526 | 2425 | 2324 | 2223
        scope: str = Query("TOP5"),    # TOP5 | TOP4_NOBL | E0 | SP1 | I1 | D1 | F1 | N1 | P1 | E1
        min_ev: float = Query(3.5, ge=0.0, le=25.0),
        max_ev: float = Query(15.0, ge=5.0, le=50.0),
        max_odds: float = Query(5.5, ge=1.5, le=15.0),
        min_matches: int = Query(5, ge=2, le=15),
        _: dict = Depends(require_user),
    ):
        clean_season = season.strip()
        if not (len(clean_season) == 4 and clean_season.isdigit()):
            raise HTTPException(status_code=400, detail="Сезон должен быть в формате 4 цифр, например 2425 или 2526")

        async with aiohttp.ClientSession() as http:
            fd = FootballDataClient(http)
            hist_matches = await fd.fetch_scope(season_code=clean_season, scope=scope)

        if not hist_matches:
            raise HTTPException(
                status_code=404,
                detail=f"Football-Data.co.uk не вернул матчей за сезон {clean_season} (scope={scope})",
            )

        label = f"PINNACLE_CLV_{clean_season}_{scope}"
        return run_walk_forward_backtest(
            hist_matches,
            min_matches_per_team=min_matches,
            min_ev_pct=min_ev,
            max_ev_pct=max_ev,
            max_odds=max_odds,
            source_label=label,
        )

    # ---------------- Admin Control, Beta Invites & Diagnostics ----------------
    @app.post("/api/admin/access-mode")
    async def api_set_access_mode(
        payload: AccessModePayload,
        _: dict = Depends(require_admin),
        db: AsyncSession = Depends(get_db),
    ):
        mode = await set_access_mode(db, payload.mode)
        return {"access_mode": mode}

    @app.get("/api/admin/invites")
    async def api_list_invites(_: dict = Depends(require_admin), db: AsyncSession = Depends(get_db)):
        res = await db.execute(select(InviteCode).order_by(desc(InviteCode.id)).limit(50))
        items = res.scalars().all()
        return {
            "invites": [
                {
                    "code": i.code,
                    "role": i.role_granted,
                    "uses": f"{i.uses_count}/{i.max_uses}",
                    "active": i.is_active,
                    "created_at": i.created_at.isoformat(),
                }
                for i in items
            ]
        }

    @app.post("/api/admin/invites")
    async def api_create_invite(
        payload: InvitePayload,
        admin: dict = Depends(require_admin),
        db: AsyncSession = Depends(get_db),
    ):
        inv = await create_invite(db, created_by=admin["email"], role=payload.role, max_uses=payload.max_uses)
        return {"code": inv.code, "role": inv.role_granted, "max_uses": inv.max_uses}

    @app.post("/api/admin/shadow-filter")
    async def api_set_shadow_filter(
        payload: ShadowFilterPayload,
        _: dict = Depends(require_admin),
        db: AsyncSession = Depends(get_db),
    ):
        enabled = await set_shadow_top_leagues_only(db, payload.top_leagues_only)
        return {"shadow_top_leagues_only": enabled}

    @app.post("/api/admin/check-lineups-now")
    async def api_admin_check_lineups_now(
        _: dict = Depends(require_admin),
        db: AsyncSession = Depends(get_db),
    ):
        async with aiohttp.ClientSession() as http:
            pipe = AnalyticsPipeline(http)
            cnt = await pipe.check_confirmed_lineups_and_recalc(db)
        return {"status": "ok", "confirmed_lineup_recalcs": cnt}

    @app.post("/api/admin/sync-now")
    async def api_admin_sync_now(_: dict = Depends(require_admin), db: AsyncSession = Depends(get_db)):
        async with aiohttp.ClientSession() as http:
            pipe = AnalyticsPipeline(http)
            r0 = await pipe.sync_sports_news(db)
            r1 = await pipe.sync_upcoming_matches(db)
            r2 = await pipe.sync_odds_and_generate_predictions(db, max_ext_odds_calls=5)
            r3 = await pipe.settle_finished_matches(db)
        return {"news": r0, "matches": r1, "odds": r2, "settlement": r3}

    @app.get("/api/admin/health-check")
    async def api_health_check(_: dict = Depends(require_admin), db: AsyncSession = Depends(get_db)):
        checks = []
        t0 = time.perf_counter()
        try:
            await db.execute(select(User.id).limit(1))
            checks.append({
                "service": "База данных (SQLAlchemy Async)",
                "status": "OK",
                "latency_ms": int((time.perf_counter() - t0) * 1000),
                "details": settings.database_url.split("://")[0],
            })
        except Exception as e:
            checks.append({"service": "База данных", "status": "FAIL", "latency_ms": 0, "details": str(e)[:120]})

        async with aiohttp.ClientSession() as http:
            bzz = BzzoiroClient(http)
            if settings.bzzoiro_api_key.strip():
                ok_b, ms_b, det_b = await bzz.health_check()
                top_cnt = 0
                if ok_b:
                    res_lg = await bzz.resolve_top_leagues(settings.load_leagues_config())
                    top_cnt = len(res_lg.get("top_ids") or [])
                checks.append({
                    "service": "Bzzoiro Sports API v2 (Основной)",
                    "status": "OK" if ok_b else "FAIL",
                    "latency_ms": ms_b,
                    "details": f"{det_b} | Топ-лиг найдено: {top_cnt} | активен: {settings.active_provider() == 'bzzoiro'}",
                })
            else:
                checks.append({
                    "service": "Bzzoiro Sports API v2",
                    "status": "SKIP",
                    "latency_ms": 0,
                    "details": "Добавьте BZZOIRO_API_KEY в .env для активации портала v3.0",
                })

        async with aiohttp.ClientSession() as http:
            fb = FootbolnoClient(http)
            ok_fb, ms_fb, det_fb = await fb.health_check()
            checks.append({
                "service": "Footbolno.ru Open Data (РФ — 203 турнира)",
                "status": "OK" if ok_fb else "WARN",
                "latency_ms": ms_fb,
                "details": det_fb,
            })

        t0 = time.perf_counter()
        async with aiohttp.ClientSession() as http:
            client = SStatsClient(http)
            if settings.sstats_api_key:
                info = await client.get_account_info()
                ms = int((time.perf_counter() - t0) * 1000)
                if info and info.get("data"):
                    d = info["data"]
                    pm = d.get("perMinute") or {}
                    pd = d.get("perDay") or {}
                    checks.append({
                        "service": "SStats.net API",
                        "status": "OK",
                        "latency_ms": ms,
                        "details": f"Аккаунт: {d.get('userName')} | ост/мин: {pm.get('remaining')} | ост/день: {pd.get('remaining')}",
                    })
                else:
                    checks.append({"service": "SStats.net API", "status": "FAIL", "latency_ms": ms, "details": "Ключ не принят или нет ответа"})
            else:
                leagues = await client.get_leagues()
                ms = int((time.perf_counter() - t0) * 1000)
                checks.append({
                    "service": "SStats.net API",
                    "status": "WARN" if leagues else "FAIL",
                    "latency_ms": ms,
                    "details": f"Анонимный режим (без SSTATS_API_KEY), лиг: {len(leagues)}" if leagues else "Нет ответа от api.sstats.net",
                })

        scout = AIScout()
        tokens_today = await scout.get_today_tokens_used(db)
        checks.append({
            "service": "AI Scout (Shadow C)",
            "status": "OK" if (settings.ai_scout_enabled and settings.llm_api_key) else "SKIP",
            "latency_ms": 0,
            "details": (
                f"Модель: {settings.llm_smart_model} | токены сегодня: {tokens_today}/{settings.llm_max_tokens_day}"
                if settings.ai_scout_enabled
                else f"Отключён (0 токенов — работают Shadow A/B; лимит {settings.llm_max_tokens_day}/день)"
            ),
        })
        t0 = time.perf_counter()
        async with aiohttp.ClientSession() as http:
            nc = SportsNewsCollector(http)
            _, nstats = await nc.fetch_all_feeds()
            ms = int((time.perf_counter() - t0) * 1000)
            checks.append({
                "service": "Спортивные RSS (Травмы/Контекст)",
                "status": "OK" if nstats["feeds_ok"] > 0 else "WARN",
                "latency_ms": ms,
                "details": f"Лент OK: {nstats['feeds_ok']}/{nstats['feeds_total']} | релевантных: {nstats['items_matched']}",
            })

        async with aiohttp.ClientSession() as http:
            om_ok, om_ms, om_det = await OpenMeteoClient(http).health_check()
            checks.append({
                "service": "Open-Meteo (Погода и ветер)",
                "status": "OK" if om_ok else "WARN",
                "latency_ms": om_ms,
                "details": om_det,
            })
            ce_ok, ce_ms, ce_det = await ClubEloClient(http).health_check()
            checks.append({
                "service": "ClubElo API (Ансамбль Elo)",
                "status": "OK" if ce_ok else "WARN",
                "latency_ms": ce_ms,
                "details": ce_det,
            })
            fd_ok, fd_ms, fd_det = await FootballDataClient(http).health_check()
            checks.append({
                "service": "Football-Data.co.uk (Pinnacle CLV)",
                "status": "OK" if fd_ok else "WARN",
                "latency_ms": fd_ms,
                "details": fd_det,
            })
            sh_ok, sh_ms, sh_det = await SharpOddsClient(http, settings.the_odds_api_key, settings.oddspapi_api_key).health_check()
            checks.append({
                "service": "The Odds API (Sharp vs Soft Pinnacle)",
                "status": "OK" if sh_ok else ("SKIP" if not (settings.the_odds_api_key.strip() or settings.oddspapi_api_key.strip()) else "WARN"),
                "latency_ms": sh_ms,
                "details": sh_det,
            })

        checks.append({
            "service": "Telegram Нотариус",
            "status": "OK" if (settings.tg_notary_enabled and settings.tg_bot_token) else "SKIP",
            "latency_ms": 0,
            "details": f"Канал: {settings.tg_notary_chat_id}" if settings.tg_notary_enabled else "Отключён в .env",
        })
        return {"checks": checks}

    return app
