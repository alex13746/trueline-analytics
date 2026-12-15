import csv
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import time
import aiohttp
from fastapi import Depends, FastAPI, Form, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession
from collectors.sstats import SStatsClient
from config import settings
from core.auth import (
    COOKIE_NAME,
    create_invite,
    create_session_token,
    decode_session_token,
    get_access_mode,
    hash_password,
    set_access_mode,
    verify_password,
)
from core.backtester import generate_synthetic_season, run_walk_forward_backtest
from core.math_engine import compute_match_probabilities, estimate_expected_goals, find_value_opportunities
from core.pipeline import AnalyticsPipeline
from core.truth_engine import evaluate_portfolio_truth, verify_hash_chain
from db.models import InviteCode, Match, OddsSnapshot, ShadowPrediction, User
from db.session import get_db

TEMPLATES_DIR = Path(__file__).parent / "templates"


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


def create_app() -> FastAPI:
    app = FastAPI(title="TrueLine Analytics", version="1.0.0")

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
        return {"user": user, "access_mode": await get_access_mode(db)}

    # ---------------- Screener & Match List Export (BIKBOT + FootyStats + 4SCORE) ----------------
    @app.get("/api/screener")
    async def api_screener(
        hours: int = Query(48, ge=1, le=168),
        split_mode: str = Query("home_away"),  # home_away | all
        preset: str = Query("all"),  # all | value | high_btts | high_over25 | home_edge
        min_ev: float = Query(0.0),
        league: str = Query(""),
        _: dict = Depends(require_user),
        db: AsyncSession = Depends(get_db),
    ):
        now = datetime.now(timezone.utc)
        end_dt = now + timedelta(hours=hours)
        q = select(Match).where(Match.kickoff_at >= now - timedelta(hours=2), Match.kickoff_at <= end_dt)
        if league.strip():
            q = q.where(Match.league_name.ilike(f"%{league.strip()}%"))
        q = q.order_by(Match.kickoff_at.asc()).limit(250)

        res = await db.execute(q)
        matches = res.scalars().all()
        rows = []

        for m in matches:
            model_data = json.loads(m.model_json or "{}")
            odds_map = model_data.get("odds") or {}
            lam_h = model_data.get("lambda_home")
            lam_a = model_data.get("lambda_away")
            if lam_h is None or lam_a is None:
                lam_h, lam_a = estimate_expected_goals(
                    m.home_xg_avg, m.home_xga_avg, m.away_xg_avg, m.away_xga_avg, m.home_glicko, m.away_glicko
                )
                probs = compute_match_probabilities(lam_h, lam_a)
            else:
                probs = compute_match_probabilities(lam_h, lam_a)

            opps = find_value_opportunities(probs, odds_map, min_ev_pct=-5.0) if odds_map else []
            best_opp = opps[0] if opps else None
            best_ev = best_opp.ev_pct if best_opp else 0.0

            h_ppg = m.home_ppg_home if split_mode == "home_away" else m.home_ppg_all
            a_ppg = m.away_ppg_away if split_mode == "home_away" else m.away_ppg_all

            # Применение пресетов
            if preset == "value" and best_ev < max(min_ev, settings.min_ev_pct):
                continue
            if preset == "high_btts" and probs.p_btts_yes < 0.58:
                continue
            if preset == "high_over25" and probs.p_over_25 < 0.58:
                continue
            if preset == "home_edge" and probs.p_home < 0.55:
                continue
            if min_ev > 0 and best_ev < min_ev:
                continue

            rows.append({
                "id": m.id,
                "external_id": m.external_id,
                "league": m.league_name,
                "country": m.country,
                "kickoff_at": m.kickoff_at.isoformat(),
                "status": m.status,
                "home_team": m.home_team,
                "away_team": m.away_team,
                "referee": m.referee,
                "home_ppg": h_ppg,
                "away_ppg": a_ppg,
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

        return {"count": len(rows), "matches": rows}

    @app.get("/api/screener/export.csv")
    async def export_matchlist_csv(
        hours: int = Query(48, ge=1, le=168),
        _: dict = Depends(require_user),
        db: AsyncSession = Depends(get_db),
    ):
        data = await api_screener(hours=hours, split_mode="home_away", preset="all", min_ev=0.0, league="", _=_, db=db)
        buf = io.StringIO()
        writer = csv.writer(buf, delimiter=";")
        writer.writerow([
            "Kickoff (UTC)", "League", "Home", "Away", "xG_H", "xG_A",
            "P1%", "PX%", "P2%", "Over2.5%", "BTTS%", "Best Signal", "Odds", "Fair Odds", "EV%"
        ])
        for m in data["matches"]:
            sig = m["best_signal"] or {}
            writer.writerow([
                m["kickoff_at"][:16].replace("T", " "),
                m["league"],
                m["home_team"],
                m["away_team"],
                m["lambda_home"],
                m["lambda_away"],
                m["p_home"],
                m["p_draw"],
                m["p_away"],
                m["p_over_25"],
                m["p_btts_yes"],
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
                    "portfolio": p.portfolio,
                    "league": p.league_name,
                    "match_label": p.match_label,
                    "kickoff_at": p.kickoff_at.isoformat(),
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

    # ---------------- Proof-of-Truth Lab (Verification & A/B Audit) ----------------
    @app.get("/api/truth/audit")
    async def api_truth_audit(_: dict = Depends(require_user), db: AsyncSession = Depends(get_db)):
        res = await db.execute(select(ShadowPrediction).order_by(ShadowPrediction.id.asc()))
        all_preds = res.scalars().all()

        serialized = [
            {
                "id": p.id,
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
                "kickoff_iso": p.kickoff_at.isoformat(),
                "created_iso": p.created_at.isoformat(),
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
        return run_walk_forward_backtest(season, min_matches_per_team=5, min_ev_pct=min_ev)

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

    @app.post("/api/admin/sync-now")
    async def api_admin_sync_now(_: dict = Depends(require_admin), db: AsyncSession = Depends(get_db)):
        async with aiohttp.ClientSession() as http:
            pipe = AnalyticsPipeline(http)
            r1 = await pipe.sync_upcoming_matches(db)
            r2 = await pipe.sync_odds_and_generate_predictions(db)
            r3 = await pipe.settle_finished_matches(db)
        return {"matches": r1, "odds": r2, "settlement": r3}

    @app.get("/api/admin/health-check")
    async def api_health_check(_: dict = Depends(require_admin), db: AsyncSession = Depends(get_db)):
        checks = []
        # 1. Database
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

        # 2. SStats.net API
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

        # 3. AI Scout & Telegram Notary
        checks.append({
            "service": "AI Scout (Shadow C)",
            "status": "OK" if (settings.ai_scout_enabled and settings.llm_api_key) else "SKIP",
            "latency_ms": 0,
            "details": f"Модель: {settings.llm_smart_model}" if settings.ai_scout_enabled else "Отключён (0 токенов — работают Shadow A/B)",
        })
        checks.append({
            "service": "Telegram Нотариус",
            "status": "OK" if (settings.tg_notary_enabled and settings.tg_bot_token) else "SKIP",
            "latency_ms": 0,
            "details": f"Канал: {settings.tg_notary_chat_id}" if settings.tg_notary_enabled else "Отключён в .env",
        })
        return {"checks": checks}

    return app
