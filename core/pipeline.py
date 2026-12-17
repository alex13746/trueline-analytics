import json
from datetime import datetime, timedelta, timezone
import aiohttp
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession
from collectors.sports_news import find_match_news, sync_sports_news_to_db
from collectors.sstats import SStatsClient, parse_sstats_game
from core.auth import get_shadow_top_leagues_only
from config import settings
from core.ai_scout import AIScout
from core.form_engine import build_team_split_stats
from core.math_engine import (
    compute_match_probabilities,
    estimate_expected_goals,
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


class AnalyticsPipeline:
    """Единый фоновый конвейер v2: матчи, сплит-статистика Дома/Гости, прогрузы, Shadow A/B/C и авторасчёт."""

    def __init__(self, session: aiohttp.ClientSession):
        self.http = session
        self.sstats = SStatsClient(session)
        self.scout = AIScout()
        self.notary = TelegramNotary()

    async def sync_sports_news(self, db: AsyncSession) -> dict:
        return await sync_sports_news_to_db(self.http, db)

    async def sync_upcoming_matches(self, db: AsyncSession) -> dict:
        cfg = settings.load_leagues_config()
        filter_by_leagues = bool(cfg.get("filter_by_leagues", False))
        enabled_leagues = [l for l in cfg.get("leagues", []) if l.get("enabled")]
        allowed_names = {str(l.get("name", "")).strip().lower() for l in enabled_leagues}

        now = datetime.now(timezone.utc)
        from_dt = (now - timedelta(hours=3)).strftime("%Y-%m-%d %H:%M:%S")
        to_dt = (now + timedelta(days=2)).strftime("%Y-%m-%d %H:%M:%S")

        # 1. Загружаем недавние завершённые матчи (1 запрос) для расчёта реальных сплитов Дома/Гости, формы и серий
        recent_finished_raw = await self.sstats.fetch_recent_finished_games(days_back=120, limit=1000)
        recent_finished = [p for raw in recent_finished_raw if (p := parse_sstats_game(raw))]
        split_map = build_team_split_stats(recent_finished)

        # 2. Загружаем предстоящие матчи на 48ч
        source_used = "POST /Games/query"
        raw_games = await self.sstats.query_games(
            condition=f"Date >= '{from_dt}' AND Date <= '{to_dt}'",
            order="Date ASC",
            limit=250,
        )
        if not raw_games:
            source_used = "GET /Games/list"
            raw_games = await self.sstats.get_games_list(upcoming=True, limit=150)

        synced = 0
        enriched_splits = 0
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
                match = Match(**parsed)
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

            # Применяем реальную раздельную статистику Дома / В гостях + серии
            hs = split_map.get(match.home_team.strip().lower())
            as_ = split_map.get(match.away_team.strip().lower())
            if hs:
                match.home_ppg_all = hs.ppg_all
                match.home_ppg_home = hs.ppg_home
                match.home_btts_pct = hs.btts_pct_home if hs.btts_pct_home is not None else hs.btts_pct_all
                match.home_over25_pct = hs.over25_pct_home if hs.over25_pct_home is not None else hs.over25_pct_all
                match.home_matches_played = hs.matches_all
                if match.home_xg_avg is None:
                    match.home_xg_avg = hs.gf_home if hs.gf_home is not None else hs.gf_all
                if match.home_xga_avg is None:
                    match.home_xga_avg = hs.ga_home if hs.ga_home is not None else hs.ga_all
                enriched_splits += 1
            if as_:
                match.away_ppg_all = as_.ppg_all
                match.away_ppg_away = as_.ppg_away
                match.away_btts_pct = as_.btts_pct_away if as_.btts_pct_away is not None else as_.btts_pct_all
                match.away_over25_pct = as_.over25_pct_away if as_.over25_pct_away is not None else as_.over25_pct_all
                match.away_matches_played = as_.matches_all
                if match.away_xg_avg is None:
                    match.away_xg_avg = as_.gf_away if as_.gf_away is not None else as_.gf_all
                if match.away_xga_avg is None:
                    match.away_xga_avg = as_.ga_away if as_.ga_away is not None else as_.ga_all

            # Дообогащение Glicko-2, если не пришло в /Games/query (лимит 20 за прогон)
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

            lam_h, lam_a = estimate_expected_goals(
                home_xg=match.home_xg_avg,
                home_xga=match.home_xga_avg,
                away_xg=match.away_xg_avg,
                away_xga=match.away_xga_avg,
                home_glicko=match.home_glicko,
                away_glicko=match.away_glicko,
                home_sample_size=max(3, match.home_matches_played or 6),
                away_sample_size=max(3, match.away_matches_played or 6),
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
                    "splits": split_payload,
                },
                ensure_ascii=False,
            )
            synced += 1

        await db.commit()
        return {
            "source": source_used,
            "raw_received": len(raw_games),
            "synced_matches": synced,
            "recent_finished_loaded": len(recent_finished),
            "teams_with_split_stats": len(split_map),
            "enriched_matches": enriched_splits,
            "skipped_by_league": skipped_by_league,
        }

    async def sync_odds_and_generate_predictions(self, db: AsyncSession, max_ext_odds_calls: int = 8) -> dict:
        now = datetime.now(timezone.utc)
        horizon = now + timedelta(hours=48)

        res = await db.execute(
            select(Match)
            .where(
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

            # Запрашиваем доп. рынки (/Odds/{id}) только ограниченным батчем, чтобы синхронизация шла за 5–15 сек без таймаута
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
                home_sample_size=max(3, m.home_matches_played or 6),
                away_sample_size=max(3, m.away_matches_played or 6),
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

            # 1) SHADOW_A: Чистая математика (0 токенов)
            created_a = await self._record_shadow_prediction(
                db=db,
                match=m,
                portfolio="SHADOW_A",
                opp=best,
                steam_drop=steam_drop,
                ai_verdict="N/A",
                reasoning=f"Пуассон/xG/Glicko-2: честный кэф {best.fair_odds} vs БК {best.bookie_odds} (EV +{best.ev_pct}%)",
            )
            if created_a:
                predictions_created += 1

            # 2) SHADOW_B: Математика + отсутствие отката линии против нас
            if steam_drop >= -2.5:
                created_b = await self._record_shadow_prediction(
                    db=db,
                    match=m,
                    portfolio="SHADOW_B",
                    opp=best,
                    steam_drop=steam_drop,
                    ai_verdict="N/A",
                    reasoning=f"Математика + тренд линии ({steam_drop:+.1f}%): EV +{best.ev_pct}%",
                )
                if created_b:
                    predictions_created += 1

            # 3) SHADOW_C: Математика + Линия + ИИ-фильтр травм/контекста (с контролем дневного лимита токенов)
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
                            db=db,
                            match=m,
                            portfolio="SHADOW_C",
                            opp=best,
                            steam_drop=steam_drop,
                            ai_verdict="BET",
                            reasoning=f"AI-Scout: {ai_res['reasoning']}",
                        )
                        if created_c:
                            predictions_created += 1

        await db.commit()
        return {"snapshots_saved": snapshots_saved, "predictions_created": predictions_created}

    async def settle_finished_matches(self, db: AsyncSession) -> dict:
        res = await db.execute(select(ShadowPrediction).where(ShadowPrediction.status == "PENDING"))
        pending = res.scalars().all()
        settled_cnt = 0
        now = datetime.now(timezone.utc)

        # Пакетно подтягиваем результаты для всех просроченных матчей одним запросом /Games/query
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
    ) -> bool:
        if await self._prediction_exists(db, match.id, portfolio, opp.market, opp.selection):
            return False

        now = datetime.now(timezone.utc).replace(microsecond=0)
        if now >= _as_utc(match.kickoff_at):
            return False
        if _is_noisy_match(match.league_name, match.home_team, match.away_team):
            return False
        if await get_shadow_top_leagues_only(db):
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
