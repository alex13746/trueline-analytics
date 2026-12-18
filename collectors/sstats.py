import asyncio
from datetime import datetime, timedelta, timezone
import time
try:
    import aiohttp
except ImportError:
    aiohttp = None  # type: ignore
try:
    from config import settings
except Exception:
    class _FallbackSettings:
        sstats_base_url = 'https://api.sstats.net'
        sstats_api_key = ''
        sstats_rate_limit_per_min = 25
    settings = _FallbackSettings()  # type: ignore

BROWSER_HEADERS = {
    "User-Agent": "TrueLineAnalytics/1.1 (+https://trueline.local)",
    "Accept": "application/json",
}

QUERY_FIELDS = [
    "Id",
    "Date",
    "LeagueId",
    "LeagueName",
    "CountryName",
    "Year",
    "Status",
    "HomeTeamId",
    "HomeTeamName",
    "AwayTeamId",
    "AwayTeamName",
    "ScoreHomeFT",
    "ScoreAwayFT",
    "Winner1",
    "WinnerX",
    "Winner2",
    "ExpectedGoalsHome",
    "ExpectedGoalsAway",
    "GlickoRatingHome",
    "GlickoRatingAway",
    "GlickoXgHome",
    "GlickoXgAway",
    "GlickoWinProbHome",
    "GlickoWinProbAway",
]


def _ci_get(d: dict, *keys):
    """Регистронезависимый поиск ключа в словаре (поддержка PascalCase и camelCase)."""
    if not isinstance(d, dict):
        return None
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    lower_map = {str(k).lower(): v for k, v in d.items() if v is not None}
    for k in keys:
        lk = k.lower()
        if lk in lower_map:
            return lower_map[lk]
    return None


class SStatsClient:
    """
    Асинхронный клиент для https://api.sstats.net (OpenAPI 3.2).
    Использует POST /Games/query для пакетного получения матчей с Glicko-2, xG и 1X2 кэфами
    за один запрос, с резервным переходом на GET /Games/list.
    """

    def __init__(self, session):
        self.session = session
        self.base_url = settings.sstats_base_url.rstrip("/")
        self.api_key = settings.sstats_api_key.strip()
        self._min_interval = 60.0 / max(1, settings.sstats_rate_limit_per_min)
        self._last_req_ts = 0.0
        self._lock = asyncio.Lock()

    async def _throttle(self) -> None:
        async with self._lock:
            elapsed = time.monotonic() - self._last_req_ts
            if elapsed < self._min_interval:
                await asyncio.sleep(self._min_interval - elapsed)
            self._last_req_ts = time.monotonic()

    async def _get(self, path: str, params: dict | None = None, skip_rate_limit: bool = False) -> dict | list | None:
        query = dict(params or {})
        if self.api_key:
            query["apikey"] = self.api_key

        if not skip_rate_limit:
            await self._throttle()

        url = f"{self.base_url}/{path.lstrip('/')}"
        try:
            async with self.session.get(
                url,
                params=query,
                headers=BROWSER_HEADERS,
                timeout=aiohttp.ClientTimeout(total=18),
            ) as resp:
                if resp.status != 200:
                    return None
                return await resp.json()
        except Exception:
            return None

    async def _post(self, path: str, payload: dict) -> dict | list | None:
        query = {"apikey": self.api_key} if self.api_key else {}
        await self._throttle()
        url = f"{self.base_url}/{path.lstrip('/')}"
        try:
            async with self.session.post(
                url,
                params=query,
                json=payload,
                headers={**BROWSER_HEADERS, "Content-Type": "application/json"},
                timeout=aiohttp.ClientTimeout(total=20),
            ) as resp:
                if resp.status != 200:
                    return None
                return await resp.json()
        except Exception:
            return None

    async def get_account_info(self) -> dict | None:
        if not self.api_key:
            return None
        return await self._get("/Account/Info", skip_rate_limit=True)

    async def get_leagues(self) -> list[dict]:
        res = await self._get("/Leagues")
        if isinstance(res, dict):
            return res.get("data") or []
        return res if isinstance(res, list) else []

    async def query_games(
        self,
        condition: str,
        order: str = "Date ASC",
        limit: int = 250,
        offset: int = 0,
    ) -> list[dict]:
        payload = {
            "Condition": condition,
            "Fields": QUERY_FIELDS,
            "Order": order,
            "Limit": limit,
            "Offset": offset,
            "Format": "json",
        }
        res = await self._post("/Games/query", payload)
        if isinstance(res, dict):
            return res.get("data") or []
        return res if isinstance(res, list) else []

    async def get_games_list(
        self,
        league_id: int | None = None,
        year: int | None = None,
        upcoming: bool | None = None,
        ended: bool | None = None,
        limit: int = 100,
    ) -> list[dict]:
        params: dict = {"Limit": limit}
        if league_id is not None:
            params["LeagueId"] = league_id
        if year is not None:
            params["Year"] = year
        if upcoming is not None:
            params["Upcoming"] = str(upcoming).lower()
        if ended is not None:
            params["Ended"] = str(ended).lower()

        res = await self._get("/Games/list", params=params)
        if isinstance(res, dict):
            return res.get("data") or []
        return res if isinstance(res, list) else []

    async def get_game_details(self, game_id: int) -> dict | None:
        res = await self._get(f"/Games/{game_id}")
        if isinstance(res, dict):
            return res.get("data") or res
        return None

    async def get_game_glicko(self, game_id: int) -> dict | None:
        res = await self._get(f"/Games/glicko/{game_id}")
        if isinstance(res, dict):
            return res.get("data") or res
        return None

    async def get_game_injuries(self, game_id: int) -> list[dict]:
        res = await self._get("/Games/injuries", params={"GameId": game_id})
        if isinstance(res, dict):
            return res.get("data") or []
        return res if isinstance(res, list) else []

    async def get_game_odds(self, game_id: int) -> dict[str, dict[str, float]]:
        """
        Извлекает усреднённые коэффициенты на 1X2, OU_2_5 и BTTS
        из эндпоинта /Odds/{gameId}.
        """
        res = await self._get(f"/Odds/{game_id}")
        raw_items = res.get("data") if isinstance(res, dict) else res
        if not raw_items:
            return {}

        collected: dict[str, dict[str, list[float]]] = {
            "1X2": {"HOME": [], "DRAW": [], "AWAY": []},
            "OU_2_5": {"OVER": [], "UNDER": []},
            "BTTS": {"YES": [], "NO": []},
        }

        def _push(market: str, sel: str, val) -> None:
            try:
                f = float(val)
                if 1.02 <= f <= 50.0:
                    collected[market][sel].append(f)
            except (TypeError, ValueError):
                pass

        items = raw_items if isinstance(raw_items, list) else [raw_items]
        for book in items:
            if not isinstance(book, dict):
                continue
            markets = book.get("odds") or book.get("markets") or book.get("bets") or [book]
            if not isinstance(markets, list):
                markets = [markets]
            for mk in markets:
                if not isinstance(mk, dict):
                    continue
                m_name = str(mk.get("marketName") or mk.get("name") or "").lower()
                values = mk.get("odds") or mk.get("values") or []
                if not isinstance(values, list):
                    continue
                for v in values:
                    if not isinstance(v, dict):
                        continue
                    lbl = str(v.get("name") or v.get("value") or v.get("label") or "").strip().lower()
                    odd = v.get("value") if isinstance(v.get("value"), (int, float)) else (v.get("odd") or v.get("odds"))
                    if any(k in m_name for k in ("match winner", "1x2", "fulltime result", "winner")):
                        if lbl in ("1", "home", "w1"):
                            _push("1X2", "HOME", odd)
                        elif lbl in ("x", "draw"):
                            _push("1X2", "DRAW", odd)
                        elif lbl in ("2", "away", "w2"):
                            _push("1X2", "AWAY", odd)
                    elif any(k in m_name for k in ("goals over/under", "over/under", "total")):
                        if "over 2.5" in lbl or lbl == "over 2.5":
                            _push("OU_2_5", "OVER", odd)
                        elif "under 2.5" in lbl or lbl == "under 2.5":
                            _push("OU_2_5", "UNDER", odd)
                    elif any(k in m_name for k in ("both teams score", "btts", "обе забьют")):
                        if lbl in ("yes", "да"):
                            _push("BTTS", "YES", odd)
                        elif lbl in ("no", "нет"):
                            _push("BTTS", "NO", odd)

        result: dict[str, dict[str, float]] = {}
        for m, sels in collected.items():
            avg_map = {s: round(sum(vals) / len(vals), 3) for s, vals in sels.items() if vals}
            if len(avg_map) >= 2:
                result[m] = avg_map
        return result



    async def fetch_recent_finished_games(self, days_back: int = 120, limit: int = 1000) -> list[dict]:
        """Загружает последние завершённые матчи одним запросом для расчёта формы и сплитов Дома/Гости."""
        now = datetime.now(timezone.utc)
        from_dt = (now - timedelta(days=days_back)).strftime("%Y-%m-%d %H:%M:%S")
        to_dt = now.strftime("%Y-%m-%d %H:%M:%S")
        return await self.query_games(
            condition=f"Date >= '{from_dt}' AND Date <= '{to_dt}' AND ScoreHomeFT >= 0",
            order="Date DESC",
            limit=limit,
        )


    async def fetch_upcoming_games_for_leagues(
        self,
        league_ids: list[int],
        days_ahead: int = 7,
        limit: int = 300,
    ) -> list[dict]:
        """Загружает предстоящие матчи именно целевых лиг (чтобы их не вытесняли мелкие лиги мира)."""
        if not league_ids:
            return []
        now = datetime.now(timezone.utc)
        from_dt = (now - timedelta(hours=3)).strftime("%Y-%m-%d %H:%M:%S")
        to_dt = (now + timedelta(days=days_ahead)).strftime("%Y-%m-%d %H:%M:%S")
        ids_str = ", ".join(str(int(x)) for x in league_ids)
        return await self.query_games(
            condition=f"LeagueId IN ({ids_str}) AND Date >= '{from_dt}' AND Date <= '{to_dt}'",
            order="Date ASC",
            limit=limit,
        )

    async def fetch_finished_games_for_leagues(
        self,
        league_ids: list[int],
        days_back: int = 180,
        max_records: int = 3000,
    ) -> list[dict]:
        """
        Загружает завершённые матчи целевых лиг за последние days_back дней (текущий сезон)
        с пагинацией. В отличие от глобального лимита 1000 по всему миру, даёт полную историю команд.
        """
        if not league_ids:
            return []
        now = datetime.now(timezone.utc)
        from_dt = (now - timedelta(days=days_back)).strftime("%Y-%m-%d %H:%M:%S")
        to_dt = now.strftime("%Y-%m-%d %H:%M:%S")
        ids_str = ", ".join(str(int(x)) for x in league_ids)
        cond = f"LeagueId IN ({ids_str}) AND Date >= '{from_dt}' AND Date <= '{to_dt}' AND ScoreHomeFT >= 0"

        all_rows: list[dict] = []
        offset = 0
        page_size = min(1000, max_records)
        while len(all_rows) < max_records:
            chunk = await self.query_games(
                condition=cond,
                order="Date DESC",
                limit=page_size,
                offset=offset,
            )
            if not chunk:
                break
            all_rows.extend(chunk)
            if len(chunk) < page_size:
                break
            offset += len(chunk)
        return all_rows[:max_records]

    async def fetch_finished_games_for_teams(
        self,
        team_ids: list[int],
        days_back: int = 240,
        batch_size: int = 50,
        max_batches: int = 2,
    ) -> list[dict]:
        """
        Догружает завершённые матчи конкретных команд (для клубов вне списка Топ-лиг
        или новичков/участников еврокубков). Два отдельных запроса (Home / Away) без OR.
        """
        clean_ids = sorted({int(x) for x in team_ids if x and int(x) > 0})
        if not clean_ids:
            return []
        now = datetime.now(timezone.utc)
        from_dt = (now - timedelta(days=days_back)).strftime("%Y-%m-%d %H:%M:%S")
        to_dt = now.strftime("%Y-%m-%d %H:%M:%S")

        collected: list[dict] = []
        for idx in range(0, min(len(clean_ids), batch_size * max_batches), batch_size):
            chunk = clean_ids[idx : idx + batch_size]
            ids_str = ", ".join(str(x) for x in chunk)
            for field in ("HomeTeamId", "AwayTeamId"):
                rows = await self.query_games(
                    condition=f"{field} IN ({ids_str}) AND Date >= '{from_dt}' AND Date <= '{to_dt}' AND ScoreHomeFT >= 0",
                    order="Date DESC",
                    limit=600,
                )
                collected.extend(rows)
        return collected


    async def resolve_russian_leagues(self) -> list[dict]:
        """Возвращает список взрослых российских турниров в SStats.net (РПЛ 235 + ФНЛ/Кубок при наличии)."""
        from collectors.bzzoiro import _cache_get, _cache_set

        cache_key = "sstats:ru_leagues_v33"
        cached = _cache_get(cache_key)
        if cached is not None:
            return cached

        # Гарантированный минимум — РПЛ (235)
        found: dict[int, dict] = {
            235: {"id": 235, "name": "РПЛ (Premier League)", "raw_name": "Premier League", "country": "Russia"},
        }
        raw_lgs = await self.get_leagues()
        bad = ("women", "youth", "u19", "u20", "u21", "mfl", "reserve", "friendly", "amateur")
        for lg in (raw_lgs or []):
            if not isinstance(lg, dict):
                continue
            lid = _ci_get(lg, "id", "Id")
            name = str(_ci_get(lg, "name", "Name") or "")
            c_obj = _ci_get(lg, "country", "Country")
            country = str(c_obj.get("name") if isinstance(c_obj, dict) else (c_obj or ""))
            if not lid or "russ" not in country.lower():
                continue
            low = name.lower()
            if any(b in low for b in bad):
                continue
            lid_i = int(lid)
            if lid_i == 235 or "premier" in low:
                found[lid_i] = {"id": lid_i, "name": "РПЛ (Premier League)", "raw_name": name, "country": "Russia"}
            elif any(k in low for k in ("fnl", "first league", "1. division", "1st division", "первая")):
                if "2" not in low:
                    found[lid_i] = {"id": lid_i, "name": f"ФНЛ ({name})", "raw_name": name, "country": "Russia"}
            elif "cup" in low and "super" not in low:
                found[lid_i] = {"id": lid_i, "name": f"Кубок России ({name})", "raw_name": name, "country": "Russia"}

        order_key = lambda x: (0 if x["id"] == 235 else (1 if "ФНЛ" in x["name"] else 2), x["id"])
        out = sorted(found.values(), key=order_key)[:4]
        _cache_set(cache_key, out, 86400)
        return out

    async def fetch_russian_league_bundle(
        self,
        league_id: int,
        days_back: int = 230,
        days_ahead: int = 150,
    ) -> tuple[list[dict], list[dict]]:
        """Загружает завершённые матчи текущего сезона и предстоящие туры российской лиги (кэш 15 мин)."""
        from collectors.bzzoiro import _cache_get, _cache_set

        cache_key = f"sstats:ru_bundle:{league_id}"
        cached = _cache_get(cache_key)
        if cached is not None:
            return cached

        now = datetime.now(timezone.utc)
        dt_back = (now - timedelta(days=days_back)).strftime("%Y-%m-%d %H:%M:%S")
        dt_now = now.strftime("%Y-%m-%d %H:%M:%S")
        dt_from_up = (now - timedelta(hours=3)).strftime("%Y-%m-%d %H:%M:%S")
        dt_ahead = (now + timedelta(days=days_ahead)).strftime("%Y-%m-%d %H:%M:%S")

        fin_raw = await self.query_games(
            condition=f"LeagueId = {int(league_id)} AND Date >= '{dt_back}' AND Date <= '{dt_now}' AND ScoreHomeFT >= 0",
            order="Date ASC",
            limit=500,
        )
        up_raw = await self.query_games(
            condition=f"LeagueId = {int(league_id)} AND Date >= '{dt_from_up}' AND Date <= '{dt_ahead}'",
            order="Date ASC",
            limit=120,
        )
        res = (fin_raw, up_raw)
        if fin_raw or up_raw:
            _cache_set(cache_key, res, 900)
        return res

    async def fetch_historical_season(
        self,
        year: int,
        league_id: int | None = None,
        league_ids: list[int] | None = None,
        max_records: int = 1500,
    ) -> list[dict]:
        """
        Загружает завершённые матчи реального сезона из SStats.net с коэффициентами 1X2,
        Glicko-2 и xG для Walk-Forward бэктеста (Zero-Leakage).
        Поддерживает одну лигу (league_id) или пакет лиг (league_ids, например Топ-5 Европы).
        """
        cond = f"Year = {int(year)} AND ScoreHomeFT >= 0 AND Winner1 > 1.01 AND WinnerX > 1.01 AND Winner2 > 1.01"
        if league_ids:
            ids_str = ", ".join(str(int(x)) for x in league_ids)
            cond += f" AND LeagueId IN ({ids_str})"
        elif league_id is not None and int(league_id) > 0:
            cond += f" AND LeagueId = {int(league_id)}"

        all_rows: list[dict] = []
        offset = 0
        page_size = min(1000, max_records)
        while len(all_rows) < max_records:
            chunk = await self.query_games(
                condition=cond,
                order="Date ASC",
                limit=page_size,
                offset=offset,
            )
            if not chunk:
                break
            all_rows.extend(chunk)
            if len(chunk) < page_size:
                break
            offset += len(chunk)
        return all_rows[:max_records]


def _to_float(val) -> float | None:
    try:
        f = float(val) if val is not None else None
        return f if (f is not None and f > 0) else None
    except (TypeError, ValueError):
        return None


def parse_sstats_game(raw: dict) -> dict | None:
    """Нормализует объект матча SStats.net (поддержка /Games/query и /Games/list)."""
    if not isinstance(raw, dict):
        return None
    ext_id = _ci_get(raw, "Id", "id", "gameId")
    if not ext_id:
        return None

    home_obj = _ci_get(raw, "homeTeam", "HomeTeam") or {}
    away_obj = _ci_get(raw, "awayTeam", "AwayTeam") or {}
    season_obj = _ci_get(raw, "season", "Season") or {}
    league_obj = (season_obj.get("league") if isinstance(season_obj, dict) else None) or _ci_get(raw, "league", "League") or {}

    date_raw = _ci_get(raw, "Date", "date", "dateUtc")
    kickoff = datetime.now(timezone.utc) + timedelta(hours=2)
    if isinstance(date_raw, str):
        try:
            kickoff = datetime.fromisoformat(date_raw.replace("Z", "+00:00"))
            if kickoff.tzinfo is None:
                kickoff = kickoff.replace(tzinfo=timezone.utc)
        except ValueError:
            pass

    h_goals = _ci_get(raw, "ScoreHomeFT", "ScoreHome", "homeResult", "homeGoals")
    a_goals = _ci_get(raw, "ScoreAwayFT", "ScoreAway", "awayResult", "awayGoals")

    status_val = _ci_get(raw, "statusName", "Status", "status")
    status_str = str(status_val or "").upper()
    if any(k in status_str for k in ("FT", "FINISH", "ENDED", "AET", "PEN")) or status_str in ("8", "9", "10"):
        status = "FINISHED"
    elif any(k in status_str for k in ("LIVE", "1H", "2H", "HT")) or status_str in ("3", "4", "5", "6", "7"):
        status = "LIVE"
    elif h_goals is not None and a_goals is not None and kickoff < datetime.now(timezone.utc) - timedelta(hours=2):
        status = "FINISHED"
    else:
        status = "SCHEDULED"

    league_id = (league_obj.get("id") if isinstance(league_obj, dict) else None) or _ci_get(raw, "LeagueId", "leagueId") or 0
    league_name = (league_obj.get("name") if isinstance(league_obj, dict) else None) or _ci_get(raw, "LeagueName", "leagueName") or "Unknown League"
    country_obj = league_obj.get("country") if isinstance(league_obj, dict) else None
    country = (country_obj.get("name") if isinstance(country_obj, dict) else None) or _ci_get(raw, "CountryName", "country") or ""

    home_team_id = (home_obj.get("id") if isinstance(home_obj, dict) else None) or _ci_get(raw, "HomeTeamId", "homeTeamId") or 0
    home_team = (home_obj.get("name") if isinstance(home_obj, dict) else None) or _ci_get(raw, "HomeTeamName", "homeTeamName") or "Home"
    away_team_id = (away_obj.get("id") if isinstance(away_obj, dict) else None) or _ci_get(raw, "AwayTeamId", "awayTeamId") or 0
    away_team = (away_obj.get("name") if isinstance(away_obj, dict) else None) or _ci_get(raw, "AwayTeamName", "awayTeamName") or "Away"

    # Встроенные 1X2 коэффициенты из /Games/query
    w1 = _to_float(_ci_get(raw, "Winner1", "winner1"))
    wx = _to_float(_ci_get(raw, "WinnerX", "winnerX"))
    w2 = _to_float(_ci_get(raw, "Winner2", "winner2"))
    inline_odds = {}
    if w1 and wx and w2 and w1 > 1.01 and wx > 1.01 and w2 > 1.01:
        inline_odds["1X2"] = {"HOME": round(w1, 3), "DRAW": round(wx, 3), "AWAY": round(w2, 3)}

    return {
        "external_id": int(ext_id),
        "league_id": int(league_id),
        "league_name": str(league_name),
        "country": str(country),
        "season": int((season_obj.get("year") if isinstance(season_obj, dict) else None) or _ci_get(raw, "Year", "year") or datetime.now(timezone.utc).year),
        "home_team_id": int(home_team_id),
        "home_team": str(home_team),
        "away_team_id": int(away_team_id),
        "away_team": str(away_team),
        "kickoff_at": kickoff,
        "status": status,
        "referee": str(_ci_get(raw, "referee", "Referee") or ""),
        "home_goals": int(h_goals) if h_goals is not None else None,
        "away_goals": int(a_goals) if a_goals is not None else None,
        "home_glicko": _to_float(_ci_get(raw, "GlickoRatingHome", "glickoRatingHome")),
        "away_glicko": _to_float(_ci_get(raw, "GlickoRatingAway", "glickoRatingAway")),
        "home_xg_avg": _to_float(_ci_get(raw, "GlickoXgHome", "ExpectedGoalsHome", "glickoXgHome")),
        "away_xg_avg": _to_float(_ci_get(raw, "GlickoXgAway", "ExpectedGoalsAway", "glickoXgAway")),
        "glicko_win_prob_home": _to_float(_ci_get(raw, "GlickoWinProbHome", "glickoWinProbHome")),
        "glicko_win_prob_away": _to_float(_ci_get(raw, "GlickoWinProbAway", "glickoWinProbAway")),
        "inline_odds": inline_odds,
    }
