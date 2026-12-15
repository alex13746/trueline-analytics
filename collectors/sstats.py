import asyncio
from datetime import datetime, timedelta, timezone
import time
import aiohttp
from config import settings

BROWSER_HEADERS = {
    "User-Agent": "TrueLineAnalytics/1.0 (+https://trueline.local)",
    "Accept": "application/json",
}


class SStatsClient:
    """
    Асинхронный клиент для https://api.sstats.net (OpenAPI 3.2).
    Поддерживает rate-limit, проверку остатка квоты (/Account/Info),
    список матчей, Glicko-2/xG, травмы и коэффициенты.
    """

    def __init__(self, session: aiohttp.ClientSession):
        self.session = session
        self.base_url = settings.sstats_base_url.rstrip("/")
        self.api_key = settings.sstats_api_key.strip()
        self._min_interval = 60.0 / max(1, settings.sstats_rate_limit_per_min)
        self._last_req_ts = 0.0
        self._lock = asyncio.Lock()

    async def _get(self, path: str, params: dict | None = None, skip_rate_limit: bool = False) -> dict | list | None:
        query = dict(params or {})
        if self.api_key:
            query["apikey"] = self.api_key

        if not skip_rate_limit:
            async with self._lock:
                elapsed = time.monotonic() - self._last_req_ts
                if elapsed < self._min_interval:
                    await asyncio.sleep(self._min_interval - elapsed)
                self._last_req_ts = time.monotonic()

        url = f"{self.base_url}/{path.lstrip('/')}"
        try:
            async with self.session.get(
                url,
                params=query,
                headers=BROWSER_HEADERS,
                timeout=aiohttp.ClientTimeout(total=15),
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

    async def get_games_list(
        self,
        league_id: int | None = None,
        year: int | None = None,
        from_date: str | None = None,
        to_date: str | None = None,
        upcoming: bool | None = None,
        ended: bool | None = None,
        limit: int = 100,
    ) -> list[dict]:
        params: dict = {"Limit": limit}
        if league_id is not None:
            params["LeagueId"] = league_id
        if year is not None:
            params["Year"] = year
        if from_date:
            params["From"] = from_date
        if to_date:
            params["To"] = to_date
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
        Извлекает лучшие/усреднённые коэффициенты на 1X2, OU_2_5 и BTTS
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


def parse_sstats_game(raw: dict) -> dict | None:
    """Нормализует объект матча SStats.net (поддержка camelCase и PascalCase)."""
    if not isinstance(raw, dict):
        return None
    ext_id = raw.get("id") or raw.get("Id") or raw.get("gameId")
    if not ext_id:
        return None

    home_obj = raw.get("homeTeam") or raw.get("HomeTeam") or {}
    away_obj = raw.get("awayTeam") or raw.get("AwayTeam") or {}
    season_obj = raw.get("season") or raw.get("Season") or {}
    league_obj = season_obj.get("league") or raw.get("league") or raw.get("League") or {}

    date_raw = raw.get("date") or raw.get("Date") or raw.get("dateUtc")
    kickoff = datetime.now(timezone.utc) + timedelta(hours=2)
    if isinstance(date_raw, str):
        try:
            kickoff = datetime.fromisoformat(date_raw.replace("Z", "+00:00"))
            if kickoff.tzinfo is None:
                kickoff = kickoff.replace(tzinfo=timezone.utc)
        except ValueError:
            pass

    status_raw = str(raw.get("statusName") or raw.get("status") or "SCHEDULED").upper()
    if any(k in status_raw for k in ("FT", "FINISH", "ENDED", "AET", "PEN")):
        status = "FINISHED"
    elif any(k in status_raw for k in ("LIVE", "1H", "2H", "HT")):
        status = "LIVE"
    else:
        status = "SCHEDULED"

    h_goals = raw.get("homeResult") if raw.get("homeResult") is not None else raw.get("homeGoals")
    a_goals = raw.get("awayResult") if raw.get("awayResult") is not None else raw.get("awayGoals")

    return {
        "external_id": int(ext_id),
        "league_id": int(league_obj.get("id") or raw.get("leagueId") or 0),
        "league_name": str(league_obj.get("name") or raw.get("leagueName") or "Unknown League"),
        "country": str((league_obj.get("country") or {}).get("name") or raw.get("country") or ""),
        "season": int(season_obj.get("year") or raw.get("year") or datetime.now(timezone.utc).year),
        "home_team_id": int(home_obj.get("id") or raw.get("homeTeamId") or 0),
        "home_team": str(home_obj.get("name") or raw.get("homeTeamName") or "Home"),
        "away_team_id": int(away_obj.get("id") or raw.get("awayTeamId") or 0),
        "away_team": str(away_obj.get("name") or raw.get("awayTeamName") or "Away"),
        "kickoff_at": kickoff,
        "status": status,
        "referee": str(raw.get("referee") or ""),
        "home_goals": int(h_goals) if h_goals is not None else None,
        "away_goals": int(a_goals) if a_goals is not None else None,
    }
