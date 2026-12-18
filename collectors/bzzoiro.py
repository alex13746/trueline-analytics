import asyncio
from datetime import datetime, timedelta, timezone
import time
from typing import Any

try:
    import aiohttp
except ImportError:
    aiohttp = None  # type: ignore

try:
    from config import settings
except Exception:
    class _FallbackSettings:
        bzzoiro_base_url = "https://sports.bzzoiro.com"
        bzzoiro_api_key = ""
        bzzoiro_rate_limit_per_min = 50
        def load_leagues_config(self):
            return {}
    settings = _FallbackSettings()  # type: ignore

BZZOIRO_ID_OFFSET = 100_000_000

# Общий потокобезопасный TTL-кэш на процесс (чтобы веб-запросы и воркер не дублировали вызовы API)
_TTL_CACHE: dict[str, tuple[float, Any]] = {}

WEATHER_LABELS_RU = {
    0: "Закрытый стадион / нет данных",
    1: "Ясно",
    2: "Облачно",
    3: "Дождь",
    4: "Снег",
    5: "Экстремальная погода",
}


def encode_bzzoiro_external_id(bzz_event_id: int) -> int:
    val = int(bzz_event_id)
    return val if val >= BZZOIRO_ID_OFFSET else (BZZOIRO_ID_OFFSET + val)


def decode_bzzoiro_external_id(external_id: int) -> int:
    val = int(external_id)
    return (val - BZZOIRO_ID_OFFSET) if val >= BZZOIRO_ID_OFFSET else val


def bzzoiro_img_url(
    entity_type: str,
    entity_id: int | None,
    transparent: bool = True,
    sor: bool = False,
) -> str | None:
    """Строит прямой URL прокси картинок Bzzoiro (/img/{type}/{id}/) без авторизации."""
    if not entity_id or int(entity_id) <= 0:
        return None
    base = settings.bzzoiro_base_url.rstrip("/")
    params: list[str] = []
    if sor and entity_type == "player":
        params.append("sor=true")
    if transparent:
        params.append("bg=transparent")
    qs = f"?{'&'.join(params)}" if params else ""
    return f"{base}/img/{entity_type}/{int(entity_id)}/{qs}"


def _cache_get(key: str):
    item = _TTL_CACHE.get(key)
    if not item:
        return None
    exp, data = item
    if time.monotonic() > exp:
        _TTL_CACHE.pop(key, None)
        return None
    return data


def _cache_set(key: str, data: Any, ttl_sec: float) -> None:
    if len(_TTL_CACHE) > 2500:
        now = time.monotonic()
        expired = [k for k, (e, _) in _TTL_CACHE.items() if now > e]
        for k in expired[:800]:
            _TTL_CACHE.pop(k, None)
    _TTL_CACHE[key] = (time.monotonic() + ttl_sec, data)


def clear_bzzoiro_cache() -> None:
    _TTL_CACHE.clear()


def _to_float(val) -> float | None:
    try:
        if val is None or val == "":
            return None
        return float(val)
    except (TypeError, ValueError):
        return None


def _to_int(val) -> int | None:
    try:
        if val is None or val == "":
            return None
        return int(val)
    except (TypeError, ValueError):
        return None


def _parse_iso_dt(raw: str | None) -> datetime:
    if isinstance(raw, str) and raw.strip():
        s = raw.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s)
            return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
        except ValueError:
            pass
    return datetime.now(timezone.utc) + timedelta(hours=2)


class BzzoiroClient:
    """
    Асинхронный клиент Bzzoiro Sports Data API v2 (https://sports.bzzoiro.com).
    Использует строго эндпоинты бесплатного тарифа:
    /api/v2/leagues/, /events/, /events/live/, /events/{id}/(odds|polymarket|prediction|lineups|availability),
    /odds/ (consensus), /ratings/, /teams/{id}/(form|squad), /leagues/{id}/projections/.
    """

    def __init__(self, session):
        self.session = session
        self.base_url = settings.bzzoiro_base_url.rstrip("/")
        self.api_key = settings.bzzoiro_api_key.strip()
        self._min_interval = 60.0 / max(1, settings.bzzoiro_rate_limit_per_min)
        self._last_req_ts = 0.0
        self._lock = asyncio.Lock()

    async def _throttle(self) -> None:
        async with self._lock:
            elapsed = time.monotonic() - self._last_req_ts
            if elapsed < self._min_interval:
                await asyncio.sleep(self._min_interval - elapsed)
            self._last_req_ts = time.monotonic()

    async def _get(
        self,
        path: str,
        params: dict | None = None,
        cache_ttl: float = 0.0,
        allow_404: bool = False,
    ) -> dict | list | None:
        if not self.api_key:
            return None

        clean_params = {k: v for k, v in (params or {}).items() if v is not None and v != ""}
        cache_key = f"bzz:{path}:{sorted(clean_params.items())}"
        if cache_ttl > 0:
            cached = _cache_get(cache_key)
            if cached is not None:
                return None if cached == "__NONE__" else cached

        await self._throttle()
        url = path if path.startswith("http") else f"{self.base_url}/{path.lstrip('/')}"
        headers = {
            "Authorization": f"Token {self.api_key}",
            "Accept": "application/json",
            "User-Agent": "TrueLineStats/3.0 (+https://trueline.local)",
        }
        try:
            async with self.session.get(
                url,
                params=None if path.startswith("http") else clean_params,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=18),
            ) as resp:
                if resp.status == 404 and allow_404:
                    if cache_ttl > 0:
                        _cache_set(cache_key, "__NONE__", min(cache_ttl, 300.0))
                    return None
                if resp.status != 200:
                    return None
                data = await resp.json()
                if cache_ttl > 0:
                    _cache_set(cache_key, data, cache_ttl)
                return data
        except Exception:
            return None

    async def health_check(self) -> tuple[bool, int, str]:
        t0 = time.perf_counter()
        if not self.api_key:
            return False, 0, "Не указан BZZOIRO_API_KEY в .env"
        res = await self._get("/api/v2/leagues/", params={"limit": 1}, cache_ttl=0)
        ms = int((time.perf_counter() - t0) * 1000)
        if isinstance(res, dict) and "results" in res:
            cnt = res.get("count", len(res.get("results") or []))
            return True, ms, f"Токен принят | доступно лиг: {cnt}"
        return False, ms, "Нет ответа или токен отклонён (проверьте BZZOIRO_API_KEY)"

    async def get_leagues(self, is_women: bool = False, max_pages: int = 5) -> list[dict]:
        cache_key = f"bzz:all_leagues:w={is_women}"
        cached = _cache_get(cache_key)
        if cached is not None:
            return cached

        all_rows: list[dict] = []
        offset = 0
        limit = 200
        for _ in range(max_pages):
            params = {"limit": limit, "offset": offset}
            if is_women:
                params["is_women"] = "true"
            res = await self._get("/api/v2/leagues/", params=params, cache_ttl=3600)
            if not isinstance(res, dict):
                break
            chunk = res.get("results") or []
            if not is_women:
                chunk = [x for x in chunk if not x.get("is_women")]
            all_rows.extend(chunk)
            if not res.get("next") or len(chunk) == 0:
                break
            offset += limit

        if all_rows:
            _cache_set(cache_key, all_rows, 86400)
        return all_rows

    async def resolve_top_leagues(self, cfg: dict | None = None) -> dict:
        """
        Автоматически определяет реальные Bzzoiro league_id для целевых Топ-лиг из leagues.yaml.
        Возвращает {"top_ids": [...], "verified_ids": [...], "by_id": {id: league_dict}}.
        """
        cache_key = "bzz:resolved_top_leagues"
        cached = _cache_get(cache_key)
        if cached is not None:
            return cached

        leagues = await self.get_leagues(is_women=False, max_pages=6)
        by_id: dict[int, dict] = {}
        for lg in leagues:
            lid = _to_int(lg.get("id"))
            if lid:
                by_id[lid] = lg

        cfg = cfg or settings.load_leagues_config()
        targets = cfg.get("bzzoiro_top_targets") or [
            {"country": "England", "names": ["Premier League"], "verified": True},
            {"country": "Italy", "names": ["Serie A"], "verified": True},
            {"country": "Spain", "names": ["La Liga", "LaLiga"], "verified": True},
            {"country": "Germany", "names": ["Bundesliga"], "verified": False},
            {"country": "France", "names": ["Ligue 1"], "verified": True},
            {"country": "Russia", "names": ["Premier League", "Russian Premier League"], "verified": True},
            {"country": "Netherlands", "names": ["Eredivisie"], "verified": True},
            {"country": "Portugal", "names": ["Liga Portugal", "Primeira Liga"], "verified": True},
            {"country": "England", "names": ["Championship", "EFL Championship"], "verified": True},
            {"country": "", "names": ["UEFA Champions League", "Champions League"], "verified": True},
            {"country": "", "names": ["UEFA Europa League", "Europa League"], "verified": True},
        ]

        top_ids: list[int] = []
        verified_ids: list[int] = []
        bad_tokens = ("women", "u19", "u20", "u21", "u23", "youth", "reserve", "2.", " 2", "cup", "playoff")

        for t in targets:
            t_country = str(t.get("country") or "").strip().lower()
            t_names = [str(n).strip().lower() for n in (t.get("names") or [])]
            is_ver = bool(t.get("verified", True))

            matched_id = None
            # 1) Сначала точное совпадение (страна + точное название)
            for lg in leagues:
                lname = str(lg.get("name") or "").strip().lower()
                lcountry = str(lg.get("country") or "").strip().lower()
                if lg.get("is_women"):
                    continue
                if t_country and lcountry != t_country:
                    continue
                if lname in t_names:
                    matched_id = _to_int(lg.get("id"))
                    break

            # 2) Затем мягкое совпадение по подстроке без youth/women/2-й лиги
            if matched_id is None:
                for lg in leagues:
                    lname = str(lg.get("name") or "").strip().lower()
                    lcountry = str(lg.get("country") or "").strip().lower()
                    if lg.get("is_women") or any(bt in lname for bt in bad_tokens):
                        continue
                    if t_country and t_country not in lcountry:
                        continue
                    if any(tn in lname for tn in t_names):
                        matched_id = _to_int(lg.get("id"))
                        break

            if matched_id and matched_id not in top_ids:
                top_ids.append(matched_id)
                if is_ver:
                    verified_ids.append(matched_id)

        # Поддержка ручных ID из конфига, если пользователь захочет добавить
        for pin in (cfg.get("bzzoiro_pinned_league_ids") or []):
            pid = _to_int(pin)
            if pid and pid not in top_ids:
                top_ids.append(pid)
                verified_ids.append(pid)

        out = {"top_ids": top_ids, "verified_ids": verified_ids, "by_id": by_id}
        if top_ids:
            _cache_set(cache_key, out, 86400)
        return out

    async def get_events(
        self,
        date_from: str | None = None,
        date_to: str | None = None,
        league_id: int | None = None,
        season_id: int | None = None,
        status: str | None = None,
        limit: int = 200,
        max_pages: int = 2,
    ) -> list[dict]:
        all_rows: list[dict] = []
        offset = 0
        for _ in range(max_pages):
            res = await self._get(
                "/api/v2/events/",
                params={
                    "date_from": date_from,
                    "date_to": date_to,
                    "league_id": league_id,
                    "season_id": season_id,
                    "status": status,
                    "limit": min(200, limit),
                    "offset": offset,
                },
                cache_ttl=60,
            )
            if not isinstance(res, dict):
                break
            chunk = res.get("results") or []
            all_rows.extend(chunk)
            if not res.get("next") or len(all_rows) >= limit * max_pages or not chunk:
                break
            offset += len(chunk)
        return all_rows

    async def get_live_events(self, league_id: int | None = None) -> list[dict]:
        res = await self._get(
            "/api/v2/events/live/",
            params={"league_id": league_id},
            cache_ttl=15,
        )
        if isinstance(res, dict):
            return res.get("results") or res.get("events") or res.get("data") or []
        return res if isinstance(res, list) else []

    async def get_event_detail(self, event_id: int) -> dict | None:
        res = await self._get(f"/api/v2/events/{int(event_id)}/", cache_ttl=300, allow_404=True)
        return res if isinstance(res, dict) else None

    async def get_event_availability(self, event_id: int) -> dict | None:
        res = await self._get(f"/api/v2/events/{int(event_id)}/availability/", cache_ttl=300, allow_404=True)
        return res if isinstance(res, dict) else None

    async def get_event_odds(self, event_id: int) -> dict | None:
        res = await self._get(f"/api/v2/events/{int(event_id)}/odds/", cache_ttl=300, allow_404=True)
        return res if isinstance(res, dict) else None

    async def get_odds_feed(
        self,
        event_id: int | None = None,
        league_id: int | None = None,
        market: str | None = None,
        is_live: bool | None = False,
        limit: int = 200,
        max_pages: int = 2,
    ) -> list[dict]:
        all_rows: list[dict] = []
        next_url: str | None = None
        for page_idx in range(max_pages):
            if next_url:
                res = await self._get(next_url, cache_ttl=180)
            else:
                params: dict[str, Any] = {
                    "event_id": event_id,
                    "league_id": league_id,
                    "market": market,
                    "limit": min(200, limit),
                }
                if is_live is not None:
                    params["is_live"] = "true" if is_live else "false"
                if event_id is None:
                    params["cursor"] = ""
                res = await self._get("/api/v2/odds/", params=params, cache_ttl=180)
            if not isinstance(res, dict):
                break
            chunk = res.get("results") or []
            all_rows.extend(chunk)
            next_url = res.get("next")
            if not next_url or not chunk:
                break
        return all_rows

    async def get_event_polymarket(self, event_id: int) -> dict | None:
        res = await self._get(f"/api/v2/events/{int(event_id)}/polymarket/", cache_ttl=300, allow_404=True)
        return res if isinstance(res, dict) else None

    async def get_event_prediction(self, event_id: int) -> dict | None:
        res = await self._get(f"/api/v2/events/{int(event_id)}/prediction/", cache_ttl=600, allow_404=True)
        return res if isinstance(res, dict) else None

    async def get_event_lineups(self, event_id: int) -> dict | None:
        res = await self._get(f"/api/v2/events/{int(event_id)}/lineups/", cache_ttl=600, allow_404=True)
        return res if isinstance(res, dict) else None

    async def get_ratings(
        self,
        league_id: int | None = None,
        team_id: int | None = None,
        limit: int = 500,
        offset: int = 0,
    ) -> list[dict]:
        res = await self._get(
            "/api/v2/ratings/",
            params={
                "league_id": league_id,
                "team_id": team_id,
                "ordering": "global",
                "limit": min(500, limit),
                "offset": offset if offset > 0 else None,
            },
            cache_ttl=7200,
        )
        if isinstance(res, dict):
            return res.get("results") or []
        return res if isinstance(res, list) else []

    async def get_all_ratings(self, max_pages: int = 6) -> list[dict]:
        """
        Загружает полную многолетнюю базу рейтингов Bzzoiro (~1800+ клубов, ~420 000 матчей за прошлые годы)
        с пагинацией по 500 записей и кэшированием на 2 часа.
        """
        cache_key = f"bzz:all_ratings_v32:p={max_pages}"
        cached = _cache_get(cache_key)
        if cached is not None:
            return cached

        all_rows: list[dict] = []
        offset = 0
        limit = 500
        for _ in range(max_pages):
            res = await self._get(
                "/api/v2/ratings/",
                params={"ordering": "global", "limit": limit, "offset": offset if offset > 0 else None},
                cache_ttl=7200,
            )
            if not isinstance(res, dict):
                break
            chunk = res.get("results") or []
            all_rows.extend(chunk)
            if not res.get("next") or len(chunk) < limit:
                break
            offset += limit

        if all_rows:
            _cache_set(cache_key, all_rows, 7200)
        return all_rows

    async def get_team_form(self, team_id: int, last: int = 10, league_id: int | None = None) -> dict | None:
        res = await self._get(
            f"/api/v2/teams/{int(team_id)}/form/",
            params={"last": last, "league_id": league_id},
            cache_ttl=1800,
            allow_404=True,
        )
        return res if isinstance(res, dict) else None

    async def get_team_squad(self, team_id: int, played_within_days: int = 90) -> list[dict]:
        res = await self._get(
            f"/api/v2/teams/{int(team_id)}/squad/",
            params={"played_within_days": played_within_days},
            cache_ttl=7200,
            allow_404=True,
        )
        if isinstance(res, dict):
            return res.get("results") or res.get("squad") or res.get("players") or []
        return res if isinstance(res, list) else []

    async def get_league_projections(self, league_id: int) -> dict | None:
        res = await self._get(
            f"/api/v2/leagues/{int(league_id)}/projections/",
            cache_ttl=7200,
            allow_404=True,
        )
        return res if isinstance(res, dict) else None

    async def get_league_detail(self, league_id: int) -> dict | None:
        res = await self._get(f"/api/v2/leagues/{int(league_id)}/", cache_ttl=3600, allow_404=True)
        return res if isinstance(res, dict) else None

    async def get_league_current_season(self, league_id: int) -> dict | None:
        res = await self._get(f"/api/v2/leagues/{int(league_id)}/season/", cache_ttl=3600, allow_404=True)
        return res if isinstance(res, dict) else None

    async def get_league_standings(self, league_id: int, season_id: int | None = None) -> dict | None:
        res = await self._get(
            f"/api/v2/leagues/{int(league_id)}/standings/",
            params={"season_id": season_id},
            cache_ttl=600,
            allow_404=True,
        )
        return res if isinstance(res, dict) else None

    async def get_league_top(
        self,
        league_id: int,
        stat: str = "scorers",
        season_id: int | None = None,
        limit: int = 20,
    ) -> list[dict]:
        clean_stat = stat if stat in ("scorers", "assists", "yellowcards", "redcards", "fouls") else "scorers"
        res = await self._get(
            f"/api/v2/leagues/{int(league_id)}/top/{clean_stat}/",
            params={"season_id": season_id, "limit": min(50, max(5, limit))},
            cache_ttl=600,
            allow_404=True,
        )
        if isinstance(res, dict):
            return res.get("results") or res.get("players") or res.get("data") or []
        return res if isinstance(res, list) else []

    async def get_league_bestxi(
        self,
        league_id: int,
        season_id: int,
        round_number: int | None = None,
    ) -> dict | None:
        path = (
            f"/api/v2/leagues/{int(league_id)}/bestxi/{int(season_id)}/{int(round_number)}/"
            if round_number
            else f"/api/v2/leagues/{int(league_id)}/bestxi/{int(season_id)}/"
        )
        res = await self._get(path, cache_ttl=1800, allow_404=True)
        return res if isinstance(res, dict) else None

    async def get_event_stats(self, event_id: int, is_live: bool = False) -> dict | None:
        res = await self._get(
            f"/api/v2/events/{int(event_id)}/stats/",
            cache_ttl=25 if is_live else 600,
            allow_404=True,
        )
        return res if isinstance(res, dict) else None

    async def get_event_incidents(self, event_id: int, is_live: bool = False) -> list[dict]:
        res = await self._get(
            f"/api/v2/events/{int(event_id)}/incidents/",
            cache_ttl=25 if is_live else 600,
            allow_404=True,
        )
        if isinstance(res, dict):
            return res.get("incidents") or res.get("results") or res.get("data") or []
        return res if isinstance(res, list) else []

    async def get_event_commentary(self, event_id: int, order: str = "desc", is_live: bool = False) -> dict | None:
        res = await self._get(
            f"/api/v2/events/{int(event_id)}/commentary/",
            params={"order": order},
            cache_ttl=25 if is_live else 600,
            allow_404=True,
        )
        return res if isinstance(res, dict) else None

    async def get_event_h2h(self, event_id: int) -> dict | None:
        res = await self._get(f"/api/v2/events/{int(event_id)}/h2h/", cache_ttl=3600, allow_404=True)
        return res if isinstance(res, dict) else None

    async def get_event_player_stats(self, event_id: int, is_live: bool = False) -> list[dict]:
        res = await self._get(
            f"/api/v2/events/{int(event_id)}/player-stats/",
            cache_ttl=60 if is_live else 1800,
            allow_404=True,
        )
        if isinstance(res, dict):
            return res.get("players") or res.get("player_stats") or res.get("results") or res.get("data") or []
        return res if isinstance(res, list) else []

    # -------- Stage 3: Teams, Players, Managers, Transfers & Search --------

    async def get_russian_teams(self) -> list[dict]:
        """Загружает справочник российских клубов из Bzzoiro (country_code=RU, кэш 24ч) для эмблем, составов и профилей."""
        cache_key = "bzz:ru_teams_all"
        cached = _cache_get(cache_key)
        if cached is not None:
            return cached
        all_rows: list[dict] = []
        for offset in (0, 200):
            res = await self._get(
                "/api/v2/teams/",
                params={"country_code": "RU", "limit": 200, "offset": offset if offset else None},
                cache_ttl=86400,
            )
            if not isinstance(res, dict):
                break
            chunk = res.get("results") or []
            all_rows.extend(chunk)
            if not res.get("next") or len(chunk) < 200:
                break
        if all_rows:
            _cache_set(cache_key, all_rows, 86400)
        return all_rows

    async def search_teams(self, name: str, limit: int = 12) -> list[dict]:
        res = await self._get("/api/v2/teams/", params={"name": name.strip(), "limit": limit}, cache_ttl=1800)
        return (res.get("results") or []) if isinstance(res, dict) else (res if isinstance(res, list) else [])

    async def get_team_detail(self, team_id: int) -> dict | None:
        res = await self._get(f"/api/v2/teams/{int(team_id)}/", cache_ttl=86400, allow_404=True)
        return res if isinstance(res, dict) else None

    async def get_team_fixtures(
        self,
        team_id: int,
        status: str | None = None,
        league_id: int | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int = 25,
    ) -> list[dict]:
        res = await self._get(
            f"/api/v2/teams/{int(team_id)}/fixtures/",
            params={
                "status": status,
                "league_id": league_id,
                "date_from": date_from,
                "date_to": date_to,
                "limit": min(100, limit),
            },
            cache_ttl=3600 if status == "finished" else 300,
            allow_404=True,
        )
        if isinstance(res, dict):
            return res.get("results") or res.get("fixtures") or res.get("events") or res.get("data") or []
        return res if isinstance(res, list) else []

    async def search_players(self, name: str, limit: int = 12) -> list[dict]:
        res = await self._get("/api/v2/players/", params={"name": name.strip(), "limit": limit}, cache_ttl=1800)
        return (res.get("results") or []) if isinstance(res, dict) else (res if isinstance(res, list) else [])

    async def get_player_detail(self, player_id: int) -> dict | None:
        res = await self._get(f"/api/v2/players/{int(player_id)}/", cache_ttl=86400, allow_404=True)
        return res if isinstance(res, dict) else None

    async def get_player_stats(self, player_id: int, limit: int = 30) -> list[dict]:
        res = await self._get(
            f"/api/v2/players/{int(player_id)}/stats/",
            params={"limit": min(60, limit)},
            cache_ttl=1800,
            allow_404=True,
        )
        if isinstance(res, dict):
            return res.get("results") or res.get("stats") or res.get("data") or []
        return res if isinstance(res, list) else []

    async def get_player_career(self, player_id: int) -> list[dict]:
        res = await self._get(f"/api/v2/players/{int(player_id)}/career/", cache_ttl=86400, allow_404=True)
        if isinstance(res, dict):
            return res.get("results") or res.get("career") or res.get("seasons") or res.get("data") or []
        return res if isinstance(res, list) else []

    async def get_player_transfers(self, player_id: int) -> list[dict]:
        res = await self._get(f"/api/v2/players/{int(player_id)}/transfers/", cache_ttl=86400, allow_404=True)
        if isinstance(res, dict):
            return res.get("results") or res.get("transfers") or res.get("data") or []
        return res if isinstance(res, list) else []

    async def get_player_national_team(self, player_id: int) -> dict | list | None:
        return await self._get(f"/api/v2/players/{int(player_id)}/national-team/", cache_ttl=86400, allow_404=True)

    async def search_managers(self, name: str, limit: int = 10) -> list[dict]:
        res = await self._get("/api/v2/managers/", params={"name": name.strip(), "limit": limit}, cache_ttl=3600)
        return (res.get("results") or []) if isinstance(res, dict) else (res if isinstance(res, list) else [])

    async def get_manager_detail(self, manager_id: int) -> dict | None:
        res = await self._get(f"/api/v2/managers/{int(manager_id)}/", cache_ttl=86400, allow_404=True)
        return res if isinstance(res, dict) else None

    async def get_manager_career(self, manager_id: int, window: int = 10) -> list[dict]:
        res = await self._get(
            f"/api/v2/managers/{int(manager_id)}/career/",
            params={"window": window},
            cache_ttl=3600,
            allow_404=True,
        )
        if isinstance(res, dict):
            return res.get("results") or res.get("spells") or res.get("career") or res.get("data") or []
        return res if isinstance(res, list) else []

    async def get_transfers_feed(
        self,
        league_id: int | None = None,
        team_id: int | None = None,
        has_fee: bool | None = None,
        min_fee: int | None = None,
        date_to: str | None = None,
        limit: int = 40,
    ) -> list[dict]:
        # По документации всегда ограничиваем date_to сегодняшним днём, чтобы не попадали будущие возвраты из аренд
        cap_date = date_to or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        params: dict[str, Any] = {
            "league_id": league_id,
            "team_id": team_id,
            "date_to": cap_date,
            "ordering": "-date",
            "limit": min(100, limit),
        }
        if has_fee is True:
            params["has_fee"] = "true"
        if min_fee is not None and min_fee > 0:
            params["min_fee"] = int(min_fee)
        res = await self._get("/api/v2/transfers/", params=params, cache_ttl=1800, allow_404=True)
        if isinstance(res, dict):
            return res.get("results") or res.get("transfers") or res.get("data") or []
        return res if isinstance(res, list) else []




    # -------- v3.7 Complete Free Bzzoiro API v2 Reserves --------
    async def get_event_metadata(self, event_id: int) -> dict | None:
        """Цвета формы (kit colours), интересные факты и AI-превью матча (/events/{id}/metadata/)."""
        res = await self._get(f"/api/v2/events/{int(event_id)}/metadata/", cache_ttl=7200, allow_404=True)
        return res if isinstance(res, dict) else None

    async def get_broadcasts_schedule(
        self,
        country_code: str | None = "RU",
        date_from: str | None = None,
        date_to: str | None = None,
        league_id: int | None = None,
        limit: int = 80,
    ) -> list[dict]:
        """Глобальная телепрограмма (/api/v2/broadcasts/), по умолчанию 7 дней вперёд."""
        params: dict[str, Any] = {"limit": min(150, limit)}
        if country_code:
            params["country_code"] = country_code.strip().upper()
        if date_from:
            params["date_from"] = date_from
        if date_to:
            params["date_to"] = date_to
        if league_id:
            params["league_id"] = int(league_id)
        res = await self._get("/api/v2/broadcasts/", params=params, cache_ttl=900, allow_404=True)
        if isinstance(res, dict):
            return res.get("results") or res.get("broadcasts") or res.get("data") or []
        return res if isinstance(res, list) else []

    async def get_fixture_changes(
        self,
        since_hours: int = 48,
        change: str | None = None,
        league_id: int | None = None,
        limit: int = 80,
    ) -> dict:
        """Лента изменений расписания: переносы времени, статусов, стадионов, новые трансляции."""
        hrs = max(1, min(168, int(since_hours)))
        since_iso = (datetime.now(timezone.utc) - timedelta(hours=hrs)).strftime("%Y-%m-%dT%H:%M:%SZ")
        params: dict[str, Any] = {"since": since_iso, "limit": min(200, limit)}
        if change:
            params["change"] = change
        if league_id:
            params["league_id"] = int(league_id)
        res = await self._get("/api/v2/fixtures/changes/", params=params, cache_ttl=300, allow_404=True)
        if isinstance(res, dict):
            return res
        return {"since": since_iso, "count": 0, "changes": []}

    async def get_player_market_value(self, player_id: int) -> list[dict]:
        """История рыночной стоимости игрока в EUR (/players/{id}/market-value/)."""
        res = await self._get(f"/api/v2/players/{int(player_id)}/market-value/", cache_ttl=86400, allow_404=True)
        if isinstance(res, dict):
            return res.get("results") or res.get("history") or res.get("market_values") or res.get("data") or []
        return res if isinstance(res, list) else []

    async def get_player_social(self, player_id: int, media_type: str | None = None) -> list[dict]:
        params = {"type": media_type} if media_type else None
        res = await self._get(f"/api/v2/players/{int(player_id)}/social/", params=params, cache_ttl=1800, allow_404=True)
        if isinstance(res, dict):
            return res.get("results") or res.get("items") or res.get("data") or []
        return res if isinstance(res, list) else []

    async def get_team_player_stats(
        self,
        team_id: int,
        season_id: int | None = None,
        league_id: int | None = None,
    ) -> list[dict]:
        """Сезонная статистика всех игроков клуба (/teams/{id}/player-stats/)."""
        params: dict[str, Any] = {}
        if season_id:
            params["season_id"] = int(season_id)
        if league_id:
            params["league_id"] = int(league_id)
        res = await self._get(f"/api/v2/teams/{int(team_id)}/player-stats/", params=params or None, cache_ttl=3600, allow_404=True)
        if isinstance(res, dict):
            return res.get("results") or res.get("players") or res.get("stats") or res.get("data") or []
        return res if isinstance(res, list) else []

    async def get_team_social(self, team_id: int, media_type: str | None = None) -> list[dict]:
        params = {"type": media_type} if media_type else None
        res = await self._get(f"/api/v2/teams/{int(team_id)}/social/", params=params, cache_ttl=1800, allow_404=True)
        if isinstance(res, dict):
            return res.get("results") or res.get("items") or res.get("data") or []
        return res if isinstance(res, list) else []

    async def get_venue_competitions(self, venue_id: int) -> list[dict]:
        res = await self._get(f"/api/v2/venues/{int(venue_id)}/competitions/", cache_ttl=86400 * 7, allow_404=True)
        if isinstance(res, dict):
            return res.get("results") or res.get("competitions") or res.get("leagues") or res.get("data") or []
        return res if isinstance(res, list) else []

    async def get_referee_matches(self, referee_id: int, limit: int = 15) -> list[dict]:
        res = await self._get(
            f"/api/v2/referees/{int(referee_id)}/matches/",
            params={"status": "finished", "limit": min(50, limit)},
            cache_ttl=3600,
            allow_404=True,
        )
        if isinstance(res, dict):
            return res.get("results") or res.get("matches") or res.get("events") or res.get("data") or []
        return res if isinstance(res, list) else []

    async def get_manager_matches(self, manager_id: int, limit: int = 15) -> list[dict]:
        res = await self._get(
            f"/api/v2/managers/{int(manager_id)}/matches/",
            params={"status": "finished", "limit": min(50, limit)},
            cache_ttl=3600,
            allow_404=True,
        )
        if isinstance(res, dict):
            return res.get("results") or res.get("matches") or res.get("events") or res.get("data") or []
        return res if isinstance(res, list) else []

    async def get_manager_social(self, manager_id: int, media_type: str | None = None) -> list[dict]:
        params = {"type": media_type} if media_type else None
        res = await self._get(f"/api/v2/managers/{int(manager_id)}/social/", params=params, cache_ttl=1800, allow_404=True)
        if isinstance(res, dict):
            return res.get("results") or res.get("items") or res.get("data") or []
        return res if isinstance(res, list) else []

    async def get_event_heatmaps(self, event_id: int) -> list[dict]:
        res = await self._get(f"/api/v2/events/{int(event_id)}/heatmaps/", cache_ttl=3600, allow_404=True)
        if isinstance(res, dict):
            return res.get("heatmaps") or res.get("players") or res.get("results") or res.get("data") or []
        return res if isinstance(res, list) else []

    async def get_event_broadcasts(self, event_id: int, country_code: str | None = "RU") -> list[dict]:
        res = await self._get(
            f"/api/v2/events/{int(event_id)}/broadcasts/",
            params={"country_code": country_code} if country_code else None,
            cache_ttl=3600,
            allow_404=True,
        )
        if isinstance(res, dict):
            return res.get("broadcasts") or res.get("channels") or res.get("results") or res.get("data") or []
        return res if isinstance(res, list) else []

    async def get_event_social(self, event_id: int, media_type: str = "video") -> list[dict]:
        res = await self._get(
            f"/api/v2/events/{int(event_id)}/social/",
            params={"type": media_type},
            cache_ttl=900,
            allow_404=True,
        )
        if isinstance(res, dict):
            return res.get("results") or res.get("items") or res.get("videos") or res.get("data") or []
        return res if isinstance(res, list) else []

    async def get_transfer_routes(self, team_id: int, min_moves: int = 2, limit: int = 15) -> list[dict]:
        res = await self._get(
            "/api/v2/transfers/routes/",
            params={"team_id": int(team_id), "min_moves": min_moves, "limit": min(50, limit)},
            cache_ttl=21600,
            allow_404=True,
        )
        if isinstance(res, dict):
            return res.get("routes") or res.get("results") or res.get("data") or []
        return res if isinstance(res, list) else []

    async def get_referee_detail(self, referee_id: int) -> dict | None:
        res = await self._get(f"/api/v2/referees/{int(referee_id)}/", cache_ttl=86400, allow_404=True)
        return res if isinstance(res, dict) else None

    async def get_venue_detail(self, venue_id: int) -> dict | None:
        res = await self._get(f"/api/v2/venues/{int(venue_id)}/", cache_ttl=86400 * 7, allow_404=True)
        return res if isinstance(res, dict) else None

    async def get_transfer_ledger(
        self,
        team_id: int | None = None,
        league_id: int | None = None,
        date_from: str | None = None,
    ) -> dict | list | None:
        if not team_id and not league_id:
            return None
        params: dict[str, Any] = {}
        if team_id:
            params["team_id"] = int(team_id)
        elif league_id:
            params["league_id"] = int(league_id)
        if date_from:
            params["date_from"] = date_from
        return await self._get("/api/v2/transfers/ledger/", params=params, cache_ttl=3600, allow_404=True)




def parse_bzzoiro_event(raw: dict, leagues_by_id: dict[int, dict] | None = None) -> dict | None:
    """Нормализует объект события Bzzoiro API v2 во внутренний формат TrueLine."""
    if not isinstance(raw, dict):
        return None
    bzz_id = _to_int(raw.get("id") or raw.get("event_id"))
    if not bzz_id:
        return None

    league_obj = raw.get("league") if isinstance(raw.get("league"), dict) else {}
    league_id = _to_int(raw.get("league_id") or league_obj.get("id")) or 0
    lg_meta = (leagues_by_id or {}).get(league_id) or {}
    league_name = str(
        raw.get("league_name")
        or league_obj.get("name")
        or lg_meta.get("name")
        or f"League #{league_id}"
    )
    country = str(
        raw.get("country")
        or league_obj.get("country")
        or lg_meta.get("country")
        or ""
    )

    home_obj = raw.get("home_team") if isinstance(raw.get("home_team"), dict) else {}
    away_obj = raw.get("away_team") if isinstance(raw.get("away_team"), dict) else {}
    home_team_id = _to_int(raw.get("home_team_id") or home_obj.get("id")) or 0
    away_team_id = _to_int(raw.get("away_team_id") or away_obj.get("id")) or 0
    home_team = str(home_obj.get("name") if home_obj else (raw.get("home_team") or "Home"))
    away_team = str(away_obj.get("name") if away_obj else (raw.get("away_team") or "Away"))

    raw_status = str(raw.get("status") or "upcoming").strip().lower()
    if raw_status in ("finished", "ft", "ended", "aet", "pen"):
        status = "FINISHED"
    elif raw_status in ("live", "inprogress", "in_play", "ht", "1h", "2h"):
        status = "LIVE"
    elif raw_status in ("postponed", "cancelled", "abandoned", "suspended"):
        status = "POSTPONED"
    else:
        status = "SCHEDULED"

    kickoff = _parse_iso_dt(raw.get("event_date"))

    ref_obj = raw.get("referee")
    referee = str(ref_obj.get("name") if isinstance(ref_obj, dict) else (ref_obj or ""))
    referee_id = _to_int(raw.get("referee_id") or (ref_obj.get("id") if isinstance(ref_obj, dict) else None))

    weather_raw = raw.get("weather") if isinstance(raw.get("weather"), dict) else {}
    weather_code = _to_int(weather_raw.get("code"))
    weather_info = None
    if weather_raw:
        weather_info = {
            "code": weather_code,
            "description": weather_raw.get("description") or WEATHER_LABELS_RU.get(weather_code or 0, ""),
            "temp_c": _to_float(weather_raw.get("temperature_c") or weather_raw.get("temp_c") or weather_raw.get("temperature")),
        }

    venue_raw = raw.get("venue") if isinstance(raw.get("venue"), dict) else {}
    venue_id_top = _to_int(raw.get("venue_id"))
    venue_info = None
    if venue_raw or venue_id_top:
        venue_info = {
            "id": _to_int(venue_raw.get("id")) or venue_id_top,
            "name": str(venue_raw.get("name") or ""),
            "city": str(venue_raw.get("city") or ""),
            "capacity": _to_int(venue_raw.get("capacity")),
        }

    def _coach_dict(c) -> dict | None:
        if not isinstance(c, dict) or not c.get("name"):
            return None
        return {
            "id": _to_int(c.get("id")),
            "name": str(c.get("name") or ""),
            "tactical_profile": str(c.get("tactical_profile") or ""),
            "preferred_formation": str(c.get("preferred_formation") or ""),
            "pressing_intensity": _to_float(c.get("pressing_intensity")),
            "defensive_line": str(c.get("defensive_line") or ""),
        }

    return {
        "bzz_event_id": bzz_id,
        "external_id": encode_bzzoiro_external_id(bzz_id),
        "provider": "bzzoiro",
        "league_id": league_id,
        "league_name": league_name,
        "country": country,
        "season": _to_int(raw.get("season_year") or kickoff.year) or kickoff.year,
        "season_id": _to_int(raw.get("season_id")),
        "home_team_id": home_team_id,
        "home_team": home_team,
        "away_team_id": away_team_id,
        "away_team": away_team,
        "kickoff_at": kickoff,
        "status": status,
        "referee": referee,
        "referee_id": referee_id,
        "home_goals": _to_int(raw.get("home_score")),
        "away_goals": _to_int(raw.get("away_score")),
        "extra_time_score": raw.get("extra_time_score"),
        "penalty_shootout": raw.get("penalty_shootout"),
        "current_minute": _to_int(raw.get("current_minute")),
        "period": str(raw.get("period") or ""),
        "derby": bool(raw.get("is_local_derby") or raw.get("derby")),
        "neutral_ground": bool(raw.get("is_neutral_ground") or raw.get("neutral_ground")),
        "travel_distance": _to_float(raw.get("travel_distance_km") if raw.get("travel_distance_km") is not None else raw.get("travel_distance")),
        "has_xg": bool(raw.get("has_xg")),
        "previous_leg_event_id": _to_int(raw.get("previous_leg_event_id")),
        "replaced_by": _to_int(raw.get("replaced_by")),
        "round_number": _to_int(raw.get("round_number")),
        "round_name": str(raw.get("round_name") or ""),
        "weather": weather_info,
        "venue": venue_info,
        "home_coach": _coach_dict(raw.get("home_coach")),
        "away_coach": _coach_dict(raw.get("away_coach")),
    }


def parse_bzzoiro_event_odds_payload(payload: dict | None) -> dict[str, dict[str, float]]:
    """Преобразует ответ /api/v2/events/{id}/odds/ в карту рынков TrueLine."""
    if not isinstance(payload, dict):
        return {}
    o = payload.get("odds") if isinstance(payload.get("odds"), dict) else payload
    out: dict[str, dict[str, float]] = {}

    h = _to_float(o.get("home_win"))
    d = _to_float(o.get("draw"))
    a = _to_float(o.get("away_win"))
    if h and d and a and h > 1.01 and d > 1.01 and a > 1.01:
        out["1X2"] = {"HOME": round(h, 3), "DRAW": round(d, 3), "AWAY": round(a, 3)}

    o25 = _to_float(o.get("over_25_goals"))
    u25 = _to_float(o.get("under_25_goals"))
    if o25 and u25 and o25 > 1.01 and u25 > 1.01:
        out["OU_2_5"] = {"OVER": round(o25, 3), "UNDER": round(u25, 3)}

    by = _to_float(o.get("btts_yes"))
    bn = _to_float(o.get("btts_no"))
    if by and bn and by > 1.01 and bn > 1.01:
        out["BTTS"] = {"YES": round(by, 3), "NO": round(bn, 3)}

    return out


def parse_bzzoiro_consensus_odds_rows(rows: list[dict]) -> dict[int, dict]:
    """
    Группирует строки из GET /api/v2/odds/?is_live=false по bzz_event_id:
    возвращает {event_id: {"odds": {...}, "opening": {...}, "closing": {...}, "drop_pct": {...}, "bookmaker_count": int}}.
    """
    mk_map = {
        "1x2": "1X2",
        "over_under_25": "OU_2_5",
        "btts": "BTTS",
        "double_chance": "DC",
        "draw_no_bet": "DNB",
        "total_corners": "CORNERS",
    }
    sel_map = {
        "HOME": "HOME", "DRAW": "DRAW", "AWAY": "AWAY",
        "home": "HOME", "draw": "DRAW", "away": "AWAY",
        "over": "OVER", "under": "UNDER", "OVER": "OVER", "UNDER": "UNDER",
        "yes": "YES", "no": "NO", "YES": "YES", "NO": "NO",
        "1X": "1X", "12": "12", "X2": "X2", "1x": "1X", "x2": "X2",
    }

    by_event: dict[int, dict] = {}
    for r in rows:
        if not isinstance(r, dict):
            continue
        ev_id = _to_int(r.get("event_id") or (r.get("event") or {}).get("id") if isinstance(r.get("event"), dict) else r.get("event_id"))
        if not ev_id:
            continue
        raw_mk = str(r.get("market") or "").strip().lower()
        mk = mk_map.get(raw_mk)
        sel = sel_map.get(str(r.get("outcome") or "").strip())
        if not mk or not sel:
            continue
        if mk == "CORNERS":
            line_val = _to_float(r.get("line"))
            if line_val is not None and abs(line_val - 9.5) > 0.05:
                continue
            mk = "CORNERS_95"

        cur = _to_float(r.get("decimal_odds"))
        opn = _to_float(r.get("opening_decimal_odds"))
        cls = _to_float(r.get("closing_decimal_odds"))
        bcnt = _to_int(r.get("bookmaker_count")) or 0

        entry = by_event.setdefault(ev_id, {
            "odds": {},
            "opening": {},
            "closing": {},
            "drop_pct": {},
            "movement": {},
            "bookmaker_count": 0,
        })
        if bcnt > entry["bookmaker_count"]:
            entry["bookmaker_count"] = bcnt

        if cur and cur > 1.01:
            entry["odds"].setdefault(mk, {})[sel] = round(cur, 3)
        if opn and opn > 1.01:
            entry["opening"].setdefault(mk, {})[sel] = round(opn, 3)
        if cls and cls > 1.01:
            entry["closing"].setdefault(mk, {})[sel] = round(cls, 3)
        if opn and cur and opn > 1.01:
            entry["drop_pct"][f"{mk}:{sel}"] = round(((opn - cur) / opn) * 100.0, 2)
        if r.get("movement"):
            entry["movement"][f"{mk}:{sel}"] = str(r.get("movement"))

    # Оставляем только полные рынки (>= 2 исходов)
    for ev_id, entry in by_event.items():
        entry["odds"] = {mk: sels for mk, sels in entry["odds"].items() if len(sels) >= 2}
        entry["closing"] = {mk: sels for mk, sels in entry["closing"].items() if len(sels) >= 2}
    return by_event


def parse_bzzoiro_form_to_split(form_payload: dict | None, is_home: bool) -> dict:
    """
    Конвертирует ответ /api/v2/teams/{id}/form/ в формат сплитов TrueLine.
    В Bzzoiro строка form идёт от НОВОГО матча к СТАРОМУ — переворачиваем её слева направо
    (самый правый квадратик — последний матч), чтобы совпадало с нашим UI.
    """
    if not isinstance(form_payload, dict):
        return {}
    ov = form_payload.get("overall") if isinstance(form_payload.get("overall"), dict) else {}
    venue_blk = form_payload.get("home" if is_home else "away")
    if not isinstance(venue_blk, dict):
        venue_blk = {}
    vs_str = form_payload.get("vs_stronger") if isinstance(form_payload.get("vs_stronger"), dict) else {}
    vs_wk = form_payload.get("vs_weaker") if isinstance(form_payload.get("vs_weaker"), dict) else {}

    def _to_form5(s: str | None) -> list[str]:
        if not s:
            return []
        # Bzzoiro: most recent first -> take first 5, then reverse so rightmost is most recent
        chars = [c for c in str(s).upper() if c in ("W", "D", "L")][:5]
        return list(reversed(chars))

    m_all = _to_int(ov.get("matches")) or 0
    m_v = _to_int(venue_blk.get("matches")) or 0
    gf_all = round((_to_float(ov.get("goals_for")) or 0.0) / m_all, 2) if m_all > 0 else None
    ga_all = round((_to_float(ov.get("goals_against")) or 0.0) / m_all, 2) if m_all > 0 else None
    gf_v = round((_to_float(venue_blk.get("goals_for")) or 0.0) / m_v, 2) if m_v > 0 else None
    ga_v = round((_to_float(venue_blk.get("goals_against")) or 0.0) / m_v, 2) if m_v > 0 else None

    ppg_all = _to_float(ov.get("points_per_match"))
    ppg_v = _to_float(venue_blk.get("points_per_match"))

    f5 = _to_form5(ov.get("form"))
    fv5 = _to_form5(venue_blk.get("form"))

    streaks: list[str] = []
    if f5:
        w_run = 0
        for c in reversed(f5):
            if c == "W":
                w_run += 1
            else:
                break
        if w_run >= 3:
            streaks.append(f"{w_run} побед подряд")
        l_run = 0
        for c in reversed(f5):
            if c == "L":
                l_run += 1
            else:
                break
        if l_run >= 3:
            streaks.append(f"{l_run} пораж. подряд")
        u_run = 0
        for c in reversed(f5):
            if c in ("W", "D"):
                u_run += 1
            else:
                break
        if w_run < 3 and u_run >= 4:
            streaks.append(f"{u_run} без поражений")

    res = {
        "matches_all": m_all,
        "ppg_all": round(ppg_all, 2) if ppg_all is not None else None,
        "gf_all": gf_all,
        "ga_all": ga_all,
        "form5": f5,
        "streaks": streaks,
        "vs_stronger_ppg": _to_float(vs_str.get("points_per_match")),
        "vs_stronger_matches": _to_int(vs_str.get("matches")) or 0,
        "vs_weaker_ppg": _to_float(vs_wk.get("points_per_match")),
        "vs_weaker_matches": _to_int(vs_wk.get("matches")) or 0,
    }
    if is_home:
        res.update({
            "matches_home": m_v,
            "ppg_home": round(ppg_v, 2) if ppg_v is not None else None,
            "gf_home": gf_v,
            "ga_home": ga_v,
            "form_home5": fv5,
        })
    else:
        res.update({
            "matches_away": m_v,
            "ppg_away": round(ppg_v, 2) if ppg_v is not None else None,
            "gf_away": gf_v,
            "ga_away": ga_v,
            "form_away5": fv5,
        })
    return res


def compute_injury_impact(
    squad_rows: list[dict] | None,
    team_name: str = "",
) -> dict:
    """
    Рассчитывает консервативный математический штраф за травмы и дисквалификации игроков основы
    из /api/v2/teams/{id}/squad/?played_within_days=90.
    Возвращает {"att_mult": 0.88..1.0, "def_mult": 1.0..1.08, "missing_count": int, "missing_share_pct": float, "injuries": [...]}.
    """
    if not squad_rows:
        return {"att_mult": 1.0, "def_mult": 1.0, "missing_count": 0, "missing_share_pct": 0.0, "injuries": []}

    total_weight = 0.0
    missing_weight = 0.0
    missing_att_w = 0.0
    missing_def_w = 0.0
    injuries: list[dict] = []

    for p in squad_rows:
        if not isinstance(p, dict):
            continue
        mv = _to_float(p.get("market_value_eur")) or 0.0
        apps = _to_int(p.get("apps_365d")) or 0
        # Вес игрока: стоимость (если есть) или базовый вес по сыгранным матчам
        w = (mv / 1_000_000.0) if mv > 0 else max(1.0, min(10.0, apps * 0.4))
        total_weight += w

        avail = str(p.get("availability") or "available").strip().lower()
        if avail in ("injured", "suspended", "doubtful"):
            severity = 1.0 if avail in ("injured", "suspended") else 0.45
            eff_w = w * severity
            missing_weight += eff_w
            pos = str(p.get("position") or "").upper()
            if pos in ("F", "M"):
                missing_att_w += eff_w
            elif pos in ("G", "D"):
                missing_def_w += eff_w
            else:
                missing_att_w += eff_w * 0.5
                missing_def_w += eff_w * 0.5

            reason_txt = str(p.get("injury_type") or avail)
            ret_dt = p.get("injury_expected_return")
            if ret_dt:
                reason_txt += f" (до {ret_dt})"
            injuries.append({
                "player": str(p.get("name") or p.get("player_name") or "Игрок"),
                "player_id": _to_int(p.get("id") or p.get("player_id")),
                "team": team_name,
                "position": pos,
                "status": avail,
                "reason": reason_txt,
                "market_value_eur": mv if mv > 0 else None,
            })

    if total_weight <= 0 or not injuries:
        return {"att_mult": 1.0, "def_mult": 1.0, "missing_count": 0, "missing_share_pct": 0.0, "injuries": []}

    share = min(0.5, missing_weight / total_weight)
    att_share = min(0.4, missing_att_w / total_weight)
    def_share = min(0.4, missing_def_w / total_weight)

    # Консервативные границы: атака падает макс. на 12%, пропускаемость растёт макс. на 8%
    att_mult = round(max(0.88, 1.0 - 0.35 * att_share - 0.12 * share), 4)
    def_mult = round(min(1.08, 1.0 + 0.25 * def_share + 0.08 * share), 4)

    return {
        "att_mult": att_mult,
        "def_mult": def_mult,
        "missing_count": len(injuries),
        "missing_share_pct": round(share * 100.0, 1),
        "injuries": injuries[:12],
    }


def extract_team_motivation(projections_payload: dict | None, team_id: int) -> dict | None:
    """Извлекает вероятности титула, еврокубков и вылета команды из /leagues/{id}/projections/."""
    if not isinstance(projections_payload, dict) or not projections_payload.get("available"):
        return None
    zones_legend = {str(z.get("key")): z for z in (projections_payload.get("zones") or []) if isinstance(z, dict)}
    for t in (projections_payload.get("teams") or []):
        if _to_int(t.get("team_id")) == int(team_id):
            z_probs = t.get("zones") or {}
            rel_prob = 0.0
            qual_prob = 0.0
            for zk, zp in z_probs.items():
                zmeta = zones_legend.get(str(zk)) or {}
                ztype = str(zmeta.get("type") or "")
                pval = _to_float(zp) or 0.0
                if ztype == "relegation":
                    rel_prob = max(rel_prob, pval)
                elif ztype in ("qualification", "promotion"):
                    qual_prob = max(qual_prob, pval)
            return {
                "exp_position": _to_float(t.get("exp_position")),
                "exp_points": _to_float(t.get("exp_points")),
                "title_pct": round((_to_float(t.get("p_first")) or 0.0) * 100.0, 1),
                "qual_pct": round(qual_prob * 100.0, 1),
                "relegation_pct": round(rel_prob * 100.0, 1),
                "remaining": _to_int(t.get("remaining")),
            }
    return None


def clean_shotmap(raw_shots: list[dict] | None) -> list[dict]:
    """
    Очищает карту ударов строго по правилам документации Bzzoiro API v2:
    - Исключает удары послематчевой серии пенальти (sit == "shootout").
    - Дедуплицирует повторные строки (одинаковые сторона, минута и player_id).
    - Нормализует координаты pos (0-100 x 0-100), тип удара, xG и xg_estimated.
    """
    if not isinstance(raw_shots, list):
        return []
    seen: set[tuple] = set()
    cleaned: list[dict] = []

    for s in raw_shots:
        if not isinstance(s, dict):
            continue
        sit = str(s.get("sit") or s.get("situation") or "").strip().lower()
        if sit == "shootout":
            continue

        is_home = bool(s.get("home")) if s.get("home") is not None else (str(s.get("team") or "").lower() == "home")
        minute = _to_float(s.get("min") if s.get("min") is not None else s.get("minute"))
        pid = _to_int(s.get("player_id") or (s.get("player") or {}).get("id") if isinstance(s.get("player"), dict) else s.get("player_id"))

        # Дедупликация дублей (side, minute, player_id)
        if pid is not None and minute is not None:
            sig = (is_home, int(minute), pid)
            if sig in seen:
                continue
            seen.add(sig)

        pos = s.get("pos") if isinstance(s.get("pos"), dict) else {}
        x = _to_float(pos.get("x") if pos else s.get("x"))
        y = _to_float(pos.get("y") if pos else s.get("y"))
        if x is None or y is None:
            continue

        # Гарантируем попадание в 0..100
        x = max(0.0, min(100.0, x))
        y = max(0.0, min(100.0, y))
        shot_type = str(s.get("type") or s.get("shot_type") or "miss").strip().lower()
        xg_val = _to_float(s.get("xg"))
        xgot_val = _to_float(s.get("xgot"))
        p_name = str(
            s.get("player_name")
            or ((s.get("player") or {}).get("name") if isinstance(s.get("player"), dict) else "")
            or ""
        )

        cleaned.append({
            "player_id": pid,
            "player_name": p_name,
            "home": is_home,
            "min": int(minute) if minute is not None else 0,
            "type": shot_type,  # goal | save | miss | block | post
            "sit": sit,
            "body": str(s.get("body") or ""),
            "x": round(x, 1),
            "y": round(y, 1),
            "xg": round(xg_val, 3) if xg_val is not None else None,
            "xgot": round(xgot_val, 3) if xgot_val is not None else None,
            "xg_estimated": s.get("xg_estimated"),
        })

    cleaned.sort(key=lambda r: (r["min"], 0 if r["type"] == "goal" else 1))
    return cleaned


def normalize_momentum(raw_momentum: list[dict] | None) -> dict:
    """
    Нормализует график давления (Momentum):
    в Bzzoiro значения v не имеют жёсткой шкалы (бывают от -215 до +315),
    поэтому рассчитываем max_abs отдельно для каждого матча.
    """
    if not isinstance(raw_momentum, list) or not raw_momentum:
        return {"max_abs": 100.0, "points": []}
    pts: list[dict] = []
    max_abs = 40.0
    for item in raw_momentum:
        if not isinstance(item, dict):
            continue
        m = _to_float(item.get("m") if item.get("m") is not None else item.get("minute"))
        v = _to_float(item.get("v") if item.get("v") is not None else item.get("value"))
        if m is None or v is None:
            continue
        max_abs = max(max_abs, abs(v))
        pts.append({"m": m, "v": round(v, 1)})
    pts.sort(key=lambda p: p["m"])
    return {"max_abs": round(max_abs, 1), "points": pts}


def normalize_player_stats_rows(raw_rows: list[dict] | None, home_team_id: int = 0, away_team_id: int = 0) -> dict:
    """
    Фильтрует игроков по minutes_played > 0 (исключая невышедших запасных с нулями)
    и группирует по командам с BSD Rating и расшифровкой категорий.
    """
    home_list: list[dict] = []
    away_list: list[dict] = []
    other_list: list[dict] = []

    for r in (raw_rows or []):
        if not isinstance(r, dict):
            continue
        mins = _to_int(r.get("minutes_played")) or 0
        if mins <= 0:
            continue

        p_obj = r.get("player") if isinstance(r.get("player"), dict) else {}
        pid = _to_int(r.get("player_id") or p_obj.get("id"))
        tid = _to_int(r.get("team_id") or (r.get("team") or {}).get("id") if isinstance(r.get("team"), dict) else r.get("team_id")) or 0
        name = str(r.get("player_name") or p_obj.get("name") or r.get("name") or f"Player #{pid or '?'}")
        pos = str(r.get("position") or r.get("specific_position") or p_obj.get("position") or "")
        bsd = _to_float(r.get("bsd_rating"))
        rat = _to_float(r.get("rating"))
        bd = r.get("bsd_rating_breakdown") if isinstance(r.get("bsd_rating_breakdown"), dict) else None

        row = {
            "player_id": pid,
            "photo": bzzoiro_img_url("player", pid, transparent=True, sor=True),
            "name": name,
            "team_id": tid,
            "position": pos,
            "minutes": mins,
            "bsd_rating": round(bsd, 2) if bsd is not None else None,
            "rating": round(rat, 2) if rat is not None else None,
            "breakdown": bd,
            "goals": _to_int(r.get("goals")) or 0,
            "assists": _to_int(r.get("assists") or r.get("goal_assist")) or 0,
            "shots": _to_int(r.get("total_shots") or r.get("shots")) or 0,
            "xg": round(_to_float(r.get("expected_goals") or r.get("xg")) or 0.0, 2),
            "xa": round(_to_float(r.get("expected_assists") or r.get("xa")) or 0.0, 2),
            "key_passes": _to_int(r.get("key_passes") or r.get("key_pass")) or 0,
            "market_value_eur": _to_int(r.get("market_value_eur")),
        }

        if home_team_id and tid == home_team_id:
            home_list.append(row)
        elif away_team_id and tid == away_team_id:
            away_list.append(row)
        elif r.get("is_home") is True or str(r.get("side") or "").lower() == "home":
            home_list.append(row)
        elif r.get("is_home") is False or str(r.get("side") or "").lower() == "away":
            away_list.append(row)
        else:
            other_list.append(row)

    sort_key = lambda x: (x["bsd_rating"] if x["bsd_rating"] is not None else (x["rating"] or 0.0), x["minutes"])
    home_list.sort(key=sort_key, reverse=True)
    away_list.sort(key=sort_key, reverse=True)
    other_list.sort(key=sort_key, reverse=True)
    return {"home": home_list, "away": away_list, "other": other_list}


def _parse_form_field_to_list(form_val) -> list[str]:
    """Нормализует поле form из таблицы (строка 'WWDLW' или список ['W','D',...]) в последние 5 матчей."""
    if isinstance(form_val, list):
        chars = [str(c).upper()[:1] for c in form_val if str(c).upper()[:1] in ("W", "D", "L")]
        return chars[-5:]
    if isinstance(form_val, str) and form_val.strip():
        chars = [c for c in form_val.strip().upper() if c in ("W", "D", "L")]
        return chars[-5:]
    return []


def parse_standings_to_team_form(standings_payload: dict | None) -> dict[int, dict]:
    """
    Извлекает сводку (ppg_all, matches_all, gf_all, ga_all, form5, position, points) для всех клубов лиги
    из одного вызова /api/v2/leagues/{id}/standings/, чтобы заполнять PPG и Форму во всём Скринере без лишних запросов.
    """
    if not isinstance(standings_payload, dict):
        return {}

    tables_rows: list[dict] = []
    if isinstance(standings_payload.get("standings"), list):
        tables_rows.extend(standings_payload["standings"])
    elif isinstance(standings_payload.get("results"), list):
        tables_rows.extend(standings_payload["results"])
    if isinstance(standings_payload.get("groups"), list):
        for g in standings_payload["groups"]:
            if isinstance(g, dict):
                tables_rows.extend(g.get("standings") or g.get("rows") or g.get("teams") or [])

    out: dict[int, dict] = {}
    for row in tables_rows:
        if not isinstance(row, dict):
            continue
        t_obj = row.get("team") if isinstance(row.get("team"), dict) else {}
        tid = _to_int(row.get("team_id") or t_obj.get("id"))
        if not tid:
            continue
        played = _to_int(row.get("played") or row.get("matches")) or 0
        pts = _to_int(row.get("points") if row.get("points") is not None else row.get("pts")) or 0
        gf = _to_int(row.get("goals_for") if row.get("goals_for") is not None else row.get("gf"))
        ga = _to_int(row.get("goals_against") if row.get("goals_against") is not None else row.get("ga"))
        ppg = round(pts / played, 2) if played > 0 else None
        f5 = _parse_form_field_to_list(row.get("form") or row.get("recent_form"))
        out[tid] = {
            "position": _to_int(row.get("position") or row.get("rank")),
            "points": pts,
            "matches_all": played,
            "ppg_all": ppg,
            "gf_all": round(gf / played, 2) if (played > 0 and gf is not None) else None,
            "ga_all": round(ga / played, 2) if (played > 0 and ga is not None) else None,
            "form5": f5,
            "streaks": [],
        }
    return out


def normalize_standings_payload(standings_payload: dict | None) -> dict:
    """
    Унифицирует ответ /api/v2/leagues/{id}/standings/ для как плоской таблицы, так и группового турнира.
    Добавляет логотипы команд и сохраняет зоны квалификации/вылета и флаг live.
    """
    if not isinstance(standings_payload, dict):
        return {"is_grouped": False, "tables": [], "zones": []}

    def _norm_row(r: dict) -> dict:
        t_obj = r.get("team") if isinstance(r.get("team"), dict) else {}
        tid = _to_int(r.get("team_id") or t_obj.get("id")) or 0
        tname = str(r.get("team_name") or t_obj.get("name") or r.get("name") or f"Team #{tid}")
        played = _to_int(r.get("played") or r.get("matches")) or 0
        won = _to_int(r.get("won") if r.get("won") is not None else r.get("wins")) or 0
        drawn = _to_int(r.get("drawn") if r.get("drawn") is not None else r.get("draws")) or 0
        lost = _to_int(r.get("lost") if r.get("lost") is not None else r.get("losses")) or 0
        gf = _to_int(r.get("goals_for") if r.get("goals_for") is not None else r.get("gf")) or 0
        ga = _to_int(r.get("goals_against") if r.get("goals_against") is not None else r.get("ga")) or 0
        gd = _to_int(r.get("goal_diff") if r.get("goal_diff") is not None else r.get("gd"))
        if gd is None:
            gd = gf - ga
        pts = _to_int(r.get("points") if r.get("points") is not None else r.get("pts")) or 0
        zone = r.get("zone") if isinstance(r.get("zone"), dict) else None
        return {
            "position": _to_int(r.get("position") or r.get("rank")) or 0,
            "team_id": tid,
            "team_name": tname,
            "logo": bzzoiro_img_url("team", tid),
            "played": played,
            "won": won,
            "drawn": drawn,
            "lost": lost,
            "gf": gf,
            "ga": ga,
            "gd": gd,
            "points": pts,
            "ppg": round(pts / played, 2) if played > 0 else 0.0,
            "form": _parse_form_field_to_list(r.get("form") or r.get("recent_form")),
            "live": bool(r.get("live")),
            "zone": zone,
        }

    groups = standings_payload.get("groups")
    if isinstance(groups, list) and groups:
        zones_map = standings_payload.get("zones") if isinstance(standings_payload.get("zones"), dict) else {}
        tables = []
        for g in groups:
            if not isinstance(g, dict):
                continue
            gname = str(g.get("name") or g.get("group_name") or "Группа")
            grows = [_norm_row(x) for x in (g.get("standings") or g.get("rows") or []) if isinstance(x, dict)]
            tables.append({
                "name": gname,
                "rows": grows,
                "zones": zones_map.get(gname) or g.get("zones") or [],
            })
        return {"is_grouped": True, "tables": tables, "zones": []}

    raw_rows = standings_payload.get("standings") or standings_payload.get("results") or []
    rows = [_norm_row(x) for x in raw_rows if isinstance(x, dict)]
    zones = standings_payload.get("zones") if isinstance(standings_payload.get("zones"), list) else []
    return {
        "is_grouped": False,
        "tables": [{"name": "", "rows": rows, "zones": zones}] if rows else [],
        "zones": zones,
    }


def build_split_from_team_fixtures(team_id: int, raw_fixtures: list[dict] | None, is_home: bool) -> dict:
    """
    Строит многолетнюю статистику команды (PPG, голы, ОЗ%, ТБ 2.5%, форма, серии) по её
    завершённым матчам из /api/v2/teams/{id}/fixtures/?status=finished (включая прошлые сезоны).
    """
    if not raw_fixtures or not team_id:
        return {}
    tid = int(team_id)
    parsed = [p for raw in raw_fixtures if (p := parse_bzzoiro_event(raw))]
    finished = [
        p for p in parsed
        if p["home_goals"] is not None and p["away_goals"] is not None
        and (p["home_team_id"] == tid or p["away_team_id"] == tid)
    ]
    if not finished:
        return {}
    # Дедупликация по external_id и сортировка от старых к новым
    by_id: dict[int, dict] = {p["external_id"]: p for p in finished}
    ordered = sorted(by_id.values(), key=lambda x: x["kickoff_at"])

    recs_all: list[dict] = []
    recs_h: list[dict] = []
    recs_a: list[dict] = []
    years: set[int] = set()

    for p in ordered:
        hg = int(p["home_goals"])
        ag = int(p["away_goals"])
        years.add(int(p["kickoff_at"].year))
        if p["home_team_id"] == tid:
            rec = {
                "gf": hg, "ga": ag,
                "pts": 3 if hg > ag else (1 if hg == ag else 0),
                "res": "W" if hg > ag else ("D" if hg == ag else "L"),
                "btts": hg >= 1 and ag >= 1,
                "over25": (hg + ag) >= 3,
            }
            recs_all.append(rec)
            recs_h.append(rec)
        else:
            rec = {
                "gf": ag, "ga": hg,
                "pts": 3 if ag > hg else (1 if ag == hg else 0),
                "res": "W" if ag > hg else ("D" if ag == hg else "L"),
                "btts": hg >= 1 and ag >= 1,
                "over25": (hg + ag) >= 3,
            }
            recs_all.append(rec)
            recs_a.append(rec)

    def _agg(recs: list[dict]):
        n = len(recs)
        if n == 0:
            return None, None, None, None, None
        return (
            round(sum(r["pts"] for r in recs) / n, 2),
            round(sum(r["gf"] for r in recs) / n, 2),
            round(sum(r["ga"] for r in recs) / n, 2),
            round((sum(1 for r in recs if r["btts"]) / n) * 100.0, 1),
            round((sum(1 for r in recs if r["over25"]) / n) * 100.0, 1),
        )

    ppg_all, gf_all, ga_all, btts_all, o25_all = _agg(recs_all)
    ppg_h, gf_h, ga_h, btts_h, o25_h = _agg(recs_h)
    ppg_a, gf_a, ga_a, btts_a, o25_a = _agg(recs_a)

    f5 = [r["res"] for r in recs_all[-5:]]
    streaks: list[str] = []
    w_run = 0
    for r in reversed(recs_all):
        if r["res"] == "W":
            w_run += 1
        else:
            break
    if w_run >= 3:
        streaks.append(f"{w_run} побед подряд")
    l_run = 0
    for r in reversed(recs_all):
        if r["res"] == "L":
            l_run += 1
        else:
            break
    if l_run >= 3:
        streaks.append(f"{l_run} пораж. подряд")

    out = {
        "matches_all": len(recs_all),
        "ppg_all": ppg_all,
        "gf_all": gf_all,
        "ga_all": ga_all,
        "btts_all": btts_all,
        "over25_all": o25_all,
        "form5": f5,
        "streaks": streaks,
        "history_years": sorted(years),
    }
    if is_home:
        out.update({
            "matches_home": len(recs_h),
            "ppg_home": ppg_h,
            "gf_home": gf_h,
            "ga_home": ga_h,
            "btts_home": btts_h,
            "over25_home": o25_h,
            "form_home5": [r["res"] for r in recs_h[-5:]],
        })
    else:
        out.update({
            "matches_away": len(recs_a),
            "ppg_away": ppg_a,
            "gf_away": gf_a,
            "ga_away": ga_a,
            "btts_away": btts_a,
            "over25_away": o25_a,
            "form_away5": [r["res"] for r in recs_a[-5:]],
        })
    return out


def aggregate_player_match_log(raw_logs: list[dict] | None) -> dict:
    """Агрегирует поматчевую статистику игрока в сводку и чистый журнал матчей с BSD Rating."""
    played_rows: list[dict] = []
    tot_mins = 0
    tot_goals = 0
    tot_assists = 0
    tot_shots = 0
    tot_xg = 0.0
    tot_xa = 0.0
    bsd_vals: list[float] = []
    rat_vals: list[float] = []

    for r in (raw_logs or []):
        if not isinstance(r, dict):
            continue
        mins = _to_int(r.get("minutes_played") if r.get("minutes_played") is not None else r.get("minutes")) or 0
        if mins <= 0:
            continue
        g = _to_int(r.get("goals")) or 0
        a = _to_int(r.get("assists") or r.get("goal_assist")) or 0
        sh = _to_int(r.get("total_shots") or r.get("shots")) or 0
        xg = _to_float(r.get("expected_goals") or r.get("xg")) or 0.0
        xa = _to_float(r.get("expected_assists") or r.get("xa")) or 0.0
        bsd = _to_float(r.get("bsd_rating"))
        rat = _to_float(r.get("rating"))

        tot_mins += mins
        tot_goals += g
        tot_assists += a
        tot_shots += sh
        tot_xg += xg
        tot_xa += xa
        if bsd is not None:
            bsd_vals.append(bsd)
        if rat is not None:
            rat_vals.append(rat)

        ev = r.get("event") if isinstance(r.get("event"), dict) else {}
        ev_id = _to_int(r.get("event_id") or ev.get("id"))
        dt_str = str(r.get("event_date") or ev.get("event_date") or r.get("date") or "")[:10]
        match_lbl = str(
            r.get("match_label")
            or (f"{ev.get('home_team', '')} — {ev.get('away_team', '')}" if ev.get("home_team") else "")
            or r.get("opponent")
            or f"Матч #{ev_id or '?'}"
        )
        played_rows.append({
            "event_id": ev_id,
            "date": dt_str,
            "match_label": match_lbl,
            "minutes": mins,
            "goals": g,
            "assists": a,
            "shots": sh,
            "xg": round(xg, 2),
            "xa": round(xa, 2),
            "bsd_rating": round(bsd, 2) if bsd is not None else None,
            "rating": round(rat, 2) if rat is not None else None,
            "breakdown": r.get("bsd_rating_breakdown") if isinstance(r.get("bsd_rating_breakdown"), dict) else None,
        })

    return {
        "totals": {
            "matches": len(played_rows),
            "minutes": tot_mins,
            "goals": tot_goals,
            "assists": tot_assists,
            "shots": tot_shots,
            "xg": round(tot_xg, 2),
            "xa": round(tot_xa, 2),
            "avg_bsd_rating": round(sum(bsd_vals) / len(bsd_vals), 2) if bsd_vals else None,
            "avg_rating": round(sum(rat_vals) / len(rat_vals), 2) if rat_vals else None,
        },
        "matches": played_rows[:20],
    }


def compute_fatigue_index(
    finished_fixtures: list[dict] | None,
    kickoff_utc: datetime,
    travel_distance_km: float | None = None,
) -> dict | None:
    """
    Индекс усталости и плотности календаря перед матчем:
    - days_rest: дней отдыха после последнего сыгранного матча
    - matches_14d: количество матчей за последние 14 дней
    - travel_km: дистанция выездного перелёта
    - fatigue_score: 0..100 (0 — свежая, 60+ — усталость, 80+ — перегруз)
    - xg_mult: консервативный коэффициент для ожидаемых голов (0.93..1.02)
    """
    if not finished_fixtures:
        return None
    ko = kickoff_utc if kickoff_utc.tzinfo else kickoff_utc.replace(tzinfo=timezone.utc)
    ko = ko.astimezone(timezone.utc)

    past_dates: list[datetime] = []
    for raw in finished_fixtures:
        dt = _parse_iso_dt(raw.get("event_date") or raw.get("kickoff_at"))
        if dt < ko - timedelta(hours=2):
            past_dates.append(dt)
    if not past_dates:
        return None

    past_dates.sort(reverse=True)
    last_dt = past_dates[0]
    days_rest = round(max(0.0, (ko - last_dt).total_seconds() / 86400.0), 1)
    cutoff_14 = ko - timedelta(days=14)
    matches_14d = sum(1 for d in past_dates if d >= cutoff_14)
    travel = round(float(travel_distance_km), 0) if travel_distance_km is not None else 0.0

    score = 20
    if days_rest <= 2.7:
        score += 42
    elif days_rest <= 3.7:
        score += 24
    elif days_rest <= 4.7:
        score += 10
    elif days_rest >= 7.5:
        score -= 10

    if matches_14d >= 5:
        score += 28
    elif matches_14d == 4:
        score += 16
    elif matches_14d == 3:
        score += 6

    if travel >= 2500:
        score += 15
    elif travel >= 1200:
        score += 8

    score = max(0, min(100, int(score)))
    if score >= 75:
        label = "Перегруз"
        xg_mult = 0.935
    elif score >= 55:
        label = "Усталость"
        xg_mult = 0.965
    elif score <= 20:
        label = "Свежая"
        xg_mult = 1.015
    else:
        label = "Норма"
        xg_mult = 1.0

    return {
        "days_rest": days_rest,
        "matches_14d": matches_14d,
        "travel_km": int(travel) if travel > 0 else None,
        "score": score,
        "label": label,
        "xg_mult": xg_mult,
    }


def analyze_two_legged_tie(
    prev_leg_raw: dict | None,
    home_team_id: int,
    away_team_id: int,
) -> dict | None:
    """
    Анализирует контекст ответного матча двухматчевой серии (previous_leg_event_id):
    если одна команда ведёт 3+ мяча по сумме, растёт риск ротации; если проигрывает 2+, вынуждена раскрываться.
    """
    if not isinstance(prev_leg_raw, dict):
        return None
    p = parse_bzzoiro_event(prev_leg_raw)
    if not p or p["home_goals"] is None or p["away_goals"] is None:
        return None

    # Определяем, сколько забили нынешние хозяева и гости в первом матче
    if p["home_team_id"] == away_team_id and p["away_team_id"] == home_team_id:
        h_leg1 = int(p["away_goals"])
        a_leg1 = int(p["home_goals"])
    elif p["home_team_id"] == home_team_id and p["away_team_id"] == away_team_id:
        h_leg1 = int(p["home_goals"])
        a_leg1 = int(p["away_goals"])
    else:
        return None

    agg_home_diff = h_leg1 - a_leg1  # >0 значит нынешние хозяева ведут после 1-го матча
    home_mult = 1.0
    away_mult = 1.0
    note = f"Ответный матч (1-я игра: {p['home_team']} {p['home_goals']}:{p['away_goals']} {p['away_team']})"

    if agg_home_diff <= -2:
        # Хозяевам нужно отыгрывать >=2 гола -> идут вперёд, раскрывают зоны
        home_mult = 1.07
        away_mult = 1.06
        note += " · Хозяева отыгрываются (+темп и открытый футбол)"
    elif agg_home_diff >= 3:
        # Хозяева уже решили исход (запас >=3 гола) -> риск ротации и спокойный темп
        home_mult = 0.94
        away_mult = 0.96
        note += " · Комфортный запас хозяев (риск ротации)"
    elif agg_home_diff >= 2:
        # Гостям нужно раскрываться
        home_mult = 1.05
        away_mult = 1.06
        note += " · Гости отыгрываются (открытые зоны)"

    return {
        "prev_event_id": p["bzz_event_id"],
        "first_leg_score": f"{p['home_goals']}:{p['away_goals']}",
        "first_leg_label": f"{p['home_team']} {p['home_goals']}:{p['away_goals']} {p['away_team']}",
        "agg_home_diff": agg_home_diff,
        "home_mult": home_mult,
        "away_mult": away_mult,
        "note": note,
    }


def summarize_referee_profile(ref_raw: dict | None) -> dict | None:
    """Формирует компактный профиль судьи (жёлтые/красные/фолы/пенальти за матч и флаг строгости)."""
    if not isinstance(ref_raw, dict):
        return None
    rid = _to_int(ref_raw.get("id") or ref_raw.get("referee_id"))
    name = str(ref_raw.get("name") or "").strip()
    if not name:
        return None
    avg_y = _to_float(ref_raw.get("avg_yellow_cards") or ref_raw.get("yellow_cards_per_match"))
    avg_r = _to_float(ref_raw.get("avg_red_cards") or ref_raw.get("red_cards_per_match"))
    avg_f = _to_float(ref_raw.get("avg_fouls") or ref_raw.get("fouls_per_match"))
    avg_p = _to_float(ref_raw.get("avg_penalties") or ref_raw.get("penalties_per_match"))
    matches = _to_int(ref_raw.get("matches_total") or ref_raw.get("matches")) or 0
    is_strict = bool((avg_y is not None and avg_y >= 4.7) or (avg_r is not None and avg_r >= 0.25))
    return {
        "id": rid,
        "name": name,
        "photo": bzzoiro_img_url("referee", rid, transparent=False),
        "nationality": str(ref_raw.get("nationality") or ref_raw.get("nationality_code") or ""),
        "matches": matches,
        "avg_yellow": round(avg_y, 2) if avg_y is not None else None,
        "avg_red": round(avg_r, 2) if avg_r is not None else None,
        "avg_fouls": round(avg_f, 1) if avg_f is not None else None,
        "avg_penalties": round(avg_p, 2) if avg_p is not None else None,
        "is_strict": is_strict,
    }


def compute_confirmed_lineup_delta(
    lineups_payload: dict | None,
    squad_rows: list[dict] | None,
    side_key: str,
    team_name: str = "",
) -> dict | None:
    """
    Сверяет официальный стартовый состав (lineup_status == 'confirmed') с топ-игроками основы клуба.
    Выявляет ключевых звёзд/бомбардиров, оставшихся вне старта (на скамейке или вне заявки),
    и возвращает обновлённый штраф (att_mult, def_mult, missing_stars).
    """
    if not isinstance(lineups_payload, dict) or lineups_payload.get("lineup_status") != "confirmed":
        return None
    lu = lineups_payload.get("lineups")
    if not isinstance(lu, dict) or not isinstance(lu.get(side_key), dict):
        return None
    side = lu[side_key]
    starters = side.get("startXI") or side.get("starting_xi") or side.get("starters") or side.get("players") or []
    if len(starters) < 9 or not squad_rows:
        return None

    starter_ids: set[int] = set()
    starter_names: set[str] = set()
    for pl in starters:
        if not isinstance(pl, dict):
            continue
        pid = _to_int(pl.get("player_id") or pl.get("id") or (pl.get("player") or {}).get("id") if isinstance(pl.get("player"), dict) else pl.get("player_id"))
        if pid:
            starter_ids.add(pid)
        nm = str(pl.get("name") or pl.get("player_name") or (pl.get("player") or {}).get("name") if isinstance(pl.get("player"), dict) else "").strip().lower()
        if nm:
            starter_names.add(nm)

    # Берём 11 самых ценных / часто играющих игроков основы
    ranked = sorted(
        [p for p in squad_rows if isinstance(p, dict)],
        key=lambda p: ((_to_float(p.get("market_value_eur")) or 0.0), (_to_int(p.get("apps_365d")) or 0)),
        reverse=True,
    )[:11]
    if not ranked:
        return None

    total_w = 0.0
    missing_w = 0.0
    missing_att = 0.0
    missing_def = 0.0
    missing_stars: list[str] = []

    for p in ranked:
        pid = _to_int(p.get("id") or p.get("player_id"))
        nm = str(p.get("name") or p.get("player_name") or "").strip()
        mv = _to_float(p.get("market_value_eur")) or 0.0
        w = (mv / 1_000_000.0) if mv > 0 else max(2.0, (_to_int(p.get("apps_365d")) or 10) * 0.4)
        total_w += w

        in_xi = (pid in starter_ids) if pid else False
        if not in_xi and nm:
            in_xi = nm.lower() in starter_names
        if not in_xi:
            missing_w += w
            pos = str(p.get("position") or "").upper()[:1]
            if pos in ("F", "M"):
                missing_att += w
            else:
                missing_def += w
            missing_stars.append(nm or f"#{pid}")

    if total_w <= 0:
        return None

    share = min(0.55, missing_w / total_w)
    att_sh = min(0.45, missing_att / total_w)
    def_sh = min(0.45, missing_def / total_w)
    att_mult = round(max(0.86, 1.0 - 0.32 * att_sh - 0.10 * share), 4)
    def_mult = round(min(1.09, 1.0 + 0.24 * def_sh + 0.08 * share), 4)

    return {
        "team": team_name,
        "confirmed": True,
        "missing_count": len(missing_stars),
        "missing_share_pct": round(share * 100.0, 1),
        "missing_stars": missing_stars[:5],
        "att_mult": att_mult,
        "def_mult": def_mult,
    }


def normalize_average_positions(raw_avg_pos: dict | None) -> dict:
    """Нормализует средние позиции игроков на поле (0..100 x 0..100) из /events/{id}/stats/."""
    if not isinstance(raw_avg_pos, dict):
        return {"home": [], "away": []}

    def _norm_side(arr) -> list[dict]:
        out = []
        if not isinstance(arr, list):
            return out
        for p in arr[:18]:
            if not isinstance(p, dict):
                continue
            x = _to_float(p.get("x"))
            y = _to_float(p.get("y"))
            if x is None or y is None:
                continue
            out.append({
                "player_id": _to_int(p.get("player_id") or p.get("id")),
                "name": str(p.get("name") or p.get("player_name") or "?"),
                "pos": str(p.get("pos") or p.get("position") or ""),
                "x": round(max(0.0, min(100.0, x)), 1),
                "y": round(max(0.0, min(100.0, y)), 1),
                "n": _to_int(p.get("n") or p.get("touches")) or 1,
            })
        out.sort(key=lambda r: r["n"], reverse=True)
        return out[:11]

    return {
        "home": _norm_side(raw_avg_pos.get("home")),
        "away": _norm_side(raw_avg_pos.get("away")),
    }


def normalize_heatmaps(
    raw_heatmaps: list[dict] | None,
    name_by_pid: dict[int, str] | None = None,
    home_team_id: int = 0,
    away_team_id: int = 0,
) -> list[dict]:
    """Нормализует тепловые карты касаний игроков (/events/{id}/heatmaps/) для SVG-визуализации."""
    if not isinstance(raw_heatmaps, list):
        return []
    names = name_by_pid or {}
    out: list[dict] = []
    for hm in raw_heatmaps:
        if not isinstance(hm, dict):
            continue
        pid = _to_int(hm.get("player_id") or hm.get("id"))
        tid = _to_int(hm.get("team_id")) or 0
        raw_pts = hm.get("points") or hm.get("heatmap") or []
        if not isinstance(raw_pts, list) or not raw_pts:
            continue
        pts: list[list[float]] = []
        for pt in raw_pts[:220]:
            if isinstance(pt, dict):
                px, py = _to_float(pt.get("x")), _to_float(pt.get("y"))
            elif isinstance(pt, (list, tuple)) and len(pt) >= 2:
                px, py = _to_float(pt[0]), _to_float(pt[1])
            else:
                continue
            if px is not None and py is not None:
                pts.append([round(max(0.0, min(100.0, px)), 1), round(max(0.0, min(100.0, py)), 1)])
        if not pts:
            continue
        side = "home" if (home_team_id and tid == home_team_id) else ("away" if (away_team_id and tid == away_team_id) else "other")
        out.append({
            "player_id": pid,
            "name": str(hm.get("player_name") or hm.get("name") or names.get(pid or 0) or f"Игрок #{pid or '?'}"),
            "team_id": tid,
            "side": side,
            "minutes": _to_int(hm.get("minutes_played")) or 0,
            "touches": len(pts),
            "points": pts,
        })
    out.sort(key=lambda r: (0 if r["side"] == "home" else (1 if r["side"] == "away" else 2), -r["touches"]))
    return out[:30]


def extract_corners_prob_over_95(pred_raw: dict | None) -> float | None:
    """Извлекает вероятность ТБ 9.5 угловых (0..1) из ответа /events/{id}/prediction/."""
    if not isinstance(pred_raw, dict):
        return None
    markets = pred_raw.get("markets") if isinstance(pred_raw.get("markets"), dict) else pred_raw
    c_blk = markets.get("corners") if isinstance(markets, dict) else None
    if not isinstance(c_blk, dict):
        return None
    val = c_blk.get("prob_over_95")
    if val is None:
        return None
    p = _to_float(val)
    if p is None:
        return None
    if p > 1.0:
        p = p / 100.0
    return round(p, 4) if 0.05 <= p <= 0.95 else None


def extract_total_corners_from_stats(stats_raw: dict | None) -> int | None:
    """Извлекает фактическую сумму угловых матча из /events/{id}/stats/ для расчёта CORNERS_95."""
    if not isinstance(stats_raw, dict):
        return None
    for side_key in ("periods", "statistics", "stats"):
        blk = stats_raw.get(side_key)
        if isinstance(blk, dict):
            all_blk = blk.get("ALL") or blk.get("all") or blk
            if isinstance(all_blk, dict):
                hc = _to_int(all_blk.get("home_corners") or all_blk.get("corners_home"))
                ac = _to_int(all_blk.get("away_corners") or all_blk.get("corners_away"))
                if hc is not None and ac is not None:
                    return hc + ac
            if isinstance(all_blk, list):
                for item in all_blk:
                    if isinstance(item, dict) and "corner" in str(item.get("name") or item.get("key") or "").lower():
                        hc = _to_int(item.get("home") or item.get("home_value"))
                        ac = _to_int(item.get("away") or item.get("away_value"))
                        if hc is not None and ac is not None:
                            return hc + ac
    hc = _to_int(stats_raw.get("home_corners"))
    ac = _to_int(stats_raw.get("away_corners"))
    if hc is not None and ac is not None:
        return hc + ac
    hs = stats_raw.get("home_stats") if isinstance(stats_raw.get("home_stats"), dict) else {}
    as_ = stats_raw.get("away_stats") if isinstance(stats_raw.get("away_stats"), dict) else {}
    hc2 = _to_int(hs.get("corner_kicks") or hs.get("corners"))
    ac2 = _to_int(as_.get("corner_kicks") or as_.get("corners"))
    if hc2 is not None and ac2 is not None:
        return hc2 + ac2
    return None


def normalize_event_metadata(meta_raw: dict | None) -> dict | None:
    """Нормализует /events/{id}/metadata/: цвета формы (kit_colours), факты (fun_facts) и превью."""
    if not isinstance(meta_raw, dict):
        return None
    kits = meta_raw.get("kit_colours") or meta_raw.get("kit_colors") or meta_raw.get("kits") or {}
    home_kit = None
    away_kit = None
    if isinstance(kits, dict):
        hk = kits.get("home")
        ak = kits.get("away")
        if isinstance(hk, dict):
            home_kit = {
                "primary": str(hk.get("primary") or hk.get("main") or hk.get("shirt") or "").strip(),
                "secondary": str(hk.get("secondary") or hk.get("number") or "").strip(),
            }
        elif isinstance(hk, str) and hk.strip():
            home_kit = {"primary": hk.strip(), "secondary": ""}
        if isinstance(ak, dict):
            away_kit = {
                "primary": str(ak.get("primary") or ak.get("main") or ak.get("shirt") or "").strip(),
                "secondary": str(ak.get("secondary") or ak.get("number") or "").strip(),
            }
        elif isinstance(ak, str) and ak.strip():
            away_kit = {"primary": ak.strip(), "secondary": ""}

    raw_facts = meta_raw.get("fun_facts") or meta_raw.get("facts") or meta_raw.get("notes") or []
    facts: list[str] = []
    if isinstance(raw_facts, list):
        for f in raw_facts[:6]:
            if isinstance(f, dict):
                txt = str(f.get("text") or f.get("fact") or f.get("title") or "").strip()
            else:
                txt = str(f or "").strip()
            if txt:
                facts.append(txt[:260])

    preview = str(
        meta_raw.get("preview")
        or meta_raw.get("match_preview")
        or meta_raw.get("ai_preview")
        or meta_raw.get("summary")
        or ""
    ).strip()[:900]

    if not (home_kit or away_kit or facts or preview):
        return None
    return {
        "home_kit": home_kit,
        "away_kit": away_kit,
        "fun_facts": facts,
        "preview": preview,
    }


def normalize_market_value_history(rows: list[dict] | None) -> list[dict]:
    """Нормализует историю трансферной стоимости игрока в EUR, отсортированную хронологически."""
    pts: list[dict] = []
    for r in (rows or []):
        if not isinstance(r, dict):
            continue
        dt = str(r.get("date") or r.get("recorded_at") or r.get("timestamp") or "")[:10]
        val = _to_float(
            r.get("market_value_eur")
            if r.get("market_value_eur") is not None
            else (r.get("value_eur") if r.get("value_eur") is not None else r.get("value"))
        )
        if not dt or val is None or val < 0:
            continue
        t_obj = r.get("team") if isinstance(r.get("team"), dict) else {}
        pts.append({
            "date": dt,
            "value_eur": int(round(val)),
            "team_name": str(r.get("team_name") or t_obj.get("name") or ""),
        })
    pts.sort(key=lambda x: x["date"])
    return pts[-40:]


def normalize_social_items(rows: list[dict] | None, limit: int = 8) -> list[dict]:
    out: list[dict] = []
    for v in (rows or [])[:limit]:
        if not isinstance(v, dict):
            continue
        url = str(v.get("url") or v.get("video_url") or v.get("link") or v.get("embed_url") or "").strip()
        if not url:
            continue
        out.append({
            "type": str(v.get("type") or "video"),
            "title": str(v.get("title") or v.get("text") or "Медиа")[:120],
            "url": url,
            "source": str(v.get("source") or v.get("author") or v.get("account_name") or "Media"),
            "date": str(v.get("published_at") or v.get("created_at") or "")[:10],
        })
    return out
