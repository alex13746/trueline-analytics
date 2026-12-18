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
            return res.get("results") or res.get("data") or []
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

    async def get_ratings(self, league_id: int | None = None, team_id: int | None = None, limit: int = 500) -> list[dict]:
        res = await self._get(
            "/api/v2/ratings/",
            params={"league_id": league_id, "team_id": team_id, "ordering": "global", "limit": min(500, limit)},
            cache_ttl=3600,
        )
        if isinstance(res, dict):
            return res.get("results") or []
        return res if isinstance(res, list) else []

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
    venue_info = None
    if venue_raw:
        venue_info = {
            "id": _to_int(venue_raw.get("id")),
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
        "home_goals": _to_int(raw.get("home_score")),
        "away_goals": _to_int(raw.get("away_score")),
        "extra_time_score": raw.get("extra_time_score"),
        "penalty_shootout": raw.get("penalty_shootout"),
        "current_minute": _to_int(raw.get("current_minute")),
        "period": str(raw.get("period") or ""),
        "derby": bool(raw.get("derby")),
        "neutral_ground": bool(raw.get("neutral_ground")),
        "travel_distance": _to_float(raw.get("travel_distance")),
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
    }
    sel_map = {
        "HOME": "HOME", "DRAW": "DRAW", "AWAY": "AWAY",
        "over": "OVER", "under": "UNDER", "OVER": "OVER", "UNDER": "UNDER",
        "yes": "YES", "no": "NO", "YES": "YES", "NO": "NO",
    }

    by_event: dict[int, dict] = {}
    for r in rows:
        if not isinstance(r, dict):
            continue
        ev_id = _to_int(r.get("event_id") or (r.get("event") or {}).get("id") if isinstance(r.get("event"), dict) else r.get("event_id"))
        if not ev_id:
            continue
        mk = mk_map.get(str(r.get("market") or "").strip().lower())
        sel = sel_map.get(str(r.get("outcome") or "").strip())
        if not mk or not sel:
            continue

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
