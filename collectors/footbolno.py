import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import time
from typing import Any

try:
    import aiohttp
except ImportError:
    aiohttp = None  # type: ignore

from collectors.bzzoiro import _cache_get, _cache_set

FOOTBOLNO_BASE_URL = "https://footbolno.ru/data"
FOOTBOLNO_SOURCE_URL = "https://footbolno.ru/otkrytye-dannye"
FOOTBOLNO_EXTERNAL_ID_OFFSET = 200_000_000

HEADERS = {
    "User-Agent": "TrueLineStats/3.4 (+https://trueline.local; CC-BY-4.0)",
    "Accept": "application/json, text/csv, */*",
}

# Ключевые слова для распознавания российских турниров в leagues.json
RU_LEAGUE_HINTS = (
    "росси", "рф", "рпл", "фнл", "лфл", "медиалиг", "мфл", "юфл", "суперлиг",
    "первая лига", "вторая лига", "третий дивизион", "кубок россии", "москв",
    "санкт-петербург", "ленинград", "татарстан", "краснодар", "сибир", "урал",
    "приволж", "чернозем", "дальний восток", "юфо", "скфо", "золотое кольцо",
    "северо-запад", "russia", "russian", "fnl", "rpl", "футзал", "мини-футбол",
)

# Приоритет для витрины российских турниров
PRIORITY_RU_ORDER = [
    ("235", "РПЛ", ("премьер-лиг", "рпл", "premier league")),
    ("fnl", "Первая лига (ФНЛ)", ("первая лига", "фнл", "first league", "fnl")),
    ("2div", "Вторая лига", ("вторая лига", "second league", "дивизион а")),
    ("cup", "Кубок России", ("кубок россии", "russian cup")),
    ("media", "Медиалига", ("медиалиг", "media league", "мфл")),
]


def _to_int(val) -> int | None:
    try:
        if val is None or val == "":
            return None
        return int(float(str(val).strip()))
    except (TypeError, ValueError):
        return None


def _to_float(val) -> float | None:
    try:
        if val is None or val == "":
            return None
        return float(str(val).strip().replace(",", "."))
    except (TypeError, ValueError):
        return None


def encode_footbolno_match_id(raw_match_id: Any, fallback_key: str = "") -> int:
    """Формирует устойчивый числовой external_id (>= 200_000_000) без коллизий с SStats и Bzzoiro."""
    if raw_match_id is not None and str(raw_match_id).strip().isdigit():
        num = int(str(raw_match_id).strip())
        return num if num >= FOOTBOLNO_EXTERNAL_ID_OFFSET else (FOOTBOLNO_EXTERNAL_ID_OFFSET + num)
    digest = hashlib.sha256(f"fb:{raw_match_id}:{fallback_key}".encode("utf-8")).hexdigest()[:8]
    return FOOTBOLNO_EXTERNAL_ID_OFFSET + (int(digest, 16) % 700_000_000)


def _parse_footbolno_dt(date_utc: str | None, date_msk: str | None) -> datetime:
    for raw, is_msk in ((date_utc, False), (date_msk, True)):
        s = (raw or "").strip()
        if not s:
            continue
        s_norm = s.replace(" ", "T")
        if s_norm.endswith("Z"):
            s_norm = s_norm[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s_norm)
            if dt.tzinfo is None:
                if is_msk:
                    dt = dt.replace(tzinfo=timezone(timedelta(hours=3))).astimezone(timezone.utc)
                else:
                    dt = dt.replace(tzinfo=timezone.utc)
            else:
                dt = dt.astimezone(timezone.utc)
            return dt
        except ValueError:
            # Дата вида YYYY-MM-DD
            if len(s) >= 10:
                try:
                    dt = datetime.strptime(s[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
                    return dt
                except ValueError:
                    pass
    return datetime.now(timezone.utc) + timedelta(days=1)


def is_russian_footbolno_league(lg: dict) -> bool:
    if not isinstance(lg, dict):
        return False
    if lg.get("is_russian") is True or lg.get("is_ru") is True:
        return True
    country = str(lg.get("country") or lg.get("country_ru") or lg.get("country_code") or "").strip().lower()
    if country in ("ru", "rus", "russia", "россия", "рф"):
        return True
    if "russ" in country or "росси" in country:
        return True
    blob = f"{lg.get('name', '')} {lg.get('name_ru', '')} {lg.get('category', '')} {lg.get('region', '')}".lower()
    return any(h in blob for h in RU_LEAGUE_HINTS)


def parse_footbolno_leagues(raw_payload: Any) -> list[dict]:
    """Нормализует справочник турниров из https://footbolno.ru/data/leagues.json."""
    rows = raw_payload
    if isinstance(raw_payload, dict):
        rows = (
            raw_payload.get("leagues")
            or raw_payload.get("items")
            or raw_payload.get("data")
            or raw_payload.get("results")
            or []
        )
    if not isinstance(rows, list):
        return []

    out: list[dict] = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        lid = _to_int(r.get("id") or r.get("league_id"))
        if not lid:
            continue
        name = str(r.get("name_ru") or r.get("name") or r.get("title") or f"Турнир #{lid}").strip()
        country = str(r.get("country_ru") or r.get("country") or "").strip()
        category = str(r.get("category") or r.get("sport") or r.get("level") or "").strip()
        is_ru = is_russian_footbolno_league(r)
        out.append({
            "id": lid,
            "name": name,
            "country": country or ("Россия" if is_ru else ""),
            "category": category,
            "is_russian": is_ru,
            "matches_count": _to_int(r.get("matches_count") or r.get("matches")) or 0,
        })
    return out


def pick_featured_russian_leagues(ru_leagues: list[dict]) -> list[dict]:
    """Выбирает 5 главных российских турниров (РПЛ, ФНЛ, Вторая лига, Кубок, Медиалига) для быстрых кнопок."""
    if not ru_leagues:
        return [{"id": 235, "name": "РПЛ", "country": "Россия", "is_russian": True}]

    bad_sub = ("женск", "women", "мол", "юфл", "u19", "u20", "u21", "футзал", "пляж", "лфл", "суперкуб")
    picked: list[dict] = []
    used_ids: set[int] = set()

    # 1) РПЛ (235) — всегда первая
    rpl = next((x for x in ru_leagues if x["id"] == 235), None)
    if rpl:
        picked.append(rpl)
        used_ids.add(235)

    for code, _lbl, patterns in PRIORITY_RU_ORDER:
        if code == "235" and 235 in used_ids:
            continue
        for lg in ru_leagues:
            if lg["id"] in used_ids:
                continue
            low = lg["name"].lower()
            if code != "media" and any(b in low for b in bad_sub):
                continue
            if any(p in low for p in patterns):
                picked.append(lg)
                used_ids.add(lg["id"])
                break

    if not picked:
        picked.append({"id": 235, "name": "РПЛ", "country": "Россия", "is_russian": True})
    return picked[:6]


def parse_footbolno_matches_csv(csv_text: str, league_id_default: int = 0) -> list[dict]:
    """
    Парсит CSV матчей турнира https://footbolno.ru/data/league/{id}-matches.csv.
    Поля: match_id, league_id, league, season, date_utc, date_msk, time_confirmed, round,
    home_id, away_id, home, away, home_goals, away_goals, home_pens, away_pens,
    status, venue, city, venue_ru, city_ru, attendance.
    """
    if not csv_text or not csv_text.strip():
        return []

    reader = csv.DictReader(io.StringIO(csv_text.lstrip("﻿")))
    parsed: list[dict] = []

    for row in reader:
        if not isinstance(row, dict):
            continue
        home = str(row.get("home") or "").strip()
        away = str(row.get("away") or "").strip()
        if not home or not away:
            continue

        lid = _to_int(row.get("league_id")) or league_id_default
        ko = _parse_footbolno_dt(row.get("date_utc"), row.get("date_msk"))
        raw_st = str(row.get("status") or "").strip().lower()
        hg = _to_int(row.get("home_goals"))
        ag = _to_int(row.get("away_goals"))

        if raw_st in ("finished", "ft", "ended") or (hg is not None and ag is not None and raw_st != "live"):
            st = "FINISHED"
        elif raw_st in ("live", "inprogress", "in_play"):
            st = "LIVE"
        elif raw_st in ("cancelled", "postponed", "canceled"):
            st = "POSTPONED"
        else:
            st = "SCHEDULED"

        ext_id = encode_footbolno_match_id(row.get("match_id"), f"{lid}:{ko.date()}:{home}:{away}")
        venue_ru = str(row.get("venue_ru") or row.get("venue") or "").strip()
        city_ru = str(row.get("city_ru") or row.get("city") or "").strip()

        parsed.append({
            "match_id_raw": str(row.get("match_id") or ""),
            "external_id": ext_id,
            "provider": "footbolno",
            "league_id": lid,
            "league_name": str(row.get("league") or f"Лига РФ #{lid}").strip(),
            "country": "Россия",
            "season": str(row.get("season") or ko.year).strip(),
            "kickoff_at": ko,
            "date_msk": str(row.get("date_msk") or "").strip(),
            "time_confirmed": str(row.get("time_confirmed") or "1").strip() == "1",
            "round": str(row.get("round") or "").strip(),
            "home_id_raw": str(row.get("home_id") or "").strip(),
            "away_id_raw": str(row.get("away_id") or "").strip(),
            "home_team": home,
            "away_team": away,
            "home_goals": hg,
            "away_goals": ag,
            "home_pens": _to_int(row.get("home_pens")),
            "away_pens": _to_int(row.get("away_pens")),
            "status": st,
            "venue": venue_ru,
            "city": city_ru,
            "attendance": _to_int(row.get("attendance")),
        })

    return parsed


def _norm_form_str(val) -> list[str]:
    ru_map = {"В": "W", "Н": "D", "П": "L", "W": "W", "D": "D", "L": "L"}
    if isinstance(val, list):
        return [ru_map[str(c).strip().upper()[:1]] for c in val if str(c).strip().upper()[:1] in ru_map][-5:]
    if isinstance(val, str):
        return [ru_map[ch] for ch in val.strip().upper() if ch in ru_map][-5:]
    return []


def parse_footbolno_league_json(
    payload: dict | None,
    league_id: int,
    bzz_ru_teams: list[dict],
    match_team_fn,
    img_url_fn,
    zones_fn,
    zone_for_pos_fn,
) -> dict:
    """
    Нормализует ответ https://footbolno.ru/data/league/{id}.json (таблица + бомбардиры + метаданные).
    Привязывает эмблемы и ID клубов из Bzzoiro там, где клуб есть в базе.
    """
    if not isinstance(payload, dict):
        return {"league_name": "", "season": "", "updated": "", "standings": None, "top_scorers": []}

    lg_obj = payload.get("league") if isinstance(payload.get("league"), dict) else {}
    lg_name = str(payload.get("name_ru") or payload.get("name") or lg_obj.get("name") or "").strip()
    season_name = str(payload.get("season") or lg_obj.get("season") or "").strip()
    updated = str(payload.get("updated") or payload.get("updated_at") or "").strip()

    # --- Таблица (плоская или по группам) ---
    def _parse_rows(raw_rows: list[dict]) -> list[dict]:
        rows_out = []
        n = len(raw_rows)
        zones = zones_fn(league_id, n)
        for idx, r in enumerate(raw_rows, start=1):
            if not isinstance(r, dict):
                continue
            tname = str(r.get("team") or r.get("team_name") or r.get("name") or "").strip()
            if not tname:
                continue
            pos = _to_int(r.get("position") or r.get("pos") or r.get("rank")) or idx
            played = _to_int(r.get("played") or r.get("games") or r.get("matches") or r.get("mp")) or 0
            won = _to_int(r.get("won") or r.get("wins") or r.get("w")) or 0
            drawn = _to_int(r.get("drawn") or r.get("draws") or r.get("d")) or 0
            lost = _to_int(r.get("lost") or r.get("losses") or r.get("l")) or 0
            gf = _to_int(r.get("goals_for") or r.get("gf") or r.get("scored")) or 0
            ga = _to_int(r.get("goals_against") or r.get("ga") or r.get("conceded")) or 0
            gd = _to_int(r.get("goal_diff") or r.get("gd") or r.get("diff"))
            if gd is None:
                gd = gf - ga
            pts = _to_int(r.get("points") or r.get("pts")) or 0
            bzz_tid = match_team_fn(tname, bzz_ru_teams)
            rows_out.append({
                "position": pos,
                "team_id": bzz_tid or 0,
                "team_name": tname,
                "logo": img_url_fn("team", bzz_tid) if bzz_tid else None,
                "played": played,
                "won": won,
                "drawn": drawn,
                "lost": lost,
                "gf": gf,
                "ga": ga,
                "gd": gd,
                "points": pts,
                "ppg": round(pts / played, 2) if played > 0 else 0.0,
                "form": _norm_form_str(r.get("form") or r.get("recent_form")),
                "live": False,
                "zone": zone_for_pos_fn(pos, zones),
            })
        return rows_out

    standings_norm = None
    raw_groups = payload.get("groups")
    raw_st = payload.get("standings") or payload.get("table")
    if isinstance(raw_groups, list) and raw_groups:
        tables = []
        for g in raw_groups:
            if not isinstance(g, dict):
                continue
            grows = _parse_rows(g.get("standings") or g.get("rows") or g.get("table") or [])
            if grows:
                tables.append({
                    "name": str(g.get("name") or g.get("group") or "Группа"),
                    "rows": grows,
                    "zones": zones_fn(league_id, len(grows)),
                })
        if tables:
            standings_norm = {"is_grouped": True, "tables": tables, "zones": []}
    elif isinstance(raw_st, list) and raw_st:
        # Иногда standings — это список групп [{group: "...", rows: [...]}]
        if isinstance(raw_st[0], dict) and ("rows" in raw_st[0] or "teams" in raw_st[0]):
            tables = []
            for g in raw_st:
                grows = _parse_rows(g.get("rows") or g.get("teams") or [])
                if grows:
                    tables.append({
                        "name": str(g.get("group") or g.get("name") or "Группа"),
                        "rows": grows,
                        "zones": zones_fn(league_id, len(grows)),
                    })
            if tables:
                standings_norm = {"is_grouped": len(tables) > 1, "tables": tables, "zones": tables[0]["zones"]}
        else:
            rows = _parse_rows(raw_st)
            if rows:
                z = zones_fn(league_id, len(rows))
                standings_norm = {"is_grouped": False, "tables": [{"name": "", "rows": rows, "zones": z}], "zones": z}

    # --- Бомбардиры ---
    raw_sc = (
        payload.get("scorers")
        or payload.get("top_scorers")
        or payload.get("bombardirs")
        or payload.get("leaders")
        or []
    )
    top_scorers: list[dict] = []
    if isinstance(raw_sc, list):
        for idx, s in enumerate(raw_sc[:30], start=1):
            if not isinstance(s, dict):
                continue
            pname = str(s.get("player") or s.get("player_name") or s.get("name") or "").strip()
            if not pname:
                continue
            tname = str(s.get("team") or s.get("team_name") or s.get("club") or "").strip()
            bzz_tid = match_team_fn(tname, bzz_ru_teams) if tname else None
            goals = _to_int(s.get("goals") if s.get("goals") is not None else s.get("value"))
            pens = _to_int(s.get("penalties") or s.get("pens"))
            val_str = f"{goals} ({pens} пен.)" if (goals is not None and pens) else (goals if goals is not None else "—")
            top_scorers.append({
                "rank": _to_int(s.get("rank") or s.get("position")) or idx,
                "player_id": None,
                "player_name": pname,
                "photo": None,
                "position": str(s.get("position_code") or s.get("pos") or ""),
                "team_id": bzz_tid or 0,
                "team_name": tname,
                "team_logo": img_url_fn("team", bzz_tid) if bzz_tid else None,
                "value": val_str,
                "matches": _to_int(s.get("matches") or s.get("games") or s.get("played")) or 0,
            })

    return {
        "league_name": lg_name,
        "season": season_name,
        "updated": updated,
        "standings": standings_norm,
        "top_scorers": top_scorers,
    }


class FootbolnoClient:
    """
    Асинхронный клиент открытых данных российского футбола https://footbolno.ru/data/ (CC BY 4.0).
    Работает без ключей и лимитов, с локальным TTL-кэшированием.
    """

    def __init__(self, session):
        self.session = session
        self.base_url = FOOTBOLNO_BASE_URL

    async def _get_json(self, path: str, cache_ttl: float = 3600.0) -> dict | list | None:
        key = f"fb:json:{path}"
        if cache_ttl > 0:
            cached = _cache_get(key)
            if cached is not None:
                return None if cached == "__NONE__" else cached
        url = f"{self.base_url}/{path.lstrip('/')}"
        try:
            async with self.session.get(url, headers=HEADERS, timeout=aiohttp.ClientTimeout(total=18)) as resp:
                if resp.status != 200:
                    if cache_ttl > 0:
                        _cache_set(key, "__NONE__", 300.0)
                    return None
                data = await resp.json(content_type=None)
                if cache_ttl > 0:
                    _cache_set(key, data, cache_ttl)
                return data
        except Exception:
            return None

    async def _get_text(self, path: str, cache_ttl: float = 1800.0) -> str | None:
        key = f"fb:txt:{path}"
        if cache_ttl > 0:
            cached = _cache_get(key)
            if cached is not None:
                return None if cached == "__NONE__" else cached
        url = f"{self.base_url}/{path.lstrip('/')}"
        try:
            async with self.session.get(url, headers=HEADERS, timeout=aiohttp.ClientTimeout(total=22)) as resp:
                if resp.status != 200:
                    if cache_ttl > 0:
                        _cache_set(key, "__NONE__", 300.0)
                    return None
                text = await resp.text(encoding="utf-8", errors="replace")
                if cache_ttl > 0:
                    _cache_set(key, text, cache_ttl)
                return text
        except Exception:
            return None

    async def health_check(self) -> tuple[bool, int, str]:
        t0 = time.perf_counter()
        idx = await self._get_json("index.json", cache_ttl=0)
        ms = int((time.perf_counter() - t0) * 1000)
        if isinstance(idx, dict):
            upd = idx.get("updated") or idx.get("generated") or "активно"
            return True, ms, f"CC BY 4.0 (без ключа) | обновление: {str(upd)[:19]}"
        lgs = await self.get_leagues()
        ms = int((time.perf_counter() - t0) * 1000)
        if lgs:
            ru_cnt = sum(1 for x in lgs if x.get("is_russian"))
            return True, ms, f"CC BY 4.0 | турниров: {len(lgs)} (РФ: {ru_cnt})"
        return False, ms, "Нет ответа от footbolno.ru/data/"

    async def get_leagues(self) -> list[dict]:
        raw = await self._get_json("leagues.json", cache_ttl=86400.0)
        return parse_footbolno_leagues(raw)

    async def get_russian_leagues(self) -> list[dict]:
        all_lgs = await self.get_leagues()
        ru = [x for x in all_lgs if x.get("is_russian")]
        ru.sort(key=lambda x: (0 if x["id"] == 235 else 1, -(x.get("matches_count") or 0), x["name"]))
        return ru

    async def get_league_json(self, league_id: int) -> dict | None:
        res = await self._get_json(f"league/{int(league_id)}.json", cache_ttl=1800.0)
        return res if isinstance(res, dict) else None

    async def get_league_matches(self, league_id: int) -> list[dict]:
        txt = await self._get_text(f"league/{int(league_id)}-matches.csv", cache_ttl=1800.0)
        if not txt:
            return []
        return parse_footbolno_matches_csv(txt, league_id_default=int(league_id))
