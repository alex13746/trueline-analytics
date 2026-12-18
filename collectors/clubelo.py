import csv
from datetime import datetime, timezone
import io
import re
import time

try:
    import aiohttp
except ImportError:
    aiohttp = None  # type: ignore

from collectors.bzzoiro import _cache_get, _cache_set

CLUBELO_BASE_URL = "http://api.clubelo.com"
HEADERS = {"User-Agent": "TrueLineStats/3.5 (+https://trueline.local)"}

# Типовые сокращения ClubElo <-> Bzzoiro/SStats
CLUBELO_ALIASES: dict[str, str] = {
    "man city": "manchester city",
    "man united": "manchester united",
    "man utd": "manchester united",
    "spurs": "tottenham",
    "tottenham hotspur": "tottenham",
    "newcastle united": "newcastle",
    "west ham united": "west ham",
    "wolverhampton wanderers": "wolves",
    "wolverhampton": "wolves",
    "nottingham forest": "forest",
    "brighton hove albion": "brighton",
    "brighton and hove albion": "brighton",
    "leeds united": "leeds",
    "bayern munich": "bayern",
    "fc bayern munchen": "bayern",
    "fc bayern munich": "bayern",
    "bayer 04 leverkusen": "leverkusen",
    "bayer leverkusen": "leverkusen",
    "borussia dortmund": "dortmund",
    "rb leipzig": "rb leipzig",
    "eintracht frankfurt": "frankfurt",
    "paris saint germain": "paris sg",
    "psg": "paris sg",
    "olympique de marseille": "marseille",
    "olympique lyonnais": "lyon",
    "as monaco": "monaco",
    "ac milan": "milan",
    "inter milan": "inter",
    "fc internazionale milano": "inter",
    "as roma": "roma",
    "ss lazio": "lazio",
    "atletico de madrid": "atletico",
    "atletico madrid": "atletico",
    "real sociedad": "sociedad",
    "athletic club": "bilbao",
    "athletic bilbao": "bilbao",
    "fc barcelona": "barcelona",
    "real betis": "betis",
    "sporting cp": "sporting",
    "sl benfica": "benfica",
    "fc porto": "porto",
    "psv eindhoven": "psv",
    "afc ajax": "ajax",
    "feyenoord rotterdam": "feyenoord",
    "zenit st petersburg": "zenit",
    "spartak moscow": "spartak moskva",
    "cska moscow": "cska moskva",
    "dynamo moscow": "dinamo moskva",
    "lokomotiv moscow": "lokomotiv moskva",
    "fc krasnodar": "krasnodar",
}


def _norm_elo_name(name: str) -> str:
    s = (name or "").lower()
    # Убираем диакритику наиболее частых европейских букв
    repl = {"ü": "u", "ö": "o", "ä": "a", "ß": "ss", "é": "e", "è": "e", "á": "a", "í": "i", "ó": "o", "ú": "u", "ñ": "n", "ç": "c", "ø": "o", "å": "a"}
    for k, v in repl.items():
        s = s.replace(k, v)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    words = [w for w in s.split() if w not in ("fc", "cf", "ac", "as", "ss", "sc", "sv", "tsg", "vfb", "vfl", "fsv", "1", "04", "05", "07", "fk", "pfc", "afc", "rc", "rcd", "ud", "cd")]
    norm = " ".join(words).strip()
    return CLUBELO_ALIASES.get(norm, norm)


def parse_clubelo_csv(csv_text: str) -> dict[str, dict]:
    """Парсит ежедневный CSV ClubElo в словарь {norm_name: {club, country, elo, rank}}."""
    if not csv_text or not csv_text.strip():
        return {}
    out: dict[str, dict] = {}
    reader = csv.DictReader(io.StringIO(csv_text.lstrip("﻿")))
    for row in reader:
        if not isinstance(row, dict):
            continue
        club = str(row.get("Club") or "").strip()
        if not club:
            continue
        try:
            elo = round(float(row["Elo"]), 1)
        except (KeyError, TypeError, ValueError):
            continue
        rank_raw = str(row.get("Rank") or "").strip()
        rank = int(rank_raw) if rank_raw.isdigit() else None
        rec = {
            "club": club,
            "country": str(row.get("Country") or "").strip(),
            "elo": elo,
            "rank": rank,
        }
        k1 = _norm_elo_name(club)
        if k1:
            out[k1] = rec
        k2 = re.sub(r"[^a-z0-9\s]", " ", club.lower()).strip()
        if k2 and k2 not in out:
            out[k2] = rec
    return out


def match_clubelo_rating(team_name: str, clubelo_map: dict[str, dict]) -> dict | None:
    """Находит Elo-рейтинг клуба в таблице ClubElo по имени команды."""
    if not team_name or not clubelo_map:
        return None
    norm = _norm_elo_name(team_name)
    if norm in clubelo_map:
        return clubelo_map[norm]
    raw_low = re.sub(r"[^a-z0-9\s]", " ", team_name.lower()).strip()
    if raw_low in clubelo_map:
        return clubelo_map[raw_low]
    if raw_low in CLUBELO_ALIASES and CLUBELO_ALIASES[raw_low] in clubelo_map:
        return clubelo_map[CLUBELO_ALIASES[raw_low]]

    # Поиск по длинному уникальному слову (>= 5 символов)
    words = [w for w in norm.split() if len(w) >= 5 and w not in ("united", "athletic", "sporting", "dynamo", "dinamo", "moscow", "moskva", "saint", "real")]
    for w in words:
        for k, v in clubelo_map.items():
            if w == k or f" {w} " in f" {k} ":
                return v
    return None


def blend_elo_ensemble(
    bzz_elo: float | None = None,
    club_elo: float | None = None,
    sstats_glicko: float | None = None,
) -> float | None:
    """
    Ансамбль из до 3 независимых рейтингов силы (Bzzoiro Elo + ClubElo + SStats Glicko-2).
    Взвешенно усредняет доступные источники для снижения шума одного провайдера.
    """
    weighted_sum = 0.0
    total_w = 0.0
    if bzz_elo is not None and 800 <= float(bzz_elo) <= 2500:
        weighted_sum += 0.50 * float(bzz_elo)
        total_w += 0.50
    if club_elo is not None and 800 <= float(club_elo) <= 2500:
        weighted_sum += 0.35 * float(club_elo)
        total_w += 0.35
    if sstats_glicko is not None and 800 <= float(sstats_glicko) <= 2500:
        weighted_sum += 0.15 * float(sstats_glicko)
        total_w += 0.15
    if total_w <= 0:
        return None
    return round(weighted_sum / total_w, 1)


class ClubEloClient:
    """Асинхронный клиент api.clubelo.com (бесплатный CSV API без ключей, кэш 12ч)."""

    def __init__(self, session):
        self.session = session

    async def get_daily_ratings(self, date_str: str | None = None) -> dict[str, dict]:
        dt_str = date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        ck = f"clubelo:{dt_str}"
        cached = _cache_get(ck)
        if cached is not None:
            return cached

        url = f"{CLUBELO_BASE_URL}/{dt_str}"
        try:
            async with self.session.get(url, headers=HEADERS, timeout=aiohttp.ClientTimeout(total=14)) as resp:
                if resp.status != 200:
                    return {}
                txt = await resp.text(encoding="utf-8", errors="ignore")
                parsed = parse_clubelo_csv(txt)
                if parsed:
                    _cache_set(ck, parsed, 43200)
                return parsed
        except Exception:
            return {}

    async def health_check(self) -> tuple[bool, int, str]:
        t0 = time.perf_counter()
        ratings = await self.get_daily_ratings()
        ms = int((time.perf_counter() - t0) * 1000)
        if ratings:
            return True, ms, f"Без ключа | загружено клубов в Elo-базе: {len(ratings)}"
        return False, ms, "Нет ответа от api.clubelo.com"
