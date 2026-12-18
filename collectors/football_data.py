import csv
from datetime import datetime, timezone
import io
import time

try:
    import aiohttp
except ImportError:
    aiohttp = None  # type: ignore

from collectors.bzzoiro import _cache_get, _cache_set
from core.math_engine import remove_vig

FD_BASE_URL = "https://www.football-data.co.uk/mmz4281"
FD_NEW_URL = "https://www.football-data.co.uk/new"
HEADERS = {"User-Agent": "TrueLineStats/3.6 (+https://trueline.local)"}

# Все 22 европейские лиги (сезонные файлы mmz4281/{season}/{code}.csv)
FD_EURO_DIVISIONS: dict[str, str] = {
    "E0": "England • Premier League",
    "E1": "England • Championship",
    "E2": "England • League One",
    "E3": "England • League Two",
    "EC": "England • National League",
    "SC0": "Scotland • Premiership",
    "SC1": "Scotland • Championship",
    "SC2": "Scotland • League One",
    "SC3": "Scotland • League Two",
    "D1": "Germany • Bundesliga",
    "D2": "Germany • 2. Bundesliga",
    "I1": "Italy • Serie A",
    "I2": "Italy • Serie B",
    "SP1": "Spain • La Liga",
    "SP2": "Spain • Segunda",
    "F1": "France • Ligue 1",
    "F2": "France • Ligue 2",
    "N1": "Netherlands • Eredivisie",
    "B1": "Belgium • Jupiler Pro League",
    "P1": "Portugal • Liga Portugal",
    "T1": "Turkey • Süper Lig",
    "G1": "Greece • Super League",
}

# Все 16 мировых лиг (мультисезонные файлы new/{code}.csv, вкл. РФ, Бразилию, Аргентину, МЛС, Японию)
FD_WORLD_DIVISIONS: dict[str, str] = {
    "RUS": "Russia • РПЛ (Premier League)",
    "BRA": "Brazil • Serie A",
    "ARG": "Argentina • Primera Division",
    "USA": "USA • MLS",
    "MEX": "Mexico • Liga MX",
    "JPN": "Japan • J1 League",
    "CHN": "China • Super League",
    "AUT": "Austria • Bundesliga",
    "SWZ": "Switzerland • Super League",
    "DNK": "Denmark • Superliga",
    "NOR": "Norway • Eliteserien",
    "SWE": "Sweden • Allsvenskan",
    "POL": "Poland • Ekstraklasa",
    "ROU": "Romania • Liga 1",
    "FIN": "Finland • Veikkausliiga",
    "IRL": "Ireland • Premier Division",
}

FD_DIVISIONS: dict[str, str] = {**FD_EURO_DIVISIONS, **FD_WORLD_DIVISIONS}


def _f(val) -> float | None:
    try:
        if val is None or val == "":
            return None
        v = float(str(val).strip())
        return v if v > 1.01 else None
    except (TypeError, ValueError):
        return None


def _parse_fd_date(raw_date: str, raw_time: str = "") -> datetime | None:
    s = (raw_date or "").strip()
    t = (raw_time or "15:00").strip()
    if len(t) < 4:
        t = "15:00"
    for fmt in ("%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(s, fmt)
            hh, mm = (t.split(":") + ["00"])[:2]
            return dt.replace(hour=int(hh) % 24, minute=int(mm) % 60, tzinfo=timezone.utc)
        except Exception:
            continue
    return None


def _season_window_utc(season_code: str) -> tuple[datetime, datetime]:
    """Преобразует код сезона '2425' в диапазон [2024-07-01, 2025-07-01] (для календарных лиг берём 2024-01-01..2025-12-31)."""
    y1 = 2000 + int(season_code[:2])
    y2 = 2000 + int(season_code[2:])
    return (
        datetime(y1, 1, 1, tzinfo=timezone.utc),
        datetime(y2, 7, 15, tzinfo=timezone.utc),
    )


def parse_football_data_csv(
    csv_text: str,
    div_code: str = "E0",
    season_filter: str | None = None,
) -> list[dict]:
    """
    Преобразует CSV Football-Data.co.uk (как европейские mmz4281/, так и мировые new/)
    в формат Walk-Forward бэктестера с реальной линией закрытия Pinnacle (PSCH/PSCD/PSCA и PC>2.5/PC<2.5).
    """
    if not csv_text or not csv_text.strip():
        return []
    lg_label = FD_DIVISIONS.get(div_code, div_code)
    reader = csv.DictReader(io.StringIO(csv_text.lstrip("﻿")))
    matches: list[dict] = []

    win_start, win_end = _season_window_utc(season_filter) if (season_filter and len(season_filter) == 4 and season_filter.isdigit()) else (None, None)
    target_y1 = (2000 + int(season_filter[:2])) if (season_filter and len(season_filter) == 4 and season_filter.isdigit()) else None
    target_y2 = (2000 + int(season_filter[2:])) if (season_filter and len(season_filter) == 4 and season_filter.isdigit()) else None

    for idx, row in enumerate(reader, start=1):
        if not isinstance(row, dict):
            continue
        h = str(row.get("HomeTeam") or row.get("Home") or "").strip()
        a = str(row.get("AwayTeam") or row.get("Away") or "").strip()
        if not h or not a:
            continue

        dt = _parse_fd_date(str(row.get("Date") or ""), str(row.get("Time") or ""))
        if dt is None:
            continue

        # Для мультисезонных файлов /new/{code}.csv отбираем нужный сезон по Season или дате
        if season_filter and div_code in FD_WORLD_DIVISIONS:
            s_col = str(row.get("Season") or "").strip()
            if s_col and target_y1 and target_y2:
                if (f"{target_y1}/{target_y2}" not in s_col) and (str(target_y1) != s_col) and (str(target_y2) != s_col):
                    continue
            elif win_start and win_end and not (win_start <= dt <= win_end):
                continue

        try:
            hg = int(float(str(row.get("FTHG") if row.get("FTHG") not in (None, "") else (row.get("HG") or "")).strip()))
            ag = int(float(str(row.get("FTAG") if row.get("FTAG") not in (None, "") else (row.get("AG") or "")).strip()))
        except ValueError:
            continue

        # Прематч-коэффициенты (рыночный консенсус / Bet365 / Pinnacle)
        o_h = _f(row.get("AvgH")) or _f(row.get("B365H")) or _f(row.get("PSH")) or _f(row.get("PH"))
        o_d = _f(row.get("AvgD")) or _f(row.get("B365D")) or _f(row.get("PSD")) or _f(row.get("PD"))
        o_a = _f(row.get("AvgA")) or _f(row.get("B365A")) or _f(row.get("PSA")) or _f(row.get("PA"))
        odds: dict[str, dict[str, float]] = {}
        if o_h and o_d and o_a:
            odds["1X2"] = {"HOME": round(o_h, 3), "DRAW": round(o_d, 3), "AWAY": round(o_a, 3)}

        o_o25 = _f(row.get("Avg>2.5")) or _f(row.get("B365>2.5")) or _f(row.get("P>2.5"))
        o_u25 = _f(row.get("Avg<2.5")) or _f(row.get("B365<2.5")) or _f(row.get("P<2.5"))
        if o_o25 and o_u25:
            odds["OU_2_5"] = {"OVER": round(o_o25, 3), "UNDER": round(o_u25, 3)}

        if not odds:
            continue

        # Линия закрытия Pinnacle (No-Vig) — золотой стандарт для CLV%!
        closing_novig: dict[str, float] = {}
        c_h = _f(row.get("PSCH")) or _f(row.get("AvgCH")) or _f(row.get("B365CH"))
        c_d = _f(row.get("PSCD")) or _f(row.get("AvgCD")) or _f(row.get("B365CD"))
        c_a = _f(row.get("PSCA")) or _f(row.get("AvgCA")) or _f(row.get("B365CA"))
        if c_h and c_d and c_a:
            nv, _ = remove_vig({"HOME": c_h, "DRAW": c_d, "AWAY": c_a})
            for sel, p in nv.items():
                closing_novig[f"1X2:{sel}"] = round(1.0 / max(p, 1e-6), 4)

        co25 = _f(row.get("PC>2.5")) or _f(row.get("AvgC>2.5")) or _f(row.get("B365C>2.5"))
        cu25 = _f(row.get("PC<2.5")) or _f(row.get("AvgC<2.5")) or _f(row.get("B365C<2.5"))
        if co25 and cu25:
            nv2, _ = remove_vig({"OVER": co25, "UNDER": cu25})
            for sel, p in nv2.items():
                closing_novig[f"OU_2_5:{sel}"] = round(1.0 / max(p, 1e-6), 4)

        matches.append({
            "id": f"{div_code}_{idx}",
            "kickoff_at": dt.isoformat(),
            "league": lg_label,
            "home_team": h,
            "away_team": a,
            "home_goals": hg,
            "away_goals": ag,
            "odds": odds,
            "closing_novig_odds": closing_novig,
        })

    return matches


class FootballDataClient:
    """Асинхронный загрузчик всех 38 лиг Football-Data.co.uk с линией закрытия Pinnacle (без ключа)."""

    def __init__(self, session):
        self.session = session

    async def fetch_season_division(self, season_code: str, div_code: str) -> list[dict]:
        code = div_code.strip().upper()
        ck = f"fd:{season_code}:{code}"
        cached = _cache_get(ck)
        if cached is not None:
            return cached

        is_world = code in FD_WORLD_DIVISIONS
        url = f"{FD_NEW_URL}/{code}.csv" if is_world else f"{FD_BASE_URL}/{season_code}/{code}.csv"
        try:
            async with self.session.get(url, headers=HEADERS, timeout=aiohttp.ClientTimeout(total=18)) as resp:
                if resp.status != 200:
                    return []
                txt = await resp.text(encoding="utf-8", errors="replace")
                parsed = parse_football_data_csv(
                    txt,
                    div_code=code,
                    season_filter=season_code if is_world else None,
                )
                if parsed:
                    _cache_set(ck, parsed, 86400)
                return parsed
        except Exception:
            return []

    async def fetch_scope(self, season_code: str = "2425", scope: str = "TOP5") -> list[dict]:
        sc = (scope or "TOP5").strip().upper()
        if sc == "TOP5":
            divs = ["E0", "SP1", "I1", "D1", "F1"]
        elif sc == "TOP4_NOBL":
            divs = ["E0", "SP1", "I1", "F1"]
        elif sc == "ALL_EUROPE":
            divs = ["E0", "E1", "SP1", "I1", "D1", "F1", "N1", "P1", "B1", "T1", "SC0"]
        elif sc == "WORLD_EXTRA":
            divs = ["RUS", "BRA", "ARG", "USA", "MEX", "JPN", "AUT", "SWZ", "POL", "NOR", "SWE"]
        elif sc in FD_DIVISIONS:
            divs = [sc]
        else:
            divs = ["E0", "SP1", "I1", "D1", "F1"]

        all_m: list[dict] = []
        for d in divs:
            all_m.extend(await self.fetch_season_division(season_code, d))
        all_m.sort(key=lambda x: x["kickoff_at"])
        return all_m

    async def health_check(self) -> tuple[bool, int, str]:
        t0 = time.perf_counter()
        rows = await self.fetch_season_division("2425", "E0")
        ms = int((time.perf_counter() - t0) * 1000)
        if rows:
            with_clv = sum(1 for r in rows if r.get("closing_novig_odds"))
            return True, ms, f"Без ключа | {len(FD_DIVISIONS)} лиг мира | тест E0: {len(rows)} игр (Pinnacle CLV: {with_clv})"
        return False, ms, "Нет ответа от football-data.co.uk"
