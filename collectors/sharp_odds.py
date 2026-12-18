import re
import time

try:
    import aiohttp
except ImportError:
    aiohttp = None  # type: ignore

from collectors.bzzoiro import _cache_get, _cache_set
from core.math_engine import remove_vig

THE_ODDS_API_BASE = "https://api.the-odds-api.com/v4"
ODDSPAPI_BASE = "https://api.oddspapi.io/v4"

# Глобальные футбольные лиги, покрытые Pinnacle в The Odds API
SPORT_KEYS = [
    "soccer_epl",
    "soccer_spain_la_liga",
    "soccer_italy_serie_a",
    "soccer_germany_bundesliga",
    "soccer_france_ligue_one",
    "soccer_uefa_champs_league",
    "soccer_uefa_europa_league",
    "soccer_efl_champ",
    "soccer_netherlands_eredivisie",
    "soccer_portugal_primeira_liga",
    "soccer_brazil_campeonato",
    "soccer_usa_mls",
]


def _norm_t(name: str) -> str:
    s = re.sub(r"[^a-z0-9\s]", " ", (name or "").lower())
    words = [w for w in s.split() if w not in ("fc", "cf", "ac", "as", "sc", "afc", "sv", "tsg", "vfb", "vfl", "fsv", "rc", "rcd", "ud", "cd", "fk", "pfc")]
    return " ".join(words).strip()


def evaluate_sharp_vs_soft(
    market: str,
    selection: str,
    soft_consensus_odds: float,
    pinnacle_odds_map: dict | None,
) -> dict | None:
    """
    Детектор «Sharp vs Soft»: сравнивает резкую линию Pinnacle (без маржи) с консенсусом мягких БК.
    Поддерживает 1X2 и OU_2_5. Если Pinnacle оценивает исход заметно выше (sharp_edge_pct >= 1.5%),
    сигнал подтверждён резким рынком.
    """
    if not isinstance(pinnacle_odds_map, dict) or market not in pinnacle_odds_map:
        return None
    pmk = pinnacle_odds_map.get(market)
    if not isinstance(pmk, dict) or selection not in pmk:
        return None
    novig, _ = remove_vig(pmk)
    if selection not in novig:
        return None

    pin_odds = float(pmk[selection])
    pin_prob = float(novig[selection])
    sharp_ev_pct = round((pin_prob * float(soft_consensus_odds) - 1.0) * 100.0, 2)
    return {
        "pinnacle_odds": round(pin_odds, 3),
        "pinnacle_prob_pct": round(pin_prob * 100.0, 1),
        "sharp_edge_pct": sharp_ev_pct,
        "sharp_agrees": sharp_ev_pct >= 1.5,
    }


class SharpOddsClient:
    """
    Клиент Sharp Line (Pinnacle):
    - Основной: The Odds API (THE_ODDS_API_KEY, кэш 2ч, 1X2 + OU_2_5).
    - Резервный/дополнительный: OddsPapi (ODDSPAPI_API_KEY, если задан).
    """

    def __init__(self, session, api_key: str = "", oddspapi_key: str = ""):
        self.session = session
        self.api_key = (api_key or "").strip()
        self.oddspapi_key = (oddspapi_key or "").strip()
        self.last_remaining_credits: str | None = None

    async def fetch_pinnacle_map(self, max_leagues: int = 8) -> dict[tuple[str, str], dict]:
        if not self.api_key and not self.oddspapi_key:
            return {}
        ck = f"sharp:pinnacle_map_v36:{max_leagues}"
        cached = _cache_get(ck)
        if cached is not None:
            return cached

        out: dict[tuple[str, str], dict] = {}
        if self.api_key:
            for sk in SPORT_KEYS[:max_leagues]:
                try:
                    async with self.session.get(
                        f"{THE_ODDS_API_BASE}/sports/{sk}/odds/",
                        params={
                            "apiKey": self.api_key,
                            "regions": "eu",
                            "markets": "h2h,totals",
                            "bookmakers": "pinnacle",
                        },
                        timeout=aiohttp.ClientTimeout(total=10),
                    ) as resp:
                        rem = resp.headers.get("x-requests-remaining")
                        if rem is not None:
                            self.last_remaining_credits = str(rem)
                        if resp.status != 200:
                            continue
                        rows = await resp.json()
                        for ev in (rows or []):
                            ht = str(ev.get("home_team") or "")
                            at = str(ev.get("away_team") or "")
                            entry: dict[str, dict[str, float]] = {}
                            for bk in (ev.get("bookmakers") or []):
                                if bk.get("key") != "pinnacle":
                                    continue
                                for mk in (bk.get("markets") or []):
                                    mkey = mk.get("key")
                                    if mkey == "h2h":
                                        m1: dict[str, float] = {}
                                        for o in (mk.get("outcomes") or []):
                                            nm = str(o.get("name") or "")
                                            pr = float(o.get("price") or 0)
                                            if pr <= 1.01:
                                                continue
                                            if nm == ht:
                                                m1["HOME"] = round(pr, 3)
                                            elif nm == at:
                                                m1["AWAY"] = round(pr, 3)
                                            elif nm.lower() == "draw":
                                                m1["DRAW"] = round(pr, 3)
                                        if len(m1) == 3:
                                            entry["1X2"] = m1
                                    elif mkey == "totals":
                                        mo: dict[str, float] = {}
                                        for o in (mk.get("outcomes") or []):
                                            pt = o.get("point")
                                            if pt is not None and abs(float(pt) - 2.5) > 0.01:
                                                continue
                                            nm = str(o.get("name") or "").strip().lower()
                                            pr = float(o.get("price") or 0)
                                            if pr <= 1.01:
                                                continue
                                            if nm == "over":
                                                mo["OVER"] = round(pr, 3)
                                            elif nm == "under":
                                                mo["UNDER"] = round(pr, 3)
                                        if len(mo) == 2:
                                            entry["OU_2_5"] = mo
                            if entry:
                                out[(_norm_t(ht), _norm_t(at))] = entry
                except Exception:
                    continue

        # Опциональный фолбэк на OddsPapi, если задан ODDSPAPI_API_KEY и The Odds API пуст
        if not out and self.oddspapi_key:
            try:
                async with self.session.get(
                    f"{ODDSPAPI_BASE}/fixtures",
                    params={"sportId": 10, "apiKey": self.oddspapi_key},
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        rows = data if isinstance(data, list) else (data.get("fixtures") or data.get("data") or [])
                        for fx in rows[:80]:
                            if not isinstance(fx, dict):
                                continue
                            ht = str(fx.get("participant1Name") or fx.get("homeTeam") or "")
                            at = str(fx.get("participant2Name") or fx.get("awayTeam") or "")
                            pin = ((fx.get("bookmakerOdds") or {}).get("pinnacle") or {}).get("markets") or {}
                            if ht and at and isinstance(pin, dict):
                                m1_p = pin.get("101") or pin.get("1x2") or {}
                                outs = m1_p.get("outcomes") if isinstance(m1_p, dict) else {}
                                if isinstance(outs, dict):
                                    o1 = float(((outs.get("101") or outs.get("home") or {}).get("players") or {}).get("0", {}).get("price") or 0)
                                    ox = float(((outs.get("102") or outs.get("draw") or {}).get("players") or {}).get("0", {}).get("price") or 0)
                                    o2 = float(((outs.get("103") or outs.get("away") or {}).get("players") or {}).get("0", {}).get("price") or 0)
                                    if o1 > 1.01 and ox > 1.01 and o2 > 1.01:
                                        out[(_norm_t(ht), _norm_t(at))] = {"1X2": {"HOME": round(o1, 3), "DRAW": round(ox, 3), "AWAY": round(o2, 3)}}
            except Exception:
                pass

        if out:
            _cache_set(ck, out, 7200)
        return out

    async def health_check(self) -> tuple[bool, int, str]:
        if not self.api_key and not self.oddspapi_key:
            return False, 0, "Опционально: укажите THE_ODDS_API_KEY (или ODDSPAPI_API_KEY) в .env"
        t0 = time.perf_counter()
        mp = await self.fetch_pinnacle_map(max_leagues=2)
        ms = int((time.perf_counter() - t0) * 1000)
        if mp:
            rem_s = f" | ост. квота: {self.last_remaining_credits}" if self.last_remaining_credits else ""
            return True, ms, f"Pinnacle Sharp Line активна | матчей: {len(mp)}{rem_s}"
        return False, ms, "Ключ не принят или нет активных рынков Pinnacle"
