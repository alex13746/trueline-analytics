from datetime import datetime, timezone
import time
from typing import Any

try:
    import aiohttp
except ImportError:
    aiohttp = None  # type: ignore

from collectors.bzzoiro import _cache_get, _cache_set

GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

HEADERS = {
    "User-Agent": "TrueLineStats/3.5 (+https://trueline.local)",
    "Accept": "application/json",
}


# Координаты футбольных столиц мира (фолбэк, когда у стадиона не указаны координаты/город)
COUNTRY_DEFAULT_COORDS: dict[str, tuple[float, float]] = {
    "england": (51.51, -0.13), "united kingdom": (51.51, -0.13), "uk": (51.51, -0.13),
    "scotland": (55.86, -4.25), "wales": (51.48, -3.18), "northern ireland": (54.60, -5.93),
    "spain": (40.42, -3.70), "italy": (45.46, 9.19), "germany": (50.94, 6.96),
    "france": (48.86, 2.35), "netherlands": (52.37, 4.90), "portugal": (38.72, -9.14),
    "belgium": (50.85, 4.35), "turkey": (41.01, 28.98), "türkiye": (41.01, 28.98),
    "greece": (37.98, 23.73), "russia": (55.76, 37.62), "россия": (55.76, 37.62),
    "austria": (48.21, 16.37), "switzerland": (47.37, 8.54), "poland": (52.23, 21.01),
    "czechia": (50.08, 14.44), "czech republic": (50.08, 14.44), "denmark": (55.68, 12.57),
    "sweden": (59.33, 18.07), "norway": (59.91, 10.75), "finland": (60.17, 24.94),
    "croatia": (45.81, 15.98), "serbia": (44.82, 20.46), "ukraine": (50.45, 30.52),
    "romania": (44.43, 26.10), "hungary": (47.50, 19.04), "bulgaria": (42.70, 23.32),
    "ireland": (53.35, -6.26), "israel": (32.09, 34.78), "cyprus": (35.19, 33.38),
    "brazil": (-23.55, -46.63), "argentina": (-34.60, -58.38), "colombia": (4.71, -74.07),
    "chile": (-33.45, -70.67), "uruguay": (-34.90, -56.16), "peru": (-12.05, -77.04),
    "ecuador": (-0.18, -78.47), "paraguay": (-25.26, -57.58), "mexico": (19.43, -99.13),
    "usa": (40.71, -74.01), "united states": (40.71, -74.01), "canada": (43.65, -79.38),
    "japan": (35.68, 139.69), "south korea": (37.57, 126.98), "korea republic": (37.57, 126.98),
    "china": (31.23, 121.47), "australia": (-33.87, 151.21), "saudi arabia": (24.71, 46.68),
    "uae": (25.20, 55.27), "qatar": (25.29, 51.53), "egypt": (30.04, 31.24),
    "morocco": (33.57, -7.59), "south africa": (-26.20, 28.05), "nigeria": (6.52, 3.38),
    "india": (19.08, 72.88), "thailand": (13.76, 100.50), "indonesia": (-6.21, 106.85),
    "belarus": (53.90, 27.57), "kazakhstan": (43.24, 76.89), "georgia": (41.72, 44.78),
    "armenia": (40.18, 44.51), "azerbaijan": (40.41, 49.87), "uzbekistan": (41.30, 69.24),
}


def fallback_coords_for_country(country: str | None) -> tuple[float, float] | None:
    if not country:
        return None
    low = country.strip().lower()
    if low in COUNTRY_DEFAULT_COORDS:
        return COUNTRY_DEFAULT_COORDS[low]
    for k, v in COUNTRY_DEFAULT_COORDS.items():
        if k in low or low in k:
            return v
    return None

WMO_DESC_RU = {
    0: "Ясно",
    1: "Преимущественно ясно",
    2: "Переменная облачность",
    3: "Пасмурно",
    45: "Туман",
    48: "Изморозь",
    51: "Лёгкая морось",
    53: "Морось",
    55: "Сильная морось",
    61: "Небольшой дождь",
    63: "Дождь",
    65: "Сильный ливень",
    71: "Небольшой снег",
    73: "Снег",
    75: "Сильный снегопад",
    80: "Ливневый дождь",
    81: "Сильный ливень",
    82: "Шквальный ливень",
    85: "Снежный заряд",
    86: "Сильная метель",
    95: "Гроза",
    96: "Гроза с градом",
    99: "Сильная гроза с градом",
}


def compute_weather_xg_adjustment(weather: dict | None) -> tuple[float, list[str]]:
    """
    Рассчитывает консервативный множитель для ожидаемых голов (xG / λ) по данным Open-Meteo:
    - Сильный ветер (>9 м/с) сбивает навесы и дальние удары (-4%..-9%).
    - Обильные осадки (>2 мм/ч) замедляют мяч и снижают точность (-4%..-8%).
    - Сильный мороз (<-5°C) или сильная жара (>32°C) снижают темп (-3%..-6%).
    Возвращает (multiplier in [0.85, 1.0], list_of_factors_ru).
    """
    if not isinstance(weather, dict):
        return 1.0, []

    mult = 1.0
    notes: list[str] = []

    wind = weather.get("wind_ms")
    precip = weather.get("precip_mm")
    temp = weather.get("temp_c")
    wmo = weather.get("wmo_code")

    if wind is not None:
        w = float(wind)
        if w >= 13.0:
            mult *= 0.91
            notes.append(f"Штормовой ветер {w:.1f} м/с (−9% к голам)")
        elif w >= 9.0:
            mult *= 0.95
            notes.append(f"Сильный ветер {w:.1f} м/с (−5% к голам)")

    if precip is not None:
        p = float(precip)
        if p >= 5.0:
            mult *= 0.92
            notes.append(f"Сильный ливень {p:.1f} мм/ч (−8% к голам)")
        elif p >= 1.8:
            mult *= 0.96
            notes.append(f"Осадки {p:.1f} мм/ч (−4% к голам)")
    elif wmo in (65, 75, 82, 86, 95, 96, 99):
        mult *= 0.93
        notes.append(f"{WMO_DESC_RU.get(wmo, 'Непогода')} (−7% к голам)")

    if temp is not None:
        t = float(temp)
        if t <= -10.0:
            mult *= 0.94
            notes.append(f"Сильный мороз {t:.0f}°C (−6% к голам)")
        elif t <= -5.0:
            mult *= 0.97
            notes.append(f"Мороз {t:.0f}°C (−3% к голам)")
        elif t >= 33.0:
            mult *= 0.96
            notes.append(f"Жара +{t:.0f}°C (−4% к голам)")

    return round(max(0.85, min(1.0, mult)), 4), notes


class OpenMeteoClient:
    """Асинхронный клиент Open-Meteo (почасовой прогноз ветра, осадков и температуры без API-ключа)."""

    def __init__(self, session):
        self.session = session

    async def health_check(self) -> tuple[bool, int, str]:
        t0 = time.perf_counter()
        try:
            async with self.session.get(
                FORECAST_URL,
                params={"latitude": 59.93, "longitude": 30.31, "current": "temperature_2m,wind_speed_10m", "wind_speed_unit": "ms"},
                headers=HEADERS,
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                ms = int((time.perf_counter() - t0) * 1000)
                if resp.status == 200:
                    d = await resp.json()
                    cur = d.get("current") or {}
                    return True, ms, f"Без ключа (CC BY 4.0) | тест СПб: {cur.get('temperature_2m')}°C, ветер {cur.get('wind_speed_10m')} м/с"
                return False, ms, f"HTTP {resp.status}"
        except Exception as e:
            return False, int((time.perf_counter() - t0) * 1000), f"Ошибка: {str(e)[:90]}"

    async def geocode_city(self, city_name: str) -> tuple[float, float] | None:
        clean = (city_name or "").strip()
        if len(clean) < 2:
            return None
        ck = f"om:geo:{clean.lower()}"
        cached = _cache_get(ck)
        if cached is not None:
            return None if cached == "__NONE__" else cached

        try:
            async with self.session.get(
                GEO_URL,
                params={"name": clean, "count": 1, "language": "ru", "format": "json"},
                headers=HEADERS,
                timeout=aiohttp.ClientTimeout(total=8),
            ) as resp:
                if resp.status != 200:
                    _cache_set(ck, "__NONE__", 3600)
                    return None
                data = await resp.json()
                results = data.get("results") or []
                if not results:
                    _cache_set(ck, "__NONE__", 86400)
                    return None
                lat = float(results[0]["latitude"])
                lon = float(results[0]["longitude"])
                _cache_set(ck, (lat, lon), 86400 * 14)
                return (lat, lon)
        except Exception:
            return None

    async def get_kickoff_weather(
        self,
        kickoff_utc: datetime,
        lat: float | None = None,
        lon: float | None = None,
        city: str | None = None,
    ) -> dict | None:
        """Возвращает точный прогноз погоды на час начала матча (температура, ветер м/с, осадки мм/ч, влажность)."""
        if lat is None or lon is None:
            if not city:
                return None
            coords = await self.geocode_city(city)
            if not coords:
                return None
            lat, lon = coords

        ko = kickoff_utc if kickoff_utc.tzinfo else kickoff_utc.replace(tzinfo=timezone.utc)
        ko = ko.astimezone(timezone.utc)
        now = datetime.now(timezone.utc)
        diff_days = (ko - now).total_seconds() / 86400.0
        # Open-Meteo forecast покрывает от -1 дня до +15 дней
        if diff_days < -1.0 or diff_days > 15.0:
            return None

        target_hour = ko.strftime("%Y-%m-%dT%H:00")
        date_str = ko.strftime("%Y-%m-%d")
        ck = f"om:fc:{lat:.2f}:{lon:.2f}:{date_str}"
        data = _cache_get(ck)
        if data is None:
            try:
                async with self.session.get(
                    FORECAST_URL,
                    params={
                        "latitude": round(lat, 4),
                        "longitude": round(lon, 4),
                        "hourly": "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
                        "wind_speed_unit": "ms",
                        "timezone": "UTC",
                        "start_date": date_str,
                        "end_date": date_str,
                    },
                    headers=HEADERS,
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as resp:
                    if resp.status != 200:
                        return None
                    data = await resp.json()
                    _cache_set(ck, data, 10800)
            except Exception:
                return None

        hourly = data.get("hourly") if isinstance(data, dict) else None
        if not isinstance(hourly, dict):
            return None
        times = hourly.get("time") or []
        if not times:
            return None

        idx = times.index(target_hour) if target_hour in times else min(ko.hour, len(times) - 1)

        def _pick(key: str):
            arr = hourly.get(key) or []
            return arr[idx] if idx < len(arr) else None

        wmo = _pick("weather_code")
        temp = _pick("temperature_2m")
        wind = _pick("wind_speed_10m")
        precip = _pick("precipitation")
        hum = _pick("relative_humidity_2m")

        return {
            "source": "open-meteo",
            "temp_c": round(float(temp), 1) if temp is not None else None,
            "wind_ms": round(float(wind), 1) if wind is not None else None,
            "precip_mm": round(float(precip), 1) if precip is not None else None,
            "humidity_pct": int(round(float(hum))) if hum is not None else None,
            "wmo_code": int(wmo) if wmo is not None else None,
            "description": WMO_DESC_RU.get(int(wmo), "Облачно") if wmo is not None else "Погода",
        }

    @staticmethod
    def _extract_hour_weather(data: dict | None, ko: datetime, source_note: str = "open-meteo") -> dict | None:
        if not isinstance(data, dict):
            return None
        hourly = data.get("hourly")
        if not isinstance(hourly, dict):
            return None
        times = hourly.get("time") or []
        if not times:
            return None
        target_hour = ko.strftime("%Y-%m-%dT%H:00")
        idx = times.index(target_hour) if target_hour in times else min(ko.hour, len(times) - 1)

        def _pick(key: str):
            arr = hourly.get(key) or []
            return arr[idx] if idx < len(arr) else None

        wmo = _pick("weather_code")
        temp = _pick("temperature_2m")
        wind = _pick("wind_speed_10m")
        precip = _pick("precipitation")
        hum = _pick("relative_humidity_2m")
        return {
            "source": source_note,
            "temp_c": round(float(temp), 1) if temp is not None else None,
            "wind_ms": round(float(wind), 1) if wind is not None else None,
            "precip_mm": round(float(precip), 1) if precip is not None else None,
            "humidity_pct": int(round(float(hum))) if hum is not None else None,
            "wmo_code": int(wmo) if wmo is not None else None,
            "description": WMO_DESC_RU.get(int(wmo), "Облачно") if wmo is not None else "Погода",
        }

    async def get_kickoff_weather_batch(
        self,
        items: list[dict],
        chunk_size: int = 35,
    ) -> dict[Any, dict]:
        """
        Пакетный запрос погоды Open-Meteo сразу для всех матчей мира (до 35 локаций за 1 HTTP-запрос).
        Каждый элемент items: {"key": any_id, "kickoff_utc": datetime, "lat": float|None, "lon": float|None, "city": str|None, "country": str|None}.
        Возвращает {key: weather_dict}.
        """
        now = datetime.now(timezone.utc)
        results: dict[Any, dict] = {}
        # Группируем некэшированные запросы по дате (YYYY-MM-DD), чтобы в одном batch-вызове были одинаковые start_date/end_date
        pending_by_date: dict[str, list[dict]] = {}

        for it in (items or []):
            key = it.get("key")
            ko = it.get("kickoff_utc")
            if key is None or not isinstance(ko, datetime):
                continue
            ko_utc = ko.replace(tzinfo=timezone.utc) if ko.tzinfo is None else ko.astimezone(timezone.utc)
            diff_days = (ko_utc - now).total_seconds() / 86400.0
            if diff_days < -1.0 or diff_days > 15.0:
                continue

            lat = it.get("lat")
            lon = it.get("lon")
            src = "open-meteo"
            if (lat is None or lon is None) and it.get("city"):
                coords = await self.geocode_city(str(it["city"]))
                if coords:
                    lat, lon = coords
            if (lat is None or lon is None) and it.get("country"):
                coords = fallback_coords_for_country(str(it["country"]))
                if coords:
                    lat, lon = coords
                    src = "open-meteo-region"
            if lat is None or lon is None:
                continue

            date_str = ko_utc.strftime("%Y-%m-%d")
            ck = f"om:fc:{float(lat):.2f}:{float(lon):.2f}:{date_str}"
            cached = _cache_get(ck)
            if cached is not None:
                w = self._extract_hour_weather(cached, ko_utc, source_note=src)
                if w:
                    results[key] = w
                continue

            pending_by_date.setdefault(date_str, []).append({
                "key": key,
                "ko": ko_utc,
                "lat": round(float(lat), 4),
                "lon": round(float(lon), 4),
                "ck": ck,
                "src": src,
            })

        for date_str, bucket in pending_by_date.items():
            # Дедупликация одинаковых координат (округляем до 0.01 град) внутри одного дня
            uniq_by_ck: dict[str, list[dict]] = {}
            for entry in bucket:
                uniq_by_ck.setdefault(entry["ck"], []).append(entry)

            uniq_keys = list(uniq_by_ck.keys())
            for i in range(0, len(uniq_keys), chunk_size):
                chunk_cks = uniq_keys[i : i + chunk_size]
                reps = [uniq_by_ck[ck][0] for ck in chunk_cks]
                lats = ",".join(str(r["lat"]) for r in reps)
                lons = ",".join(str(r["lon"]) for r in reps)
                try:
                    async with self.session.get(
                        FORECAST_URL,
                        params={
                            "latitude": lats,
                            "longitude": lons,
                            "hourly": "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
                            "wind_speed_unit": "ms",
                            "timezone": "UTC",
                            "start_date": date_str,
                            "end_date": date_str,
                        },
                        headers=HEADERS,
                        timeout=aiohttp.ClientTimeout(total=15),
                    ) as resp:
                        if resp.status != 200:
                            continue
                        payload = await resp.json()
                except Exception:
                    continue

                loc_responses = payload if isinstance(payload, list) else ([payload] if isinstance(payload, dict) else [])
                for ck, loc_data in zip(chunk_cks, loc_responses):
                    if isinstance(loc_data, dict) and loc_data.get("hourly"):
                        _cache_set(ck, loc_data, 10800)
                        for entry in uniq_by_ck[ck]:
                            w = self._extract_hour_weather(loc_data, entry["ko"], source_note=entry["src"])
                            if w:
                                results[entry["key"]] = w

        return results
