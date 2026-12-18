from collections import defaultdict
from datetime import datetime, timezone
import math
import random
import re
from core.math_engine import compute_match_probabilities, estimate_expected_goals

# Словарь русских названий клубов и частых запросов -> точные латинские запросы для Bzzoiro
RU_CLUB_SEARCH_MAP: dict[str, str] = {
    "зенит": "Zenit",
    "спартак": "Spartak Moscow",
    "цска": "CSKA Moscow",
    "краснодар": "Krasnodar",
    "динамо": "Dynamo Moscow",
    "динамо москва": "Dynamo Moscow",
    "динамо махачкала": "Dinamo Makhachkala",
    "локомотив": "Lokomotiv Moscow",
    "ростов": "Rostov",
    "рубин": "Rubin Kazan",
    "крылья советов": "Krylya Sovetov",
    "крылья": "Krylya Sovetov",
    "ахмат": "Akhmat Grozny",
    "акрон": "Akron Togliatti",
    "пари нн": "Nizhny Novgorod",
    "нижний новгород": "Nizhny Novgorod",
    "оренбург": "Orenburg",
    "факел": "Fakel",
    "химки": "Khimki",
    "балтика": "Baltika",
    "сочи": "Sochi",
    "урал": "Ural",
    "торпедо": "Torpedo Moscow",
    "арсенал тула": "Arsenal Tula",
    "енисей": "Enisey",
    "родина": "Rodina",
    "черноморец": "Chernomorets",
    "ска хабаровск": "SKA Khabarovsk",
    "шинник": "Shinnik",
    "алания": "Alania",
    "нефтехимик": "Neftekhimik",
    "ротор": "Rotor",
    "чайка": "Chayka",
    "уфа": "Ufa",
    "сокол": "Sokol",
    "тюмень": "Tyumen",
    "камаз": "KAMAZ",
    # Популярные европейские клубы для удобства русского поиска
    "арсенал": "Arsenal",
    "ливерпуль": "Liverpool",
    "челси": "Chelsea",
    "манчестер сити": "Manchester City",
    "манчестер юнайтед": "Manchester United",
    "тоттенхэм": "Tottenham",
    "реал мадрид": "Real Madrid",
    "барселона": "Barcelona",
    "атлетико": "Atletico Madrid",
    "бавария": "Bayern",
    "боруссия": "Borussia Dortmund",
    "ювентус": "Juventus",
    "милан": "AC Milan",
    "интер": "Inter",
    "наполи": "Napoli",
    "рома": "AS Roma",
    "лацио": "Lazio",
    "псж": "Paris Saint-Germain",
}

CYR_TO_LAT: dict[str, str] = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}

# Синонимы латинских написаний российских клубов между SStats и Bzzoiro
LATIN_CLUB_SYNONYMS: dict[str, list[str]] = {
    "zenit": ["zenit st. petersburg", "zenit saint petersburg", "zenit"],
    "spartak": ["spartak moscow", "fk spartak moskva", "spartak moskva"],
    "cska": ["cska moscow", "pfc cska moscow", "cska moskva"],
    "krasnodar": ["krasnodar", "fk krasnodar", "fc krasnodar"],
    "lokomotiv": ["lokomotiv moscow", "lokomotiv moskva"],
    "dynamo moscow": ["dynamo moscow", "dinamo moscow", "dinamo moskva"],
    "dinamo makhachkala": ["dinamo makhachkala", "dynamo makhachkala", "makhachkala"],
    "rostov": ["rostov", "fk rostov", "fc rostov"],
    "rubin": ["rubin kazan", "rubin"],
    "krylya": ["krylya sovetov", "krylia sovetov", "samara"],
    "akhmat": ["akhmat grozny", "akhmat"],
    "akron": ["akron togliatti", "akron tolyatti", "akron"],
    "nizhny novgorod": ["pari nizhny novgorod", "nizhny novgorod", "pari nn"],
    "orenburg": ["orenburg", "fk orenburg"],
    "fakel": ["fakel voronezh", "fakel"],
    "khimki": ["khimki", "fk khimki"],
    "baltika": ["baltika kaliningrad", "baltika"],
    "sochi": ["sochi", "pfc sochi", "fk sochi"],
    "ural": ["ural yekaterinburg", "ural ekaterinburg", "ural"],
    "torpedo": ["torpedo moscow", "torpedo moskva"],
    "arsenal tula": ["arsenal tula"],
    "enisey": ["enisey krasnoyarsk", "yenisey", "enisey"],
    "rodina": ["rodina moscow", "rodina"],
    "chernomorets": ["chernomorets novorossiysk", "chernomorets"],
    "ska khabarovsk": ["ska khabarovsk", "ska-khabarovsk"],
}

RESERVE_TOKENS = ("-2", " ii", " u19", " u20", " u21", " u23", " youth", " reserve", " women", "(w)", " b ")


def has_cyrillic(text: str) -> bool:
    return bool(re.search(r"[а-яёА-ЯЁ]", text or ""))


def transliterate_cyrillic(text: str) -> str:
    out: list[str] = []
    for ch in (text or "").strip().lower():
        out.append(CYR_TO_LAT.get(ch, ch))
    return re.sub(r"\s+", " ", "".join(out)).strip()


_REV_I18N_CACHE: dict[str, str] | None = None


def _get_rev_i18n_map() -> dict[str, str]:
    global _REV_I18N_CACHE
    if _REV_I18N_CACHE is not None:
        return _REV_I18N_CACHE
    mp: dict[str, str] = {}
    try:
        from core.i18n_ru import PEOPLE_RU, TEAMS_RU
        for en_k, ru_v in TEAMS_RU.items():
            rk = ru_v.strip().lower()
            if rk not in mp or len(en_k) < len(mp[rk]):
                mp[rk] = en_k
        for en_k, ru_v in PEOPLE_RU.items():
            rk = ru_v.strip().lower()
            if rk not in mp or len(en_k) > len(mp[rk]):
                mp[rk] = en_k
    except Exception:
        pass
    mp.update(RU_CLUB_SEARCH_MAP)
    _REV_I18N_CACHE = mp
    return mp


def translate_russian_query(query: str) -> str:
    """Преобразует русский поисковый запрос в латиницу для Bzzoiro API (400+ клубов, звёзды, тренеры)."""
    clean = re.sub(r"\s+", " ", (query or "").strip())
    if not has_cyrillic(clean):
        return clean
    low = clean.lower()
    rev = _get_rev_i18n_map()
    if low in rev:
        return rev[low]
    for ru_key, lat_val in sorted(rev.items(), key=lambda kv: len(kv[0]), reverse=True):
        if len(ru_key) >= 4 and (low.startswith(ru_key) or ru_key.startswith(low)):
            return lat_val
    return transliterate_cyrillic(clean)


def is_reserve_or_youth_name(name: str) -> bool:
    low = f" {(name or '').lower()} "
    return any(tok in low for tok in RESERVE_TOKENS)


def rank_search_teams(teams: list[dict], prefer_russia: bool = False) -> list[dict]:
    """Сортирует результаты поиска клубов: взрослые команды выше дублей (-2/U20), при русском запросе РФ выше."""
    def _key(t: dict):
        name = str(t.get("name") or "")
        country = str(t.get("country") or "").lower()
        is_res = 1 if is_reserve_or_youth_name(name) else 0
        no_country = 1 if not country else 0
        not_ru = 0 if (prefer_russia and "russ" in country) else (1 if prefer_russia else 0)
        return (is_res, not_ru, no_country, len(name))

    return sorted(teams, key=_key)


def _norm_club(name: str) -> str:
    s = re.sub(r"[^a-z0-9\s]", " ", (name or "").lower())
    # Убираем типовые префиксы клубов
    words = [w for w in s.split() if w not in ("fc", "fk", "pfc", "pfk", "sc", "sk", "cf", "ac")]
    return " ".join(words).strip()


def match_russian_team_to_bzz(team_name: str, bzz_ru_teams: list[dict]) -> int | None:
    """
    Сопоставляет название российского клуба (латиницей из SStats или кириллицей из footbolno.ru)
    с его ID в Bzzoiro (для эмблем, составов и профилей).
    """
    if not team_name or not bzz_ru_teams:
        return None
    lat_name = translate_russian_query(team_name) if has_cyrillic(team_name) else team_name
    target_raw = lat_name.strip().lower()
    target_norm = _norm_club(target_raw)

    # Кандидаты: сначала взрослые команды (не -2/U20)
    senior = [t for t in bzz_ru_teams if not is_reserve_or_youth_name(str(t.get("name") or ""))]
    pool = senior if senior else bzz_ru_teams

    # 1) Точное совпадение нормализованных названий
    for t in pool:
        if _norm_club(str(t.get("name") or "")) == target_norm:
            return int(t["id"])

    # 2) Проверка по словарю синонимов
    for canonical, syns in LATIN_CLUB_SYNONYMS.items():
        if any(s in target_raw or target_norm == _norm_club(s) for s in syns):
            for t in pool:
                tn = str(t.get("name") or "").lower()
                if any(s in tn for s in syns) or canonical in tn:
                    return int(t["id"])

    # 3) Совпадение по ключевому слову (>= 4 символов)
    t_words = [w for w in target_norm.split() if len(w) >= 4 and w not in ("moscow", "moskva", "saint", "petersburg", "city")]
    if t_words:
        best_id = None
        best_score = 0
        for t in pool:
            bn = _norm_club(str(t.get("name") or ""))
            b_words = set(bn.split())
            score = sum(1 for w in t_words if w in b_words or w in bn)
            if score > best_score:
                best_score = score
                best_id = int(t["id"])
        if best_id and best_score >= 1:
            return best_id
    return None


def _rpl_zones(league_id: int, num_teams: int) -> list[dict]:
    if league_id == 235:
        return [
            {"key": "champ", "label": "Чемпионство (1 место)", "type": "qualification", "from": 1, "to": 1},
            {"key": "top3", "label": "Медали / Топ-3", "type": "promotion", "from": 2, "to": 3},
            {"key": "playoff", "label": "Стыковые матчи", "type": "playoff", "from": max(1, num_teams - 3), "to": max(1, num_teams - 2)},
            {"key": "rel", "label": "Прямой вылет", "type": "relegation", "from": max(1, num_teams - 1), "to": num_teams},
        ]
    if league_id == 236:
        return [
            {"key": "promo", "label": "Выход в РПЛ", "type": "promotion", "from": 1, "to": 2},
            {"key": "playoff", "label": "Стыки за РПЛ", "type": "playoff", "from": 3, "to": 4},
            {"key": "rel", "label": "Зона вылета", "type": "relegation", "from": max(1, num_teams - 2), "to": num_teams},
        ]
    return []


def _zone_for_pos(pos: int, zones: list[dict]) -> dict | None:
    for z in zones:
        if int(z["from"]) <= pos <= int(z["to"]):
            return {"key": z["key"], "label": z["label"], "type": z["type"]}
    return None


def filter_current_ru_season_games(finished_games: list[dict], reference_dt: datetime | None = None) -> tuple[list[dict], str]:
    """
    Отбирает матчи текущего российского сезона (Осень-Весна: с 1 июля по 30 июня).
    Например, в декабре 2026 текущий сезон — 2026/27 (матчи с 2026-07-01).
    """
    now = reference_dt or datetime.now(timezone.utc)
    start_year = now.year if now.month >= 7 else (now.year - 1)
    season_start = datetime(start_year, 7, 1, tzinfo=timezone.utc)
    label = f"{start_year}/{str(start_year + 1)[-2:]}"

    dedup: dict[int, dict] = {}
    for g in finished_games:
        if g.get("home_goals") is None or g.get("away_goals") is None:
            continue
        ko = g.get("kickoff_at")
        if isinstance(ko, str):
            ko = datetime.fromisoformat(ko.replace("Z", "+00:00"))
        if ko and ko.tzinfo is None:
            ko = ko.replace(tzinfo=timezone.utc)
        if ko and ko >= season_start:
            dedup[int(g["external_id"])] = g

    if dedup:
        return sorted(dedup.values(), key=lambda x: str(x.get("kickoff_at", ""))), label

    # Фолбэк: если новый сезон ещё не начался (например, июль до 1-го тура), берём прошлый сезон
    prev_start = datetime(start_year - 1, 7, 1, tzinfo=timezone.utc)
    for g in finished_games:
        if g.get("home_goals") is None or g.get("away_goals") is None:
            continue
        ko = g.get("kickoff_at")
        if isinstance(ko, str):
            ko = datetime.fromisoformat(ko.replace("Z", "+00:00"))
        if ko and ko.tzinfo is None:
            ko = ko.replace(tzinfo=timezone.utc)
        if ko and prev_start <= ko < season_start:
            dedup[int(g["external_id"])] = g
    return sorted(dedup.values(), key=lambda x: str(x.get("kickoff_at", ""))), f"{start_year - 1}/{str(start_year)[-2:]}"


def build_russian_standings_and_projections(
    league_id: int,
    finished_games: list[dict],
    upcoming_games: list[dict],
    bzz_ru_teams: list[dict],
    img_url_fn,
    n_sims: int = 2000,
    seed: int = 2026,
) -> tuple[dict, dict | None, str]:
    """
    Строит полноценную турнирную таблицу и прогноз итогов сезона (Монте-Карло)
    для российской лиги по данным SStats.net + эмблемам и ID клубов из Bzzoiro.
    """
    season_finished, season_label = filter_current_ru_season_games(finished_games)
    if not season_finished:
        return {"is_grouped": False, "tables": [], "zones": []}, None, season_label

    # Агрегируем таблицу и силу команд
    stats: dict[str, dict] = {}
    played_pairs: set[tuple[str, str]] = set()
    all_h_goals: list[float] = []
    all_a_goals: list[float] = []

    def _slot(name: str, sstats_tid: int) -> dict:
        if name not in stats:
            bzz_tid = match_russian_team_to_bzz(name, bzz_ru_teams)
            stats[name] = {
                "team_name": name,
                "sstats_team_id": sstats_tid,
                "team_id": bzz_tid or 0,
                "logo": img_url_fn("team", bzz_tid) if bzz_tid else None,
                "played": 0, "won": 0, "drawn": 0, "lost": 0,
                "gf": 0, "ga": 0, "points": 0,
                "form": [],
                "glicko": None,
                "gf_list": [], "ga_list": [],
            }
        return stats[name]

    for g in season_finished:
        h = str(g["home_team"])
        a = str(g["away_team"])
        hg = int(g["home_goals"])
        ag = int(g["away_goals"])
        played_pairs.add((h, a))
        all_h_goals.append(float(hg))
        all_a_goals.append(float(ag))

        hs = _slot(h, int(g.get("home_team_id") or 0))
        as_ = _slot(a, int(g.get("away_team_id") or 0))
        hs["played"] += 1
        as_["played"] += 1
        hs["gf"] += hg
        hs["ga"] += ag
        as_["gf"] += ag
        as_["ga"] += hg
        hs["gf_list"].append(float(hg))
        hs["ga_list"].append(float(ag))
        as_["gf_list"].append(float(ag))
        as_["ga_list"].append(float(hg))

        if g.get("home_glicko"):
            hs["glicko"] = float(g["home_glicko"])
        if g.get("away_glicko"):
            as_["glicko"] = float(g["away_glicko"])

        if hg > ag:
            hs["won"] += 1; hs["points"] += 3; hs["form"].append("W")
            as_["lost"] += 1; as_["form"].append("L")
        elif hg == ag:
            hs["drawn"] += 1; hs["points"] += 1; hs["form"].append("D")
            as_["drawn"] += 1; as_["points"] += 1; as_["form"].append("D")
        else:
            as_["won"] += 1; as_["points"] += 3; as_["form"].append("W")
            hs["lost"] += 1; hs["form"].append("L")

    team_names = list(stats.keys())
    n_teams = len(team_names)
    zones = _rpl_zones(league_id, n_teams)

    sorted_teams = sorted(
        stats.values(),
        key=lambda x: (x["points"], x["won"], x["gf"] - x["ga"], x["gf"]),
        reverse=True,
    )

    table_rows = []
    for pos, t in enumerate(sorted_teams, start=1):
        gd = t["gf"] - t["ga"]
        table_rows.append({
            "position": pos,
            "team_id": t["team_id"],
            "sstats_team_id": t["sstats_team_id"],
            "team_name": t["team_name"],
            "logo": t["logo"],
            "played": t["played"],
            "won": t["won"],
            "drawn": t["drawn"],
            "lost": t["lost"],
            "gf": t["gf"],
            "ga": t["ga"],
            "gd": gd,
            "points": t["points"],
            "ppg": round(t["points"] / t["played"], 2) if t["played"] > 0 else 0.0,
            "form": t["form"][-5:],
            "live": False,
            "zone": _zone_for_pos(pos, zones),
        })

    standings_norm = {
        "is_grouped": False,
        "tables": [{"name": "", "rows": table_rows, "zones": zones}],
        "zones": zones,
    }

    # --- Monte Carlo симуляции оставшегося календаря ---
    remaining_pairs: list[tuple[str, str]] = []
    # Сначала пробуем взять реальные оставшиеся пары из двухкругового турнира (каждый с каждым дома и в гостях)
    if 6 <= n_teams <= 22 and league_id in (235, 236):
        for h in team_names:
            for a in team_names:
                if h != a and (h, a) not in played_pairs:
                    remaining_pairs.append((h, a))
    else:
        for u in upcoming_games:
            h, a = str(u.get("home_team") or ""), str(u.get("away_team") or "")
            if h in stats and a in stats and h != a:
                remaining_pairs.append((h, a))

    if not remaining_pairs or n_teams < 6:
        return standings_norm, None, season_label

    lg_avg_h = sum(all_h_goals) / max(1, len(all_h_goals))
    lg_avg_a = sum(all_a_goals) / max(1, len(all_a_goals))

    # Предвычисляем вероятности (P1, X, P2) и ожидаемую разницу голов для каждой оставшейся пары
    pair_probs: list[tuple[str, str, float, float, float]] = []
    for h, a in remaining_pairs:
        hs, as_ = stats[h], stats[a]
        h_gf = sum(hs["gf_list"]) / max(1, len(hs["gf_list"]))
        h_ga = sum(hs["ga_list"]) / max(1, len(hs["ga_list"]))
        a_gf = sum(as_["gf_list"]) / max(1, len(as_["gf_list"]))
        a_ga = sum(as_["ga_list"]) / max(1, len(as_["ga_list"]))
        lam_h, lam_a = estimate_expected_goals(
            home_xg=h_gf, home_xga=h_ga,
            away_xg=a_gf, away_xga=a_ga,
            home_glicko=hs["glicko"], away_glicko=as_["glicko"],
            league_avg_home_goals=lg_avg_h, league_avg_away_goals=lg_avg_a,
            home_sample_size=hs["played"], away_sample_size=as_["played"],
        )
        pr = compute_match_probabilities(lam_h, lam_a)
        pair_probs.append((h, a, pr.p_home, pr.p_draw, lam_h - lam_a))

    rng = random.Random(seed)
    sum_pts = defaultdict(float)
    sum_pos = defaultdict(float)
    cnt_first = defaultdict(int)
    cnt_qual = defaultdict(int)
    cnt_rel = defaultdict(int)

    qual_cut = 3 if league_id == 235 else 4
    rel_cut = max(1, n_teams - 3) if league_id == 235 else max(1, n_teams - 2)

    for _ in range(n_sims):
        sim_pts = {t: stats[t]["points"] for t in team_names}
        sim_gd = {t: float(stats[t]["gf"] - stats[t]["ga"]) for t in team_names}
        for h, a, ph, pd, exp_gd in pair_probs:
            r = rng.random()
            if r < ph:
                sim_pts[h] += 3
                sim_gd[h] += max(1.0, 1.3 + 0.3 * max(0.0, exp_gd))
                sim_gd[a] -= max(1.0, 1.3 + 0.3 * max(0.0, exp_gd))
            elif r < ph + pd:
                sim_pts[h] += 1
                sim_pts[a] += 1
            else:
                sim_pts[a] += 3
                sim_gd[a] += max(1.0, 1.3 + 0.3 * max(0.0, -exp_gd))
                sim_gd[h] -= max(1.0, 1.3 + 0.3 * max(0.0, -exp_gd))

        order = sorted(team_names, key=lambda t: (sim_pts[t], sim_gd[t]), reverse=True)
        for pos, t in enumerate(order, start=1):
            sum_pts[t] += sim_pts[t]
            sum_pos[t] += pos
            if pos == 1:
                cnt_first[t] += 1
            if pos <= qual_cut:
                cnt_qual[t] += 1
            if pos >= rel_cut:
                cnt_rel[t] += 1

    proj_teams = []
    for t in team_names:
        rem_t = sum(1 for h, a in remaining_pairs if h == t or a == t)
        proj_teams.append({
            "team_id": stats[t]["team_id"],
            "team_name": t,
            "logo": stats[t]["logo"],
            "played": stats[t]["played"],
            "points": stats[t]["points"],
            "remaining": rem_t,
            "exp_points": round(sum_pts[t] / n_sims, 1),
            "exp_position": round(sum_pos[t] / n_sims, 1),
            "title_pct": round((cnt_first[t] / n_sims) * 100.0, 1),
            "qual_pct": round((cnt_qual[t] / n_sims) * 100.0, 1),
            "relegation_pct": round((cnt_rel[t] / n_sims) * 100.0, 1),
        })
    proj_teams.sort(key=lambda x: x["exp_position"])

    projections = {
        "available": True,
        "n_sims": n_sims,
        "remaining": len(remaining_pairs),
        "computed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "zones": zones,
        "teams": proj_teams,
    }
    return standings_norm, projections, season_label


def compute_multiyear_ru_team_stats(all_matches: list[dict], window_games: int = 30) -> dict[str, dict]:
    """
    Считает многолетнюю статистику российских клубов по архиву матчей footbolno.ru (с 2016 года):
    PPG (все/дома/гости), средние голы (заб/проп), ОЗ%, ТБ 2.5%, форма (5), серии и общее число игр с 2016.
    Ключ словаря — нормализованное латинское имя клуба (чтобы матчиться и с SStats, и с кириллицей).
    """
    finished = [
        m for m in all_matches
        if m.get("status") == "FINISHED" and m.get("home_goals") is not None and m.get("away_goals") is not None
    ]
    finished.sort(key=lambda x: str(x.get("kickoff_at", "")))

    recs_all: dict[str, list[dict]] = defaultdict(list)
    recs_h: dict[str, list[dict]] = defaultdict(list)
    recs_a: dict[str, list[dict]] = defaultdict(list)

    def _key_for(name: str) -> str:
        lat = translate_russian_query(name) if has_cyrillic(name) else name
        return _norm_club(lat)

    for m in finished:
        hk = _key_for(str(m["home_team"]))
        ak = _key_for(str(m["away_team"]))
        if not hk or not ak:
            continue
        hg = int(m["home_goals"])
        ag = int(m["away_goals"])
        hr = {
            "gf": hg, "ga": ag,
            "pts": 3 if hg > ag else (1 if hg == ag else 0),
            "res": "W" if hg > ag else ("D" if hg == ag else "L"),
            "btts": hg >= 1 and ag >= 1,
            "over25": (hg + ag) >= 3,
        }
        ar = {
            "gf": ag, "ga": hg,
            "pts": 3 if ag > hg else (1 if ag == hg else 0),
            "res": "W" if ag > hg else ("D" if ag == hg else "L"),
            "btts": hg >= 1 and ag >= 1,
            "over25": (hg + ag) >= 3,
        }
        recs_all[hk].append(hr)
        recs_h[hk].append(hr)
        recs_all[ak].append(ar)
        recs_a[ak].append(ar)

    def _agg(arr: list[dict]):
        sub = arr[-window_games:]
        n = len(sub)
        if n == 0:
            return None, None, None, None, None
        return (
            round(sum(r["pts"] for r in sub) / n, 2),
            round(sum(r["gf"] for r in sub) / n, 2),
            round(sum(r["ga"] for r in sub) / n, 2),
            round((sum(1 for r in sub if r["btts"]) / n) * 100.0, 1),
            round((sum(1 for r in sub if r["over25"]) / n) * 100.0, 1),
        )

    out: dict[str, dict] = {}
    for k, all_list in recs_all.items():
        ppg_all, gf_all, ga_all, btts_all, o25_all = _agg(all_list)
        ppg_h, gf_h, ga_h, btts_h, o25_h = _agg(recs_h[k])
        ppg_a, gf_a, ga_a, btts_a, o25_a = _agg(recs_a[k])
        out[k] = {
            "matches_total_since_2016": len(all_list),
            "matches_all": len(all_list),
            "matches_home": len(recs_h[k]),
            "matches_away": len(recs_a[k]),
            "ppg_all": ppg_all, "ppg_home": ppg_h, "ppg_away": ppg_a,
            "gf_all": gf_all, "ga_all": ga_all,
            "gf_home": gf_h, "ga_home": ga_h,
            "gf_away": gf_a, "ga_away": ga_a,
            "btts_all": btts_all, "btts_home": btts_h, "btts_away": btts_a,
            "over25_all": o25_all, "over25_home": o25_h, "over25_away": o25_a,
            "form5": [r["res"] for r in all_list[-5:]],
            "form_home5": [r["res"] for r in recs_h[k][-5:]],
            "form_away5": [r["res"] for r in recs_a[k][-5:]],
        }
    return out
