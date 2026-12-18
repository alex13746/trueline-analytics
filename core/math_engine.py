import math
from dataclasses import dataclass

try:
    from config import settings as _settings
except Exception:
    class _FallbackSettings:
        min_ev_pct = 3.5
        max_ev_pct = 15.0
        min_odds = 1.35
        max_odds = 5.50
        max_bookie_margin_pct = 10.5
        kelly_fraction = 0.25
        max_stake_pct = 0.03
    _settings = _FallbackSettings()


@dataclass
class MatchProbabilities:
    lambda_home: float
    lambda_away: float
    p_home: float
    p_draw: float
    p_away: float
    p_over_25: float
    p_under_25: float
    p_btts_yes: float
    p_btts_no: float
    top_scores: list[tuple[str, float]]


@dataclass
class ValueOpportunity:
    market: str
    selection: str
    model_prob: float
    bookie_novig_prob: float
    fair_odds: float
    bookie_odds: float
    ev_pct: float
    kelly_stake_pct: float


def _poisson_pmf(k: int, lam: float) -> float:
    lam = max(0.05, lam)
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def _dixon_coles_tau(x: int, y: int, lam_h: float, lam_a: float, rho: float = -0.09) -> float:
    """Поправка Диксона-Коулза для низких счетов (0:0, 1:0, 0:1, 1:1)."""
    if x == 0 and y == 0:
        return max(0.01, 1.0 - lam_h * lam_a * rho)
    if x == 0 and y == 1:
        return max(0.01, 1.0 + lam_h * rho)
    if x == 1 and y == 0:
        return max(0.01, 1.0 + lam_a * rho)
    if x == 1 and y == 1:
        return max(0.01, 1.0 - rho)
    return 1.0


def remove_vig(odds_map: dict[str, float]) -> tuple[dict[str, float], float]:
    """Убирает букмекерскую маржу и возвращает (честные вероятности, маржу в %)."""
    valid = {k: v for k, v in odds_map.items() if v and v > 1.01}
    if len(valid) < 2:
        return {}, 0.0
    implied = {k: 1.0 / v for k, v in valid.items()}
    overround = sum(implied.values())
    if overround <= 0:
        return {}, 0.0
    margin_pct = round((overround - 1.0) * 100.0, 2)
    novig = {k: p / overround for k, p in implied.items()}
    return novig, margin_pct


def estimate_expected_goals(
    home_xg: float | None,
    home_xga: float | None,
    away_xg: float | None,
    away_xga: float | None,
    home_glicko: float | None = None,
    away_glicko: float | None = None,
    league_avg_home_goals: float = 1.48,
    league_avg_away_goals: float = 1.18,
    home_sample_size: int = 8,
    away_sample_size: int = 8,
) -> tuple[float, float]:
    """
    Калиброванный расчёт ожидаемых голов (lambda_home, lambda_away):
    1) Байесовское сжатие к среднему ИМЕННО ЭТОЙ лиги в зависимости от числа сыгранных матчей
       (чем меньше выборка, тем сильнее защита от переуверенности).
    2) Мягкая корректировка на разницу рейтингов Glicko-2 (с демпфированием, чтобы не раздувать хвосты).
    """
    lh_base = max(0.75, min(2.20, league_avg_home_goals))
    la_base = max(0.60, min(1.90, league_avg_away_goals))

    # Вес эмпирики: при 5 матчах ~0.38, при 10 матчах ~0.55, при 20 матчах ~0.71
    prior_strength = 8.0
    w_h = max(0.0, home_sample_size) / (max(0.0, home_sample_size) + prior_strength)
    w_a = max(0.0, away_sample_size) / (max(0.0, away_sample_size) + prior_strength)

    raw_h_att = (home_xg / lh_base) if (home_xg is not None and home_xg > 0) else 1.0
    raw_h_def = (home_xga / la_base) if (home_xga is not None and home_xga > 0) else 1.0
    raw_a_att = (away_xg / la_base) if (away_xg is not None and away_xg > 0) else 1.0
    raw_a_def = (away_xga / lh_base) if (away_xga is not None and away_xga > 0) else 1.0

    # Ограничиваем выбросы до сжатия
    raw_h_att = max(0.45, min(1.85, raw_h_att))
    raw_h_def = max(0.45, min(1.85, raw_h_def))
    raw_a_att = max(0.45, min(1.85, raw_a_att))
    raw_a_def = max(0.45, min(1.85, raw_a_def))

    h_att = w_h * raw_h_att + (1.0 - w_h) * 1.0
    h_def = w_h * raw_h_def + (1.0 - w_h) * 1.0
    a_att = w_a * raw_a_att + (1.0 - w_a) * 1.0
    a_def = w_a * raw_a_def + (1.0 - w_a) * 1.0

    lam_h = lh_base * h_att * a_def
    lam_a = la_base * a_att * h_def

    if home_glicko is not None and away_glicko is not None:
        diff = max(-400.0, min(400.0, home_glicko - away_glicko))
        # Умеренная поправка силы (без двойного счёта с xG)
        factor_h = math.exp(0.00065 * diff)
        factor_a = math.exp(-0.00065 * diff)
        lam_h = 0.72 * lam_h + 0.28 * (lam_h * factor_h)
        lam_a = 0.72 * lam_a + 0.28 * (lam_a * factor_a)

    return round(max(0.25, min(3.60, lam_h)), 4), round(max(0.20, min(3.20, lam_a)), 4)


def _apply_temperature_scaling(probs: list[float], temperature: float = 1.12) -> list[float]:
    """
    Температурная калибровка (temperature > 1 слегка смягчает переуверенные крайние прогнозы
    и улучшает Brier Score / Log-Loss без использования кэфов букмекера).
    """
    eps = 1e-6
    scaled = [max(eps, p) ** (1.0 / max(0.5, temperature)) for p in probs]
    s = sum(scaled)
    return [x / s for x in scaled]


def compute_match_probabilities(
    lambda_home: float,
    lambda_away: float,
    max_goals: int = 8,
    rho: float = -0.09,
    glicko_win_prob_home: float | None = None,
    glicko_win_prob_away: float | None = None,
    calibration_temp: float = 1.12,
) -> MatchProbabilities:
    matrix: dict[tuple[int, int], float] = {}
    total = 0.0
    for hg in range(max_goals + 1):
        ph = _poisson_pmf(hg, lambda_home)
        for ag in range(max_goals + 1):
            pa = _poisson_pmf(ag, lambda_away)
            tau = _dixon_coles_tau(hg, ag, lambda_home, lambda_away, rho=rho)
            p = ph * pa * tau
            matrix[(hg, ag)] = p
            total += p

    for k in matrix:
        matrix[k] /= total

    p_home = sum(p for (h, a), p in matrix.items() if h > a)
    p_draw = sum(p for (h, a), p in matrix.items() if h == a)
    p_away = sum(p for (h, a), p in matrix.items() if h < a)
    p_over_25 = sum(p for (h, a), p in matrix.items() if (h + a) >= 3)
    p_under_25 = 1.0 - p_over_25
    p_btts_yes = sum(p for (h, a), p in matrix.items() if h >= 1 and a >= 1)
    p_btts_no = 1.0 - p_btts_yes

    # Ансамбль с предматчевыми вероятностями Glicko-2 (если API их прислал)
    if (
        glicko_win_prob_home is not None
        and glicko_win_prob_away is not None
        and 0.02 < glicko_win_prob_home < 0.96
        and 0.02 < glicko_win_prob_away < 0.96
    ):
        g_h = glicko_win_prob_home
        g_a = glicko_win_prob_away
        # Если сумма вероятностей Glicko > 1 (уже без ничьей), распределяем остаток через нашу p_draw
        if g_h + g_a >= 0.98:
            rem = 1.0 - p_draw
            g_sum = g_h + g_a
            g_h_3 = (g_h / g_sum) * rem
            g_a_3 = (g_a / g_sum) * rem
            g_d_3 = p_draw
        else:
            g_h_3 = g_h
            g_a_3 = g_a
            g_d_3 = max(0.05, 1.0 - g_h - g_a)
            s3 = g_h_3 + g_d_3 + g_a_3
            g_h_3, g_d_3, g_a_3 = g_h_3 / s3, g_d_3 / s3, g_a_3 / s3

        # 60% Dixon-Coles + 40% Glicko-2
        p_home = 0.60 * p_home + 0.40 * g_h_3
        p_draw = 0.60 * p_draw + 0.40 * g_d_3
        p_away = 0.60 * p_away + 0.40 * g_a_3

    # Температурная калибровка (лечение overconfidence)
    p_home, p_draw, p_away = _apply_temperature_scaling([p_home, p_draw, p_away], calibration_temp)
    p_over_25, p_under_25 = _apply_temperature_scaling([p_over_25, p_under_25], calibration_temp)
    p_btts_yes, p_btts_no = _apply_temperature_scaling([p_btts_yes, p_btts_no], calibration_temp)

    top_scores = sorted(
        [(f"{h}:{a}", round(p * 100.0, 2)) for (h, a), p in matrix.items()],
        key=lambda x: x[1],
        reverse=True,
    )[:6]

    return MatchProbabilities(
        lambda_home=lambda_home,
        lambda_away=lambda_away,
        p_home=round(p_home, 5),
        p_draw=round(p_draw, 5),
        p_away=round(p_away, 5),
        p_over_25=round(p_over_25, 5),
        p_under_25=round(p_under_25, 5),
        p_btts_yes=round(p_btts_yes, 5),
        p_btts_no=round(p_btts_no, 5),
        top_scores=top_scores,
    )


def calc_kelly_stake(prob: float, decimal_odds: float, fraction: float | None = None, cap: float | None = None) -> float:
    frac = _settings.kelly_fraction if fraction is None else fraction
    max_cap = _settings.max_stake_pct if cap is None else cap
    b = decimal_odds - 1.0
    if b <= 0 or prob <= 0:
        return 0.0
    full_kelly = (prob * b - (1.0 - prob)) / b
    if full_kelly <= 0:
        return 0.0
    return round(min(max_cap, full_kelly * frac), 4)


def find_value_opportunities(
    probs: MatchProbabilities,
    market_odds: dict[str, dict[str, float]],
    min_ev_pct: float | None = None,
    max_ev_pct: float | None = None,
    min_odds: float | None = None,
    max_odds: float | None = None,
    max_margin_pct: float | None = None,
    bzz_corners_prob_over_95: float | None = None,
) -> list[ValueOpportunity]:
    """
    Находит валуйные возможности в окне [min_ev_pct, max_ev_pct].
    Верхний потолок max_ev_pct отсекает «ложные супервалуи» (+20-40%), которые чаще всего
    означают травму лидера или неполную статистику, а не ошибку букмекера.
    """
    ev_min = _settings.min_ev_pct if min_ev_pct is None else min_ev_pct
    ev_max = _settings.max_ev_pct if max_ev_pct is None else max_ev_pct
    lo_odds = _settings.min_odds if min_odds is None else min_odds
    hi_odds = _settings.max_odds if max_odds is None else max_odds
    margin_cap = _settings.max_bookie_margin_pct if max_margin_pct is None else max_margin_pct

    non_draw = max(1e-6, probs.p_home + probs.p_away)
    model_map = {
        "1X2": {"HOME": probs.p_home, "DRAW": probs.p_draw, "AWAY": probs.p_away},
        "OU_2_5": {"OVER": probs.p_over_25, "UNDER": probs.p_under_25},
        "BTTS": {"YES": probs.p_btts_yes, "NO": probs.p_btts_no},
        "DC": {
            "1X": min(0.995, probs.p_home + probs.p_draw),
            "12": min(0.995, probs.p_home + probs.p_away),
            "X2": min(0.995, probs.p_away + probs.p_draw),
        },
        "DNB": {
            "HOME": probs.p_home / non_draw,
            "AWAY": probs.p_away / non_draw,
        },
    }
    if bzz_corners_prob_over_95 is not None and 0.05 <= float(bzz_corners_prob_over_95) <= 0.95:
        pc = float(bzz_corners_prob_over_95)
        model_map["CORNERS_95"] = {"OVER": pc, "UNDER": 1.0 - pc}

    opportunities: list[ValueOpportunity] = []
    for market, odds_dict in market_odds.items():
        if market not in model_map:
            continue
        novig, margin_pct = remove_vig(odds_dict)
        if not novig or margin_pct > margin_cap:
            continue

        for sel, book_odds in odds_dict.items():
            if sel not in model_map[market] or sel not in novig:
                continue
            if book_odds < lo_odds or book_odds > hi_odds:
                continue

            m_prob = model_map[market][sel]
            ev = (m_prob * book_odds - 1.0) * 100.0
            if ev_min <= ev <= ev_max:
                opportunities.append(
                    ValueOpportunity(
                        market=market,
                        selection=sel,
                        model_prob=round(m_prob, 5),
                        bookie_novig_prob=round(novig[sel], 5),
                        fair_odds=round(1.0 / max(m_prob, 1e-6), 3),
                        bookie_odds=round(book_odds, 3),
                        ev_pct=round(ev, 2),
                        kelly_stake_pct=calc_kelly_stake(m_prob, book_odds),
                    )
                )

    opportunities.sort(key=lambda x: x.ev_pct, reverse=True)
    return opportunities


def estimate_expected_goals_v3(
    home_rating: dict | None = None,
    away_rating: dict | None = None,
    home_form: dict | None = None,
    away_form: dict | None = None,
    home_injury: dict | None = None,
    away_injury: dict | None = None,
    weather_code: int | None = None,
    neutral_ground: bool = False,
    league_avg_home_goals: float = 1.48,
    league_avg_away_goals: float = 1.18,
    open_meteo_weather: dict | None = None,
    home_clubelo: float | None = None,
    away_clubelo: float | None = None,
    home_fatigue: dict | None = None,
    away_fatigue: dict | None = None,
    two_leg_context: dict | None = None,
    referee_profile: dict | None = None,
) -> tuple[float, float, list[str]]:
    """
    Усиленный расчёт ожидаемых голов v3.0 на базе Bzzoiro API v2:
    1) Сила атаки/обороны из /api/v2/ratings/ (goals_for, goals_against, effective_matches, global_rating).
    2) Преимущество домашнего поля (+12% хозяевам / -11% гостям), которое обнуляется на нейтральном поле.
    3) Блендинг с раздельной формой дома/в гостях и поправкой vs_stronger / vs_weaker.
    4) Математический штраф за травмы и дисквалификации основы.
    5) Поправка на погоду (дождь/снег снижают результативность).
    """
    factors: list[str] = []
    hr = home_rating or {}
    ar = away_rating or {}
    hf = home_form or {}
    af = away_form or {}

    h_eff = float(hr.get("effective_matches") or hf.get("matches_all") or 0.0)
    a_eff = float(ar.get("effective_matches") or af.get("matches_all") or 0.0)

    # 1. Базовые ожидаемые голы от рейтингов Bzzoiro (на нейтральном поле) или фолбэк к v2
    if hr.get("goals_for") and ar.get("goals_against") and ar.get("goals_for") and hr.get("goals_against"):
        # Нейтральные ожидания из attack/defence + goals_for/against
        h_att = max(0.50, min(1.80, float(hr.get("attack") or 1.0)))
        h_def = max(0.50, min(1.80, float(hr.get("defence") or 1.0)))
        a_att = max(0.50, min(1.80, float(ar.get("attack") or 1.0)))
        a_def = max(0.50, min(1.80, float(ar.get("defence") or 1.0)))

        # Средняя результативность на нейтральном поле
        neutral_avg = 0.5 * (league_avg_home_goals + league_avg_away_goals)
        lam_h = 0.5 * (float(hr["goals_for"]) * a_def + neutral_avg * h_att * a_def)
        lam_a = 0.5 * (float(ar["goals_for"]) * h_def + neutral_avg * a_att * h_def)

        # Байесовское сжатие при малом числе effective_matches
        w_h = h_eff / (h_eff + 6.0)
        w_a = a_eff / (a_eff + 6.0)
        lam_h = w_h * lam_h + (1.0 - w_h) * neutral_avg
        lam_a = w_a * lam_a + (1.0 - w_a) * neutral_avg

        # Учёт фактора поля (или его снятие на нейтральном стадионе)
        if neutral_ground:
            factors.append("Нейтральное поле (бонус хозяев отключён)")
        else:
            lam_h *= 1.12
            lam_a *= 0.89

        # Поправка на ансамбль Elo (Bzzoiro global_rating + ClubElo)
        b_h, b_a = hr.get("global_rating"), ar.get("global_rating")
        g_h = (0.60 * float(b_h) + 0.40 * float(home_clubelo)) if (b_h is not None and home_clubelo is not None) else (b_h if b_h is not None else home_clubelo)
        g_a = (0.60 * float(b_a) + 0.40 * float(away_clubelo)) if (b_a is not None and away_clubelo is not None) else (b_a if b_a is not None else away_clubelo)
        if b_h is not None and home_clubelo is not None and b_a is not None and away_clubelo is not None:
            factors.append(f"Ансамбль Elo (Bzz+ClubElo): {round(g_h)} vs {round(g_a)}")
        if g_h is not None and g_a is not None:
            home_elo_bonus = 0.0 if neutral_ground else 65.0
            diff = max(-450.0, min(450.0, (float(g_h) + home_elo_bonus) - float(g_a)))
            lam_h = 0.80 * lam_h + 0.20 * (lam_h * math.exp(0.00055 * (diff - home_elo_bonus)))
            lam_a = 0.80 * lam_a + 0.20 * (lam_a * math.exp(-0.00055 * (diff - home_elo_bonus)))
    else:
        lam_h, lam_a = estimate_expected_goals(
            home_xg=hf.get("gf_home") or hf.get("gf_all"),
            home_xga=hf.get("ga_home") or hf.get("ga_all"),
            away_xg=af.get("gf_away") or af.get("gf_all"),
            away_xga=af.get("ga_away") or af.get("ga_all"),
            home_glicko=hr.get("global_rating"),
            away_glicko=ar.get("global_rating"),
            league_avg_home_goals=(1.33 if neutral_ground else league_avg_home_goals),
            league_avg_away_goals=(1.33 if neutral_ground else league_avg_away_goals),
            home_sample_size=int(h_eff or 4),
            away_sample_size=int(a_eff or 4),
        )
        if neutral_ground:
            factors.append("Нейтральное поле")

    # 2. Мягкий блендинг со свежей формой Дома/В гостях (если есть >= 3 матча)
    if (hf.get("matches_home") or 0) >= 3 and hf.get("gf_home") is not None and hf.get("ga_home") is not None:
        lam_h = 0.82 * lam_h + 0.18 * float(hf["gf_home"])
        lam_a = 0.86 * lam_a + 0.14 * float(hf["ga_home"])
    if (af.get("matches_away") or 0) >= 3 and af.get("gf_away") is not None and af.get("ga_away") is not None:
        lam_a = 0.82 * lam_a + 0.18 * float(af["gf_away"])
        lam_h = 0.86 * lam_h + 0.14 * float(af["ga_away"])

    # 3. Коррекция vs_stronger / vs_weaker при разнице рейтингов
    g_h = hr.get("global_rating")
    g_a = ar.get("global_rating")
    if g_h is not None and g_a is not None:
        elo_gap = float(g_h) - float(g_a)
        if elo_gap <= -70 and (hf.get("vs_stronger_matches") or 0) >= 3 and hf.get("vs_stronger_ppg") is not None:
            # Хозяева играют против сильного: если обычно плохо берут очки с топами, слегка снижаем ожидания
            adj = max(-0.06, min(0.06, (float(hf["vs_stronger_ppg"]) - 1.0) * 0.04))
            lam_h *= (1.0 + adj)
        elif elo_gap >= 70 and (af.get("vs_stronger_matches") or 0) >= 3 and af.get("vs_stronger_ppg") is not None:
            adj = max(-0.06, min(0.06, (float(af["vs_stronger_ppg"]) - 1.0) * 0.04))
            lam_a *= (1.0 + adj)

    # 4. Математический штраф за травмы и дисквалификации
    h_inj = home_injury or {}
    a_inj = away_injury or {}
    h_att_m = float(h_inj.get("att_mult") or 1.0)
    h_def_m = float(h_inj.get("def_mult") or 1.0)
    a_att_m = float(a_inj.get("att_mult") or 1.0)
    a_def_m = float(a_inj.get("def_mult") or 1.0)

    if h_att_m < 0.995 or h_def_m > 1.005:
        lam_h *= h_att_m
        lam_a *= h_def_m
        factors.append(f"Потери хозяев ({h_inj.get('missing_count', 0)} игр., ~{h_inj.get('missing_share_pct', 0)}%): атака {round((h_att_m-1)*100,1)}%")
    if a_att_m < 0.995 or a_def_m > 1.005:
        lam_a *= a_att_m
        lam_h *= a_def_m
        factors.append(f"Потери гостей ({a_inj.get('missing_count', 0)} игр., ~{a_inj.get('missing_share_pct', 0)}%): атака {round((a_att_m-1)*100,1)}%")

    # 5. Погодный фактор: Open-Meteo (ветер/ливень/мороз) приоритетнее грубого кода Bzzoiro
    if isinstance(open_meteo_weather, dict) and (open_meteo_weather.get("wind_ms") is not None or open_meteo_weather.get("precip_mm") is not None or open_meteo_weather.get("temp_c") is not None):
        from collectors.open_meteo import compute_weather_xg_adjustment
        w_mult, w_notes = compute_weather_xg_adjustment(open_meteo_weather)
        if w_mult < 0.999:
            lam_h *= w_mult
            lam_a *= w_mult
            factors.extend(w_notes)
    elif weather_code == 3:
        lam_h *= 0.96
        lam_a *= 0.96
        factors.append("Дождь (−4% к ожидаемым голам)")
    elif weather_code == 4:
        lam_h *= 0.92
        lam_a *= 0.92
        factors.append("Снег (−8% к ожидаемым голам)")
    elif weather_code == 5:
        lam_h *= 0.88
        lam_a *= 0.88
        factors.append("Экстремальная погода (−12% к голам)")

    # 6. Индекс усталости (отдых / плотность календаря за 14д / перелёт)
    if isinstance(home_fatigue, dict) and home_fatigue.get("xg_mult"):
        hm = float(home_fatigue["xg_mult"])
        if abs(hm - 1.0) >= 0.01:
            lam_h *= hm
            if hm < 1.0:
                lam_a *= min(1.04, 1.0 + (1.0 - hm) * 0.5)
                factors.append(f"Усталость хозяев ({home_fatigue.get('days_rest')}д отдыха, {home_fatigue.get('matches_14d')} игр/14д)")
    if isinstance(away_fatigue, dict) and away_fatigue.get("xg_mult"):
        am = float(away_fatigue["xg_mult"])
        if abs(am - 1.0) >= 0.01:
            lam_a *= am
            if am < 1.0:
                lam_h *= min(1.04, 1.0 + (1.0 - am) * 0.5)
                factors.append(f"Усталость гостей ({away_fatigue.get('days_rest')}д отдыха, {away_fatigue.get('matches_14d')} игр/14д)")

    # 7. Контекст ответного матча плей-офф (счёт 1-й игры)
    if isinstance(two_leg_context, dict):
        lm_h = float(two_leg_context.get("home_mult") or 1.0)
        lm_a = float(two_leg_context.get("away_mult") or 1.0)
        if abs(lm_h - 1.0) >= 0.01 or abs(lm_a - 1.0) >= 0.01:
            lam_h *= lm_h
            lam_a *= lm_a
            factors.append(str(two_leg_context.get("note") or "Ответный матч плей-офф"))

    # 8. Профиль строгого арбитра (риск пенальти и удалений -> лёгкий сдвиг к верху)
    if isinstance(referee_profile, dict) and referee_profile.get("is_strict"):
        lam_h *= 1.02
        lam_a *= 1.02
        factors.append(f"Строгий судья {referee_profile.get('name')} (ЖК: {referee_profile.get('avg_yellow')}, КК: {referee_profile.get('avg_red')})")

    return round(max(0.25, min(3.70, lam_h)), 4), round(max(0.20, min(3.30, lam_a)), 4), factors


def evaluate_polymarket_alignment(
    market: str,
    selection: str,
    model_prob: float,
    bookie_novig_prob: float,
    polymarket_payload: dict | None,
) -> dict | None:
    """
    Сверяет наш сигнал с рынком предсказаний Polymarket (умные деньги).
    Возвращает {"pm_prob": float, "pm_edge_pct": float, "volume_24hr": float, "agrees": bool}.
    """
    if not isinstance(polymarket_payload, dict):
        return None
    markets = polymarket_payload.get("markets") if isinstance(polymarket_payload.get("markets"), dict) else {}
    liq = polymarket_payload.get("liquidity") if isinstance(polymarket_payload.get("liquidity"), dict) else {}

    pm_prob = None
    if market == "1X2":
        m1 = markets.get("1x2") or {}
        pm_prob = m1.get(selection.lower())
    elif market == "BTTS":
        mb = markets.get("btts") or {}
        pm_prob = mb.get(selection.lower())
    elif market == "OU_2_5":
        mo = markets.get("over_under") or {}
        pm_prob = mo.get("over_25" if selection == "OVER" else "under_25")

    if pm_prob is None:
        return None
    try:
        pm_p = float(pm_prob)
    except (TypeError, ValueError):
        return None
    if not (0.01 <= pm_p <= 0.99):
        return None

    vol_24 = float(liq.get("volume_24hr") or 0.0)
    oi = float(liq.get("open_interest") or 0.0)
    pm_edge_pct = round((pm_p - bookie_novig_prob) * 100.0, 2)
    liquid_enough = (vol_24 >= 2000.0) or (oi >= 5000.0)
    agrees = bool(liquid_enough and pm_p > bookie_novig_prob + 0.01)

    return {
        "pm_prob": round(pm_p, 4),
        "pm_prob_pct": round(pm_p * 100.0, 1),
        "pm_edge_pct": pm_edge_pct,
        "volume_24hr": round(vol_24, 1),
        "open_interest": round(oi, 1),
        "agrees": agrees,
    }


def compute_extended_and_combo_markets(
    lambda_home: float,
    lambda_away: float,
    rho: float = -0.09,
    market_odds: dict[str, dict[str, float]] | None = None,
    bzz_prediction: dict | None = None,
    max_goals: int = 8,
) -> dict:
    """
    Рассчитывает расширенные и комбинированные рынки напрямую из 81-клеточной матрицы
    Диксона-Коулза + прогноза угловых Bzzoiro:
    - Double Chance (1X, 12, X2) и Draw No Bet (Фора 0) с EV%, если есть кэфы БК
    - Комбо-рынки: П1+ТБ2.5, П2+ТБ2.5, П1+ТМ2.5, П2+ТМ2.5, 1X+ОЗ, X2+ОЗ, сухая победа, ОЗ+ТБ2.5, гол в 1-м тайме
    - Угловые (ТБ 8.5 / 9.5 / 10.5) из /events/{id}/prediction/
    """
    matrix: dict[tuple[int, int], float] = {}
    total = 0.0
    for hg in range(max_goals + 1):
        ph = _poisson_pmf(hg, lambda_home)
        for ag in range(max_goals + 1):
            pa = _poisson_pmf(ag, lambda_away)
            tau = _dixon_coles_tau(hg, ag, lambda_home, lambda_away, rho=rho)
            p = ph * pa * tau
            matrix[(hg, ag)] = p
            total += p
    for k in matrix:
        matrix[k] /= max(total, 1e-9)

    p_h = sum(p for (h, a), p in matrix.items() if h > a)
    p_d = sum(p for (h, a), p in matrix.items() if h == a)
    p_a = sum(p for (h, a), p in matrix.items() if h < a)

    odds_all = market_odds or {}
    dc_odds = odds_all.get("DC") or {}
    dnb_odds = odds_all.get("DNB") or {}

    def _mk_row(label: str, prob: float, bk_odds: float | None = None, code: str = "") -> dict:
        p = max(0.005, min(0.995, float(prob)))
        fair = round(1.0 / p, 2)
        ev = round((p * float(bk_odds) - 1.0) * 100.0, 2) if (bk_odds and float(bk_odds) > 1.01) else None
        return {
            "code": code,
            "label": label,
            "prob_pct": round(p * 100.0, 1),
            "fair_odds": fair,
            "bookie_odds": round(float(bk_odds), 3) if bk_odds else None,
            "ev_pct": ev,
        }

    # 1. Double Chance & Draw No Bet
    non_draw = max(1e-6, p_h + p_a)
    extended = [
        _mk_row("1X (Хозяева не проиграют)", p_h + p_d, dc_odds.get("1X"), "DC:1X"),
        _mk_row("12 (Без ничьей)", p_h + p_a, dc_odds.get("12"), "DC:12"),
        _mk_row("X2 (Гости не проиграют)", p_a + p_d, dc_odds.get("X2"), "DC:X2"),
        _mk_row("Фора 0 — Хозяева (DNB 1)", p_h / non_draw, dnb_odds.get("HOME"), "DNB:HOME"),
        _mk_row("Фора 0 — Гости (DNB 2)", p_a / non_draw, dnb_odds.get("AWAY"), "DNB:AWAY"),
    ]

    # 2. Combo Markets (из матрицы 81 счёта)
    p_h_o25 = sum(p for (h, a), p in matrix.items() if h > a and (h + a) >= 3)
    p_a_o25 = sum(p for (h, a), p in matrix.items() if a > h and (h + a) >= 3)
    p_h_u25 = sum(p for (h, a), p in matrix.items() if h > a and (h + a) <= 2)
    p_a_u25 = sum(p for (h, a), p in matrix.items() if a > h and (h + a) <= 2)
    p_1x_btts = sum(p for (h, a), p in matrix.items() if h >= a and h >= 1 and a >= 1)
    p_x2_btts = sum(p for (h, a), p in matrix.items() if a >= h and h >= 1 and a >= 1)
    p_h_wtn = sum(p for (h, a), p in matrix.items() if h > 0 and a == 0)
    p_a_wtn = sum(p for (h, a), p in matrix.items() if a > 0 and h == 0)
    p_btts_o25 = sum(p for (h, a), p in matrix.items() if h >= 1 and a >= 1 and (h + a) >= 3)
    # 1-й тайм исторически ~44% голов матча: P(гол в 1Т) = 1 - exp(-0.44 * (lam_h + lam_a))
    p_1h_goal = 1.0 - math.exp(-0.44 * max(0.2, lambda_home + lambda_away))

    combos = [
        _mk_row("Гол в 1-м тайме (ТБ 0.5 1Т)", p_1h_goal, None, "1H:O05"),
        _mk_row("Обе забьют + ТБ 2.5", p_btts_o25, None, "COMBO:BTTS_O25"),
        _mk_row("П1 и ТБ 2.5", p_h_o25, None, "COMBO:H_O25"),
        _mk_row("П2 и ТБ 2.5", p_a_o25, None, "COMBO:A_O25"),
        _mk_row("П1 и ТМ 2.5", p_h_u25, None, "COMBO:H_U25"),
        _mk_row("П2 и ТМ 2.5", p_a_u25, None, "COMBO:A_U25"),
        _mk_row("1X и Обе забьют", p_1x_btts, None, "COMBO:1X_BTTS"),
        _mk_row("X2 и Обе забьют", p_x2_btts, None, "COMBO:X2_BTTS"),
        _mk_row("Победа хозяев всухую", p_h_wtn, None, "WTN:HOME"),
        _mk_row("Победа гостей всухую", p_a_wtn, None, "WTN:AWAY"),
    ]

    # 3. Corners (из Bzzoiro /events/{id}/prediction/ -> markets.corners)
    corners: list[dict] = []
    c_blk = ((bzz_prediction or {}).get("markets") or {}).get("corners") if isinstance(bzz_prediction, dict) else None
    if isinstance(c_blk, dict):
        for key, lbl in (
            ("prob_over_85", "Угловые ТБ 8.5"),
            ("prob_over_95", "Угловые ТБ 9.5"),
            ("prob_over_105", "Угловые ТБ 10.5"),
        ):
            val = c_blk.get(key)
            if val is not None:
                try:
                    p_c = float(val) / 100.0 if float(val) > 1.0 else float(val)
                    if 0.02 <= p_c <= 0.98:
                        corners.append(_mk_row(lbl, p_c, None, f"CORNERS:{key}"))
                except (TypeError, ValueError):
                    pass

    # 4. Расширенные тоталы, Индивидуальные тоталы, Азиатские форы и 1-й тайм
    p_o15 = sum(p for (h, a), p in matrix.items() if (h + a) >= 2)
    p_o25 = sum(p for (h, a), p in matrix.items() if (h + a) >= 3)
    p_o35 = sum(p for (h, a), p in matrix.items() if (h + a) >= 4)
    p_h_o05 = sum(p for (h, a), p in matrix.items() if h >= 1)
    p_h_o15 = sum(p for (h, a), p in matrix.items() if h >= 2)
    p_a_o05 = sum(p for (h, a), p in matrix.items() if a >= 1)
    p_a_o15 = sum(p for (h, a), p in matrix.items() if a >= 2)

    p_h_m15 = sum(p for (h, a), p in matrix.items() if (h - a) >= 2)
    p_a_m15 = sum(p for (h, a), p in matrix.items() if (a - h) >= 2)
    # Азиатская фора -1.0 (вероятность выигрыша без учёта возврата при победе ровно в 1 мяч)
    p_h_eq1 = sum(p for (h, a), p in matrix.items() if (h - a) == 1)
    p_a_eq1 = sum(p for (h, a), p in matrix.items() if (a - h) == 1)
    p_h_m10_nv = p_h_m15 / max(1e-6, 1.0 - p_h_eq1)
    p_a_m10_nv = p_a_m15 / max(1e-6, 1.0 - p_a_eq1)
    p_h_p15 = sum(p for (h, a), p in matrix.items() if (h - a) >= -1)
    p_a_p15 = sum(p for (h, a), p in matrix.items() if (a - h) >= -1)

    # 1-й тайм (~44% от ожидаемых голов каждой команды)
    l1_h = max(0.08, 0.44 * lambda_home)
    l1_a = max(0.08, 0.44 * lambda_away)
    p_1h_o15 = 1.0 - math.exp(-(l1_h + l1_a)) * (1.0 + l1_h + l1_a)
    p_1h_btts = (1.0 - math.exp(-l1_h)) * (1.0 - math.exp(-l1_a))

    totals_and_handicaps = [
        _mk_row("ТБ 1.5 гола", p_o15, None, "TOT:O15"),
        _mk_row("ТБ 2.5 гола", p_o25, None, "TOT:O25"),
        _mk_row("ТБ 3.5 гола", p_o35, None, "TOT:O35"),
        _mk_row("ИТБ1 0.5 (Хозяева забьют)", p_h_o05, None, "TT:H_O05"),
        _mk_row("ИТБ1 1.5 (Хозяева 2+ гола)", p_h_o15, None, "TT:H_O15"),
        _mk_row("ИТБ2 0.5 (Гости забьют)", p_a_o05, None, "TT:A_O05"),
        _mk_row("ИТБ2 1.5 (Гости 2+ гола)", p_a_o15, None, "TT:A_O15"),
        _mk_row("Фора 1 (−1.5)", p_h_m15, None, "AH:H_M15"),
        _mk_row("Фора 1 (−1.0) без возврата", p_h_m10_nv, None, "AH:H_M10"),
        _mk_row("Фора 1 (+1.5)", p_h_p15, None, "AH:H_P15"),
        _mk_row("Фора 2 (−1.5)", p_a_m15, None, "AH:A_M15"),
        _mk_row("Фора 2 (−1.0) без возврата", p_a_m10_nv, None, "AH:A_M10"),
        _mk_row("Фора 2 (+1.5)", p_a_p15, None, "AH:A_P15"),
        _mk_row("1-й тайм: ТБ 1.5", p_1h_o15, None, "1H:O15"),
        _mk_row("1-й тайм: Обе забьют", p_1h_btts, None, "1H:BTTS"),
    ]

    # 5. Матрица вероятностей точных счетов 5×5 (0..4 × 0..4)
    score_matrix = [
        [round(matrix.get((hg, ag), 0.0) * 100.0, 1) for ag in range(5)]
        for hg in range(5)
    ]

    return {
        "extended": extended,
        "combos": combos,
        "corners": corners,
        "totals_handicaps": totals_and_handicaps,
        "score_matrix": score_matrix,
    }
