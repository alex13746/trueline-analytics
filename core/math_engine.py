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

    model_map = {
        "1X2": {"HOME": probs.p_home, "DRAW": probs.p_draw, "AWAY": probs.p_away},
        "OU_2_5": {"OVER": probs.p_over_25, "UNDER": probs.p_under_25},
        "BTTS": {"YES": probs.p_btts_yes, "NO": probs.p_btts_no},
    }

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
