from datetime import datetime, timezone
import math
from typing import Any

from core.math_engine import compute_match_probabilities, estimate_expected_goals_v3


def _f(val, default: float = 0.0) -> float:
    try:
        if val is None or val == "":
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return round(max(lo, min(hi, float(val))), 1)


def _norm_scale(val: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 50.0
    return _clamp(((float(val) - lo) / (hi - lo)) * 100.0, 5.0, 100.0)


def _pythagorean_xppg(gf_pg: float, ga_pg: float, exponent: float = 1.45) -> float:
    """
    Футбольная пифагорейская оценка справедливых очков за матч (xPPG) по
    забитым/пропущенным (или ожидаемым xG/xGA) с реалистичной долей ничьих.
    """
    gf = max(0.25, float(gf_pg))
    ga = max(0.25, float(ga_pg))
    # Вероятность победы/поражения через модель Диксона-Коулза против среднего соперника лиги
    probs = compute_match_probabilities(gf, ga)
    xppg_dc = 3.0 * probs.p_home + 1.0 * probs.p_draw
    # Пифагорейское ожидание в диапазоне ~0.4..2.65 PPG
    win_share = (gf ** exponent) / ((gf ** exponent) + (ga ** exponent))
    xppg_pyth = 0.35 + 2.35 * win_share
    return round(0.65 * xppg_dc + 0.35 * xppg_pyth, 3)


def compute_justice_table(
    standings_norm: dict | None,
    ratings_by_team: dict[int, dict] | None = None,
    finished_matches: list[dict] | None = None,
) -> dict:
    """
    Строит таблицу «Справедливых очков» (xPoints / Justice Table) для любой лиги:
    - Если доступны завершённые матчи с xG или голами, рассчитывает ожидаемые очки по матчам.
    - Если доступны многолетние/текущие рейтинги Bzzoiro (goals_for / goals_against), подмешивает
      ожидаемый xPPG по силе атаки и обороны команды.
    - Подсвечивает:
      * НЕДООЦЕНЁН (delta <= -2.5): команда играет сильнее своего места — кандидат на валуи!
      * ПЕРЕОЦЕНЁН (delta >= +2.5): перебор очков на везении — риск скорой просадки.
      * ПО ДЕЛУ (-2.5 < delta < +2.5)
    """
    if not isinstance(standings_norm, dict):
        return {"available": False, "rows": [], "most_undervalued": None, "most_overvalued": None}

    tables = standings_norm.get("tables") or []
    if not tables:
        return {"available": False, "rows": [], "most_undervalued": None, "most_overvalued": None}

    # Берём основную таблицу (или объединяем строки групп)
    base_rows: list[dict] = []
    for tbl in tables:
        for r in (tbl.get("rows") or []):
            if isinstance(r, dict) and r.get("team_name"):
                base_rows.append(r)
    if not base_rows:
        return {"available": False, "rows": [], "most_undervalued": None, "most_overvalued": None}

    ratings_map = ratings_by_team or {}

    # Если переданы завершённые матчи с фактическим xG — суммируем честные поматчевые xPoints
    match_xpts_by_tid: dict[int, list[float]] = {}
    match_xpts_by_name: dict[str, list[float]] = {}
    for m in (finished_matches or []):
        if not isinstance(m, dict):
            continue
        hxg = _f(m.get("home_xg"), -1.0)
        axg = _f(m.get("away_xg"), -1.0)
        if hxg < 0 or axg < 0:
            # Если нет xG, но есть счёт — используем сглаженную пуассоновскую оценку голов матча
            hg = m.get("home_goals")
            ag = m.get("away_goals")
            if hg is None or ag is None:
                continue
            hxg = 0.65 * float(hg) + 0.35 * 1.35
            axg = 0.65 * float(ag) + 0.35 * 1.15
        pr = compute_match_probabilities(max(0.15, hxg), max(0.15, axg))
        xp_h = 3.0 * pr.p_home + 1.0 * pr.p_draw
        xp_a = 3.0 * pr.p_away + 1.0 * pr.p_draw

        htid = int(m.get("home_team_id") or 0)
        atid = int(m.get("away_team_id") or 0)
        if htid > 0:
            match_xpts_by_tid.setdefault(htid, []).append(xp_h)
        if atid > 0:
            match_xpts_by_tid.setdefault(atid, []).append(xp_a)
        hn = str(m.get("home_team") or "").strip().lower()
        an = str(m.get("away_team") or "").strip().lower()
        if hn:
            match_xpts_by_name.setdefault(hn, []).append(xp_h)
        if an:
            match_xpts_by_name.setdefault(an, []).append(xp_a)

    out_rows: list[dict] = []
    for r in base_rows:
        played = max(0, int(r.get("played") or 0))
        pts = int(r.get("points") or 0)
        gf = int(r.get("gf") or 0)
        ga = int(r.get("ga") or 0)
        tid = int(r.get("team_id") or 0)
        tname = str(r.get("team_name") or "")
        tkey = tname.strip().lower()

        if played == 0:
            xpts = 0.0
            exp_gf = 0.0
            exp_ga = 0.0
        else:
            gf_pg = gf / played
            ga_pg = ga / played
            xppg_table = _pythagorean_xppg(gf_pg, ga_pg)

            rat = ratings_map.get(tid) if tid > 0 else None
            if isinstance(rat, dict) and rat.get("goals_for") is not None and rat.get("goals_against") is not None:
                r_gf = max(0.3, _f(rat.get("goals_for"), gf_pg))
                r_ga = max(0.3, _f(rat.get("goals_against"), ga_pg))
                xppg_rat = _pythagorean_xppg(r_gf, r_ga)
                # 65% фактическая разность голов сезона + 35% рейтинговая модель xG Bzzoiro
                xppg = 0.65 * xppg_table + 0.35 * xppg_rat
                exp_gf = round((0.65 * gf_pg + 0.35 * r_gf) * played, 1)
                exp_ga = round((0.65 * ga_pg + 0.35 * r_ga) * played, 1)
            else:
                xppg = xppg_table
                exp_gf = round(gf_pg * played, 1)
                exp_ga = round(ga_pg * played, 1)

            m_arr = match_xpts_by_tid.get(tid) or match_xpts_by_name.get(tkey) or []
            if len(m_arr) >= max(4, int(played * 0.5)):
                xppg_matches = sum(m_arr) / len(m_arr)
                xppg = 0.55 * xppg + 0.45 * xppg_matches

            xpts = round(xppg * played, 1)

        delta = round(pts - xpts, 1)
        if delta <= -2.5:
            status = "UNDERVALUED"
            status_label = "Недооценён (валуй)"
        elif delta >= 2.5:
            status = "OVERVALUED"
            status_label = "Переоценён (риск)"
        else:
            status = "FAIR"
            status_label = "По делу"

        out_rows.append({
            "actual_pos": int(r.get("position") or 0),
            "team_id": tid,
            "team_name": tname,
            "logo": r.get("logo"),
            "played": played,
            "points": pts,
            "xpoints": xpts,
            "delta": delta,
            "gf": gf,
            "ga": ga,
            "gd": gf - ga,
            "exp_gf": exp_gf,
            "exp_ga": exp_ga,
            "status": status,
            "status_label": status_label,
        })

    # Сортируем по справедливым очкам (xPoints) и вычисляем сдвиг позиции
    by_xpts = sorted(out_rows, key=lambda x: (x["xpoints"], x["exp_gf"] - x["exp_ga"], x["points"]), reverse=True)
    for jpos, row in enumerate(by_xpts, start=1):
        row["justice_pos"] = jpos
        row["pos_diff"] = row["actual_pos"] - jpos  # >0 значит в справедливости выше, чем сейчас в таблице

    most_under = min(by_xpts, key=lambda x: x["delta"]) if by_xpts else None
    most_over = max(by_xpts, key=lambda x: x["delta"]) if by_xpts else None

    return {
        "available": True,
        "count": len(by_xpts),
        "rows": by_xpts,
        "most_undervalued": most_under,
        "most_overvalued": most_over,
    }


def build_team_radar_summary(
    team_id: int,
    det: dict | None,
    rating: dict | None,
    form: dict | None,
    fatigue: dict | None,
    squad: list[dict] | None,
    clubelo_val: float | None = None,
    logo_url: str | None = None,
) -> dict:
    """Строит 6-осевой Radar-профиль клуба (шкала 0..100) и сводку метрик для сравнения Клуб vs Клуб."""
    det = det or {}
    rat = rating or {}
    fm = form or {}
    ov = fm.get("overall") if isinstance(fm.get("overall"), dict) else {}
    hm = fm.get("home") if isinstance(fm.get("home"), dict) else {}
    aw = fm.get("away") if isinstance(fm.get("away"), dict) else {}

    t_obj = rat.get("team") if isinstance(rat.get("team"), dict) else {}
    name = str(det.get("name") or t_obj.get("name") or f"Club #{team_id}")
    country = str(det.get("country") or "")

    gf_pg = _f(rat.get("goals_for"), 0.0)
    ga_pg = _f(rat.get("goals_against"), 0.0)
    if gf_pg <= 0 and ov.get("matches"):
        gf_pg = _f(ov.get("goals_for")) / max(1.0, _f(ov.get("matches"), 1.0))
    if ga_pg <= 0 and ov.get("matches"):
        ga_pg = _f(ov.get("goals_against")) / max(1.0, _f(ov.get("matches"), 1.0))
    if gf_pg <= 0:
        gf_pg = 1.25
    if ga_pg <= 0:
        ga_pg = 1.25

    elo_raw = _f(rat.get("global_rating"), 0.0)
    if clubelo_val and elo_raw > 0:
        elo = round(0.60 * elo_raw + 0.40 * float(clubelo_val), 1)
    else:
        elo = round(elo_raw or float(clubelo_val or 1500.0), 1)

    ppg_all = _f(ov.get("points_per_match"), 1.35)
    ppg_home = _f(hm.get("points_per_match"), ppg_all + 0.2)
    ppg_away = _f(aw.get("points_per_match"), max(0.3, ppg_all - 0.2))

    # Свежесть = 100 - fatigue_score
    fat_score = int((fatigue or {}).get("score") or 30)
    freshness = _clamp(100.0 - fat_score, 15.0, 100.0)

    # Стоимость состава
    sq_val = sum(_f(p.get("market_value_eur"), 0.0) for p in (squad or []) if isinstance(p, dict))
    injured_cnt = sum(
        1 for p in (squad or [])
        if isinstance(p, dict) and str(p.get("availability") or "").lower() in ("injured", "suspended")
    )

    axes = [
        {"key": "attack", "label": "Атака", "score": _norm_scale(gf_pg, 0.7, 2.4)},
        {"key": "defense", "label": "Оборона", "score": _norm_scale(2.3 - ga_pg, 0.2, 1.75)},
        {"key": "elo", "label": "Класс (Elo)", "score": _norm_scale(elo, 1250.0, 2080.0)},
        {"key": "form", "label": "Форма (PPG)", "score": _norm_scale(ppg_all, 0.5, 2.6)},
        {"key": "away_res", "label": "Выезд / Стойкость", "score": _norm_scale(ppg_away, 0.3, 2.3)},
        {"key": "freshness", "label": "Свежесть", "score": freshness},
    ]

    return {
        "id": team_id,
        "name": name,
        "country": country,
        "logo": logo_url,
        "axes": axes,
        "metrics": {
            "elo": elo,
            "global_rank": rat.get("global_rank"),
            "goals_for_pg": round(gf_pg, 2),
            "goals_against_pg": round(ga_pg, 2),
            "attack_idx": rat.get("attack"),
            "defence_idx": rat.get("defence"),
            "ppg_all": round(ppg_all, 2),
            "ppg_home": round(ppg_home, 2),
            "ppg_away": round(ppg_away, 2),
            "days_rest": (fatigue or {}).get("days_rest"),
            "matches_14d": (fatigue or {}).get("matches_14d"),
            "fatigue_label": (fatigue or {}).get("label") or "Норма",
            "squad_value_eur": int(round(sq_val)) if sq_val > 0 else None,
            "injured_count": injured_cnt,
        },
        "_rating_raw": rat,
        "_fatigue_raw": fatigue,
    }


def simulate_virtual_club_match(club1: dict, club2: dict, neutral_ground: bool = True) -> dict:
    """Симулирует виртуальный матч между двумя выбранными клубами по модели Диксона-Коулза v3."""
    lam1, lam2, factors = estimate_expected_goals_v3(
        home_rating=club1.get("_rating_raw"),
        away_rating=club2.get("_rating_raw"),
        home_fatigue=club1.get("_fatigue_raw"),
        away_fatigue=club2.get("_fatigue_raw"),
        neutral_ground=neutral_ground,
    )
    pr = compute_match_probabilities(lam1, lam2)
    return {
        "neutral_ground": neutral_ground,
        "lambda_1": pr.lambda_home,
        "lambda_2": pr.lambda_away,
        "p_club1_pct": round(pr.p_home * 100.0, 1),
        "p_draw_pct": round(pr.p_draw * 100.0, 1),
        "p_club2_pct": round(pr.p_away * 100.0, 1),
        "p_over25_pct": round(pr.p_over_25 * 100.0, 1),
        "p_btts_pct": round(pr.p_btts_yes * 100.0, 1),
        "top_scores": pr.top_scores[:4],
        "factors": factors,
    }


def build_player_radar_summary(
    player_id: int,
    bio: dict | None,
    agg_stats: dict | None,
    photo_url: str | None = None,
    team_logo: str | None = None,
) -> dict:
    """Строит 6-осевой Radar-профиль футболиста (0..100) по поматчевым статам и BSD Rating."""
    bio = bio or {}
    tot = (agg_stats or {}).get("totals") or {}
    matches_list = (agg_stats or {}).get("matches") or []

    cur_team = bio.get("current_team") if isinstance(bio.get("current_team"), dict) else {}
    mins = max(1, int(tot.get("minutes") or 0))
    m_cnt = int(tot.get("matches") or 0)
    per90 = 90.0 / max(90.0, float(mins))

    goals = int(tot.get("goals") or 0)
    assists = int(tot.get("assists") or 0)
    shots = int(tot.get("shots") or 0)
    xg = _f(tot.get("xg"), 0.0)
    xa = _f(tot.get("xa"), 0.0)
    avg_bsd = _f(tot.get("avg_bsd_rating") or tot.get("avg_rating"), 6.5)

    g_90 = round(goals * per90, 2)
    a_90 = round(assists * per90, 2)
    xg_90 = round(xg * per90, 2)
    xa_90 = round(xa * per90, 2)
    sh_90 = round(shots * per90, 2)
    ga_90 = round((goals + assists) * per90, 2)
    avg_mins = round(mins / max(1, m_cnt), 1) if m_cnt > 0 else 0.0

    # Если есть bsd_rating_breakdown в матчах, подтягиваем средние под-категории
    bd_sums: dict[str, list[float]] = {}
    for row in matches_list:
        bd = row.get("breakdown")
        if isinstance(bd, dict):
            for k, v in bd.items():
                fv = _f(v, -999.0)
                if fv != -999.0:
                    bd_sums.setdefault(str(k), []).append(fv)
    bd_avgs = {k: round(sum(v) / len(v), 2) for k, v in bd_sums.items() if v}

    axes = [
        {"key": "goals", "label": "Завершение (Голы/90)", "score": _norm_scale(g_90, 0.0, 0.85)},
        {"key": "creativity", "label": "Созидание (Пас+xA)", "score": _norm_scale(a_90 + xa_90, 0.0, 0.80)},
        {"key": "xg", "label": "xG-угроза / 90", "score": _norm_scale(xg_90, 0.0, 0.75)},
        {"key": "shots", "label": "Удары / 90", "score": _norm_scale(sh_90, 0.2, 4.2)},
        {"key": "bsd", "label": "BSD Рейтинг", "score": _norm_scale(avg_bsd, 5.8, 8.2)},
        {"key": "stability", "label": "Игровое время", "score": _norm_scale(avg_mins, 20.0, 90.0)},
    ]

    return {
        "id": player_id,
        "name": str(bio.get("name") or f"Player #{player_id}"),
        "photo": photo_url,
        "team_id": bio.get("team_id") or cur_team.get("id"),
        "team_name": str(cur_team.get("name") or bio.get("team_name") or ""),
        "team_logo": team_logo,
        "position": str(bio.get("specific_position") or bio.get("position") or "—"),
        "nationality": str(bio.get("nationality") or bio.get("nationality_code") or ""),
        "market_value_eur": bio.get("market_value_eur"),
        "axes": axes,
        "metrics": {
            "matches": m_cnt,
            "minutes": int(tot.get("minutes") or 0),
            "avg_mins": avg_mins,
            "avg_bsd": round(avg_bsd, 2) if (tot.get("avg_bsd_rating") or tot.get("avg_rating")) else None,
            "goals": goals,
            "assists": assists,
            "g_per_90": g_90,
            "a_per_90": a_90,
            "ga_per_90": ga_90,
            "xg_per_90": xg_90,
            "xa_per_90": xa_90,
            "shots_per_90": sh_90,
            "bsd_breakdown": bd_avgs,
        },
    }
