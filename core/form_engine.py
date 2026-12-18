from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class TeamSplitStats:
    team_name: str
    team_id: int = 0
    matches_all: int = 0
    matches_home: int = 0
    matches_away: int = 0
    ppg_all: float | None = None
    ppg_home: float | None = None
    ppg_away: float | None = None
    gf_all: float | None = None
    ga_all: float | None = None
    gf_home: float | None = None
    ga_home: float | None = None
    gf_away: float | None = None
    ga_away: float | None = None
    btts_pct_all: float | None = None
    btts_pct_home: float | None = None
    btts_pct_away: float | None = None
    over25_pct_all: float | None = None
    over25_pct_home: float | None = None
    over25_pct_away: float | None = None
    clean_sheet_pct_all: float | None = None
    form_last5: list[str] = field(default_factory=list)
    form_home5: list[str] = field(default_factory=list)
    form_away5: list[str] = field(default_factory=list)
    streaks: list[str] = field(default_factory=list)


def _norm_key(name: str) -> str:
    return (name or "").strip().lower()


def _calc_consecutive(flags: list[bool]) -> int:
    cnt = 0
    for f in reversed(flags):
        if f:
            cnt += 1
        else:
            break
    return cnt


def _dedupe_finished_games(finished_games: list[dict]) -> list[dict]:
    """Удаляет дубликаты матчей (по external_id или паре дата+команды) перед расчётом формы."""
    seen: set[tuple] = set()
    unique: list[dict] = []
    for g in finished_games:
        if g.get("home_goals") is None or g.get("away_goals") is None:
            continue
        ext_id = g.get("external_id") or g.get("id")
        if ext_id:
            sig = ("id", int(ext_id))
        else:
            sig = (
                "key",
                str(g.get("kickoff_at", ""))[:10],
                _norm_key(str(g.get("home_team", ""))),
                _norm_key(str(g.get("away_team", ""))),
            )
        if sig in seen:
            continue
        seen.add(sig)
        unique.append(g)
    return unique


def build_team_split_maps(
    finished_games: list[dict],
) -> tuple[dict[str, TeamSplitStats], dict[int, TeamSplitStats], dict[int, tuple[float, float]]]:
    """
    Строит:
    1) by_name: словарь статистики по нормализованному названию команды
    2) by_id: словарь статистики по числовому team_id (точнее, не зависит от написания имени)
    3) league_avgs: средние голы (дома, в гостях) для каждой лиги с мягким байесовским сглаживанием
    """
    deduped = _dedupe_finished_games(finished_games)
    ordered = sorted(deduped, key=lambda x: str(x.get("kickoff_at", "")))

    all_games: dict[str, list[dict]] = defaultdict(list)
    home_games: dict[str, list[dict]] = defaultdict(list)
    away_games: dict[str, list[dict]] = defaultdict(list)
    canonical_name: dict[str, str] = {}
    name_to_id: dict[str, int] = {}

    # Индексы для надёжного сопоставления по team_id
    all_games_id: dict[int, list[dict]] = defaultdict(list)
    home_games_id: dict[int, list[dict]] = defaultdict(list)
    away_games_id: dict[int, list[dict]] = defaultdict(list)
    id_to_name: dict[int, str] = {}

    lg_home_goals: dict[int, list[float]] = defaultdict(list)
    lg_away_goals: dict[int, list[float]] = defaultdict(list)

    for g in ordered:
        h_name = str(g["home_team"])
        a_name = str(g["away_team"])
        h_id = int(g.get("home_team_id") or 0)
        a_id = int(g.get("away_team_id") or 0)
        lg_id = int(g.get("league_id") or 0)

        hk = _norm_key(h_name)
        ak = _norm_key(a_name)
        canonical_name[hk] = h_name
        canonical_name[ak] = a_name
        if h_id > 0:
            name_to_id[hk] = h_id
            id_to_name[h_id] = h_name
        if a_id > 0:
            name_to_id[ak] = a_id
            id_to_name[a_id] = a_name

        hg = int(g["home_goals"])
        ag = int(g["away_goals"])
        if lg_id > 0:
            lg_home_goals[lg_id].append(float(hg))
            lg_away_goals[lg_id].append(float(ag))

        h_rec = {
            "gf": hg,
            "ga": ag,
            "pts": 3 if hg > ag else (1 if hg == ag else 0),
            "res": "W" if hg > ag else ("D" if hg == ag else "L"),
            "btts": hg >= 1 and ag >= 1,
            "over25": (hg + ag) >= 3,
            "cs": ag == 0,
        }
        a_rec = {
            "gf": ag,
            "ga": hg,
            "pts": 3 if ag > hg else (1 if ag == hg else 0),
            "res": "W" if ag > hg else ("D" if ag == hg else "L"),
            "btts": hg >= 1 and ag >= 1,
            "over25": (hg + ag) >= 3,
            "cs": hg == 0,
        }

        all_games[hk].append(h_rec)
        home_games[hk].append(h_rec)
        all_games[ak].append(a_rec)
        away_games[ak].append(a_rec)

        if h_id > 0:
            all_games_id[h_id].append(h_rec)
            home_games_id[h_id].append(h_rec)
        if a_id > 0:
            all_games_id[a_id].append(a_rec)
            away_games_id[a_id].append(a_rec)

    def _agg(recs: list[dict]):
        n = len(recs)
        if n == 0:
            return None, None, None, None, None, None
        ppg = round(sum(r["pts"] for r in recs) / n, 2)
        gf = round(sum(r["gf"] for r in recs) / n, 2)
        ga = round(sum(r["ga"] for r in recs) / n, 2)
        btts = round((sum(1 for r in recs if r["btts"]) / n) * 100.0, 1)
        o25 = round((sum(1 for r in recs if r["over25"]) / n) * 100.0, 1)
        cs = round((sum(1 for r in recs if r["cs"]) / n) * 100.0, 1)
        return ppg, gf, ga, btts, o25, cs

    def _make_stats(t_name: str, t_id: int, recs_all: list[dict], recs_h: list[dict], recs_a: list[dict]) -> TeamSplitStats:
        ppg_all, gf_all, ga_all, btts_all, o25_all, cs_all = _agg(recs_all)
        ppg_h, gf_h, ga_h, btts_h, o25_h, _ = _agg(recs_h)
        ppg_a, gf_a, ga_a, btts_a, o25_a, _ = _agg(recs_a)

        streaks: list[str] = []
        win_s = _calc_consecutive([r["res"] == "W" for r in recs_all])
        unbeaten_s = _calc_consecutive([r["res"] in ("W", "D") for r in recs_all])
        loss_s = _calc_consecutive([r["res"] == "L" for r in recs_all])
        btts_s = _calc_consecutive([r["btts"] for r in recs_all])
        o25_s = _calc_consecutive([r["over25"] for r in recs_all])
        u25_s = _calc_consecutive([not r["over25"] for r in recs_all])
        cs_s = _calc_consecutive([r["cs"] for r in recs_all])

        if win_s >= 3:
            streaks.append(f"{win_s} побед подряд")
        elif unbeaten_s >= 4:
            streaks.append(f"{unbeaten_s} без поражений")
        if loss_s >= 3:
            streaks.append(f"{loss_s} пораж. подряд")
        if btts_s >= 3:
            streaks.append(f"ОЗ {btts_s} подряд")
        if o25_s >= 3:
            streaks.append(f"ТБ 2.5 ({o25_s} игр)")
        elif u25_s >= 3:
            streaks.append(f"ТМ 2.5 ({u25_s} игр)")
        if cs_s >= 3:
            streaks.append(f"Сухие {cs_s} игр")

        return TeamSplitStats(
            team_name=t_name,
            team_id=t_id,
            matches_all=len(recs_all),
            matches_home=len(recs_h),
            matches_away=len(recs_a),
            ppg_all=ppg_all,
            ppg_home=ppg_h,
            ppg_away=ppg_a,
            gf_all=gf_all,
            ga_all=ga_all,
            gf_home=gf_h,
            ga_home=ga_h,
            gf_away=gf_a,
            ga_away=ga_a,
            btts_pct_all=btts_all,
            btts_pct_home=btts_h,
            btts_pct_away=btts_a,
            over25_pct_all=o25_all,
            over25_pct_home=o25_h,
            over25_pct_away=o25_a,
            clean_sheet_pct_all=cs_all,
            form_last5=[r["res"] for r in recs_all[-5:]],
            form_home5=[r["res"] for r in recs_h[-5:]],
            form_away5=[r["res"] for r in recs_a[-5:]],
            streaks=streaks,
        )

    by_name: dict[str, TeamSplitStats] = {
        key: _make_stats(canonical_name[key], name_to_id.get(key, 0), recs_all, home_games[key], away_games[key])
        for key, recs_all in all_games.items()
    }
    by_id: dict[int, TeamSplitStats] = {
        tid: _make_stats(id_to_name[tid], tid, recs_all, home_games_id[tid], away_games_id[tid])
        for tid, recs_all in all_games_id.items()
    }

    league_avgs: dict[int, tuple[float, float]] = {}
    for lg_id, h_list in lg_home_goals.items():
        a_list = lg_away_goals[lg_id]
        n = len(h_list)
        avg_h = round((sum(h_list) + 15.0 * 1.48) / (n + 15.0), 3)
        avg_a = round((sum(a_list) + 15.0 * 1.18) / (n + 15.0), 3)
        league_avgs[lg_id] = (avg_h, avg_a)

    return by_name, by_id, league_avgs


def build_team_split_stats(finished_games: list[dict]) -> dict[str, TeamSplitStats]:
    """Обратная совместимость: возвращает словарь сплитов по нормализованному названию команды."""
    by_name, _, _ = build_team_split_maps(finished_games)
    return by_name
