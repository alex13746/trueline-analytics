from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class TeamSplitStats:
    team_name: str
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


def build_team_split_stats(finished_games: list[dict]) -> dict[str, TeamSplitStats]:
    """
    Строит раздельную статистику (Все / Дома / В гостях), форму за последние 5 игр
    и активные серии по массиву завершённых матчей (отсортированных по дате ASC).
    Ожидает нормализованные словари parse_sstats_game().
    """
    ordered = sorted(
        [
            g
            for g in finished_games
            if g.get("home_goals") is not None and g.get("away_goals") is not None
        ],
        key=lambda x: str(x.get("kickoff_at", "")),
    )

    # По каждой команде собираем хронологический список сыгранных матчей
    all_games: dict[str, list[dict]] = defaultdict(list)
    home_games: dict[str, list[dict]] = defaultdict(list)
    away_games: dict[str, list[dict]] = defaultdict(list)
    canonical_name: dict[str, str] = {}

    for g in ordered:
        h_name = str(g["home_team"])
        a_name = str(g["away_team"])
        hk = _norm_key(h_name)
        ak = _norm_key(a_name)
        canonical_name[hk] = h_name
        canonical_name[ak] = a_name

        hg = int(g["home_goals"])
        ag = int(g["away_goals"])

        h_rec = {
            "gf": hg,
            "ga": ag,
            "xg": g.get("home_xg_avg"),
            "xga": g.get("away_xg_avg"),
            "pts": 3 if hg > ag else (1 if hg == ag else 0),
            "res": "W" if hg > ag else ("D" if hg == ag else "L"),
            "btts": hg >= 1 and ag >= 1,
            "over25": (hg + ag) >= 3,
            "cs": ag == 0,
        }
        a_rec = {
            "gf": ag,
            "ga": hg,
            "xg": g.get("away_xg_avg"),
            "xga": g.get("home_xg_avg"),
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

    def _agg(recs: list[dict]) -> tuple[float | None, float | None, float | None, float | None, float | None, float | None]:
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

    out: dict[str, TeamSplitStats] = {}
    for key, recs_all in all_games.items():
        recs_h = home_games[key]
        recs_a = away_games[key]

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

        out[key] = TeamSplitStats(
            team_name=canonical_name[key],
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
    return out
