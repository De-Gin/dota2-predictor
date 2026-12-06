"""Turn a raw OpenDota match detail into per-player rows and per-player
match performance scores.

The performance score compares each player to the OPPOSING player with the
same farm rank (rank 1 = most farm on their team ... 5 = least). Comparing
counterpart-to-counterpart makes scores self-normalising across roles: a
pos-5 is judged against the enemy pos-5, never against a carry. Score is
squashed with tanh so one stomp game cannot dominate a profile.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class PlayerRow:
    match_id: int
    start_time: int
    account_id: int
    team_id: int | None
    hero_id: int
    win: bool
    farm_rank: int          # 1..5 by GPM within own team
    lane_role: int | None
    kills: int
    deaths: int
    assists: int
    gpm: float
    xpm: float
    kda: float
    kill_participation: float
    deaths_per10: float
    tower_dpm: float
    hero_dpm: float
    farm_share: float       # share of team gold
    perf: float             # counterpart-relative performance, in [-1, 1]


def _num(v, default=0.0) -> float:
    try:
        return float(v) if v is not None else default
    except (TypeError, ValueError):
        return default


def extract_match(detail: dict, radiant_team_id: int | None, dire_team_id: int | None) -> list[PlayerRow]:
    players = detail.get("players") or []
    duration = _num(detail.get("duration"), 0)
    if len(players) != 10 or duration < 600:  # ignore broken/remake games
        return []
    start_time = int(detail.get("start_time") or 0)
    match_id = int(detail.get("match_id") or 0)
    radiant_win = bool(detail.get("radiant_win"))

    sides: dict[bool, list[dict]] = {True: [], False: []}
    for p in players:
        if p.get("account_id") is None:
            return []  # anonymous player: useless for player-level modelling
        is_rad = p.get("isRadiant")
        if is_rad is None:
            is_rad = int(p.get("player_slot", 0)) < 128
        sides[bool(is_rad)].append(p)
    if len(sides[True]) != 5 or len(sides[False]) != 5:
        return []

    mins = duration / 60.0
    rows: list[PlayerRow] = []
    ranked: dict[bool, list[dict]] = {}
    for is_rad, team in sides.items():
        ranked[is_rad] = sorted(team, key=lambda p: -_num(p.get("gold_per_min")))

    for is_rad in (True, False):
        team = ranked[is_rad]
        team_kills = sum(int(p.get("kills") or 0) for p in team) or 1
        team_gold = sum(_num(p.get("gold_per_min")) for p in team) or 1.0
        for rank_idx, p in enumerate(team):
            opp = ranked[not is_rad][rank_idx]
            k = int(p.get("kills") or 0)
            d = int(p.get("deaths") or 0)
            a = int(p.get("assists") or 0)
            gpm = _num(p.get("gold_per_min"))
            xpm = _num(p.get("xp_per_min"))
            kda = (k + a) / max(d, 1)
            opp_kda = (int(opp.get("kills") or 0) + int(opp.get("assists") or 0)) / max(int(opp.get("deaths") or 0), 1)
            win = radiant_win == is_rad

            # counterpart-relative components, each roughly in [-1, 1]
            def rel(mine: float, theirs: float) -> float:
                denom = abs(mine) + abs(theirs)
                return (mine - theirs) / denom if denom > 1e-9 else 0.0

            perf_raw = (
                0.35 * rel(gpm, _num(opp.get("gold_per_min")))
                + 0.20 * rel(xpm, _num(opp.get("xp_per_min")))
                + 0.25 * rel(kda, opp_kda)
                + 0.10 * rel(_num(p.get("hero_damage")) / mins, _num(opp.get("hero_damage")) / mins)
                + 0.10 * rel(_num(p.get("tower_damage")) / mins, _num(opp.get("tower_damage")) / mins)
            )
            rows.append(
                PlayerRow(
                    match_id=match_id,
                    start_time=start_time,
                    account_id=int(p["account_id"]),
                    team_id=radiant_team_id if is_rad else dire_team_id,
                    hero_id=int(p.get("hero_id") or 0),
                    win=win,
                    farm_rank=rank_idx + 1,
                    lane_role=p.get("lane_role"),
                    kills=k,
                    deaths=d,
                    assists=a,
                    gpm=gpm,
                    xpm=xpm,
                    kda=kda,
                    kill_participation=(k + a) / team_kills,
                    deaths_per10=d / (mins / 10.0),
                    tower_dpm=_num(p.get("tower_damage")) / mins,
                    hero_dpm=_num(p.get("hero_damage")) / mins,
                    farm_share=gpm / team_gold,
                    perf=math.tanh(1.5 * perf_raw),
                )
            )
    return rows
