"""Single chronological sweep over the patch window.

Processes every pro match in start_time order, maintaining incrementally
updated state (Elo, team form, head-to-head, per-player performance, pair
synergy, hero pools). For each match it first emits a feature row computed
from state BEFORE the match, then folds the match in — so every emitted row
is leakage-free and the same code path serves training, backtesting and
final TI prediction.
"""
from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field

from d2predict.constants import PATCH_CUTOFF_TS
from d2predict.data.store import Store
from d2predict.features.extract import PlayerRow, extract_match
from d2predict.model.rating import Elo

log = logging.getLogger(__name__)

DAY = 86400.0

# feature names, in model order
FEATURES = ("elo_diff", "form_diff", "h2h", "quality_diff", "synergy_diff")


class Decayed:
    """Exponentially decayed weighted mean/count."""

    __slots__ = ("vsum", "wsum", "last_ts", "half_life")

    def __init__(self, half_life_days: float):
        self.vsum = 0.0
        self.wsum = 0.0
        self.last_ts: float | None = None
        self.half_life = half_life_days * DAY

    def _decay(self, ts: float) -> float:
        if self.last_ts is None:
            return 1.0
        return 0.5 ** (max(0.0, ts - self.last_ts) / self.half_life)

    def add(self, value: float, ts: float, weight: float = 1.0) -> None:
        d = self._decay(ts)
        self.vsum = self.vsum * d + value * weight
        self.wsum = self.wsum * d + weight
        self.last_ts = ts if self.last_ts is None else max(self.last_ts, ts)

    def mean(self, ts: float, prior: float = 0.0, prior_weight: float = 0.0) -> float:
        d = self._decay(ts)
        v, w = self.vsum * d, self.wsum * d
        denom = w + prior_weight
        return (v + prior * prior_weight) / denom if denom > 1e-9 else prior

    def weight(self, ts: float) -> float:
        return self.wsum * self._decay(ts)


@dataclass
class FeatureRow:
    match_id: int
    start_time: int
    radiant_team_id: int | None
    dire_team_id: int | None
    radiant_win: int
    has_detail: bool
    features: dict[str, float] = field(default_factory=dict)


class State:
    # half-lives (days) tuned to a ~4.5 month patch window
    HL_FORM = 21.0
    HL_PERF = 45.0
    HL_PAIR = 60.0
    PERF_SHRINK = 6.0     # games of prior toward 0 for player perf
    FORM_PRIOR_W = 4.0

    def __init__(self):
        self.elo = Elo()
        self.form: dict[int, Decayed] = defaultdict(lambda: Decayed(self.HL_FORM))
        self.h2h: dict[tuple[int, int], Decayed] = defaultdict(lambda: Decayed(self.HL_PAIR))
        self.player_perf: dict[int, Decayed] = defaultdict(lambda: Decayed(self.HL_PERF))
        self.player_wr: dict[int, Decayed] = defaultdict(lambda: Decayed(self.HL_PERF))
        self.pair_games: dict[frozenset, Decayed] = defaultdict(lambda: Decayed(self.HL_PAIR))
        self.team_roster: dict[int, dict[int, Decayed]] = defaultdict(dict)
        self.hero_pool: dict[int, dict[int, Decayed]] = defaultdict(dict)
        self.player_team: dict[int, int] = {}
        self.player_farm_rank: dict[int, Decayed] = defaultdict(lambda: Decayed(self.HL_PERF))
        self.last_ts: float = 0.0

    # Features read the state as it was BEFORE the match.
    def player_quality(self, account_id: int, ts: float) -> float:
        d = self.player_perf.get(account_id)
        if d is None:
            return 0.0
        w = d.weight(ts)
        return d.mean(ts) * (w / (w + self.PERF_SHRINK))

    def roster_quality(self, roster: list[int], ts: float) -> float:
        return sum(self.player_quality(a, ts) for a in roster)

    def roster_synergy(self, roster: list[int], ts: float) -> float:
        if len(roster) < 2:
            return 0.0
        vals = []
        for i in range(len(roster)):
            for j in range(i + 1, len(roster)):
                d = self.pair_games.get(frozenset((roster[i], roster[j])))
                vals.append(math.tanh((d.weight(ts) if d else 0.0) / 8.0))
        return sum(vals) / len(vals)

    def team_form(self, team_id: int | None, ts: float) -> float:
        if team_id is None:
            return 0.5
        return self.form[team_id].mean(ts, prior=0.5, prior_weight=self.FORM_PRIOR_W)

    def h2h_net(self, a: int | None, b: int | None, ts: float) -> float:
        if a is None or b is None:
            return 0.0
        wins_a = self.h2h[(a, b)].mean(ts) * self.h2h[(a, b)].weight(ts)
        wins_b = self.h2h[(b, a)].mean(ts) * self.h2h[(b, a)].weight(ts)
        return math.tanh((wins_a - wins_b) / 3.0)

    def feature_vector(
        self,
        team_a: int | None,
        team_b: int | None,
        roster_a: list[int],
        roster_b: list[int],
        ts: float,
    ) -> dict[str, float]:
        # player features only when BOTH rosters are known; an unknown roster
        # is missing data, and must be neutral rather than a synergy of zero
        rosters_known = len(roster_a) == 5 and len(roster_b) == 5
        return {
            "elo_diff": (self.elo.get(team_a) - self.elo.get(team_b)) / 400.0,
            "form_diff": self.team_form(team_a, ts) - self.team_form(team_b, ts),
            "h2h": self.h2h_net(team_a, team_b, ts),
            "quality_diff": (
                self.roster_quality(roster_a, ts) - self.roster_quality(roster_b, ts)
            ) if rosters_known else 0.0,
            "synergy_diff": (
                self.roster_synergy(roster_a, ts) - self.roster_synergy(roster_b, ts)
            ) if rosters_known else 0.0,
        }

    def apply_match(self, pm, rows: list[PlayerRow]) -> None:
        ts = float(pm["start_time"])
        rad, dire = pm["radiant_team_id"], pm["dire_team_id"]
        radiant_win = bool(pm["radiant_win"])
        winner, loser = (rad, dire) if radiant_win else (dire, rad)
        self.elo.update(winner, loser)
        if rad is not None:
            self.form[rad].add(1.0 if radiant_win else 0.0, ts)
        if dire is not None:
            self.form[dire].add(0.0 if radiant_win else 1.0, ts)
        if rad is not None and dire is not None:
            self.h2h[(winner, loser)].add(1.0, ts)

        for r in rows:
            self.player_perf[r.account_id].add(r.perf, ts)
            self.player_wr[r.account_id].add(1.0 if r.win else 0.0, ts)
            self.player_farm_rank[r.account_id].add(float(r.farm_rank), ts)
            if r.team_id is not None:
                self.player_team[r.account_id] = r.team_id
                slot = self.team_roster[r.team_id].setdefault(r.account_id, Decayed(self.HL_PERF))
                slot.add(1.0, ts)
            pool = self.hero_pool[r.account_id].setdefault(r.hero_id, Decayed(self.HL_PERF))
            pool.add(1.0 if r.win else 0.0, ts)
        # pair co-play, per actual in-game 5-stacks
        teams_in_match: dict[int, list[int]] = defaultdict(list)
        for r in rows:
            if r.team_id is not None:
                teams_in_match[r.team_id].append(r.account_id)
        for accounts in teams_in_match.values():
            for i in range(len(accounts)):
                for j in range(i + 1, len(accounts)):
                    self.pair_games[frozenset((accounts[i], accounts[j]))].add(1.0, ts)
        self.last_ts = max(self.last_ts, ts)

    def guess_roster(self, team_id: int, ts: float | None = None) -> list[int]:
        """Current 5 most-established players of a team."""
        ts = ts or self.last_ts
        cand = self.team_roster.get(team_id, {})
        ranked = sorted(cand.items(), key=lambda kv: -kv[1].weight(ts))
        return [acc for acc, _ in ranked[:5]]


def sweep(store: Store, until_ts: float | None = None) -> tuple[State, list[FeatureRow]]:
    """Run the chronological sweep. Returns final state + per-match feature
    rows (features computed as-of, i.e. from state before each match)."""
    state = State()
    out: list[FeatureRow] = []
    n_details = 0
    for pm in store.pro_matches_since(PATCH_CUTOFF_TS):
        ts = float(pm["start_time"])
        if until_ts is not None and ts >= until_ts:
            break
        rows: list[PlayerRow] = []
        raw = store.conn.execute(
            "SELECT json FROM match_details WHERE match_id = ?", (pm["match_id"],)
        ).fetchone()
        if raw:
            try:
                rows = extract_match(json.loads(raw["json"]), pm["radiant_team_id"], pm["dire_team_id"])
            except Exception as exc:
                log.debug("bad detail for %s: %s", pm["match_id"], exc)
        if rows:
            n_details += 1
        rad, dire = pm["radiant_team_id"], pm["dire_team_id"]
        roster_a = [r.account_id for r in rows if r.team_id == rad]
        roster_b = [r.account_id for r in rows if r.team_id == dire]
        out.append(
            FeatureRow(
                match_id=pm["match_id"],
                start_time=int(ts),
                radiant_team_id=rad,
                dire_team_id=dire,
                radiant_win=int(pm["radiant_win"]),
                has_detail=bool(rows),
                features=state.feature_vector(rad, dire, roster_a, roster_b, ts),
            )
        )
        state.apply_match(pm, rows)
    log.info("sweep: %d matches processed (%d with player detail)", len(out), n_details)
    return state, out
