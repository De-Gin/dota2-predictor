"""Monte Carlo simulation of the TI format.

Format: two groups round-robin bo2 -> top 4 per group to the upper bracket,
next 4 to lower bracket round 1 (bo1) -> classic 16-team TI double
elimination, grand final bo5. Group assignment comes from config ("auto" =
snake seeding by rating) and can be replaced with the real groups once
Valve publishes them.
"""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field

from d2predict.model.series import bo2_outcome_probs, series_win_prob


@dataclass
class SimResult:
    n_sims: int
    champion: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    finalist: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    top3: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    gf_matchup: dict[tuple[str, str], int] = field(default_factory=lambda: defaultdict(int))


class TournamentSim:
    def __init__(self, teams: list[str], p_game: dict[tuple[str, str], float], rng: random.Random | None = None):
        """teams: 16 names ordered by seeding (best first).
        p_game[(a, b)]: P(a beats b in one game)."""
        if len(teams) != 16:
            raise ValueError(f"need exactly 16 teams, got {len(teams)}")
        self.teams = teams
        self.p = p_game
        self.rng = rng or random.Random(20260813)

    def _win(self, a: str, b: str, best_of: int) -> bool:
        return self.rng.random() < series_win_prob(self.p[(a, b)], best_of)

    def _groups(self, groups_cfg) -> tuple[list[str], list[str]]:
        if isinstance(groups_cfg, dict):  # explicit {A: [...], B: [...]}
            return list(groups_cfg["A"]), list(groups_cfg["B"])
        # snake seeding: 1,4,5,8,9,12,13,16 / 2,3,6,7,10,11,14,15
        a, b = [], []
        for i, t in enumerate(self.teams):
            (a if i % 4 in (0, 3) else b).append(t)
        return a, b

    def _play_group(self, teams: list[str]) -> list[str]:
        """Round-robin bo2, 1 point per game win. Returns standings."""
        pts = {t: 0.0 for t in teams}
        for i in range(len(teams)):
            for j in range(i + 1, len(teams)):
                a, b = teams[i], teams[j]
                p20, p11, _ = bo2_outcome_probs(self.p[(a, b)])
                r = self.rng.random()
                if r < p20:
                    pts[a] += 2
                elif r < p20 + p11:
                    pts[a] += 1
                    pts[b] += 1
                else:
                    pts[b] += 2
        # tie-break: random jitter (h2h tiebreaks are noise at sim scale)
        return sorted(teams, key=lambda t: (pts[t], self.rng.random()), reverse=True)

    def run_once(self, groups_cfg) -> tuple[str, str, list[str]]:
        """Returns (champion, runner_up, top3)."""
        ga, gb = self._groups(groups_cfg)
        sa, sb = self._play_group(ga), self._play_group(gb)

        # upper QF: A1-B4, A2-B3, B1-A4, B2-A3 (halves keep A1/B1 apart)
        ubq = [(sa[0], sb[3]), (sb[1], sa[2]), (sb[0], sa[3]), (sa[1], sb[2])]
        # lower R1 (bo1): A5-B8, B6-A7, B5-A8, A6-B7
        lbr1 = [(sa[4], sb[7]), (sb[5], sa[6]), (sb[4], sa[7]), (sa[5], sb[6])]

        ub_w, ub_l = [], []
        for a, b in ubq:
            w = a if self._win(a, b, 3) else b
            ub_w.append(w)
            ub_l.append(a if w == b else b)
        lb1_w = [a if self._win(a, b, 1) else b for a, b in lbr1]

        # LB R2: UB QF losers vs LB R1 winners (cross to avoid rematches)
        lb2_pairs = [(ub_l[0], lb1_w[1]), (ub_l[1], lb1_w[0]), (ub_l[2], lb1_w[3]), (ub_l[3], lb1_w[2])]
        lb2_w = [a if self._win(a, b, 3) else b for a, b in lb2_pairs]
        # LB R3
        lb3_pairs = [(lb2_w[0], lb2_w[1]), (lb2_w[2], lb2_w[3])]
        lb3_w = [a if self._win(a, b, 3) else b for a, b in lb3_pairs]

        # UB semis
        ubs = [(ub_w[0], ub_w[1]), (ub_w[2], ub_w[3])]
        ubs_w, ubs_l = [], []
        for a, b in ubs:
            w = a if self._win(a, b, 3) else b
            ubs_w.append(w)
            ubs_l.append(a if w == b else b)

        # LB R4: UB semi losers vs LB R3 winners (cross)
        lb4_pairs = [(ubs_l[0], lb3_w[1]), (ubs_l[1], lb3_w[0])]
        lb4_w = [a if self._win(a, b, 3) else b for a, b in lb4_pairs]
        # LB R5
        lb5_w = lb4_w[0] if self._win(lb4_w[0], lb4_w[1], 3) else lb4_w[1]

        # UB final
        ubf_w = ubs_w[0] if self._win(ubs_w[0], ubs_w[1], 3) else ubs_w[1]
        ubf_l = ubs_w[1] if ubf_w == ubs_w[0] else ubs_w[0]
        # LB final
        lbf_w = ubf_l if self._win(ubf_l, lb5_w, 3) else lb5_w
        lbf_l = lb5_w if lbf_w == ubf_l else ubf_l

        # grand final bo5
        champion = ubf_w if self._win(ubf_w, lbf_w, 5) else lbf_w
        runner_up = lbf_w if champion == ubf_w else ubf_w
        return champion, runner_up, [champion, runner_up, lbf_l]

    def run(self, n_sims: int, groups_cfg="auto") -> SimResult:
        res = SimResult(n_sims=n_sims)
        for _ in range(n_sims):
            champ, runner, top3 = self.run_once(groups_cfg)
            res.champion[champ] += 1
            res.finalist[champ] += 1
            res.finalist[runner] += 1
            for t in top3:
                res.top3[t] += 1
            res.gf_matchup[tuple(sorted((champ, runner)))] += 1
        return res
