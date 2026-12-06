"""Team Elo over the patch window."""
from __future__ import annotations


class Elo:
    def __init__(self, k: float = 32.0, base: float = 1500.0, scale: float = 400.0):
        self.k = k
        self.base = base
        self.scale = scale
        self.ratings: dict[int, float] = {}
        self.games: dict[int, int] = {}

    def get(self, team_id: int | None) -> float:
        if team_id is None:
            return self.base
        return self.ratings.get(team_id, self.base)

    def expected(self, team_a: int | None, team_b: int | None) -> float:
        """P(team_a beats team_b) from ratings alone."""
        diff = self.get(team_a) - self.get(team_b)
        return 1.0 / (1.0 + 10.0 ** (-diff / self.scale))

    def update(self, winner_id: int | None, loser_id: int | None) -> None:
        if winner_id is None or loser_id is None:
            return
        p_win = self.expected(winner_id, loser_id)
        # slightly higher K while a team is placement-fresh
        for tid, delta in ((winner_id, 1 - p_win), (loser_id, -(1 - p_win))):
            g = self.games.get(tid, 0)
            k = self.k * (1.5 if g < 10 else 1.0)
            self.ratings[tid] = self.get(tid) + k * delta
            self.games[tid] = g + 1
