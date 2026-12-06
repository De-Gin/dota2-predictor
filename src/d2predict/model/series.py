"""Series win probabilities from a per-game win probability p.

Games are treated as i.i.d. within a series (standard for this kind of
model; momentum effects are noise at this sample size).
"""
from __future__ import annotations


def series_win_prob(p: float, best_of: int) -> float:
    if best_of == 1:
        return p
    if best_of == 2:
        raise ValueError("bo2 has no winner; use bo2_outcome_probs")
    if best_of == 3:
        return p * p * (3 - 2 * p)
    if best_of == 5:
        return p**3 * (10 - 15 * p + 6 * p * p)
    raise ValueError(f"unsupported best_of={best_of}")


def bo2_outcome_probs(p: float) -> tuple[float, float, float]:
    """(P(2-0), P(1-1), P(0-2)) for the team with per-game win prob p."""
    return p * p, 2 * p * (1 - p), (1 - p) * (1 - p)
