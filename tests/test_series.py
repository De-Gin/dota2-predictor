import itertools

import pytest

from d2predict.model.series import bo2_outcome_probs, series_win_prob


def brute_force_series(p: float, best_of: int) -> float:
    """Enumerate all full-length game sequences (they partition the space)
    and sum the probability of those where we reach the win target first."""
    need = best_of // 2 + 1
    total = 0.0
    for outcome in itertools.product([1, 0], repeat=best_of):
        prob = 1.0
        for g in outcome:
            prob *= p if g else (1 - p)
        wins = losses = 0
        won = False
        for g in outcome:
            wins += g
            losses += 1 - g
            if wins == need:
                won = True
                break
            if losses == need:
                break
        if won:
            total += prob
    return total


@pytest.mark.parametrize("p", [0.3, 0.5, 0.62, 0.8])
@pytest.mark.parametrize("bo", [1, 3, 5])
def test_matches_brute_force(p, bo):
    assert series_win_prob(p, bo) == pytest.approx(brute_force_series(p, bo), abs=1e-9)


def test_bo2_outcomes_sum_to_one():
    probs = bo2_outcome_probs(0.61)
    assert sum(probs) == pytest.approx(1.0)


def test_longer_series_favors_favorite():
    p = 0.6
    assert series_win_prob(p, 1) < series_win_prob(p, 3) < series_win_prob(p, 5)


def test_symmetry():
    assert series_win_prob(0.5, 5) == pytest.approx(0.5)
    assert series_win_prob(0.7, 3) == pytest.approx(1 - series_win_prob(0.3, 3))
