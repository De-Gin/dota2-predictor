import pytest

from d2predict.model.rating import Elo
from d2predict.model.state import DAY, Decayed


def test_elo_equal_ratings_even_odds():
    elo = Elo()
    assert elo.expected(1, 2) == pytest.approx(0.5)


def test_elo_winner_gains_loser_drops():
    elo = Elo()
    elo.update(1, 2)
    assert elo.get(1) > 1500 > elo.get(2)
    assert elo.get(1) - 1500 == pytest.approx(1500 - elo.get(2))


def test_elo_upset_moves_more_than_expected_win():
    elo = Elo()
    for _ in range(20):
        elo.update(1, 2)  # team 1 becomes clearly stronger
    gap_before = elo.get(1) - elo.get(2)
    r2_before = elo.get(2)
    elo.update(2, 1)  # upset: underdog wins
    upset_gain = elo.get(2) - r2_before

    elo2 = Elo()
    for _ in range(20):
        elo2.update(1, 2)
    r1_before = elo2.get(1)
    elo2.update(1, 2)  # expected result
    expected_gain = elo2.get(1) - r1_before

    assert upset_gain > expected_gain > 0
    assert elo.get(1) - elo.get(2) < gap_before
    assert elo.expected(1, 2) > 0.5  # still the favorite after one upset


def test_decayed_half_life():
    d = Decayed(half_life_days=10)
    d.add(1.0, ts=0.0)
    assert d.weight(10 * DAY) == pytest.approx(0.5)
    assert d.weight(20 * DAY) == pytest.approx(0.25)


def test_decayed_mean_with_prior():
    d = Decayed(half_life_days=10)
    assert d.mean(0, prior=0.5, prior_weight=4) == pytest.approx(0.5)
    d.add(1.0, ts=0.0)
    d.add(1.0, ts=0.0)
    # 2 wins + prior 0.5*4 -> (2 + 2) / (2 + 4)
    assert d.mean(0.0, prior=0.5, prior_weight=4) == pytest.approx(4 / 6)


def test_decayed_recent_outweighs_old():
    d = Decayed(half_life_days=10)
    d.add(0.0, ts=0.0)
    d.add(1.0, ts=30 * DAY)
    assert d.mean(30 * DAY) > 0.8
