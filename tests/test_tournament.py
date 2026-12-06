import random

import pytest

from d2predict.model.tournament import TournamentSim

TEAMS = [f"T{i:02d}" for i in range(16)]


def uniform_p():
    return {(a, b): 0.5 for a in TEAMS for b in TEAMS if a != b}


def test_uniform_field_is_symmetric():
    sim = TournamentSim(TEAMS, uniform_p(), rng=random.Random(7))
    res = sim.run(20_000)
    assert sum(res.champion.values()) == 20_000
    assert sum(res.finalist.values()) == 2 * 20_000
    for t in TEAMS:
        assert res.champion.get(t, 0) / 20_000 == pytest.approx(1 / 16, abs=0.02)


def test_strong_team_dominates():
    p = uniform_p()
    star = TEAMS[0]
    for other in TEAMS[1:]:
        p[(star, other)] = 0.75
        p[(other, star)] = 0.25
    sim = TournamentSim(TEAMS, p, rng=random.Random(7))
    res = sim.run(20_000)
    star_share = res.champion.get(star, 0) / 20_000
    assert star_share > 0.35
    assert star_share > max(res.champion.get(t, 0) for t in TEAMS[1:]) / 20_000
    # finalist prob must be >= champion prob
    assert res.finalist[star] >= res.champion[star]


def test_needs_16_teams():
    with pytest.raises(ValueError):
        TournamentSim(TEAMS[:8], uniform_p())


def test_explicit_groups():
    sim = TournamentSim(TEAMS, uniform_p(), rng=random.Random(7))
    groups = {"A": TEAMS[:8], "B": TEAMS[8:]}
    res = sim.run(2_000, groups_cfg=groups)
    assert sum(res.champion.values()) == 2_000
