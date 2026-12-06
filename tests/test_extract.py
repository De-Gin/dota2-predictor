import pytest

from d2predict.features.extract import extract_match


def make_detail(radiant_win=True):
    players = []
    for i in range(10):
        is_rad = i < 5
        players.append(
            {
                "account_id": 100 + i,
                "player_slot": i if is_rad else 128 + (i - 5),
                "isRadiant": is_rad,
                "hero_id": 1 + i,
                "kills": 8 - (i % 5),
                "deaths": 2 + (i % 5),
                "assists": 10,
                "gold_per_min": 700 - (i % 5) * 100 + (0 if is_rad else -30),
                "xp_per_min": 750 - (i % 5) * 100 + (0 if is_rad else -40),
                "hero_damage": 30000 - (i % 5) * 4000,
                "tower_damage": 8000 - (i % 5) * 1500,
                "lane_role": (i % 5) + 1,
            }
        )
    return {
        "match_id": 1,
        "start_time": 1_750_000_000,
        "duration": 2400,
        "radiant_win": radiant_win,
        "players": players,
    }


def test_extracts_ten_rows_with_farm_ranks():
    rows = extract_match(make_detail(), radiant_team_id=11, dire_team_id=22)
    assert len(rows) == 10
    rad = [r for r in rows if r.team_id == 11]
    assert sorted(r.farm_rank for r in rad) == [1, 2, 3, 4, 5]
    assert all(r.win for r in rad)


def test_perf_is_counterpart_antisymmetric():
    rows = extract_match(make_detail(), radiant_team_id=11, dire_team_id=22)
    by_key = {(r.team_id, r.farm_rank): r for r in rows}
    for rank in range(1, 6):
        a = by_key[(11, rank)]
        b = by_key[(22, rank)]
        assert a.perf == pytest.approx(-b.perf, abs=1e-9)
    # radiant had strictly better numbers at every rank
    assert all(by_key[(11, rank)].perf > 0 for rank in range(1, 6))


def test_rejects_anonymous_and_broken_matches():
    d = make_detail()
    d["players"][3]["account_id"] = None
    assert extract_match(d, 11, 22) == []
    d2 = make_detail()
    d2["duration"] = 300  # remake
    assert extract_match(d2, 11, 22) == []


def test_farm_share_sums_to_one_per_team():
    rows = extract_match(make_detail(), 11, 22)
    for team in (11, 22):
        assert sum(r.farm_share for r in rows if r.team_id == team) == pytest.approx(1.0)
