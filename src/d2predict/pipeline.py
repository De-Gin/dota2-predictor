"""High-level flows behind the CLI: build report, match prediction,
tournament simulation. The model is retrained on every call (the sweep is
seconds; no stale-pickle problems)."""
from __future__ import annotations

import logging

from d2predict.data.store import Store
from d2predict.model import predictor
from d2predict.model.series import series_win_prob
from d2predict.model.state import FEATURES, State, sweep
from d2predict.model.tournament import TournamentSim
from d2predict.ti_config import load_ti_config, resolve_team_map, _norm

log = logging.getLogger(__name__)


def _player_names(store: Store) -> dict[int, str]:
    blob = store.load_blob("pro_players") or []
    return {p["account_id"]: (p.get("name") or p.get("personaname") or str(p["account_id"])) for p in blob}


def _prepare(db_path: str):
    """sweep + train + resolve TI teams. Shared by all prediction flows."""
    store = Store(db_path)
    cfg = load_ti_config()
    state, rows = sweep(store)
    model = predictor.train(rows)
    team_map = resolve_team_map(cfg, store)
    missing = [t["name"] for t in cfg["teams"] if t["name"] not in team_map]
    if missing:
        raise SystemExit(f"unresolved teams (fix config/ti2026.yaml): {missing}")
    return store, cfg, state, rows, model, team_map


def _roster(state: State, cfg: dict, team_name: str, team_id: int) -> list[int]:
    for t in cfg["teams"]:
        if t["name"] == team_name and t.get("account_ids"):
            return [int(a) for a in t["account_ids"]]
    return state.guess_roster(team_id)


def _resolve_one(team_map: dict[str, int], query: str) -> tuple[str, int]:
    q = _norm(query)
    for name, tid in team_map.items():
        if _norm(name) == q:
            return name, tid
    hits = [(n, t) for n, t in team_map.items() if q in _norm(n)]
    if len(hits) == 1:
        return hits[0]
    raise SystemExit(f"team {query!r} not found among TI teams ({sorted(team_map)})")


def build_features(db_path: str) -> None:
    """Report: TI team strength snapshot from the current data."""
    store, cfg, state, rows, model, team_map = _prepare(db_path)
    names = _player_names(store)
    ts = state.last_ts

    print(f"\n{'team':<18} {'elo':>6} {'form':>6} {'qual':>7} {'syn':>6}  roster (perf, games)")
    for tname, tid in sorted(team_map.items(), key=lambda kv: -state.elo.get(kv[1])):
        roster = _roster(state, cfg, tname, tid)
        parts = []
        for acc in roster:
            d = state.player_perf.get(acc)
            n = d.weight(ts) if d else 0.0
            parts.append(f"{names.get(acc, acc)}({state.player_quality(acc, ts):+.2f},{n:.0f})")
        print(
            f"{tname:<18} {state.elo.get(tid):>6.0f} {state.team_form(tid, ts):>6.2f} "
            f"{state.roster_quality(roster, ts):>+7.2f} {state.roster_synergy(roster, ts):>6.2f}  "
            + " ".join(parts)
        )


def predict_match(db_path: str, team_a: str, team_b: str, best_of: int = 3) -> None:
    store, cfg, state, rows, model, team_map = _prepare(db_path)
    name_a, tid_a = _resolve_one(team_map, team_a)
    name_b, tid_b = _resolve_one(team_map, team_b)
    ros_a = _roster(state, cfg, name_a, tid_a)
    ros_b = _roster(state, cfg, name_b, tid_b)
    p = predictor.predict_game(model, state, tid_a, tid_b, ros_a, ros_b)

    print(f"\n{name_a} vs {name_b}")
    fa = state.feature_vector(tid_a, tid_b, ros_a, ros_b, state.last_ts)
    for f in FEATURES:
        print(f"  {f:<14} {fa[f]:+.3f}")
    print(f"P({name_a} wins a game) = {p:.1%}")
    if best_of == 2:
        from d2predict.model.series import bo2_outcome_probs

        p20, p11, p02 = bo2_outcome_probs(p)
        print(f"Bo2: {name_a} 2-0 {p20:.1%} | 1-1 {p11:.1%} | {name_b} 2-0 {p02:.1%}")
    else:
        ps = series_win_prob(p, best_of)
        print(f"P({name_a} wins Bo{best_of}) = {ps:.1%}  |  {name_b}: {1 - ps:.1%}")


def predict_tournament(db_path: str, n_sims: int = 100_000) -> None:
    store, cfg, state, rows, model, team_map = _prepare(db_path)
    ti_names = [t["name"] for t in cfg["teams"]]
    rosters = {n: _roster(state, cfg, n, team_map[n]) for n in ti_names}

    p_game: dict[tuple[str, str], float] = {}
    for a in ti_names:
        for b in ti_names:
            if a != b:
                p_game[(a, b)] = predictor.predict_game(
                    model, state, team_map[a], team_map[b], rosters[a], rosters[b]
                )

    seeded = sorted(ti_names, key=lambda n: -state.elo.get(team_map[n]))
    sim = TournamentSim(seeded, p_game)
    res = sim.run(n_sims, cfg.get("groups", "auto"))

    print(f"\nTI 2026 simulation ({n_sims:,} runs)  [groups: {'auto-seeded' if cfg.get('groups') == 'auto' else 'from config'}]")
    print(f"{'team':<18} {'elo':>6} {'P(top3)':>9} {'P(finalist)':>12} {'P(champion)':>12}")
    for name in sorted(ti_names, key=lambda n: -res.champion.get(n, 0)):
        print(
            f"{name:<18} {state.elo.get(team_map[name]):>6.0f} "
            f"{res.top3.get(name, 0) / n_sims:>9.1%} "
            f"{res.finalist.get(name, 0) / n_sims:>12.1%} "
            f"{res.champion.get(name, 0) / n_sims:>12.1%}"
        )
    print("\nmost likely grand finals:")
    for (a, b), c in sorted(res.gf_matchup.items(), key=lambda kv: -kv[1])[:5]:
        print(f"  {a} vs {b}: {c / n_sims:.1%}")
