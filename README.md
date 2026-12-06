# d2predict — Dota 2 TI 2026 prediction engine

Predicts head-to-head match winners and simulates The International 2026
(Shanghai, Aug 13–23) to produce finalist and champion probabilities.

Uses only pro matches played on **patch 7.41** (since 2026-03-24) — older
data belongs to a different meta and is deliberately ignored. Data comes
from the free OpenDota API and is cached in `data/dota.sqlite`.

## How it works

1. **Player evaluation** — every player gets a decayed performance score
   from their matches: each game they are compared to the *opposing player
   with the same farm rank* (pos-1 vs pos-1, pos-5 vs pos-5) across
   GPM/XPM/KDA/hero damage/tower damage, so scores are role-normalised.
   Recent games weigh more (45-day half-life).
2. **Team compatibility** — pair-wise co-play counts (who has actually
   played together, decayed) build a roster synergy score; roster is
   auto-detected from recent games or pinned in `config/ti2026.yaml`.
3. **Team strength** — Elo over all pro matches in the patch window,
   recent form (21-day half-life) and head-to-head.
4. **Win probability** — logistic regression over the feature diffs,
   trained on the same window with strictly as-of features (no leakage).
   Side-neutral prediction averages both radiant/dire orientations.
5. **Tournament** — Monte Carlo of the TI format: two Bo2 round-robin
   groups, then double elimination where each group's top 4 start in the
   upper bracket and the rest in a Bo1 lower round; Bo5 grand final.

## Usage

```bash
# one-time (hours, resumable - re-run any time to top up):
d2predict fetch

d2predict status                       # cache coverage
d2predict build                        # TI team strength report
d2predict backtest                     # train Mar-Jun, test July: the trust gate
d2predict predict match "Team Spirit" "Team Falcons" --best-of 3
d2predict predict ti --sims 100000     # finalist + champion probabilities
```

Setup: `py -3.13 -m venv .venv && .venv\Scripts\pip install -e ".[dev]"`.
Optional: set `OPENDOTA_API_KEY` for faster fetching. Run `pytest` for the
math test suite.

When Valve publishes the real groups, replace `groups: auto` in
`config/ti2026.yaml` with explicit `A:`/`B:` team lists and re-run
`predict ti`.
