"""d2predict command line interface."""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone

from d2predict.constants import DB_PATH, PATCH_CUTOFF_TS, PATCH_NAME


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def cmd_fetch(args) -> int:
    from d2predict.data import fetch
    from d2predict.data.opendota import OpenDota
    from d2predict.data.store import Store
    from d2predict.ti_config import load_ti_config, resolve_team_ids

    store = Store(args.db)
    od = OpenDota()
    if not args.details_only:
        new = fetch.sync_pro_match_list(store, od)
        print(f"pro match list synced: {new} new matches")
        fetch.fetch_snapshots(store, od)
    if not args.list_only:
        priority: set[int] = set()
        try:
            cfg = load_ti_config()
            priority = resolve_team_ids(cfg, store)
            print(f"prioritising {len(priority)} TI team ids: {sorted(priority)}")
        except FileNotFoundError:
            print("no ti2026.yaml yet - fetching without priority ordering")
        done = fetch.fetch_match_details(
            store, od, priority_team_ids=priority, max_calls=args.max_calls
        )
        print(f"fetched {done} match details ({od.calls_made} API calls total)")
    cmd_status(args)
    return 0


def cmd_status(args) -> int:
    from d2predict.data.store import Store

    store = Store(args.db)
    cutoff = datetime.fromtimestamp(PATCH_CUTOFF_TS, tz=timezone.utc).date()
    n_matches = store.count_pro_matches(PATCH_CUTOFF_TS)
    n_details = store.count_details(PATCH_CUTOFF_TS)
    print(f"patch window : {PATCH_NAME} (since {cutoff})")
    print(f"pro matches  : {n_matches}")
    print(f"with details : {n_details} ({n_details / n_matches:.0%})" if n_matches else "with details : 0")
    return 0


def cmd_build(args) -> int:
    from d2predict.pipeline import build_features

    build_features(args.db)
    return 0


def cmd_backtest(args) -> int:
    from d2predict.eval.backtest import run_backtest

    run_backtest(args.db, holdout_from=args.holdout_from)
    return 0


def cmd_predict_match(args) -> int:
    from d2predict.pipeline import predict_match

    predict_match(args.db, args.team_a, args.team_b, best_of=args.best_of)
    return 0


def cmd_predict_ti(args) -> int:
    from d2predict.pipeline import predict_tournament

    predict_tournament(args.db, n_sims=args.sims)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="d2predict", description="Dota 2 TI prediction engine")
    parser.add_argument("--db", default=str(DB_PATH), help="sqlite db path")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("fetch", help="sync pro matches + details from OpenDota (resumable)")
    p.add_argument("--list-only", action="store_true", help="only sync the pro match list")
    p.add_argument("--details-only", action="store_true", help="only fetch missing match details")
    p.add_argument("--max-calls", type=int, default=None, help="cap detail fetches this run")
    p.set_defaults(fn=cmd_fetch)

    p = sub.add_parser("status", help="show cache status")
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("build", help="build player/team features from cached data")
    p.set_defaults(fn=cmd_build)

    p = sub.add_parser("backtest", help="chronological backtest vs Elo-only baseline")
    p.add_argument("--holdout-from", default="2026-07-01", help="test set start date (YYYY-MM-DD)")
    p.set_defaults(fn=cmd_backtest)

    pm = sub.add_parser("predict", help="predict a match or the tournament")
    psub = pm.add_subparsers(dest="what", required=True)

    p = psub.add_parser("match", help="head-to-head prediction")
    p.add_argument("team_a")
    p.add_argument("team_b")
    p.add_argument("--best-of", type=int, default=3, choices=(1, 2, 3, 5))
    p.set_defaults(fn=cmd_predict_match)

    p = psub.add_parser("ti", help="simulate TI 2026 -> finalist/champion probabilities")
    p.add_argument("--sims", type=int, default=100_000)
    p.set_defaults(fn=cmd_predict_ti)

    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
