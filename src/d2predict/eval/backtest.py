"""Chronological backtest: train on the early patch window, test on the
holdout (default: July 2026 onward). Compares the full model against an
Elo-only baseline and a coin flip. This is the gate for trusting TI output."""
from __future__ import annotations

import logging
from datetime import datetime, timezone

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss

from d2predict.data.store import Store
from d2predict.model import predictor
from d2predict.model.state import FEATURES, sweep

log = logging.getLogger(__name__)


def _fit_eval(rows_train, rows_test, features) -> dict:
    Xtr, ytr = predictor.rows_to_xy(rows_train, features)
    Xte, yte = predictor.rows_to_xy(rows_test, features)
    model = LogisticRegression(C=1.0, max_iter=1000)
    model.fit(Xtr, ytr)
    p = model.predict_proba(Xte)[:, 1]
    return {
        "n_train": len(ytr),
        "n_test": len(yte),
        "acc": accuracy_score(yte, p > 0.5),
        "logloss": log_loss(yte, p),
        "brier": brier_score_loss(yte, p),
        "p": p,
        "y": yte,
        "model": model,
    }


def run_backtest(db_path: str, holdout_from: str = "2026-07-01") -> dict:
    cut_ts = datetime.strptime(holdout_from, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()
    store = Store(db_path)
    _, rows = sweep(store)
    train_rows = [r for r in rows if r.start_time < cut_ts]
    test_rows = [r for r in rows if r.start_time >= cut_ts]
    if len(test_rows) < 50:
        raise SystemExit(f"only {len(test_rows)} holdout matches - fetch more data first")

    full = _fit_eval(train_rows, test_rows, FEATURES)
    elo = _fit_eval(train_rows, test_rows, ("elo_diff",))
    coin_ll = log_loss(full["y"], np.full_like(full["p"], 0.5))

    print(f"\nBacktest: train {full['n_train']} games (< {holdout_from}), test {full['n_test']} games")
    print(f"{'model':<12} {'acc':>7} {'logloss':>9} {'brier':>8}")
    print(f"{'coin flip':<12} {0.5:>7.3f} {coin_ll:>9.4f} {0.25:>8.4f}")
    print(f"{'elo only':<12} {elo['acc']:>7.3f} {elo['logloss']:>9.4f} {elo['brier']:>8.4f}")
    print(f"{'full model':<12} {full['acc']:>7.3f} {full['logloss']:>9.4f} {full['brier']:>8.4f}")

    coefs = {f: round(c, 3) for f, c in zip(FEATURES, full["model"].coef_[0])}
    print(f"\nfull model coefficients: {coefs}, intercept {full['model'].intercept_[0]:.3f}")

    print("\ncalibration (full model, holdout):")
    bins = np.linspace(0, 1, 11)
    idx = np.digitize(full["p"], bins) - 1
    print(f"{'pred bucket':<14} {'n':>5} {'pred':>7} {'actual':>8}")
    for b in range(10):
        mask = idx == b
        if mask.sum() == 0:
            continue
        print(
            f"{bins[b]:.1f} - {bins[b + 1]:.1f}    {mask.sum():>5} "
            f"{full['p'][mask].mean():>7.3f} {full['y'][mask].mean():>8.3f}"
        )
    return {"full": full, "elo": elo}
