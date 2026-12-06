"""Logistic blend of state features -> P(game win)."""
from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from d2predict.constants import MODELS_DIR, PATCH_CUTOFF_TS
from d2predict.model.state import DAY, FEATURES, FeatureRow, State

log = logging.getLogger(__name__)

MODEL_PATH = MODELS_DIR / "game_model.pkl"
# ignore the first two weeks after patch release: ratings are still placement-noisy
WARMUP_TS = PATCH_CUTOFF_TS + 14 * DAY


def rows_to_xy(rows: list[FeatureRow], features=FEATURES) -> tuple[np.ndarray, np.ndarray]:
    usable = [r for r in rows if r.start_time >= WARMUP_TS]
    X = np.array([[r.features[f] for f in features] for r in usable])
    y = np.array([r.radiant_win for r in usable])
    return X, y


def train(rows: list[FeatureRow], features=FEATURES) -> LogisticRegression:
    X, y = rows_to_xy(rows, features)
    model = LogisticRegression(C=1.0, max_iter=1000)
    model.fit(X, y)
    log.info(
        "trained on %d games; coefs: %s intercept %.3f",
        len(y),
        {f: round(c, 3) for f, c in zip(features, model.coef_[0])},
        model.intercept_[0],
    )
    return model


def save(model: LogisticRegression, path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump({"model": model, "features": list(FEATURES)}, fh)


def load(path: Path = MODEL_PATH) -> tuple[LogisticRegression, list[str]]:
    with open(path, "rb") as fh:
        blob = pickle.load(fh)
    return blob["model"], blob["features"]


def predict_game(
    model: LogisticRegression,
    state: State,
    team_a: int,
    team_b: int,
    roster_a: list[int],
    roster_b: list[int],
    ts: float | None = None,
) -> float:
    """Side-neutral P(team_a beats team_b): averages both orientations so the
    learned radiant-side advantage in the intercept cancels out."""
    ts = ts or state.last_ts
    fa = state.feature_vector(team_a, team_b, roster_a, roster_b, ts)
    fb = state.feature_vector(team_b, team_a, roster_b, roster_a, ts)
    xa = np.array([[fa[f] for f in FEATURES]])
    xb = np.array([[fb[f] for f in FEATURES]])
    p_a_rad = model.predict_proba(xa)[0, 1]
    p_b_rad = model.predict_proba(xb)[0, 1]
    return float((p_a_rad + (1.0 - p_b_rad)) / 2.0)
