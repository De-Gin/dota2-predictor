"""Global constants: patch window, paths."""
from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

# Patch 7.41 released 2026-03-24. Everything before it is a different meta
# and is deliberately ignored. Letter patches (7.41a-e) stay in the window.
PATCH_NAME = "7.41"
PATCH_CUTOFF_TS = int(datetime(2026, 3, 24, tzinfo=timezone.utc).timestamp())

PROJECT_ROOT = Path(
    os.environ.get("D2P_ROOT", Path(__file__).resolve().parents[2])
)
DATA_DIR = Path(os.environ.get("D2P_DATA_DIR", PROJECT_ROOT / "data"))
DB_PATH = DATA_DIR / "dota.sqlite"
MODELS_DIR = PROJECT_ROOT / "models"
CONFIG_DIR = PROJECT_ROOT / "config"

OPENDOTA_BASE = "https://api.opendota.com/api"
