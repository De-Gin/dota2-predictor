"""Load config/ti2026.yaml and resolve team names -> OpenDota team ids."""
from __future__ import annotations

import logging
import re
from pathlib import Path

import yaml

from d2predict.constants import CONFIG_DIR, PATCH_CUTOFF_TS
from d2predict.data.store import Store

log = logging.getLogger(__name__)

TI_CONFIG_PATH = CONFIG_DIR / "ti2026.yaml"


def load_ti_config(path: str | Path = TI_CONFIG_PATH) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    with open(p, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _norm(name: str) -> str:
    name = name.lower().strip()
    name = re.sub(r"[^a-z0-9 ]", "", name)
    name = re.sub(r"\s+", " ", name)
    return name


def _candidates(team: dict) -> list[str]:
    names = [team["name"], *(team.get("aliases") or [])]
    out = []
    for n in names:
        out.append(_norm(n))
        # also try without a leading "team " prefix
        if _norm(n).startswith("team "):
            out.append(_norm(n)[5:])
    return out


def resolve_team_ids(cfg: dict, store: Store) -> set[int]:
    return set(resolve_team_map(cfg, store).values())


def resolve_team_map(cfg: dict, store: Store) -> dict[str, int]:
    """Map config team name -> OpenDota team_id.

    Explicit team_id in config wins. Otherwise match names/aliases against
    team names seen in the patch-window pro matches (most matches wins ties),
    falling back to the /teams snapshot.
    """
    # name -> (team_id, n_matches) from actual window matches
    seen: dict[str, tuple[int, int]] = {}
    rows = store.conn.execute(
        """
        SELECT name, team_id, COUNT(*) AS n FROM (
            SELECT radiant_name AS name, radiant_team_id AS team_id
            FROM pro_matches WHERE start_time >= :ts
            UNION ALL
            SELECT dire_name, dire_team_id FROM pro_matches WHERE start_time >= :ts
        ) WHERE name IS NOT NULL AND team_id IS NOT NULL
        GROUP BY name, team_id
        """,
        {"ts": PATCH_CUTOFF_TS},
    ).fetchall()
    for r in rows:
        key = _norm(r["name"])
        if key not in seen or r["n"] > seen[key][1]:
            seen[key] = (r["team_id"], r["n"])

    blob = store.load_blob("teams") or []
    blob_by_name = {_norm(t.get("name") or ""): t["team_id"] for t in blob if t.get("name")}
    blob_by_tag = {_norm(t.get("tag") or ""): t["team_id"] for t in blob if t.get("tag")}

    result: dict[str, int] = {}
    for team in cfg["teams"]:
        if team.get("team_id"):
            result[team["name"]] = int(team["team_id"])
            continue
        found = None
        for cand in _candidates(team):
            if cand in seen:
                found = seen[cand][0]
                break
            if cand in blob_by_name:
                found = blob_by_name[cand]
                break
            if cand in blob_by_tag:
                found = blob_by_tag[cand]
                break
        if found is None:
            log.warning("could not resolve team id for %r", team["name"])
        else:
            result[team["name"]] = found
    return result
