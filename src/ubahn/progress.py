"""Ride-mode progress persistence: atomic JSON writes, survives restarts."""

from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
from pathlib import Path

from .model import ROOT

PROGRESS_PATH = ROOT / "data" / "progress.json"


def load(path: Path = PROGRESS_PATH) -> dict:
    if Path(path).exists():
        return json.loads(Path(path).read_text())
    return {"started_at": None, "visited": {}, "events": []}


def save(state: dict, path: Path = PROGRESS_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(state, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def mark_visited(state: dict, station_id: str) -> dict:
    now = dt.datetime.now().isoformat(timespec="seconds")
    if state["started_at"] is None:
        state["started_at"] = now
    if station_id not in state["visited"]:
        state["visited"][station_id] = now
        state["events"].append({"station": station_id, "at": now,
                                "action": "visit"})
    return state


def unmark_visited(state: dict, station_id: str) -> dict:
    if station_id in state["visited"]:
        del state["visited"][station_id]
        state["events"].append(
            {"station": station_id,
             "at": dt.datetime.now().isoformat(timespec="seconds"),
             "action": "unvisit"})
    return state


def reset(path: Path = PROGRESS_PATH) -> dict:
    state = {"started_at": None, "visited": {}, "events": []}
    save(state, path)
    return state
