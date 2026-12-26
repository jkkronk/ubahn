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
        state = json.loads(Path(path).read_text())
        state.setdefault("started_at", None)
        state.setdefault("visited", {})
        state.setdefault("events", [])
        return state
    return {"started_at": None, "visited": {}, "events": [], "step": 0}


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


def current_step(state: dict, passages: list[str]) -> int:
    """Current passage index (0 .. len(passages)); infers from visited for legacy files."""
    if "step" in state and isinstance(state["step"], int):
        return max(0, min(state["step"], len(passages)))
    visited = state.get("visited", {})
    step = 0
    while step < len(passages) and passages[step] in visited:
        step += 1
    return step


def advance_step(state: dict, passages: list[str]) -> dict:
    """Record passing the next station along `passages` and mark it visited."""
    step = current_step(state, passages)
    if step >= len(passages):
        state["step"] = len(passages)
        return state
    sid = passages[step]
    now = dt.datetime.now().isoformat(timespec="seconds")
    if state["started_at"] is None:
        state["started_at"] = now
    if sid not in state["visited"]:
        state["visited"][sid] = now
    state["step"] = step + 1
    state["events"].append({"station": sid, "step": step, "at": now,
                            "action": "pass"})
    return state


def undo_step(state: dict, passages: list[str]) -> dict:
    """Step back one passage; unmark visited only if not passed earlier."""
    step = current_step(state, passages)
    if step <= 0:
        state["step"] = 0
        return state
    prev_step = step - 1
    sid = passages[prev_step]
    state["step"] = prev_step
    if sid not in passages[:prev_step] and sid in state["visited"]:
        del state["visited"][sid]
    state["events"].append({
        "station": sid,
        "step": prev_step,
        "at": dt.datetime.now().isoformat(timespec="seconds"),
        "action": "undo",
    })
    return state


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
    state = {"started_at": None, "visited": {}, "events": [], "step": 0}
    save(state, path)
    return state
