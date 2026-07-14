"""Real-departure timetable: exact waits instead of headway/2 estimates.

data/timetable.json holds every U-Bahn departure of the service day as
departures[station][line]["+"|"-"] (direction = toward increasing index in
the line's canonical station order). `simulate` walks a solved route
against these departures, mirroring plan.py's leg/boundary rules exactly,
so the resulting waits can be substituted 1:1 for the headway/2 estimates.
"""

from __future__ import annotations

import bisect
import json
from dataclasses import dataclass, field
from pathlib import Path

from .model import Network

ROOT = Path(__file__).resolve().parent.parent.parent
TIMETABLE_PATH = ROOT / "data" / "timetable.json"


@dataclass
class Timetable:
    departures: dict[str, dict[str, dict[str, list[int]]]]
    meta: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path = TIMETABLE_PATH) -> "Timetable | None":
        """None when the file is absent — callers fall back to estimates."""
        p = Path(path)
        if not p.exists():
            return None
        raw = json.loads(p.read_text())
        return cls(departures=raw["departures"], meta=raw.get("meta", {}))

    def next_departure(self, station: str, line: str, direction: str,
                       t: float) -> float | None:
        times = self.departures.get(station, {}).get(line, {}).get(direction)
        if not times:
            return None
        i = bisect.bisect_left(times, t)
        return float(times[i]) if i < len(times) else None


@dataclass
class SimResult:
    depart_s: float                 # when you arrive at the start platform
    first_board_s: float            # actual first train departure
    end_s: float                    # arrival at the final station
    boundary_wait: dict[int, float]  # edge index -> wait (incl. walk)
    fallback_boundaries: int        # boundaries priced by estimate (no data)
    start_fallback: bool = False    # no real departure found at the start

    @property
    def total_s(self) -> float:
        """Tour duration from first boarding (comparable to estimate mode)."""
        return self.end_s - self.first_board_s


def _direction(net: Network, line: str, u: str, v: str) -> str | None:
    order = net.lines[line]["stations"]
    try:
        return "+" if order.index(v) > order.index(u) else "-"
    except ValueError:
        return None


def simulate(net: Network, tt: Timetable, edge_tuples: list[tuple],
             lines: list[str], depart_s: float, band: str = "day"
             ) -> SimResult:
    """Event-walk a route against real departures.

    edge_tuples: (u, v, key, seg) per traversed edge; lines: the line
    assigned to each edge (from solver.assign_lines). Boundary rules match
    plan.build_plan: line change = transfer (walk first), same-line u-turn
    = turnback (walk only mid-line); a street hop (walk/bike/taxi edge)
    has no boundary of its own, and boarding after one waits for the
    train only. In-train time stays run_s + dwell_s.
    """
    def is_street(seg: dict) -> bool:
        return "mode" in seg

    boundary_wait: dict[int, float] = {}
    fallback = 0

    def board_time(station: str, line: str, nxt: str, ready: float,
                   arr: float) -> float:
        nonlocal fallback
        d = _direction(net, line, station, nxt)
        t = tt.next_departure(station, line, d, ready) if d else None
        if t is None:
            fallback += 1
            t = ready + net.headway_s(line, band) / 2
        return t

    u0, v0 = edge_tuples[0][0], edge_tuples[0][1]
    if is_street(edge_tuples[0][3]):
        first, start_fallback = depart_s, False  # hop starts immediately
    else:
        d0 = _direction(net, lines[0], u0, v0)
        first = tt.next_departure(u0, lines[0], d0, depart_s) if d0 else None
        start_fallback = first is None
        if first is None:
            first = depart_s  # estimate mode has no start wait either
    t = first

    for i, (u, v, _k, seg) in enumerate(edge_tuples):
        if is_street(seg):
            t += seg["run_s"]  # hop time includes its own overhead
            continue
        if i > 0:
            prev_seg = edge_tuples[i - 1][3]
            after_street = is_street(prev_seg)
            transfer = lines[i] != lines[i - 1]
            uturn = v == edge_tuples[i - 1][0]
            if after_street:
                # the hop already delivered you to the platform: just wait
                board = board_time(u, lines[i], v, t, t)
                boundary_wait[i] = board - t
                t = board
            elif transfer or uturn:
                if transfer:
                    walk = net.transfer_walk_s(u)
                elif net.is_terminus(u, lines[i]):
                    walk = 0
                else:
                    walk = net.transfer_walk_s(u)
                board = board_time(u, lines[i], v, t + walk, t)
                boundary_wait[i] = board - t
                t = board
            else:
                t += seg["dwell_s"]
        t += seg["run_s"]

    return SimResult(depart_s=depart_s, first_board_s=first, end_s=t,
                     boundary_wait=boundary_wait,
                     fallback_boundaries=fallback,
                     start_fallback=start_fallback)


def best_departures(net: Network, tt: Timetable, edge_tuples: list[tuple],
                    lines: list[str], band: str = "day",
                    window: tuple[int, int] = (5 * 3600, 12 * 3600),
                    step: int = 300, top: int = 3) -> list[SimResult]:
    """Grid-scan departure times; best few distinct first trains, fastest
    tour first."""
    sims = [simulate(net, tt, edge_tuples, lines, float(t0), band)
            for t0 in range(window[0], window[1] + 1, step)]
    # a start with no train left would fake a zero wait — not a real option
    sims = [s for s in sims if not s.start_fallback]
    sims.sort(key=lambda s: s.total_s)
    out: list[SimResult] = []
    seen: set[float] = set()
    for sim in sims:
        if sim.first_board_s in seen:
            continue
        seen.add(sim.first_board_s)
        out.append(sim)
        if len(out) == top:
            break
    return out


def fmt_clock(seconds: float) -> str:
    s = int(seconds) % 86400
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}"
