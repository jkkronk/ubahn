"""Turn a solver Solution into a human-readable ride plan."""

from __future__ import annotations

from dataclasses import dataclass, field

from .model import Network
from .solver import Solution, assign_lines
from .timetable import Timetable, simulate


@dataclass
class Leg:
    kind: str                    # "ride" | "transfer" | "turnback"
    line: str | None
    from_station: str
    to_station: str
    toward: str | None           # terminus name in direction of travel
    stations: list[str]          # station ids passed, inclusive of both ends
    duration_s: float
    cumulative_s: float = 0.0
    new_segments: int = 0        # segments covered for the first time


@dataclass
class RidePlan:
    legs: list[Leg]
    total_s: float
    ride_s: float
    transfer_s: float
    n_transfers: int
    n_turnbacks: int
    start: str
    end: str
    station_order: list[str] = field(default_factory=list)  # first-passage order
    station_eta: dict[str, float] = field(default_factory=dict)  # planned s at first passage
    passages: list[str] = field(default_factory=list)  # every station passage along the route
    passage_eta: list[float] = field(default_factory=list)  # planned s per passage
    real_waits: bool = False          # waits from the timetable, not estimates
    first_board_s: float | None = None  # first train, seconds since midnight
    sim_fallbacks: int = 0            # boundaries priced by estimate anyway


@dataclass
class Guidance:
    leg: Leg
    station_idx: int            # index of next station to pass within leg.stations
    entry_boundary: Leg | None  # transfer/turnback to make now before riding leg
    next_boundary: Leg | None   # transfer/turnback after this leg
    follow: Leg | None          # ride leg after next_boundary


def build_plan(net: Network, sol: Solution, band: str = "day",
               timetable: Timetable | None = None,
               depart_s: float | None = None) -> RidePlan:
    """Legs from a solution. With a timetable and a departure time (seconds
    since midnight), transfer/turnback waits come from real departures;
    otherwise they are walk + headway/2 estimates."""
    edge_tuples = [
        (sol.node_sequence[i], sol.node_sequence[i + 1], None, seg)
        for i, seg in enumerate(sol.edge_sequence)
    ]
    lines, _transfer_total = assign_lines(net, edge_tuples, band)
    sim = None
    if timetable is not None and depart_s is not None:
        sim = simulate(net, timetable, edge_tuples, lines, depart_s, band)

    legs: list[Leg] = []
    covered: set[str] = set()
    station_eta: dict[str, float] = {}
    passage_eta: list[float] = []
    i = 0
    n = len(edge_tuples)
    cumulative = 0.0
    n_transfers = 0
    n_turnbacks = 0
    ride_total = 0.0
    transfer_total = 0.0

    while i < n:
        line = lines[i]
        j = i
        while j < n and lines[j] == line:
            # split the leg where the ride reverses direction (u-turn)
            if j > i and edge_tuples[j][1] == edge_tuples[j - 1][0]:
                break
            j += 1
        # boundary before this leg (not before the first): a line change is
        # a transfer, a same-line reversal is a turnback
        if i > 0:
            station = edge_tuples[i][0]
            if lines[i - 1] != line:
                pen = net.transfer_penalty_s(station, line, band)
                kind = "transfer"
            else:
                pen = net.turnback_penalty_s(station, line, band)
                kind = "turnback"
            if sim is not None:
                pen = sim.boundary_wait[i]
            cumulative += pen
            transfer_total += pen
            if kind == "transfer":
                n_transfers += 1
            else:
                n_turnbacks += 1
            legs.append(Leg(
                kind=kind, line=line,
                from_station=station, to_station=station,
                toward=None, stations=[station],
                duration_s=pen, cumulative_s=cumulative,
            ))
        stations = [edge_tuples[i][0]] + [e[1] for e in edge_tuples[i:j]]
        dur = sum(seg["run_s"] for _u, _v, _k, seg in edge_tuples[i:j])
        # dwell at intermediate stops of the leg (train stops, you stay on)
        dur += sum(seg["dwell_s"] for _u, _v, _k, seg in edge_tuples[i:j][1:])
        # planned passage times within this leg
        t = cumulative
        if i == 0:
            passage_eta.append(t)
        station_eta.setdefault(edge_tuples[i][0], t)
        for k, (_u, _v, _k2, seg) in enumerate(edge_tuples[i:j]):
            if k > 0:
                t += seg["dwell_s"]
            t += seg["run_s"]
            passage_eta.append(t)
            station_eta.setdefault(edge_tuples[i + k][1], t)
        new = sum(1 for _u, _v, _k, seg in edge_tuples[i:j]
                  if seg["id"] not in covered)
        covered.update(seg["id"] for _u, _v, _k, seg in edge_tuples[i:j])
        cumulative += dur
        ride_total += dur
        legs.append(Leg(
            kind="ride", line=line,
            from_station=stations[0], to_station=stations[-1],
            toward=_direction_terminus(net, line, stations),
            stations=stations, duration_s=dur, cumulative_s=cumulative,
            new_segments=new,
        ))
        i = j

    station_order: list[str] = []
    seen: set[str] = set()
    for node in sol.node_sequence:
        if node not in seen:
            seen.add(node)
            station_order.append(node)

    return RidePlan(
        legs=legs,
        total_s=cumulative,
        ride_s=ride_total,
        transfer_s=transfer_total,
        n_transfers=n_transfers,
        n_turnbacks=n_turnbacks,
        start=sol.start,
        end=sol.end,
        station_order=station_order,
        station_eta=station_eta,
        passages=list(sol.node_sequence),
        passage_eta=passage_eta,
        real_waits=sim is not None,
        first_board_s=sim.first_board_s if sim is not None else None,
        sim_fallbacks=sim.fallback_boundaries if sim is not None else 0,
    )


def guidance_for(plan: RidePlan, step: int) -> Guidance | None:
    """Return active ride-leg guidance for the current route passage index.

    Tracks position along `plan.passages` (0 .. len(passages)) rather than
    only unique visited stations, so pure re-ride return legs and closed-tour
    finishes back to the start station are guided step by step.
    """
    step = max(0, step)
    cursor = 0
    seen_ride = 0
    for k, leg in enumerate(plan.legs):
        if leg.kind != "ride":
            continue
        start_idx = 0 if seen_ride == 0 else 1
        count = len(leg.stations) - start_idx
        if step < cursor + count:
            station_idx = start_idx + (step - cursor)
            entry_boundary = (
                plan.legs[k - 1]
                if station_idx == 1 and k > 0 and plan.legs[k - 1].kind != "ride"
                else None
            )
            next_boundary = next((l for l in plan.legs[k + 1:]
                                  if l.kind != "ride"), None)
            follow = next((l for l in plan.legs[k + 1:]
                           if l.kind == "ride"), None)
            return Guidance(
                leg=leg,
                station_idx=station_idx,
                entry_boundary=entry_boundary,
                next_boundary=next_boundary,
                follow=follow,
            )
        cursor += count
        seen_ride += 1
    return None


def _direction_terminus(net: Network, line: str, stations: list[str]
                        ) -> str | None:
    """Terminus name shown on the train's headsign for this leg."""
    order = net.lines[line]["stations"]
    pos = {s: k for k, s in enumerate(order)}
    idx = [pos[s] for s in stations if s in pos]
    if len(idx) < 2:
        return None
    terminus = order[-1] if idx[-1] > idx[0] else order[0]
    return net.name(terminus)


def format_duration(seconds: float) -> str:
    m = round(seconds / 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d} h" if h else f"{m} min"
