"""Solver tests: synthetic graphs with known optima + full-network checks."""

import pytest

from ubahn.model import Network
from ubahn.plan import build_plan
from ubahn.solver import solve


def make_net(stations, segments, lines):
    """Build a minimal Network from short specs."""
    st = {
        sid: {"name": sid, "lat": 52.5, "lon": 13.4 + i * 0.01,
              "lines": [l for l, info in lines.items()
                        if sid in info["stations"]]}
        for i, sid in enumerate(stations)
    }
    segs = [
        {"id": f"S{i:03d}", "u": u, "v": v, "lines": ls,
         "run_s": run, "dwell_s": 0, "geometry": []}
        for i, (u, v, ls, run) in enumerate(segments)
    ]
    for l, info in lines.items():
        info.setdefault("color", "888888")
        info.setdefault("headway_min", {"day": 10.0})
    return Network(stations=st, lines=lines, segments=segs,
                   transfers={}, meta={})


def test_simple_path():
    """A-B-C line: start at A, ride straight through, no deadhead."""
    net = make_net(
        ["A", "B", "C"],
        [("A", "B", ["U1"], 100), ("B", "C", ["U1"], 100)],
        {"U1": {"stations": ["A", "B", "C"]}},
    )
    sol = solve(net, "A", restarts=50, seed=1, closed=False, mode="tracks")
    assert sol.deadhead_s == 0
    assert sol.end == "C"
    plan = build_plan(net, sol)
    assert plan.total_s == 200
    assert plan.n_transfers == 0


def test_y_branch_forces_deadhead():
    """Y shape from the center: one branch must be ridden twice."""
    net = make_net(
        ["C", "A", "B", "D"],
        [("C", "A", ["U1"], 100), ("C", "B", ["U1"], 100),
         ("C", "D", ["U1"], 100)],
        {"U1": {"stations": ["A", "C", "B"]},  # D on a stub of same line
         },
    )
    net.stations["D"]["lines"] = ["U1"]
    sol = solve(net, "C", restarts=200, seed=1, closed=False, mode="tracks")
    plan = build_plan(net, sol)
    # 3 leaves from the center: two need out-and-back, one is ridden one-way
    # and becomes the endpoint -> 5 traversals = 500s riding + 2 turnbacks.
    # B is a terminus of U1 (300s = headway/2); D is not in U1's station
    # order (fixture artifact, impossible on the real network), so it prices
    # as mid-line (120s walk + 300s wait).
    assert plan.ride_s == 500
    assert plan.n_turnbacks == 2
    assert plan.total_s == 500 + 300 + 420
    assert sol.end in {"A", "B", "D"}
    covered = {s["id"] for s in sol.edge_sequence}
    assert len(covered) == 3


def test_start_on_cycle():
    """Square cycle: Euler circuit exists, zero deadhead, ends at start."""
    net = make_net(
        ["A", "B", "C", "D"],
        [("A", "B", ["U1"], 60), ("B", "C", ["U1"], 60),
         ("C", "D", ["U1"], 60), ("D", "A", ["U1"], 60)],
        {"U1": {"stations": ["A", "B", "C", "D"]}},
    )
    sol = solve(net, "A", restarts=50, seed=1, closed=True, mode="tracks")
    assert sol.deadhead_s == 0
    assert sol.end == "A"
    plan = build_plan(net, sol)
    assert plan.total_s == 240


@pytest.fixture(scope="module")
def real():
    """Default challenge: closed tour from Leopoldplatz passing all stations."""
    net = Network.load()
    start = net.station_by_name("Leopoldplatz")
    sol = solve(net, start, restarts=300, seed=42)
    return net, sol


def test_full_network_all_stations_passed(real):
    net, sol = real
    passed = set(sol.node_sequence)
    assert passed == set(net.stations)


def test_full_network_closed_tour(real):
    net, sol = real
    start = net.station_by_name("Leopoldplatz")
    assert sol.node_sequence[0] == start
    assert sol.node_sequence[-1] == start


def test_tracks_mode_covers_every_segment():
    net = Network.load()
    start = net.station_by_name("Leopoldplatz")
    sol = solve(net, start, restarts=200, seed=42, closed=False, mode="tracks")
    covered = {s["id"] for s in sol.edge_sequence}
    assert covered == {s["id"] for s in net.segments}
    assert sol.end != start  # free end lands at a far terminus


def test_full_network_path_is_connected(real):
    net, sol = real
    nodes = sol.node_sequence
    assert nodes[0] == net.station_by_name("Leopoldplatz")
    for i, seg in enumerate(sol.edge_sequence):
        assert {nodes[i], nodes[i + 1]} == {seg["u"], seg["v"]}


def test_full_network_time_plausible(real):
    net, sol = real
    plan = build_plan(net, sol)
    assert 7 * 3600 < plan.total_s < 12 * 3600
    assert plan.n_transfers < 20


def test_ride_legs_are_unidirectional(real):
    """A ride leg must never contain a direction reversal — reversals are
    explicit turnback legs (they cost waiting time and must be visible)."""
    net, sol = real
    plan = build_plan(net, sol)
    for leg in plan.legs:
        if leg.kind != "ride":
            continue
        order = {s: k for k, s in enumerate(net.lines[leg.line]["stations"])}
        idx = [order[s] for s in leg.stations if s in order]
        deltas = {a < b for a, b in zip(idx, idx[1:])}
        assert len(deltas) == 1, f"reversal inside leg {leg}"


def test_turnbacks_priced(real):
    net, sol = real
    plan = build_plan(net, sol)
    turnbacks = [l for l in plan.legs if l.kind == "turnback"]
    assert all(t.duration_s > 0 for t in turnbacks)
    # dead-end stubs (e.g. U4) force at least a few reversals
    assert plan.n_turnbacks >= 2


def test_improve_never_worsens_and_stays_eulerian():
    """_improve must keep the walk a valid traversal of the same edge
    multiset with the same endpoints, and never increase the penalty."""
    import random
    from collections import Counter

    from ubahn.solver import (_improve, _random_euler_path, assign_lines,
                              eulerize)

    net = Network.load()
    start = net.station_by_name("Leopoldplatz")
    g, _end, _dh = eulerize(net, start, closed=True)
    rng = random.Random(7)
    edges = _random_euler_path(g, start, rng)
    p0 = assign_lines(net, edges, "day")[1]
    improved, p1 = _improve(net, edges, "day")
    assert p1 <= p0
    assert p1 == assign_lines(net, improved, "day")[1]
    assert improved[0][0] == edges[0][0] and improved[-1][1] == edges[-1][1]
    assert Counter(e[2] for e in improved) == Counter(e[2] for e in edges)
    for a, b in zip(improved, improved[1:]):
        assert a[1] == b[0], "walk broken by local search"


def test_timetable_solution_covers_everything(real):
    """Solving with the timetable re-ranker still passes every station."""
    from ubahn.timetable import Timetable

    tt = Timetable.load()
    if tt is None:
        import pytest
        pytest.skip("data/timetable.json not built")
    net, _ = real
    start = net.station_by_name("Leopoldplatz")
    sol = solve(net, start, restarts=200, seed=42,
                timetable=tt, depart_s=8 * 3600)
    assert set(sol.node_sequence) == set(net.stations)
    assert sol.node_sequence[0] == sol.node_sequence[-1] == start
    plan = build_plan(net, sol, timetable=tt, depart_s=8 * 3600)
    assert plan.real_waits
    assert plan.first_board_s >= 8 * 3600
    assert 7 * 3600 < plan.total_s < 12 * 3600


def test_plan_legs_consistent(real):
    net, sol = real
    plan = build_plan(net, sol)
    rides = [l for l in plan.legs if l.kind == "ride"]
    # legs chain: each ride starts where the previous one ended
    for a, b in zip(rides, rides[1:]):
        assert a.to_station == b.from_station
    assert abs(plan.legs[-1].cumulative_s - plan.total_s) < 1
