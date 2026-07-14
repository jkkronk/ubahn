"""Timetable simulation tests on synthetic networks with known departures."""

from ubahn.timetable import Timetable, best_departures, simulate

from test_solver import make_net


def make_line_net():
    """A-B-C on U1 (run 100 each), C-D on U2 (run 100)."""
    return make_net(
        ["A", "B", "C", "D"],
        [("A", "B", ["U1"], 100), ("B", "C", ["U1"], 100),
         ("C", "D", ["U2"], 100)],
        {"U1": {"stations": ["A", "B", "C"]},
         "U2": {"stations": ["C", "D"]}},
    )


def edges_of(net, path, lines):
    out = []
    for (u, v), _line in zip(zip(path, path[1:]), lines):
        seg = next(s for s in net.segments if {s["u"], s["v"]} == {u, v})
        out.append((u, v, seg["id"], seg))
    return out


def test_exact_wait_at_start_and_transfer():
    net = make_line_net()
    tt = Timetable(departures={
        "A": {"U1": {"+": [150, 750]}},
        "C": {"U2": {"+": [700, 1300]}},
    })
    edges = edges_of(net, ["A", "B", "C", "D"], ["U1", "U1", "U2"])
    sim = simulate(net, tt, edges, ["U1", "U1", "U2"], depart_s=0)
    # board 150, arrive C at 350; walk 120 -> ready 470; U2 leaves 700
    assert sim.first_board_s == 150
    assert sim.boundary_wait == {2: 700 - 350}
    assert sim.end_s == 800
    assert sim.total_s == 650
    assert sim.fallback_boundaries == 0
    assert not sim.start_fallback


def test_fallback_when_line_has_no_data():
    net = make_line_net()
    tt = Timetable(departures={"A": {"U1": {"+": [100]}}})  # nothing for U2
    edges = edges_of(net, ["A", "B", "C", "D"], ["U1", "U1", "U2"])
    sim = simulate(net, tt, edges, ["U1", "U1", "U2"], depart_s=0)
    # arrive C at 300; estimate: walk 120 + headway/2 (600/2) = 420
    assert sim.boundary_wait == {2: 420}
    assert sim.fallback_boundaries == 1


def test_terminus_turnback_no_walk():
    net = make_net(
        ["A", "B"],
        [("A", "B", ["U1"], 100)],
        {"U1": {"stations": ["A", "B"]}},
    )
    tt = Timetable(departures={
        "A": {"U1": {"+": [100]}},
        "B": {"U1": {"-": [450]}},
    })
    seg = net.segments[0]
    edges = [("A", "B", seg["id"], seg), ("B", "A", seg["id"], seg)]
    sim = simulate(net, tt, edges, ["U1", "U1"], depart_s=0)
    # arrive B at 200; B is a terminus: no walk, wait for the 450 train
    assert sim.boundary_wait == {1: 250}
    assert sim.end_s == 550


def test_best_departures_prefers_tight_connection():
    net = make_line_net()
    tt = Timetable(departures={
        # the 750 train connects to the 1100 U2 with a 30 s platform wait
        # (arrive 950, ready 1070); the 150 train waits 350 s for the 700
        "A": {"U1": {"+": [150, 750]}},
        "C": {"U2": {"+": [700, 1100]}},
    })
    edges = edges_of(net, ["A", "B", "C", "D"], ["U1", "U1", "U2"])
    best = best_departures(net, tt, edges, ["U1", "U1", "U2"],
                           window=(0, 800), step=100, top=2)
    assert best[0].first_board_s == 750
    assert best[0].total_s == 1200 - 750
    # departure times after the last train never appear as options
    assert all(not s.start_fallback for s in best)
