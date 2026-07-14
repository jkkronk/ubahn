"""Street-shortcut tests: mode pricing, synthetic loop closure, real net."""

from ubahn.model import Network
from ubahn.plan import build_plan
from ubahn.solver import solve
from ubahn.street import haversine_km, is_street, street_time

from test_solver import make_net


def test_mode_pricing():
    net = make_net(
        ["A", "B"], [("A", "B", ["U1"], 100)],
        {"U1": {"stations": ["A", "B"]}},
    )
    # make_net spaces stations 0.01 deg lon apart at lat 52.5 (~0.68 km)
    net.stations["B"]["lon"] = net.stations["A"]["lon"] + 0.05  # ~3.4 km
    km = haversine_km(net.stations["A"]["lat"], net.stations["A"]["lon"],
                      net.stations["B"]["lat"], net.stations["B"]["lon"])
    assert 3.0 < km < 3.8
    walk = street_time(net, "A", "B", ("walk",))
    bike = street_time(net, "A", "B", ("bike",))
    taxi = street_time(net, "A", "B", ("taxi",))
    assert walk[1] == "walk" and bike[1] == "bike" and taxi[1] == "taxi"
    # at this range: taxi < bike < walk despite taxi's larger overhead
    assert taxi[0] < bike[0] < walk[0]
    best = street_time(net, "A", "B", ("walk", "bike", "taxi"))
    assert best == taxi


def test_street_hop_replaces_branch_reride():
    """Line A-B-C-D whose terminus D is a short walk from the start A:
    a closed tour should ride the line once and walk back, not re-ride."""
    net = make_net(
        ["A", "B", "C", "D"],
        [("A", "B", ["U1"], 100), ("B", "C", ["U1"], 100),
         ("C", "D", ["U1"], 100)],
        {"U1": {"stations": ["A", "B", "C", "D"]}},
    )
    net.stations["D"]["lon"] = net.stations["A"]["lon"] + 0.0004  # ~27 m

    rail = solve(net, "A", restarts=50, seed=1, mode="tracks")
    assert not [s for s in rail.edge_sequence if is_street(s)]
    rail_plan = build_plan(net, rail)

    sol = solve(net, "A", restarts=50, seed=1, mode="tracks",
                street=("walk",))
    hops = [s for s in sol.edge_sequence if is_street(s)]
    assert len(hops) == 1 and hops[0]["mode"] == "walk"
    plan = build_plan(net, sol)
    assert plan.n_street == 1
    assert plan.total_s < rail_plan.total_s
    # ride down once (300 s) + short walk back; no turnback needed
    assert plan.ride_s == 300
    assert plan.n_turnbacks == 0
    assert sol.node_sequence[0] == sol.node_sequence[-1] == "A"


def test_real_network_taxi_helps_and_rail_coverage_holds():
    net = Network.load()
    start = net.station_by_name("Leopoldplatz")
    rail = solve(net, start, restarts=150, seed=42)
    multi = solve(net, start, restarts=150, seed=42,
                  street=("walk", "bike", "taxi"))
    hops = [s for s in multi.edge_sequence if is_street(s)]
    assert hops, "expected street hops on the real network"
    # every station is still passed by TRAIN, not just visited by taxi
    rail_nodes = {x for s in multi.edge_sequence if not is_street(s)
                  for x in (s["u"], s["v"])}
    assert rail_nodes == set(net.stations)
    assert build_plan(net, multi).total_s < build_plan(net, rail).total_s
