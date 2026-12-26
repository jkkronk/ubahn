"""Invariants of the processed network file against known facts."""

import networkx as nx
import pytest

from ubahn.model import Network

EXPECTED_STATIONS_PER_LINE = {
    "U1": 13, "U2": 29, "U3": 24, "U4": 5, "U5": 26,
    "U6": 24,  # north section closed for renovation Jul-Dec 2026, excluded
    "U7": 40, "U8": 24, "U9": 18,
}


@pytest.fixture(scope="module")
def net() -> Network:
    return Network.load()


def test_all_nine_lines(net):
    assert set(net.lines) == {f"U{i}" for i in range(1, 10)}


def test_station_counts_per_line(net):
    for line, expected in EXPECTED_STATIONS_PER_LINE.items():
        assert len(net.lines[line]["stations"]) == expected, line


def test_u1_u3_shared_track(net):
    shared = [s for s in net.segments if {"U1", "U3"} <= set(s["lines"])]
    assert len(shared) == 10  # Wittenbergplatz..Warschauer Str.


def test_parallel_tracks_not_merged(net):
    """U1/U3 and U2 both link Wittenbergplatz-Nollendorfplatz on separate
    tracks; they must stay two distinct segments."""
    pairs = [s for s in net.segments
             if {net.name(s["u"]), net.name(s["v"])}
             == {"U Wittenbergplatz", "U Nollendorfplatz"}]
    assert len(pairs) == 2
    line_groups = sorted(tuple(s["lines"]) for s in pairs)
    assert line_groups == [("U1", "U3"), ("U2",)]


def test_run_times_plausible(net):
    for s in net.segments:
        assert 20 <= s["run_s"] <= 400, (net.name(s["u"]), net.name(s["v"]))


def test_graph_connected(net):
    g = nx.Graph()
    for s in net.segments:
        g.add_edge(s["u"], s["v"])
    assert nx.is_connected(g)


def test_leopoldplatz_exists(net):
    sid = net.station_by_name("Leopoldplatz")
    assert set(net.stations[sid]["lines"]) == {"U6", "U9"}


def test_headways_present(net):
    for line, info in net.lines.items():
        for band in ("day", "evening"):
            hw = info["headway_min"][band]
            assert 4.0 <= hw <= 15.0, (line, band, hw)
