"""Route solver for the U-Bahn challenge.

Two goals are supported:

- mode="stations" (default): pass every STATION at least once — a covering
  walk. Most segments are forced anyway (any segment touching a terminus or
  a pass-through station must be swept to cover it), but "connector"
  segments whose both endpoints are junctions may be skipped. A hill-climb
  search picks the cheapest subset of connectors to drop.
- mode="tracks": traverse every distinct track segment (Chinese Postman).

Tour shapes: closed=True (default) returns to the start (Euler circuit);
closed=False leaves the end free (Euler path, end swept over candidates).

Phases: (1) choose required edge set, (2) eulerize — duplicate min-cost
paths so an Euler circuit/path exists (odd-vertex matching with line-aware
distances), (3) order the traversal via randomized Hierholzer, scoring
run + dwell + transfer + turnback penalties exactly.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass

import networkx as nx

from .model import Network
from .street import street_segment, street_time
from .timetable import Timetable, simulate


@dataclass
class Solution:
    edge_sequence: list[dict]        # segments in traversal order
    node_sequence: list[str]         # station ids, len = edges + 1
    start: str
    end: str
    deadhead_s: float                # matching cost of duplicated paths
    score_s: float                   # run + dwell + transfer + turnback
    skipped_segments: list[str]      # segment ids not required (stations mode)


# --------------------------------------------------------------------------
# distances on the line-expanded graph (transfers priced in)

def _expanded_distances(net: Network, sources: list[str], band: str
                        ) -> dict[str, dict[str, float]]:
    g = net.line_expanded_graph(band)
    dist: dict[str, dict[str, float]] = {}
    for s in sources:
        starts = [(s, line) for line in net.stations[s]["lines"]]
        lengths = nx.multi_source_dijkstra_path_length(g, starts,
                                                       weight="weight")
        best: dict[str, float] = {}
        for (station, _line), d in lengths.items():
            if station not in best or d < best[station]:
                best[station] = d
        dist[s] = best
    return dist


def _expanded_path(net: Network, u: str, v: str, band: str) -> list[str]:
    """Station-id path of the cheapest line-aware route from u to v."""
    g = net.line_expanded_graph(band)
    starts = [(u, line) for line in net.stations[u]["lines"]]
    targets = {(v, line) for line in net.stations[v]["lines"]}
    best_path, best_cost = None, float("inf")
    for s in starts:
        costs, paths = nx.single_source_dijkstra(g, s, weight="weight")
        for t in targets:
            if t in costs and costs[t] < best_cost:
                best_cost, best_path = costs[t], paths[t]
    assert best_path is not None, f"no path {u} -> {v}"
    stations = [best_path[0][0]]
    for node in best_path[1:]:
        if node[0] != stations[-1]:
            stations.append(node[0])
    return stations


def _segment_between(net: Network, u: str, v: str) -> dict:
    cands = [s for s in net.segments if {s["u"], s["v"]} == {u, v}]
    assert cands, f"no segment between {net.name(u)} and {net.name(v)}"
    return min(cands, key=net.segment_weight)


# --------------------------------------------------------------------------
# required / optional segment split (stations mode)

def split_segments(net: Network, mode: str) -> tuple[list[dict], list[dict]]:
    if mode == "tracks":
        return list(net.segments), []
    deg: Counter = Counter()
    for s in net.segments:
        deg[s["u"]] += 1
        deg[s["v"]] += 1
    required, optional = [], []
    for s in net.segments:
        # a segment with a terminus or pass-through endpoint must be swept
        # to cover that station; junction-junction connectors are optional
        (optional if deg[s["u"]] >= 3 and deg[s["v"]] >= 3
         else required).append(s)
    return required, optional


def _odd_nodes(segments: list[dict]) -> set[str]:
    deg: Counter = Counter()
    for s in segments:
        deg[s["u"]] += 1
        deg[s["v"]] += 1
    return {n for n, d in deg.items() if d % 2 == 1}


def _covers_all_stations(net: Network, segments: list[dict]) -> bool:
    touched = {x for s in segments for x in (s["u"], s["v"])}
    return touched == set(net.stations)


def _connected(segments: list[dict]) -> bool:
    g = nx.Graph()
    for s in segments:
        g.add_edge(s["u"], s["v"])
    return nx.is_connected(g)


def _matching_cost(nodes: set[str], dist: dict[str, dict[str, float]]
                   ) -> tuple[float, list[tuple[str, str]]]:
    if not nodes:
        return 0.0, []
    kg = nx.Graph()
    ordered = sorted(nodes)
    for i, a in enumerate(ordered):
        for b in ordered[i + 1:]:
            kg.add_edge(a, b, weight=dist[a][b])
    matching = nx.min_weight_matching(kg)
    return sum(dist[a][b] for a, b in matching), list(matching)


def _search_exclusions(net: Network, optional: list[dict],
                       dist: dict, seed: int, top_k: int = 3
                       ) -> list[frozenset]:
    """Hill-climb over which optional connectors to skip.

    Structural cost = ride time of included segments + odd-matching cost
    for a closed tour. Returns the best top_k exclusion sets.
    """
    opt_ids = [s["id"] for s in optional]
    cache: dict[frozenset, float | None] = {}

    def cost(excl: frozenset) -> float | None:
        if excl in cache:
            return cache[excl]
        segs = [s for s in net.segments if s["id"] not in excl]
        result = None
        if _covers_all_stations(net, segs) and _connected(segs):
            ride = sum(net.segment_weight(s) for s in segs)
            mcost, _ = _matching_cost(_odd_nodes(segs), dist)
            result = ride + mcost
        cache[excl] = result
        return result

    rng = random.Random(seed)

    def climb(state: frozenset) -> frozenset:
        cur_cost = cost(state)
        if cur_cost is None:
            state, cur_cost = frozenset(), cost(frozenset())
        improved = True
        while improved:
            improved = False
            for sid in opt_ids:
                cand = state ^ {sid}
                c = cost(cand)
                if c is not None and c < cur_cost:
                    state, cur_cost, improved = cand, c, True
        return state

    starts = [frozenset(), frozenset(opt_ids)]
    starts += [frozenset(sid for sid in opt_ids if rng.random() < 0.5)
               for _ in range(10)]
    for s in starts:
        climb(s)

    valid = [(c, e) for e, c in cache.items() if c is not None]
    valid.sort(key=lambda x: x[0])
    seen, out = set(), []
    for _c, e in valid:
        if e not in seen:
            seen.add(e)
            out.append(e)
        if len(out) == top_k:
            break
    return out


# --------------------------------------------------------------------------
# eulerization

def eulerize(net: Network, start: str, band: str = "day",
             closed: bool = False, include: list[dict] | None = None,
             dist: dict | None = None,
             street_modes: tuple[str, ...] | None = None,
             dist_rail: dict | None = None
             ) -> tuple[nx.MultiGraph, str, float]:
    """Duplicate min-cost paths so an Euler circuit (closed) or Euler path
    from `start` (open, best end swept) exists over `include` segments.
    Duplicated paths may ride ANY segment, including excluded ones.

    With street_modes, a matched odd pair may instead be joined by a
    street hop (walk/bike/taxi edge) when that beats the rail path; pass
    `dist` as the min(rail, street) matrix and `dist_rail` as rail-only
    so the per-pair winner can be identified."""
    segs = include if include is not None else list(net.segments)
    g = nx.MultiGraph()
    for seg in segs:
        g.add_edge(seg["u"], seg["v"], key=seg["id"],
                   weight=net.segment_weight(seg), seg=seg)
    odd = {n for n in g.nodes if g.degree(n) % 2 == 1}

    relevant = sorted(odd | {start} | set(g.nodes))
    if dist is None:
        dist = _expanded_distances(net, relevant, band)

    if closed:
        deadhead, matching = _matching_cost(odd, dist)
        end = start
    else:
        best = None
        for end_cand in sorted(g.nodes):
            t_set = set(odd)
            for x in (start, end_cand):
                t_set.symmetric_difference_update({x})
            if len(t_set) % 2 == 1:
                continue
            cost, m = _matching_cost(t_set, dist)
            if best is None or cost < best[0]:
                best = (cost, end_cand, m)
        assert best is not None
        deadhead, end, matching = best

    if dist_rail is None:
        dist_rail = dist
    for a, b in matching:
        if street_modes:
            st_secs, _mode = street_time(net, a, b, street_modes)
            if st_secs < dist_rail[a][b]:
                seg = street_segment(net, a, b, street_modes)
                g.add_edge(a, b, key=seg["id"], weight=seg["run_s"], seg=seg)
                continue
        path = _expanded_path(net, a, b, band)
        for x, y in zip(path, path[1:]):
            seg = _segment_between(net, x, y)
            g.add_edge(x, y, key=f"{seg['id']}-dup-{a[-4:]}{b[-4:]}",
                       weight=net.segment_weight(seg), seg=seg)

    assert nx.has_eulerian_path(g, source=start), "eulerization failed"
    if closed:
        assert nx.is_eulerian(g), "closed tour needs an Euler circuit"
    return g, end, deadhead


# --------------------------------------------------------------------------
# ordering

def _random_euler_path(g: nx.MultiGraph, start: str, rng: random.Random,
                       line_greedy_p: float = 0.9) -> list[tuple]:
    """Hierholzer with randomized, same-line-preferring edge choice."""
    unused: dict[str, list[tuple]] = {n: [] for n in g.nodes}
    for u, v, k, data in g.edges(keys=True, data=True):
        unused[u].append((u, v, k, data["seg"]))
        unused[v].append((v, u, k, data["seg"]))
    used: set = set()

    def pick(node: str, current_lines: set[str]) -> tuple | None:
        options = [e for e in unused[node] if e[2] not in used]
        if not options:
            return None
        if current_lines and rng.random() < line_greedy_p:
            same = [e for e in options
                    if set(e[3]["lines"]) & current_lines]
            if same:
                return rng.choice(same)
        return rng.choice(options)

    path_edges: list[tuple] = []
    stack: list[tuple[str, tuple | None]] = [(start, None)]
    while stack:
        node, in_edge = stack[-1]
        lines = set(in_edge[3]["lines"]) if in_edge else set()
        e = pick(node, lines)
        if e is None:
            stack.pop()
            if in_edge is not None:
                path_edges.append(in_edge)
        else:
            used.add(e[2])
            stack.append((e[1], e))
    path_edges.reverse()
    return path_edges


def _improve(net: Network, edges: list[tuple], band: str,
             max_rounds: int = 40, score_fn=None
             ) -> tuple[list[tuple], float]:
    """Local search on the Euler walk; returns (edges, score).

    Both moves operate on closed sub-loops (the walk revisits a node), so
    the result is always a valid Euler traversal with the same endpoints:
    - reverse: ride the loop in the opposite rotation
    - transplant: take the loop on a different visit to its base node
    The default scorer is the exact assign_lines DP penalty (the walk's
    ride time is constant); pass score_fn to optimize e.g. the simulated
    real-timetable total instead. Deterministic best-improvement climb.
    """
    def penalty(es: list[tuple]) -> float:
        return assign_lines(net, es, band)[1]

    if score_fn is None:
        score_fn = penalty
    cur = score_fn(edges)
    for _ in range(max_rounds):
        nodes = [edges[0][0]] + [e[1] for e in edges]
        occ: dict[str, list[int]] = defaultdict(list)
        for idx, nd in enumerate(nodes):
            occ[nd].append(idx)
        loops = [(i, j) for idxs in occ.values()
                 for a, i in enumerate(idxs) for j in idxs[a + 1:]]
        best, best_edges = cur, None
        for i, j in loops:
            if j - i < 2 or (i == 0 and j == len(edges)):
                continue
            cand = (edges[:i]
                    + [(v, u, k, s) for u, v, k, s in reversed(edges[i:j])]
                    + edges[j:])
            p = score_fn(cand)
            if p < best:
                best, best_edges = p, cand
            loop, rest = edges[i:j], edges[:i] + edges[j:]
            rest_nodes = [rest[0][0]] + [e[1] for e in rest]
            for p_idx, nd in enumerate(rest_nodes):
                if nd != nodes[i] or p_idx == i:
                    continue
                cand = rest[:p_idx] + loop + rest[p_idx:]
                p = score_fn(cand)
                if p < best:
                    best, best_edges = p, cand
        if best_edges is None:
            break
        edges, cur = best_edges, best
    return edges, cur


def assign_lines(net: Network, edge_seq: list[tuple], band: str = "day"
                 ) -> tuple[list[str], float]:
    """DP: assign a line to each traversed edge minimizing transfer plus
    turnback cost.

    Returns (line per edge, total penalty seconds). A turnback (riding a
    segment and immediately riding it back) costs waiting for the opposite
    train even without a line change. Street edges carry a pseudo-line
    ("walk"/"bike"/"taxi"): stepping OFF the system is free (the hop's own
    overhead covers it), boarding after a hop costs half a headway (the
    hop's overhead already includes reaching the platform).
    """
    INF = float("inf")
    n = len(edge_seq)
    prev: list[dict[str, tuple[float, str | None]]] = []
    first_lines = edge_seq[0][3]["lines"]
    prev.append({line: (0.0, None) for line in first_lines})
    for i in range(1, n):
        u = edge_seq[i][0]  # transfer happens at the shared station
        is_uturn = edge_seq[i][1] == edge_seq[i - 1][0]
        cur: dict[str, tuple[float, str | None]] = {}
        for line in edge_seq[i][3]["lines"]:
            on_street = line not in net.lines
            best_cost, best_prev = INF, None
            for pline, (pcost, _) in prev[i - 1].items():
                if on_street:
                    cost = pcost
                elif pline not in net.lines:  # boarding after a street hop
                    cost = pcost + net.headway_s(line, band) / 2
                elif pline != line:
                    cost = pcost + net.transfer_penalty_s(u, line, band)
                elif is_uturn:
                    cost = pcost + net.turnback_penalty_s(u, line, band)
                else:
                    cost = pcost
                if cost < best_cost:
                    best_cost, best_prev = cost, pline
            cur[line] = (best_cost, best_prev)
        prev.append(cur)
    end_line, (total, _) = min(prev[-1].items(), key=lambda kv: kv[1][0])
    lines = [end_line]
    for i in range(n - 1, 0, -1):
        lines.append(prev[i][lines[-1]][1])
    lines.reverse()
    return lines, total


# --------------------------------------------------------------------------

def solve(net: Network, start: str, band: str = "day", restarts: int = 2000,
          seed: int = 42, closed: bool = True, mode: str = "stations",
          timetable: Timetable | None = None, depart_s: float | None = None,
          street: tuple[str, ...] | None = None) -> Solution:
    required, optional = split_segments(net, mode)
    all_stations = sorted(net.stations)
    dist_rail = _expanded_distances(net, all_stations, band)
    if street:
        # matching may join an odd pair by street hop instead of rail
        dist = {a: {b: min(d, street_time(net, a, b, street)[0])
                    for b, d in row.items()}
                for a, row in dist_rail.items()}
    else:
        dist = dist_rail

    exclusion_sets = [frozenset()]  # never-worse baseline: skip nothing
    if optional:
        exclusion_sets += [e for e in
                           _search_exclusions(net, optional, dist, seed)
                           if e != frozenset()]

    rng = random.Random(seed)

    def run_ordering(excl: frozenset, n_restarts: int,
                     improve: bool = False, keep: int = 1) -> list[tuple]:
        include = [s for s in net.segments if s["id"] not in excl]
        g, end, deadhead = eulerize(net, start, band, closed=closed,
                                    include=include, dist=dist,
                                    street_modes=street, dist_rail=dist_rail)
        ride_s = sum(d["weight"]
                     for _u, _v, _k, d in g.edges(keys=True, data=True))
        entries: list[tuple[float, list[tuple]]] = []
        seen: set[tuple] = set()
        for _ in range(n_restarts):
            edges = _random_euler_path(g, start, rng)
            key = tuple(e[2] for e in edges)
            if key in seen:
                continue
            seen.add(key)
            _lines, penalty_s = assign_lines(net, edges, band)
            entries.append((ride_s + penalty_s, edges))
            if len(entries) > 4 * keep:
                entries.sort(key=lambda x: x[0])
                del entries[keep:]
        entries.sort(key=lambda x: x[0])
        del entries[keep:]
        if improve:
            edges, pen = _improve(net, entries[0][1], band)
            entries[0] = (ride_s + pen, edges)  # hill climb: never worse
        return [(s, e, end, deadhead, excl) for s, e in entries]

    # phase 1: rank skip-set variants by TRUE score with a quick pass
    # (structural cost alone misjudges transfer/turnback effects)
    scout = [run_ordering(excl, max(100, restarts // 10))[0]
             for excl in exclusion_sets]
    scout.sort(key=lambda x: x[0])
    # phase 2: full budget on the scout winner AND the skip-nothing
    # baseline (the scout pass is too noisy to discard it), plus a
    # local-search polish of each finalist's best ordering
    finalists = {scout[0][4], frozenset()}
    keep = 30 if timetable is not None else 1
    pools = [run_ordering(excl, restarts, improve=True, keep=keep)
             for excl in finalists]
    candidates = [p[0] for p in pools]

    if timetable is not None:
        # heuristic score and real-departure total can disagree by a wait
        # or two: re-rank the top orderings by simulated total
        if depart_s is None:
            depart_s = 8 * 3600
        pool = {tuple(s["id"] for _u, _v, _k, s in e[1]): e
                for e in scout + [x for p in pools for x in p]}
        def sim_score(es: list[tuple]) -> float:
            sim = simulate(net, timetable, es,
                           assign_lines(net, es, band)[0], depart_s, band)
            # a missing first train fakes a zero start wait — don't let it win
            return sim.total_s + (1e9 if sim.start_fallback else 0)

        # polish the leaders against the real timetable itself: the same
        # loop moves, but scored by simulated total instead of estimates
        # (top 3, since the sim landscape has its own local optima)
        ranked = sorted(pool.values(), key=lambda e: sim_score(e[1]))
        polished = []
        for e in ranked[:3]:
            es, s = _improve(net, e[1], band, score_fn=sim_score)
            polished.append((s, (e[0], es, e[2], e[3], e[4])))
        best = min(polished, key=lambda x: x[0])[1]
    else:
        best = min(candidates + scout, key=lambda x: x[0])

    score, edges, end, deadhead, excl = best
    nodes = [edges[0][0]] + [e[1] for e in edges]
    assert nodes[0] == start
    if closed:
        assert nodes[-1] == start
    return Solution(
        edge_sequence=[e[3] for e in edges],
        node_sequence=nodes,
        start=start,
        end=nodes[-1],
        deadhead_s=deadhead,
        score_s=score,
        skipped_segments=sorted(excl),
    )
