"""Build data/network.json from the VBB GTFS feed.

Downloads the feed (official URL with browser UA, mirror fallback), filters to
U-Bahn (route_type 400, U1-U9), and emits a compact network file with:
stations, per-line station orders, deduplicated track segments with real run
times, headways per time band, transfer walk times, and segment geometry.

Usage: uv run python scripts/build_network.py [--service-date YYYYMMDD]
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "network.json"
TT_OUT = ROOT / "data" / "timetable.json"

OFFICIAL_URL = "https://www.vbb.de/vbbgtfs"
MIRROR_BASE = "https://vbb-gtfs.jannisr.de/latest/"
BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)

GTFS_FILES = [
    "routes.txt", "trips.txt", "stop_times.txt", "stops.txt",
    "calendar.txt", "calendar_dates.txt", "transfers.txt", "shapes.txt",
]

# Station pairs served by multiple lines on physically SEPARATE tracks.
# These must NOT be collapsed into one segment. Keyed by frozenset of station
# names (after stripping the " (Berlin)" suffix); value = groups of lines
# that share track with each other.
PARALLEL_TRACK_EXCEPTIONS = {
    frozenset({"U Wittenbergplatz", "U Nollendorfplatz"}): [{"U1", "U3"}, {"U2"}],
}


def clean_name(name: str) -> str:
    return re.sub(r"\s*\(Berlin\)\s*$", "", str(name))

DEFAULT_TRANSFER_WALK_S = 120

# Known per-line station counts (July 2026) for sanity checks.
# U6 is 24 (not 29): the Kurt-Schumacher-Platz–Alt-Tegel section is closed
# for renovation for the whole feed period and is deliberately excluded
# (user decision: challenge covers stations reachable by train).
EXPECTED_STATIONS_PER_LINE = {
    "U1": 13, "U2": 29, "U3": 24, "U4": 5, "U5": 26,
    "U6": 24, "U7": 40, "U8": 24, "U9": 18,
}


def download_feed() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    have = [f for f in GTFS_FILES if (RAW / f).exists()]
    if len(have) == len(GTFS_FILES):
        print("GTFS files already present, skipping download")
        return
    zip_path = RAW / "gtfs.zip"
    if not zip_path.exists():
        print(f"Downloading {OFFICIAL_URL} ...")
        try:
            r = requests.get(OFFICIAL_URL, headers={"User-Agent": BROWSER_UA},
                             timeout=300)
            r.raise_for_status()
            zip_path.write_bytes(r.content)
        except Exception as e:  # noqa: BLE001 - fall back to mirror on any failure
            print(f"Official download failed ({e}); using mirror {MIRROR_BASE}")
            for name in GTFS_FILES:
                csv_name = name.replace(".txt", ".csv")
                url = MIRROR_BASE + csv_name
                print(f"  fetching {csv_name}")
                mr = requests.get(url, timeout=600)
                mr.raise_for_status()
                (RAW / name).write_bytes(mr.content)
            return
    print("Extracting ...")
    with zipfile.ZipFile(zip_path) as zf:
        for name in GTFS_FILES:
            if name in zf.namelist():
                zf.extract(name, RAW)


def load_ubahn_frames() -> dict[str, pd.DataFrame]:
    routes = pd.read_csv(RAW / "routes.txt", dtype=str)
    routes["route_type"] = routes["route_type"].astype(int)
    ubahn = routes[
        (routes["route_type"] == 400)
        & routes["route_short_name"].str.fullmatch(r"U[1-9]", na=False)
    ].copy()
    assert len(ubahn) > 0, "no U-Bahn routes found"

    trips = pd.read_csv(RAW / "trips.txt", dtype=str)
    trips = trips[trips["route_id"].isin(set(ubahn["route_id"]))]

    trip_ids = set(trips["trip_id"])
    st_chunks = []
    usecols = ["trip_id", "stop_id", "stop_sequence", "arrival_time",
               "departure_time"]
    for chunk in pd.read_csv(RAW / "stop_times.txt", dtype=str,
                             usecols=usecols, chunksize=2_000_000):
        st_chunks.append(chunk[chunk["trip_id"].isin(trip_ids)])
    stop_times = pd.concat(st_chunks, ignore_index=True)
    stop_times["stop_sequence"] = stop_times["stop_sequence"].astype(int)

    stops = pd.read_csv(RAW / "stops.txt", dtype=str)
    return {"routes": ubahn, "trips": trips, "stop_times": stop_times,
            "stops": stops}


def parse_gtfs_time(t: str) -> int:
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)


def service_ids_for_date(date: dt.date) -> set[str]:
    ymd = date.strftime("%Y%m%d")
    weekday_col = ["monday", "tuesday", "wednesday", "thursday", "friday",
                   "saturday", "sunday"][date.weekday()]
    active: set[str] = set()
    cal_path = RAW / "calendar.txt"
    if cal_path.exists():
        cal = pd.read_csv(cal_path, dtype=str)
        mask = (
            (cal["start_date"] <= ymd) & (cal["end_date"] >= ymd)
            & (cal[weekday_col] == "1")
        )
        active = set(cal[mask]["service_id"])
    cd_path = RAW / "calendar_dates.txt"
    if cd_path.exists():
        cd = pd.read_csv(cd_path, dtype=str)
        cd = cd[cd["date"] == ymd]
        active |= set(cd[cd["exception_type"] == "1"]["service_id"])
        active -= set(cd[cd["exception_type"] == "2"]["service_id"])
    return active


def pick_default_service_date() -> dt.date:
    """Next Saturday within the feed period (weekend U1 service is normal)."""
    today = dt.date.today()
    days_ahead = (5 - today.weekday()) % 7  # Saturday = weekday 5
    return today + dt.timedelta(days=days_ahead or 7)


def pick_covered_service_date(st, line_sequences: dict[str, list[str]],
                              start_date: dt.date, max_days: int = 180
                              ) -> dt.date:
    """First date >= start_date on which every line runs end-to-end.

    Construction can sever a line on some days (July 2026: U5 has no trains
    Kaulsdorf-Nord–Hellersdorf until 2026-08-21; weekday U1 is truncated).
    A timetable from such a day would make the challenge unrideable, so the
    build refuses those dates. Coverage = every adjacent pair of the
    canonical station order lies within some trip's stop span that day.
    """
    pos_by_line = {line: {s: i for i, s in enumerate(seq)}
                   for line, seq in line_sequences.items()}
    needed = {line: set(range(len(seq) - 1))
              for line, seq in line_sequences.items()}
    svc_cover: dict[str, dict[str, set[int]]] = defaultdict(
        lambda: defaultdict(set))
    for _trip_id, grp in st.groupby("trip_id", sort=False):
        line = grp["line"].iloc[0]
        svc = grp["service_id"].iloc[0]
        pos = pos_by_line[line]
        idx = [pos[s] for s in grp["station"] if s in pos]
        cov = svc_cover[svc][line]
        for a, b in zip(idx, idx[1:]):
            cov.update(range(min(a, b), max(a, b)))

    date = start_date
    for _ in range(max_days):
        active = service_ids_for_date(date)
        gaps = []
        for line, need in needed.items():
            cov: set[int] = set()
            for svc in active:
                cov |= svc_cover.get(svc, {}).get(line, set())
            if need - cov:
                gaps.append(f"{line} ({len(need - cov)} gap segments)")
        if not gaps:
            return date
        if date == start_date:
            print(f"NOTE: {start_date} has incomplete service: "
                  f"{', '.join(gaps)} — searching for the next full day")
        date += dt.timedelta(days=1)
    raise RuntimeError(f"no fully served date within {max_days} days "
                       f"of {start_date}")


def build(service_date: dt.date) -> tuple[dict, dict]:
    frames = load_ubahn_frames()
    routes, trips, stop_times, stops = (
        frames["routes"], frames["trips"], frames["stop_times"], frames["stops"]
    )

    route_name = dict(zip(routes["route_id"], routes["route_short_name"]))
    route_color = dict(zip(routes["route_id"],
                           routes.get("route_color", pd.Series(dtype=str))))
    trip_route = dict(zip(trips["trip_id"], trips["route_id"]))
    trip_service = dict(zip(trips["trip_id"], trips["service_id"]))
    trip_shape = dict(zip(trips["trip_id"], trips.get("shape_id",
                                                      pd.Series(dtype=str))))

    # Map platform stop_id -> parent station id, and station metadata.
    stop_parent: dict[str, str] = {}
    station_meta: dict[str, dict] = {}
    stops_idx = stops.set_index("stop_id")
    for sid, row in stops_idx.iterrows():
        parent = row.get("parent_station")
        parent = sid if (pd.isna(parent) or not parent) else parent
        stop_parent[sid] = parent
    for sid, row in stops_idx.iterrows():
        parent = stop_parent[sid]
        if parent not in station_meta and parent in stops_idx.index:
            prow = stops_idx.loc[parent]
            station_meta[parent] = {
                "name": clean_name(prow["stop_name"]),
                "lat": float(prow["stop_lat"]),
                "lon": float(prow["stop_lon"]),
            }

    st = stop_times.sort_values(["trip_id", "stop_sequence"])
    st["station"] = st["stop_id"].map(stop_parent)
    st["line"] = st["trip_id"].map(trip_route).map(route_name)

    # --- Topology: union of all trips (all service days) per line ---------
    # Build per-line canonical station order by taking the longest trip
    # sequence per direction and merging shorter variants into it.
    line_sequences: dict[str, list[str]] = {}
    trips_by_line: dict[str, list[tuple[str, list[str]]]] = defaultdict(list)
    for trip_id, grp in st.groupby("trip_id", sort=False):
        seq = grp["station"].tolist()
        trips_by_line[grp["line"].iloc[0]].append((trip_id, seq))

    for line, trip_seqs in trips_by_line.items():
        longest = max(trip_seqs, key=lambda x: len(x[1]))[1]
        canonical = list(longest)
        canon_set = set(canonical)
        # Merge any stations from variant trips not in the longest sequence
        # (e.g. short-turn or construction variants extending past it).
        for _tid, seq in trip_seqs:
            oriented = seq if _orientation_matches(seq, canonical) else seq[::-1]
            canonical = _merge_sequence(canonical, oriented)
            canon_set = set(canonical)
        line_sequences[line] = canonical

    # --- Adjacent pairs per line (edges of each line) ----------------------
    line_edges: dict[str, list[tuple[str, str]]] = {
        line: list(zip(seq, seq[1:])) for line, seq in line_sequences.items()
    }

    # --- Run times & dwell times --------------------------------------------
    # Primary source: trips on the chosen service date. Trips sometimes skip
    # stations (construction closures), producing observations that SPAN
    # several canonical segments; those get split across the spanned
    # segments. All-service-day samples serve as a final fallback.
    st["service_id"] = st["trip_id"].map(trip_service)
    st["arr_s"] = st["arrival_time"].map(parse_gtfs_time)
    st["dep_s"] = st["departure_time"].map(parse_gtfs_time)
    covered = pick_covered_service_date(st, line_sequences, service_date)
    if covered != service_date:
        print(f"service date moved {service_date} -> {covered} "
              f"(first day every line runs end-to-end)")
        service_date = covered
    active_services = service_ids_for_date(service_date)
    assert active_services, f"no services active on {service_date}"
    st_day = st[st["service_id"].isin(active_services)]
    assert len(st_day) > 0, "no U-Bahn stop_times on chosen service date"

    pos_by_line = {
        line: {s: i for i, s in enumerate(seq)}
        for line, seq in line_sequences.items()
    }

    def collect_samples(frame):
        direct: dict[tuple[str, frozenset], list[int]] = defaultdict(list)
        spans: list[tuple[str, list[frozenset], int]] = []
        dwell: dict[str, list[int]] = defaultdict(list)
        for _trip_id, grp in frame.groupby("trip_id", sort=False):
            rows = grp.to_dict("records")
            line = rows[0]["line"]
            pos = pos_by_line[line]
            seq = line_sequences[line]
            for a, b in zip(rows, rows[1:]):
                run = b["arr_s"] - a["dep_s"]
                pa, pb = pos.get(a["station"]), pos.get(b["station"])
                if pa is None or pb is None:
                    continue
                gap = abs(pa - pb)
                if gap == 1 and 20 <= run <= 400:
                    direct[(line, frozenset((a["station"], b["station"])))
                           ].append(run)
                elif gap > 1 and 20 <= run <= 400 * gap:
                    lo, hi = min(pa, pb), max(pa, pb)
                    pairs = [frozenset((seq[i], seq[i + 1]))
                             for i in range(lo, hi)]
                    spans.append((line, pairs, run))
            for r in rows[1:-1]:
                dw = r["dep_s"] - r["arr_s"]
                if 0 <= dw <= 120:
                    dwell[r["station"]].append(dw)
        return direct, spans, dwell

    direct_day, spans_day, dwell_samples = collect_samples(st_day)
    direct_all, spans_all, _ = collect_samples(st)

    def run_time(line: str, u: str, v: str) -> int | None:
        pair = frozenset((u, v))
        for direct in (direct_day, direct_all):
            if direct.get((line, pair)):
                return round(median(direct[(line, pair)]))
        # split a spanning observation across its unknown segments
        for spans, direct in ((spans_day, direct_day), (spans_all, direct_all)):
            estimates = []
            for sline, pairs, total in spans:
                if sline != line or pair not in pairs:
                    continue
                known = unknown = 0
                known_sum = 0.0
                for p in pairs:
                    samples = direct.get((sline, p))
                    if samples:
                        known += 1
                        known_sum += median(samples)
                    else:
                        unknown += 1
                est = (total - known_sum) / unknown
                if est >= 20:
                    estimates.append(est)
            if estimates:
                return round(median(estimates))
        return None

    # --- Departures & headways per line per time band -----------------------
    departures = build_departures(st_day, line_sequences, pos_by_line)

    # --- Segments: dedup shared track ---------------------------------------
    name_of = lambda s: station_meta[s]["name"]  # noqa: E731
    seg_lines: dict[tuple, set[str]] = defaultdict(set)
    for line, edges in line_edges.items():
        for u, v in edges:
            pair = frozenset({u, v})
            group_key = 0
            exc = PARALLEL_TRACK_EXCEPTIONS.get(
                frozenset({name_of(u), name_of(v)}))
            if exc:
                for gi, group in enumerate(exc):
                    if line in group:
                        group_key = gi
                        break
            seg_lines[(pair, group_key)].add(line)

    shapes = _load_shapes()

    segments = []
    for i, ((pair, _gk), lines_on) in enumerate(sorted(
            seg_lines.items(),
            key=lambda kv: (sorted(kv[1])[0],
                            min(name_of(s) for s in kv[0][0])))):
        u, v = sorted(pair, key=name_of)
        runs = [rt for line in lines_on if (rt := run_time(line, u, v))]
        assert runs, f"no run time for {name_of(u)}–{name_of(v)} ({lines_on})"
        dwell_u = round(median(dwell_samples[u])) if dwell_samples.get(u) else 30
        dwell_v = round(median(dwell_samples[v])) if dwell_samples.get(v) else 30
        geometry = _slice_geometry(shapes, trips_by_line, trip_shape,
                                   sorted(lines_on)[0], u, v, station_meta)
        segments.append({
            "id": f"S{i:03d}",
            "u": u, "v": v,
            "lines": sorted(lines_on),
            "run_s": round(median(runs)),
            "dwell_s": round((dwell_u + dwell_v) / 2),
            "geometry": geometry,
        })

    # --- Transfers ----------------------------------------------------------
    transfers = {}
    tr_path = RAW / "transfers.txt"
    if tr_path.exists():
        tr = pd.read_csv(tr_path, dtype=str)
        tr["from_parent"] = tr["from_stop_id"].map(stop_parent)
        tr["to_parent"] = tr["to_stop_id"].map(stop_parent)
        same = tr[(tr["from_parent"] == tr["to_parent"])
                  & tr["min_transfer_time"].notna()]
        for station, grp in same.groupby("from_parent"):
            secs = grp["min_transfer_time"].astype(float)
            transfers[station] = int(secs.median())

    # --- Assemble ------------------------------------------------------------
    used_stations = {s for seq in line_sequences.values() for s in seq}
    station_lines: dict[str, list[str]] = defaultdict(list)
    for line, seq in sorted(line_sequences.items()):
        for s in seq:
            station_lines[s].append(line)

    network = {
        "meta": {
            "service_date_used": service_date.isoformat(),
            "generated": dt.datetime.now().isoformat(timespec="seconds"),
            "source": "VBB GTFS (CC-BY), https://www.vbb.de/vbbgtfs",
        },
        "stations": {
            s: {**station_meta[s], "lines": station_lines[s]}
            for s in sorted(used_stations, key=name_of)
        },
        "lines": {
            route_name[rid]: {
                "color": route_color.get(rid) or "888888",
                "stations": line_sequences[route_name[rid]],
                "headway_min": compute_headways(
                    departures, route_name[rid],
                    line_sequences[route_name[rid]]),
            }
            for rid in sorted(routes["route_id"], key=lambda r: route_name[r])
            if route_name[rid] in line_sequences
        },
        "segments": segments,
        "transfers": {
            s: transfers.get(s, DEFAULT_TRANSFER_WALK_S)
            for s in sorted(used_stations)
            if len(station_lines[s]) > 1
        },
    }

    timetable = {
        "meta": {
            "service_date": service_date.isoformat(),
            "generated": dt.datetime.now().isoformat(timespec="seconds"),
            "source": "VBB GTFS (CC-BY), https://www.vbb.de/vbbgtfs",
        },
        "departures": departures,
    }
    return network, timetable


def compute_headways(departures: dict, line: str,
                     seq: list[str]) -> dict[str, float]:
    """Median single-direction headway (minutes) per time band at midpoint."""
    mid = seq[len(seq) // 2]
    # fall back to nearby stations if the exact midpoint is service-skipped
    candidates = [mid] + [s for s in seq if s != mid]
    by_dir = next((d for s in candidates
                   if (d := departures.get(s, {}).get(line))), {})
    bands = {"day": (8 * 3600, 20 * 3600), "evening": (20 * 3600, 24 * 3600)}
    out: dict[str, float] = {}
    for band, (lo, hi) in bands.items():
        gaps: list[int] = []
        for times in by_dir.values():
            window = [t for t in times if lo <= t < hi]
            gaps.extend(b - a for a, b in zip(window, window[1:])
                        if 60 <= b - a <= 3600)
        out[band] = round(median(gaps) / 60, 1) if gaps else 10.0
    return out



def build_departures(st_day, line_sequences, pos_by_line
                     ) -> dict[str, dict[str, dict[str, list[int]]]]:
    """departures[station][line]["+"|"-"] = sorted departure seconds.

    Direction "+" means travel toward increasing index in the line's
    canonical station order. The last stop of a trip takes no boardings.
    Times can exceed 86400 (late-night trips run past midnight in GTFS).
    """
    departures: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for _trip_id, grp in st_day.groupby("trip_id", sort=False):
        rows = grp.to_dict("records")
        line = rows[0]["line"]
        pos = pos_by_line[line]
        idx = [pos[r["station"]] for r in rows if r["station"] in pos]
        if len(idx) < 2:
            continue
        direction = "+" if idx[-1] > idx[0] else "-"
        for r in rows[:-1]:
            if r["station"] in pos:
                departures[r["station"]][line][direction].append(int(r["dep_s"]))
    return {
        station: {
            line: {d: sorted(set(times)) for d, times in dirs.items()}
            for line, dirs in by_line.items()
        }
        for station, by_line in departures.items()
    }


def _orientation_matches(seq: list[str], canonical: list[str]) -> bool:
    pos = {s: i for i, s in enumerate(canonical)}
    idx = [pos[s] for s in seq if s in pos]
    if len(idx) < 2:
        return True
    return idx[0] < idx[-1]


def _merge_sequence(canonical: list[str], seq: list[str]) -> list[str]:
    """Insert stations of seq missing from canonical, preserving order."""
    result = list(canonical)
    pos = {s: i for i, s in enumerate(result)}
    for j, s in enumerate(seq):
        if s in pos:
            continue
        # find neighbors of s in seq that exist in result
        left = next((pos[x] for x in reversed(seq[:j]) if x in pos), None)
        right = next((pos[x] for x in seq[j + 1:] if x in pos), None)
        if left is not None:
            insert_at = left + 1
        elif right is not None:
            insert_at = right
        else:
            insert_at = len(result)
        result.insert(insert_at, s)
        pos = {x: i for i, x in enumerate(result)}
    return result


def _load_shapes() -> dict[str, list[tuple[float, float]]] | None:
    path = RAW / "shapes.txt"
    if not path.exists():
        return None
    shapes: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    for chunk in pd.read_csv(path, chunksize=2_000_000,
                             usecols=["shape_id", "shape_pt_sequence",
                                      "shape_pt_lat", "shape_pt_lon"]):
        for row in chunk.itertuples(index=False):
            shapes[str(row.shape_id)].append(
                (int(row.shape_pt_sequence),
                 float(row.shape_pt_lat), float(row.shape_pt_lon)))
    return {
        sid: [(lat, lon) for _seq, lat, lon in sorted(pts)]
        for sid, pts in shapes.items()
    }


def _slice_geometry(shapes, trips_by_line, trip_shape, line, u, v,
                    station_meta) -> list[list[float]]:
    straight = [
        [station_meta[u]["lat"], station_meta[u]["lon"]],
        [station_meta[v]["lat"], station_meta[v]["lon"]],
    ]
    if not shapes:
        return straight
    # find a trip on this line whose sequence contains u and v adjacently
    for _tid, seq in trips_by_line[line]:
        for a, b in zip(seq, seq[1:]):
            if {a, b} == {u, v}:
                shape_id = trip_shape.get(_tid)
                pts = shapes.get(str(shape_id)) if shape_id else None
                if not pts:
                    break
                iu = _nearest_idx(pts, station_meta[u])
                iv = _nearest_idx(pts, station_meta[v])
                lo, hi = min(iu, iv), max(iu, iv)
                if hi - lo < 1:
                    break
                sliced = pts[lo:hi + 1]
                if iu > iv:
                    sliced = sliced[::-1]
                # ensure endpoints anchor to actual station coords
                return ([[station_meta[u]["lat"], station_meta[u]["lon"]]]
                        + [[lat, lon] for lat, lon in sliced]
                        + [[station_meta[v]["lat"], station_meta[v]["lon"]]])
    return straight


def _nearest_idx(pts: list[tuple[float, float]], meta: dict) -> int:
    return min(range(len(pts)),
               key=lambda i: (pts[i][0] - meta["lat"]) ** 2
               + (pts[i][1] - meta["lon"]) ** 2)


def sanity_check(network: dict) -> None:
    lines = network["lines"]
    assert set(lines) == {f"U{i}" for i in range(1, 10)}, sorted(lines)
    n_stations = len(network["stations"])
    assert 160 <= n_stations <= 185, f"unexpected station count {n_stations}"

    print(f"\n{'line':<5} {'stations':>8} {'expected':>9}")
    for line, info in sorted(lines.items()):
        n = len(info["stations"])
        exp = EXPECTED_STATIONS_PER_LINE[line]
        flag = "" if abs(n - exp) <= 1 else "  <-- CHECK"
        print(f"{line:<5} {n:>8} {exp:>9}{flag}")

    segs = network["segments"]
    shared_u1u3 = [s for s in segs if {"U1", "U3"} <= set(s["lines"])]
    # Wittenbergplatz -> Warschauer Str. is 11 stations = 10 shared segments
    assert len(shared_u1u3) == 10, f"U1∩U3 shared: {len(shared_u1u3)}"
    print(f"\nsegments: {len(segs)}, U1∩U3 shared: {len(shared_u1u3)}")
    names = {sid: s["name"] for sid, s in network["stations"].items()}
    wn = [s for s in segs
          if {names[s["u"]], names[s["v"]]}
          == {"U Wittenbergplatz", "U Nollendorfplatz"}]
    assert len(wn) == 2, f"Wittenbergplatz–Nollendorfplatz segments: {len(wn)}"
    for s in segs:
        assert 20 <= s["run_s"] <= 400, (names[s["u"]], names[s["v"]], s["run_s"])

    import networkx as nx
    g = nx.Graph()
    for s in segs:
        g.add_edge(s["u"], s["v"])
    assert nx.is_connected(g), "network graph not connected"
    total_run = sum(s["run_s"] for s in segs)
    print(f"connected: yes; total pure run time {total_run/3600:.2f} h")


def sanity_check_timetable(network: dict, timetable: dict) -> None:
    deps = timetable["departures"]
    names = {sid: s["name"] for sid, s in network["stations"].items()}
    lines_seen = {l for by_line in deps.values() for l in by_line}
    assert lines_seen == set(network["lines"]), lines_seen
    n_deps = sum(len(times) for by_line in deps.values()
                 for dirs in by_line.values() for times in dirs.values())
    for line, info in network["lines"].items():
        seq = info["stations"]
        # each terminus must have departures in the away direction
        for terminus, away in ((seq[0], "+"), (seq[-1], "-")):
            got = deps.get(terminus, {}).get(line, {}).get(away, [])
            assert len(got) >= 20, (
                f"{line} terminus {names[terminus]}: "
                f"{len(got)} departures in direction {away}")
        # non-terminus stations should have both directions (termini have
        # one; service-skipped stations, e.g. Senefelderplatz on U2, none)
        covered = sum(1 for s in seq
                      if len(deps.get(s, {}).get(line, {})) == 2)
        assert covered >= len(seq) - 4, f"{line}: only {covered}/{len(seq)}"
    print(f"timetable: {n_deps} departures across {len(deps)} stations")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--service-date",
                    help="YYYYMMDD service date for times (default: next Saturday)")
    args = ap.parse_args()
    service_date = (
        dt.datetime.strptime(args.service_date, "%Y%m%d").date()
        if args.service_date else pick_default_service_date()
    )
    print(f"Service date for run times: {service_date}")

    download_feed()
    network, timetable = build(service_date)
    sanity_check(network)
    sanity_check_timetable(network, timetable)
    OUT.write_text(json.dumps(network, ensure_ascii=False, indent=1))
    print(f"\nwrote {OUT} ({OUT.stat().st_size/1024:.0f} KB)")
    TT_OUT.write_text(json.dumps(timetable, ensure_ascii=False))
    print(f"wrote {TT_OUT} ({TT_OUT.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
