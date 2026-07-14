"""Berlin U-Bahn Challenge — network map, optimal route, ride mode.

Run with: uv run streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import folium
import streamlit as st
from folium.plugins import AntPath
from streamlit_folium import st_folium

from ubahn import progress as prog
from ubahn.model import Network
from ubahn.plan import RidePlan, build_plan, format_duration
from ubahn.solver import assign_lines, solve
from ubahn.street import is_street
from ubahn.timetable import Timetable, best_departures, fmt_clock

MODE_EMOJI = {"walk": "🚶", "bike": "🚲", "taxi": "🚕"}

st.set_page_config(page_title="U-Bahn Challenge", page_icon="🚇",
                   layout="wide")

BAND_LABELS = {"day": "Daytime (8-20h)", "evening": "Evening (20-24h)"}


@st.cache_resource(show_spinner="Loading network ...")
def load_network() -> Network:
    return Network.load()


@st.cache_resource(show_spinner="Loading timetable ...")
def load_timetable() -> Timetable | None:
    return Timetable.load()


@st.cache_resource(show_spinner="Optimizing route ...")
def solve_route(band: str, seed: int, restarts: int, closed: bool, mode: str,
                start_id: str, depart_s: int,
                street: tuple[str, ...] | None):
    net = load_network()
    tt = load_timetable()
    sol = solve(net, start_id, band=band, restarts=restarts, seed=seed,
                closed=closed, mode=mode, timetable=tt, depart_s=depart_s,
                street=street)
    plan = build_plan(net, sol, band=band, timetable=tt, depart_s=depart_s)
    return sol, plan


def line_color(net: Network, line: str) -> str:
    return "#" + net.lines[line]["color"]


def badge(net: Network, line: str) -> str:
    return (f'<span style="background:{line_color(net, line)};color:#fff;'
            f'border-radius:4px;padding:1px 7px;font-weight:600">'
            f'{line}</span>')


def card(inner_html: str, color: str) -> None:
    st.markdown(
        f'<div style="border-left:6px solid {color};'
        'background:rgba(127,127,127,.08);border-radius:8px;'
        f'padding:12px 16px;margin:4px 0 10px;font-size:1.1rem">'
        f'{inner_html}</div>',
        unsafe_allow_html=True)


def guidance(plan: RidePlan, visited: set[str]):
    """Current ride leg, index of the next station to pass within it, the
    boundary leg that follows, and the ride leg after that."""
    remaining = [s for s in plan.station_order if s not in visited]
    if not remaining:
        return None
    nxt = remaining[0]
    for k, leg in enumerate(plan.legs):
        if leg.kind == "ride" and nxt in leg.stations:
            boundary = next((l for l in plan.legs[k + 1:]
                             if l.kind != "ride"), None)
            follow = next((l for l in plan.legs[k + 1:]
                           if l.kind == "ride"), None)
            return leg, leg.stations.index(nxt), boundary, follow
    return None


def base_map(net: Network) -> folium.Map:
    m = folium.Map(location=[52.502, 13.39], zoom_start=11,
                   tiles="cartodbpositron")
    for seg in net.segments:
        color = line_color(net, seg["lines"][0])
        folium.PolyLine(
            seg["geometry"], color=color, weight=3.5, opacity=0.75,
            tooltip=f"{'/'.join(seg['lines'])}: {net.name(seg['u'])} — "
                    f"{net.name(seg['v'])} ({seg['run_s']} s)",
        ).add_to(m)
    return m


def add_stations(m: folium.Map, net: Network, visited: set[str] | None = None):
    for sid, s in net.stations.items():
        if visited is None:
            color, fill = "#333", "white"
        elif sid in visited:
            color, fill = "#1a7f37", "#4cc26a"
        else:
            color, fill = "#b3261e", "white"
        folium.CircleMarker(
            [s["lat"], s["lon"]], radius=4, color=color, weight=2,
            fill=True, fill_color=fill, fill_opacity=1,
            tooltip=f"{s['name']} ({'/'.join(s['lines'])})",
        ).add_to(m)


def add_route(m: folium.Map, net: Network, sol, animate: bool):
    nodes = sol.node_sequence
    runs: list[list[list[float]]] = []   # contiguous rail stretches
    hops: list[tuple[list[list[float]], dict]] = []  # street shortcuts
    coords: list[list[float]] = []
    for i, seg in enumerate(sol.edge_sequence):
        geom = seg["geometry"]
        if nodes[i] != seg["u"]:  # traversed v -> u
            geom = geom[::-1]
        if is_street(seg):
            hops.append((geom, seg))
            if coords:
                runs.append(coords)
                coords = []
            continue
        coords.extend(geom if not coords else geom[1:])
    if coords:
        runs.append(coords)
    for run in runs:
        if animate:
            AntPath(run, color="#111", weight=5, opacity=0.8, delay=400,
                    dash_array=[12, 24]).add_to(m)
        else:
            line = folium.PolyLine(run, color="#111", weight=4, opacity=0.65)
            line.add_to(m)
            folium.plugins.PolyLineTextPath(
                line, "  ►  ", repeat=True, offset=7,
                attributes={"fill": "#111", "font-size": "13"},
            ).add_to(m)
    for geom, seg in hops:
        folium.PolyLine(
            geom, color="#c2185b", weight=4, opacity=0.9,
            dash_array="4 10",
            tooltip=f"{MODE_EMOJI.get(seg['mode'], '🚕')} {seg['mode']}: "
                    f"{net.name(seg['u'])} → {net.name(seg['v'])} "
                    f"({seg['run_s'] // 60} min)",
        ).add_to(m)
    folium.Marker(
        [net.stations[sol.start]["lat"], net.stations[sol.start]["lon"]],
        tooltip=f"START: {net.name(sol.start)}",
        icon=folium.Icon(color="green", icon="play"),
    ).add_to(m)
    folium.Marker(
        [net.stations[sol.end]["lat"], net.stations[sol.end]["lon"]],
        tooltip=f"END: {net.name(sol.end)}",
        icon=folium.Icon(color="red", icon="stop"),
    ).add_to(m)


def render_map(m: folium.Map, key: str):
    st_folium(m, height=650, use_container_width=True, key=key,
              returned_objects=[])


# ---------------------------------------------------------------------------

net = load_network()
tt = load_timetable()

st.sidebar.title("🚇 U-Bahn Challenge")
st.sidebar.caption(
    "Fastest route past every station on every U-Bahn line."
)
name_to_id = {s["name"]: sid for sid, s in net.stations.items()}
start_names = sorted(name_to_id)
start_name = st.sidebar.selectbox(
    "Start station", start_names,
    index=start_names.index("U Leopoldplatz"))
start_id = name_to_id[start_name]
band = st.sidebar.radio("Time of day", list(BAND_LABELS),
                        format_func=BAND_LABELS.get)
departure = st.sidebar.time_input("Departure time", dt.time(8, 0))
depart_s = departure.hour * 3600 + departure.minute * 60
closed = st.sidebar.radio(
    "Finish", [f"Back at {start_name}", "Anywhere"]) == f"Back at {start_name}"
mode = st.sidebar.radio(
    "Goal", ["stations", "tracks"],
    format_func={"stations": "Pass every station",
                 "tracks": "Cover every track segment"}.get)
street_opts = st.sidebar.multiselect(
    "Street shortcuts", ["walk", "bike", "taxi"],
    format_func=lambda m: f"{MODE_EMOJI[m]} {m}",
    help="Allow hopping between stations off-rail (e.g. taxi between two "
         "dead-end termini) instead of riding a branch back. Every station "
         "is still passed by train.")
street = tuple(sorted(street_opts)) or None
with st.sidebar.expander("Solver settings"):
    seed = st.number_input("Random seed", 0, 9999, 7)
    restarts = st.number_input("Restarts", 100, 20000, 2000, step=100)

sol, plan = solve_route(band, int(seed), int(restarts), closed, mode,
                        start_id, depart_s, street)
if not hasattr(plan, "real_waits") or not hasattr(sol, "skipped_segments"):
    # hot reload left an object from an older code version in the cache
    st.cache_resource.clear()
    st.rerun()

st.sidebar.divider()
st.sidebar.metric("Total time", format_duration(plan.total_s))
st.sidebar.metric("Riding time", format_duration(plan.ride_s))
st.sidebar.metric("Transfers / turnbacks",
                  f"{plan.n_transfers}× / {plan.n_turnbacks}× "
                  f"({format_duration(plan.transfer_s)})")
ridden = {s["id"] for s in sol.edge_sequence if not is_street(s)}
st.sidebar.metric("Stations / segments ridden",
                  f"{len(plan.station_order)} / {len(ridden)}")
if plan.n_street:
    st.sidebar.metric("Street hops",
                      f"{plan.n_street}× ({format_duration(plan.street_s)})")
if sol.skipped_segments:
    st.sidebar.caption(
        f"{len(sol.skipped_segments)} connector segment(s) skipped — "
        "every station is still passed.")
if plan.real_waits:
    service_date = (tt.meta.get("service_date", "?") if tt else "?")
    note = (f" ({plan.sim_fallbacks} waits estimated)"
            if plan.sim_fallbacks else "")
    st.sidebar.caption(
        f"Waits from the real VBB timetable of {service_date} — the first "
        f"day every line runs end-to-end{note}.")
else:
    st.sidebar.caption("Waits estimated as walk + half headway "
                       "(no timetable.json found).")
st.sidebar.caption(
    "U6 Kurt-Schumacher-Platz–Alt-Tegel is excluded (closed for renovation "
    "during the current timetable period)."
)

tab_map, tab_plan, tab_ride, tab_about = st.tabs(
    ["🗺️ Map", "📋 Plan", "✅ Ride mode", "📖 How it works"])

# --- Map tab ---------------------------------------------------------------
with tab_map:
    animate = st.toggle("Animate route direction", value=False)
    m = base_map(net)
    add_route(m, net, sol, animate)
    add_stations(m, net)
    render_map(m, key="map_main")

# --- Plan tab ---------------------------------------------------------------
with tab_plan:
    midnight = dt.datetime.combine(dt.date.today(), dt.time(0))
    if plan.real_waits:
        dep_dt = midnight + dt.timedelta(seconds=plan.first_board_s)
        board_note = f" · first train {dep_dt:%H:%M}"
    else:
        dep_dt = dt.datetime.combine(dt.date.today(), departure)
        board_note = ""
    st.subheader(
        f"{net.name(plan.start)} → {net.name(plan.end)} · "
        f"{format_duration(plan.total_s)}{board_note} · "
        f"finish ≈ {(dep_dt + dt.timedelta(seconds=plan.total_s)):%H:%M}"
    )
    # plain HTML table: st.dataframe's pyarrow serialization segfaults on
    # this pyarrow build under Streamlit's script threads
    html = ["""<table style="width:100%;border-collapse:collapse;font-size:0.95rem">
    <tr style="text-align:left;border-bottom:2px solid #999">
    <th>#</th><th>arr.</th><th>leg</th><th>details</th><th>dur.</th></tr>"""]
    step = 0
    for leg in plan.legs:
        clock = (dep_dt + dt.timedelta(seconds=leg.cumulative_s)).strftime("%H:%M")
        if leg.kind == "transfer":
            row = ("", clock,
                   f"🚶 change to {badge(net, leg.line)} at "
                   f"{net.name(leg.from_station)}",
                   f"walk + wait ≈ {format_duration(leg.duration_s)}",
                   format_duration(leg.duration_s))
        elif leg.kind == "turnback":
            row = ("", clock,
                   f"↩️ turn back ({badge(net, leg.line)}) at "
                   f"{net.name(leg.from_station)}",
                   f"wait for opposite train ≈ {format_duration(leg.duration_s)}",
                   format_duration(leg.duration_s))
        elif leg.kind == "street":
            step += 1
            row = (str(step), clock,
                   f"{MODE_EMOJI.get(leg.line, '🚕')} {leg.line} "
                   f"{net.name(leg.from_station)} → "
                   f"{net.name(leg.to_station)}",
                   "street hop — leave the system, every station is still "
                   "passed by train",
                   format_duration(leg.duration_s))
        else:
            step += 1
            n_st = len(leg.stations) - 1
            row = (str(step), clock,
                   f"{badge(net, leg.line)} {net.name(leg.from_station)} → "
                   f"{net.name(leg.to_station)}",
                   f"toward {leg.toward}, {n_st} stops"
                   + ("" if leg.new_segments == n_st
                      else f" ({n_st - leg.new_segments} re-ridden)"),
                   format_duration(leg.duration_s))
        html.append(
            '<tr style="border-bottom:1px solid #ccc">'
            + "".join(f'<td style="padding:4px 8px 4px 0">{c}</td>' for c in row)
            + "</tr>")
    html.append("</table>")
    st.markdown("".join(html), unsafe_allow_html=True)
    if tt is not None:
        with st.expander("⏱️ Best departure time for this route"):
            edges = [(sol.node_sequence[i], sol.node_sequence[i + 1], None, s)
                     for i, s in enumerate(sol.edge_sequence)]
            lines_per_edge, _ = assign_lines(net, edges, band)
            rows = []
            for s in best_departures(net, tt, edges, lines_per_edge, band):
                rows.append(
                    f"board **{fmt_clock(s.first_board_s)}** → done "
                    f"{fmt_clock(s.end_s)} ({format_duration(s.total_s)})")
            st.markdown("\n\n".join(rows))
            st.caption("Scanned 05:00–12:00 in 5-min steps for this exact "
                       "route; re-solve with a different departure time to "
                       "let the optimizer adapt the order too.")
    with st.expander("All station passages in order"):
        for leg in plan.legs:
            if leg.kind == "ride":
                st.markdown(
                    f"**{leg.line}** "
                    + " → ".join(net.name(s) for s in leg.stations))

# --- Ride mode ---------------------------------------------------------------
def _sync_checkbox(sid: str) -> None:
    """Checkbox on_change: write the toggled value through to the file."""
    state = prog.load()
    if st.session_state.get(f"chk_{sid}"):
        prog.save(prog.mark_visited(state, sid))
    else:
        prog.save(prog.unmark_visited(state, sid))


with tab_ride:
    state = prog.load()
    visited = set(state["visited"])
    order = plan.station_order
    remaining = [s for s in order if s not in visited]

    g = guidance(plan, visited)
    if g is not None:
        leg, idx, boundary, follow = g
        color = line_color(net, leg.line)
        to_pass = leg.stations[idx:]
        stations_txt = " · ".join(net.name(s) for s in to_pass[:8])
        if len(to_pass) > 8:
            stations_txt += " · …"
        card(
            f"{badge(net, leg.line)} toward <b>{leg.toward}</b> — "
            f"get off at <b>{net.name(leg.to_station)}</b> "
            f"({len(to_pass)} station{'s' if len(to_pass) > 1 else ''} "
            f"to tick)<br>"
            f'<span style="font-size:0.85rem;opacity:0.75">{stations_txt}'
            f"</span>",
            color)
        if boundary is not None and follow is not None:
            b_station = net.name(boundary.from_station)
            if boundary.kind == "street":
                nxt_txt = (f"{MODE_EMOJI.get(boundary.line, '🚕')} then "
                           f"{boundary.line} from {b_station} to "
                           f"<b>{net.name(boundary.to_station)}</b> "
                           f"(≈ {format_duration(boundary.duration_s)}), "
                           f"board {badge(net, follow.line)} toward "
                           f"<b>{follow.toward}</b>")
            elif boundary.kind == "transfer":
                nxt_txt = (f"🚶 then change to {badge(net, follow.line)} "
                           f"toward <b>{follow.toward}</b> at {b_station} "
                           f"(≈ {format_duration(boundary.duration_s)})")
            else:
                nxt_txt = (f"↩️ then turn back at {b_station} "
                           f"({badge(net, follow.line)} toward "
                           f"<b>{follow.toward}</b>, "
                           f"≈ {format_duration(boundary.duration_s)} wait)")
            card(nxt_txt, line_color(net, follow.line))
        else:
            card(f"🏁 last leg — finish at <b>{net.name(plan.end)}</b>",
                 "#1a7f37")

    col_a, col_b = st.columns([2, 1])
    with col_a:
        if remaining:
            nxt = remaining[0]
            if st.button(f"✅ Passed **{net.name(nxt)}**",
                         type="primary", width="stretch"):
                prog.save(prog.mark_visited(state, nxt))
                st.session_state[f"chk_{nxt}"] = True
                st.rerun()
            upcoming = remaining[1:6]
            if upcoming:
                st.caption("then: " + " → ".join(net.name(s) for s in upcoming))
        else:
            st.success("🎉 All stations passed — challenge complete!")
        if visited:
            last = max(visited, key=lambda s: state["visited"][s])
            if st.button(f"↩︎ Undo {net.name(last)}"):
                prog.save(prog.unmark_visited(state, last))
                st.session_state[f"chk_{last}"] = False
                st.rerun()
        if st.button("🗑️ Reset all progress"):
            prog.reset()
            for sid in order:
                st.session_state[f"chk_{sid}"] = False
            st.rerun()

    with col_b:
        pct = len(visited) / len(order) if order else 0
        st.metric("Stations", f"{len(visited)} / {len(order)}")
        seg_done = sum(
            1 for seg in net.segments
            if seg["u"] in visited and seg["v"] in visited)
        st.metric("Segments (both ends passed)",
                  f"{seg_done} / {len(net.segments)}")
        if state["started_at"] and visited:
            started = dt.datetime.fromisoformat(state["started_at"])
            elapsed = (dt.datetime.now() - started).total_seconds()
            planned = max(plan.station_eta.get(s, 0) for s in visited)
            delta = elapsed - planned
            sign = "+" if delta >= 0 else "−"
            st.metric("Elapsed vs plan",
                      f"{format_duration(elapsed)}",
                      delta=f"{sign}{format_duration(abs(delta))} vs plan",
                      delta_color="inverse")
    st.progress(pct, text=f"{pct:.0%} of stations passed")

    m2 = base_map(net)
    add_stations(m2, net, visited=visited)
    render_map(m2, key="map_ride")

    with st.expander("Fix mistakes: toggle individual stations"):
        cols = st.columns(3)
        for k, sid in enumerate(order):
            with cols[k % 3]:
                key = f"chk_{sid}"
                if key not in st.session_state:
                    st.session_state[key] = sid in visited
                st.checkbox(net.name(sid), key=key,
                            on_change=_sync_checkbox, args=(sid,))

# --- How it works -----------------------------------------------------------
with tab_about:
    report = Path(__file__).parent.parent / "docs" / "report.html"
    if report.exists():
        # isolated iframe: the report brings its own styles and SVG figures
        st.iframe(report, height="content")
    else:
        st.info("docs/report.html not found — see the README for how the "
                "optimization works.")
