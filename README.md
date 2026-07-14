# Berlin U-Bahn Challenge 🚇

Compute the fastest route that travels past **every station on every Berlin
U-Bahn line** (U1–U9, no S-Bahn), starting anywhere you like (Leopoldplatz
by default) — and track your progress live while riding.

## The math

The goal "pass every station" is a **covering walk** on the track graph
(you can't jump between stations TSP-style; you can only ride tracks).
Almost every segment is forced — a segment touching a terminus or a
pass-through station must be swept to cover it — leaving only 12 optional
junction-to-junction connectors in the city centre; a search decides which
(if any) are worth skipping. In practice skipping loses: connectors help
line continuity, and extra transfers cost more than the ~2 min of track
they save, so the result matches the Chinese-Postman (all-segments)
solution. The solver:

1. **Matching** — picks which segments must be ridden twice (dead-end
   branches force this) via minimum-weight matching of odd-degree stations,
   with distances priced on a line-expanded graph so detours account for the
   transfers they cause. The end station is swept over all candidates.
2. **Ordering** — searches the space of Euler paths with randomized
   Hierholzer + same-line-greedy tie-breaking (thousands of restarts),
   scoring each complete route by run time + dwell + transfer penalties
   + turnback penalties (reversing direction means waiting for the
   opposite train; mid-line reversals also cost a platform change).
3. **Local search** — polishes the best ordering with two moves that keep
   the walk valid (reverse a closed sub-loop; ride a sub-loop on a
   different visit to its base station). This makes results essentially
   seed-independent.
4. **Timetable re-ranking** — the top orderings are re-scored against the
   **real VBB departure times** (`data/timetable.json`), and the winner is
   polished again with the simulator as the objective. Real waits beat
   headway/2 estimates by ~15–20 min.

Result (closed tour from Leopoldplatz, real timetable, depart 08:00):
~**9¼ hours** — ~7:53 riding, ~11 transfers, 15 direction reversals
(dead-end branches force them). The Plan tab's "best departure time"
scanner finds the departure with the tightest connections; ending anywhere
instead of returning saves ~45 min. Estimated-wait mode (no timetable
file) gives ~9:42.

## Setup

```bash
uv sync
uv run python scripts/build_network.py   # one-time: downloads VBB GTFS (~80 MB)
uv run streamlit run app/streamlit_app.py
```

`data/network.json` and `data/timetable.json` are committed, so the app
works without the GTFS download; re-run the pipeline to refresh.

## App

- **Map** — the whole network in official BVG line colors with the optimized
  route overlaid (direction arrows / animation).
- **Plan** — ordered leg list ("U9 toward Rathaus Steglitz, 17 stops …"),
  real clock times from the timetable, best-departure-time scanner.
- **Ride mode** — step-by-step guidance cards (current train, where to get
  off, what to change to), tick off stations as you pass them (persisted to
  `data/progress.json`, survives restarts), map of visited vs remaining,
  elapsed-vs-plan delta.
- **How it works** — a one-page illustrated report on the optimization
  ([docs/report.html](docs/report.html)), rendered in-app.
- Sidebar: start station, departure time, closed vs open tour,
  station-cover vs track-cover.

## Data notes (July 2026)

- Source: VBB open GTFS feed (CC-BY), U-Bahn filtered by `route_type=400`,
  `route_short_name U1–U9`.
- **The service date is auto-picked as the first day every line runs
  end-to-end** — currently **Saturday 2026-08-22**. Before then,
  construction severs U5 (no trains Kaulsdorf-Nord–Hellersdorf) and
  truncates weekday U1, so the full challenge isn't rideable on those days.
- **U6 Kurt-Schumacher-Platz–Alt-Tegel is excluded**: closed for renovation
  for the entire timetable period (replacement buses). Re-run the pipeline
  when it reopens.
- Waits come from real departures; in-train times are medians per segment
  (stable for U-Bahn), so arrivals can drift a minute or two over a long
  leg.

## Tests

```bash
uv run pytest
```
