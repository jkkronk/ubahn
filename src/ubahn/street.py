"""Street-level shortcuts between stations: walk, bike share, taxi.

The challenge only requires PASSING every station by train; nothing says
the connecting travel between two rides must be rail. Leaving the system
at a dead-end terminus and hopping to a nearby station of another line
can beat re-riding the whole branch. These helpers price such hops from
station coordinates: great-circle distance, a per-mode detour factor for
the street grid, an effective speed, and a fixed overhead (leaving the
station, hailing/unlocking, reaching the next platform).

Times are deliberately conservative estimates — a hop is only proposed
when it beats rail by a real margin, not by model noise.
"""

from __future__ import annotations

from math import asin, cos, radians, sin, sqrt

from .model import Network

# mode: (effective speed km/h on the street grid, detour factor over
# great-circle distance, fixed overhead seconds)
MODES = {
    "walk": (4.7, 1.25, 120),    # station stairs + orientation
    "bike": (14.0, 1.25, 300),   # find + unlock a share bike, park it
    "taxi": (25.0, 1.30, 420),   # hail/order + wait + station stairs
}

STREET_SEG_PREFIX = "street"


def is_street(seg: dict) -> bool:
    return "mode" in seg


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1, lon1, lat2, lon2 = map(radians, (lat1, lon1, lat2, lon2))
    a = (sin((lat2 - lat1) / 2) ** 2
         + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * asin(sqrt(a))


def street_time(net: Network, a: str, b: str, modes: tuple[str, ...]
                ) -> tuple[float, str] | None:
    """(seconds, mode) for the fastest enabled street hop a -> b."""
    sa, sb = net.stations[a], net.stations[b]
    km = haversine_km(sa["lat"], sa["lon"], sb["lat"], sb["lon"])
    best: tuple[float, str] | None = None
    for mode in modes:
        speed, detour, overhead = MODES[mode]
        secs = km * detour / speed * 3600 + overhead
        if best is None or secs < best[0]:
            best = (secs, mode)
    return best


def street_segment(net: Network, a: str, b: str, modes: tuple[str, ...]
                   ) -> dict:
    """A segment-shaped dict for a street hop, usable in the multigraph."""
    secs, mode = street_time(net, a, b, modes)
    sa, sb = net.stations[a], net.stations[b]
    return {
        "id": f"{STREET_SEG_PREFIX}-{a}-{b}",
        "u": a, "v": b,
        "lines": [mode],       # pseudo-line so assign_lines can label it
        "run_s": round(secs),
        "dwell_s": 0,
        "geometry": [[sa["lat"], sa["lon"]], [sb["lat"], sb["lon"]]],
        "mode": mode,
    }
