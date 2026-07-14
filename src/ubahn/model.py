"""Load network.json and build the graphs the solver works on."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parent.parent.parent
NETWORK_PATH = ROOT / "data" / "network.json"

DEFAULT_TRANSFER_WALK_S = 120
TIME_BANDS = ("day", "evening")


@dataclass
class Network:
    stations: dict[str, dict]
    lines: dict[str, dict]
    segments: list[dict]
    transfers: dict[str, int]
    meta: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path = NETWORK_PATH) -> "Network":
        raw = json.loads(Path(path).read_text())
        return cls(
            stations=raw["stations"],
            lines=raw["lines"],
            segments=raw["segments"],
            transfers=raw.get("transfers", {}),
            meta=raw.get("meta", {}),
        )

    def name(self, station_id: str) -> str:
        return self.stations[station_id]["name"]

    def station_by_name(self, name: str) -> str:
        matches = [sid for sid, s in self.stations.items()
                   if name.lower() in s["name"].lower()]
        if not matches:
            raise KeyError(name)
        exact = [sid for sid in matches
                 if self.stations[sid]["name"].lower()
                 in (name.lower(), f"u {name.lower()}")]
        return exact[0] if exact else matches[0]

    def headway_s(self, line: str, band: str = "day") -> float:
        return self.lines[line]["headway_min"].get(band, 10.0) * 60

    def transfer_walk_s(self, station_id: str) -> int:
        return self.transfers.get(station_id, DEFAULT_TRANSFER_WALK_S)

    def transfer_penalty_s(self, station_id: str, boarding_line: str,
                           band: str = "day") -> float:
        return self.transfer_walk_s(station_id) + self.headway_s(
            boarding_line, band) / 2

    def is_terminus(self, station_id: str, line: str) -> bool:
        order = self.lines[line]["stations"]
        return station_id in (order[0], order[-1])

    def turnback_penalty_s(self, station_id: str, line: str,
                           band: str = "day") -> float:
        """Cost of reversing direction on the same line at a station.

        At a terminus the train itself turns around (or the next one leaves
        from the same platform): expected wait = headway/2. Mid-line you must
        cross to the opposite platform first.
        """
        wait = self.headway_s(line, band) / 2
        if self.is_terminus(station_id, line):
            return wait
        return self.transfer_walk_s(station_id) + wait

    def segment_weight(self, seg: dict) -> float:
        """Approximate in-train time to traverse a segment mid-journey."""
        return seg["run_s"] + seg["dwell_s"]

    def multigraph(self) -> nx.MultiGraph:
        """Collapsed physical-track graph; one edge per distinct segment."""
        g = nx.MultiGraph()
        for sid, s in self.stations.items():
            g.add_node(sid, name=s["name"])
        for seg in self.segments:
            g.add_edge(seg["u"], seg["v"], key=seg["id"],
                       weight=self.segment_weight(seg), seg=seg)
        return g

    def line_expanded_graph(self, band: str = "day") -> nx.Graph:
        """Nodes are (station, line); riding edges + transfer edges.

        Shortest paths here price in the transfers a deadhead ride causes.
        """
        g = nx.Graph()
        for seg in self.segments:
            w = self.segment_weight(seg)
            for line in seg["lines"]:
                g.add_edge((seg["u"], line), (seg["v"], line),
                           weight=w, seg_id=seg["id"])
        for sid, s in self.stations.items():
            lines_here = set(s["lines"])
            for l1 in lines_here:
                for l2 in lines_here:
                    if l1 < l2:
                        if (sid, l1) in g and (sid, l2) in g:
                            w12 = self.transfer_penalty_s(sid, l2, band)
                            w21 = self.transfer_penalty_s(sid, l1, band)
                            g.add_edge((sid, l1), (sid, l2),
                                       weight=min(w12, w21), transfer=True)
        return g
