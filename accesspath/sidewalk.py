"""Import a bounded OSM extract without adding links or joining approximate coordinates."""

import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from .data import ROOT, BOUNDS, meters, save

SOURCE = ROOT / "data/sidewalk.json"
URL = "https://api.openstreetmap.org/api/0.6/map?bbox=-77.049,38.902,-77.037,38.911"


def tags(element):
    return {n.get("k"): n.get("v") for n in element.findall("tag")}


def extract(path):
    root = ET.parse(path).getroot()
    nodes = {}
    attrs = {}
    west, south, east, north = BOUNDS
    for n in root.findall("node"):
        lon, lat = float(n.get("lon")), float(n.get("lat"))
        if west <= lon <= east and south <= lat <= north:
            key = n.get("id")
            nodes[key] = [lon, lat]
            attrs[key] = tags(n)
    ways = {}
    streets = {}
    for w in root.findall("way"):
        t = tags(w)
        road = t.get("highway")
        ids = [n.get("ref") for n in w.findall("nd")]
        if road in {"primary", "secondary", "tertiary", "residential"} and t.get(
            "name"
        ):
            for k in ids:
                if k in nodes:
                    streets.setdefault(k, set()).add(t["name"])
        if (
            road not in {"footway", "pedestrian", "steps", "path"}
            or t.get("area") == "yes"
        ):
            continue
        if (
            t.get("access") in ("no", "private")
            or t.get("foot") in ("no", "private")
            or t.get("indoor") == "yes"
        ):
            continue
        allowed = (
            "highway",
            "footway",
            "name",
            "surface",
            "crossing",
            "wheelchair",
            "incline",
            "lit",
            "smoothness",
            "kerb",
        )
        ways[w.get("id")] = {"nodes": ids, "tags": {k: t[k] for k in allowed if k in t}}
    used = {k for w in ways.values() for k in w["nodes"] if k in nodes}
    locations = {k: sorted(v) for k, v in streets.items() if len(v) >= 2}
    names = {}
    for k in sorted(used):
        intersection = min(locations, key=lambda a: meters(nodes[k], nodes[a]))
        names[k] = " / ".join(locations[intersection])
    return dict(
        source=URL,
        bounds=BOUNDS,
        nodes={k: nodes[k] for k in sorted(used)},
        ways=ways,
        names=names,
        kerbs={k: attrs[k]["kerb"] for k in sorted(used) if "kerb" in attrs[k]},
    )


def load():
    src = json.loads(SOURCE.read_text(encoding="utf8"))
    nodes, edges = {}, {}
    for way, w in src["ways"].items():
        t = w["tags"]
        for idx, (a, b) in enumerate(zip(w["nodes"], w["nodes"][1:])):
            if a not in src["nodes"] or b not in src["nodes"]:
                continue
            points = [src["nodes"][a], src["nodes"][b]]
            length = meters(*points)
            if length <= 0:
                continue
            nodes[a], nodes[b] = points
            key = f"{way}-{idx}"
            kerbs = [src["kerbs"][n] for n in (a, b) if n in src["kerbs"]]
            if "kerb" in t:
                kerbs.append(t["kerb"])
            edges[key] = dict(
                id=key,
                a=a,
                b=b,
                osm=way,
                meters=length,
                points=points,
                way=t.get("footway", t["highway"]),
                tags=t,
                kerbs=kerbs,
                grade=None,
                evidence=[],
            )
    return dict(
        nodes=nodes,
        edges=edges,
        bounds=src["bounds"],
        names=src["names"],
        source=src["source"],
        snapshot="2026-12-23",
        default=src["default"],
    )


if __name__ == "__main__":
    import sys

    src = extract(Path(sys.argv[1]))
    src["default"] = []
    save(src, SOURCE)
    graph = load()
    from .routing import Planner

    planner = Planner(graph)
    group = max(planner.components(), key=len)
    src["default"] = [
        min(group, key=lambda k: meters(graph["nodes"][k], point))
        for point in [(-77.0476, 38.9047), (-77.0415, 38.9091)]
    ]
    save(src, SOURCE)
    print(
        len(graph["nodes"]),
        len(graph["edges"]),
        Counter(e["way"] for e in graph["edges"].values()),
    )
    print(sorted(map(len, planner.components()), reverse=True), src["default"])
