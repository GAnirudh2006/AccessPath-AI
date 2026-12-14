"""Build a compact neighborhood graph from Project Sidewalk v3 GeoJSON."""

import argparse
import json
import math
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "data" / "dc.json"
BOUNDS = (-77.049, 38.902, -77.037, 38.911)
API = "https://sidewalk-dc.cs.washington.edu/v3/api/"
WAY_TYPES = {
    "tertiary",
    "secondary",
    "primary",
    "residential",
    "unclassified",
    "living_street",
    "pedestrian",
    "service",
    "footway",
    "path",
    "steps",
    "crossing",
}
TYPES = {"NoCurbRamp", "CurbRamp", "NoSidewalk", "Obstacle", "SurfaceProblem"}


def meters(a, b):
    lon, lat = map(math.radians, a)
    x, y = map(math.radians, b)
    h = (
        math.sin((y - lat) / 2) ** 2
        + math.cos(lat) * math.cos(y) * math.sin((x - lon) / 2) ** 2
    )
    return 12742000 * math.asin(min(1, math.sqrt(h)))


def download(endpoint, bounds):
    url = (
        API
        + endpoint
        + "?"
        + urllib.parse.urlencode(
            {"bbox": ",".join(map(str, bounds)), "filetype": "geojson"}
        )
    )
    with urllib.request.urlopen(url, timeout=90) as response:
        return json.load(response)


def build(streets, labels, bounds=BOUNDS):
    west, south, east, north = bounds
    nodes, edges = {}, {}

    def node(point):
        key = f"{point[0]:.7f},{point[1]:.7f}"
        nodes[key] = point
        return key

    for feature in streets["features"]:
        props = feature["properties"]
        points = feature["geometry"]["coordinates"]
        if feature["geometry"]["type"] != "LineString" or len(points) < 2:
            continue
        if props["way_type"] not in WAY_TYPES or props.get("status") != "open":
            continue
        if not all(west <= x <= east and south <= y <= north for x, y in points):
            continue
        length = sum(meters(a, b) for a, b in zip(points, points[1:]))
        if length <= 0 or points[0] == points[-1]:
            continue
        key = str(props["street_edge_id"])
        edges[key] = dict(
            id=key,
            a=node(points[0]),
            b=node(points[-1]),
            points=points,
            meters=length,
            way=props["way_type"],
            osm=props.get("osm_way_id"),
            grade=props.get("max_grade"),
            grade_source=props.get("dem_source"),
            evidence=[],
        )
    seen = set()
    for f in labels["features"]:
        p = f["properties"]
        edge = edges.get(str(p["street_edge_id"]))
        k = p["label_type"]
        if (
            not edge
            or k not in TYPES
            or p.get("correct") is False
            or p["label_id"] in seen
        ):
            continue
        seen.add(p["label_id"])
        edge["evidence"].append(
            dict(
                id=str(p["label_id"]),
                kind=k,
                severity=p.get("severity"),
                date=(p.get("image_capture_date") or "")[:10],
                side=p.get("street_side") or "unknown",
                confirmed=p.get("correct") is True,
                source="Project Sidewalk",
                point=f["geometry"]["coordinates"],
            )
        )
    if not edges:
        raise ValueError("No usable street segments in this area.")
    return dict(
        city="Washington, DC · Golden Triangle and surroundings",
        bounds=bounds,
        nodes=nodes,
        edges=edges,
        snapshot=str(date.today()),
        source=API,
        default=[],
    )


def save(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf8"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--streets", type=Path)
    p.add_argument("--labels", type=Path)
    p.add_argument("--output", type=Path, default=DEFAULT)
    args = p.parse_args()

    def read(path, endpoint):
        return (
            json.loads(path.read_text(encoding="utf8"))
            if path
            else download(endpoint, BOUNDS)
        )

    graph = build(read(args.streets, "streets"), read(args.labels, "rawLabels"))
    from .routing import choose_example

    graph["default"] = choose_example(graph)
    save(graph, args.output)
    print(
        f"Saved {len(graph['nodes'])} intersections and {len(graph['edges'])} segments."
    )


if __name__ == "__main__":
    main()
