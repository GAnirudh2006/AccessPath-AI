"""Fixed, unconditioned endpoint draw. Report wall times separately from outcomes."""

import json
import random
from datetime import date
from statistics import mean, median
from time import perf_counter

from .data import ROOT, DEFAULT
from .routing import Planner, PROFILES, MODES
from .sidewalk import load


def benchmark(graph):
    planner = Planner(graph)
    nodes = sorted(graph["nodes"])
    groups = planner.components()
    rng = random.Random(1729)
    day = date.fromisoformat(graph["snapshot"])
    profile = PROFILES["Manual wheelchair"]
    pairs = []
    while len(pairs) < 50:
        pair = sorted(rng.sample(nodes, 2))
        if pair not in pairs:
            pairs.append(pair)
    stats = {mode: [] for mode in MODES}
    times = {mode: 0.0 for mode in MODES}
    impacts = []
    for a, b in pairs:
        routes = {}
        for mode in MODES:
            start = perf_counter()
            route = planner.route(a, b, profile, mode, today=day)
            times[mode] += 1000 * (perf_counter() - start)
            routes[mode] = route
            if route:
                stats[mode].append(route["meters"] / routes["distance"]["meters"])
        if routes["barriers"]:
            path = routes["distance"]["ids"]
            key = path[len(path) // 2]
            for kind in ("step", "stair"):
                pinned = Planner(graph, {key: [kind]})
                changed = pinned.route(a, b, profile, "barriers", today=day)
                impacts.append(
                    dict(
                        pair=[a, b],
                        kind=kind,
                        segment=key,
                        changed=changed["ids"] != routes["barriers"]["ids"],
                        initially_on_route=key in routes["barriers"]["ids"],
                        avoided=key not in changed["ids"],
                    )
                )
    return dict(
        nodes=len(nodes),
        edges=len(graph["edges"]),
        components=sorted(map(len, groups), reverse=True),
        largest_share=max(map(len, groups)) / len(nodes),
        pairs=pairs,
        modes={
            mode: dict(
                found=len(v),
                unreachable=50 - len(v),
                mean=mean(v),
                median=median(v),
                maximum=max(v),
                mean_ms=times[mode] / 50,
            )
            for mode, v in stats.items()
        },
        reroutes={
            kind: sum(item["changed"] for item in impacts if item["kind"] == kind)
            for kind in ("step", "stair")
        },
        trials=impacts,
    )


if __name__ == "__main__":
    report = {
        "seed": 1729,
        "sidewalk": benchmark(load()),
        "street": benchmark(json.loads(DEFAULT.read_text(encoding="utf8"))),
    }
    (ROOT / "reports/routing_benchmark.json").write_text(json.dumps(report, indent=2))
    for name in ("sidewalk", "street"):
        print(
            name,
            {k: v for k, v in report[name].items() if k not in ("pairs", "trials")},
        )
