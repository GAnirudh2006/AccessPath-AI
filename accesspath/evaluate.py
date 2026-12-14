"""Evaluate route policies on seeded endpoint pairs. All outcomes use map proxies."""

import argparse
import json
import random
from datetime import date
from pathlib import Path
from statistics import median

from .data import DEFAULT, save
from .routing import MODES, PROFILES, Planner, assess


def evaluate(g, n=120):
    planner = Planner(g)
    today = date.fromisoformat(g["snapshot"])
    nodes = sorted(g["nodes"])
    pairs = random.Random(42).sample(
        [(a, b) for i, a in enumerate(nodes) for b in nodes[i + 1 :]],
        min(n, len(nodes) * (len(nodes) - 1) // 2),
    )
    totals = {}
    for name, profile in PROFILES.items():
        metrics = {
            k: dict(
                found=0, changed=0, profile_exclusions=0, flagged_segments=0, detours=[]
            )
            for k in MODES
        }
        mismatch = 0
        checks = {k: assess(e, profile, today) for k, e in g["edges"].items()}
        for a, b in pairs:
            base = None
            for mode in MODES:
                args = dict(today=today, assessments=checks)
                route = planner.route(a, b, profile, mode, **args)
                other = planner.route(a, b, profile, mode, algorithm="dijkstra", **args)
                if (route is None) != (other is None) or (
                    route and abs(route["cost"] - other["cost"]) > 0.002
                ):
                    mismatch += 1
                if route is None:
                    continue
                if mode == "distance":
                    base = route
                v = metrics[mode]
                v["found"] += 1
                v["changed"] += route["ids"] != base["ids"]
                v["profile_exclusions"] += route["excluded_on_profile"]
                v["flagged_segments"] += route["flagged"]
                v["detours"].append(route["meters"] / base["meters"])
        for v in metrics.values():
            ratios = v.pop("detours")
            v["median_distance_ratio"] = round(median(ratios), 3) if ratios else None
            v["no_route"] = len(pairs) - v["found"]
        totals[name] = dict(methods=metrics, astar_dijkstra_disagreements=mismatch)
    sample = planner.compare(*g["default"], PROFILES["Manual wheelchair"], today=today)
    return dict(
        seed=42,
        as_of=str(today),
        endpoint_pairs=len(pairs),
        profiles=totals,
        example=sample,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map", type=Path, default=DEFAULT)
    p.add_argument("--output", type=Path, default=Path("reports/routing.json"))
    a = p.parse_args()
    report = evaluate(json.loads(a.map.read_text(encoding="utf8")))
    save(report, a.output)
    print(json.dumps(report["profiles"], indent=2))
