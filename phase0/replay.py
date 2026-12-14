"""Reproduce the group/split assignments from the audited per-image table."""

import argparse
import csv
import json
from pathlib import Path

from audit import CLASSES, choose, groups


def main():
    p = argparse.ArgumentParser()
    p.add_argument("evidence", type=Path)
    p.add_argument(
        "--pilot",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data/pilot/manifest.json",
    )
    a = p.parse_args()

    def load(name):
        with (a.evidence / name).open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f))

    rows = load("images.csv")
    for r in rows:
        for k in ["block", *CLASSES]:
            r[k] = int(r[k])
    merged, _, _ = groups(rows)
    pilot = {r["image"] for r in json.loads(a.pilot.read_text())["images"]}
    assigned = choose(rows, merged, pilot)
    actual = {
        r["image"]: (int(r["group"]), r["split"]) for r in load("frozen_split.csv")
    }
    rebuilt = {
        rows[i]["image"]: (k, assigned[k]) for k, ids in merged.items() for i in ids
    }
    assert actual == rebuilt
    print(
        "PASS: rederived",
        len(rows),
        "group/split assignments from images.csv at the frozen seed.",
    )


if __name__ == "__main__":
    main()
