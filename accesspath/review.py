"""Attach a human-verified photo barrier to a chosen segment in a new map file."""

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

from .data import DEFAULT, save


def attach(graph, segment, detection, index, captured, side, photo_id):
    if segment not in graph["edges"]:
        raise ValueError("Unknown segment.")
    if not 0 <= index < len(detection):
        raise ValueError("Choose a valid detection index.")
    if side not in {"left", "right", "unknown"}:
        raise ValueError("Invalid side.")
    if date.fromisoformat(captured) > date.today():
        raise ValueError("Capture date is in the future.")
    hit = detection[index]
    if hit["name"] not in {"stair", "step"}:
        raise ValueError(
            "Only visually verified steps and stairs can add this barrier."
        )
    if not photo_id.strip():
        raise ValueError("Provide a photo source ID.")
    key = (
        "review-"
        + hashlib.sha256(f"{photo_id}|{index}|{segment}".encode()).hexdigest()[:16]
    )
    evidence = graph["edges"][segment]["evidence"]
    if not any(e["id"] == key for e in evidence):
        evidence.append(
            dict(
                id=key,
                kind="Steps",
                date=captured,
                side=side,
                confirmed=True,
                severity=None,
                source="Human-reviewed photo " + photo_id,
                confidence=hit["confidence"],
                box=hit["box"],
            )
        )
    return key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("detections", type=Path)
    p.add_argument("--map", type=Path, default=DEFAULT)
    for name in ("segment", "date", "photo-id"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--side", choices=["left", "right", "unknown"], default="unknown")
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--verified-location-and-barrier", action="store_true", required=True
    )
    a = p.parse_args()
    if a.output.resolve() == a.map.resolve():
        p.error("Choose a separate output map.")
    graph = json.loads(a.map.read_text(encoding="utf8"))
    hits = json.loads(a.detections.read_text(encoding="utf8"))
    print(attach(graph, a.segment, hits, a.index, a.date, a.side, a.photo_id))
    save(graph, a.output)


if __name__ == "__main__":
    main()
