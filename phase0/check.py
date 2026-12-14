"""Recheck released tables and optionally compare a second run."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(out, reference=None):
    meta = json.loads((out / "summary.json").read_text())
    ids = read(out / "frozen_split.csv")
    images = read(out / "images.csv")
    assert len(ids) == meta["images"] == len(images)
    splits = {r["image"]: r["split"] for r in ids}
    assert len(splits) == len(ids)
    for field in ("group", "block", "sha256"):
        assigned = {}
        for r in ids:
            assert assigned.setdefault(r[field], r["split"]) == r["split"], field
    assert sha(out / "frozen_split.csv") == meta["split_sha256"]
    counts = Counter(splits.values())
    assert counts["test"] == counts["val"] == round(0.15 * len(ids))
    hashes = {r["image"]: int(r["phash"], 16) for r in images}
    train = [(v, hashes[v]) for v in splits if splits[v] == "train"]
    nn = read(out / "test_nearest_train.csv")
    assert {r["test"] for r in nn} == {k for k in splits if splits[k] == "test"}
    for row in nn:
        h = hashes[row["test"]]
        minimum = min((h ^ v).bit_count() for _, v in train)
        assert minimum == int(row["hamming"]) and minimum > meta["hamming_threshold"]
        assert splits[row["nearest_train"]] == "train"
        assert (h ^ hashes[row["nearest_train"]]).bit_count() == minimum
    for r in read(out / "near_duplicate_links.csv"):
        assert splits[r["a"]] == splits[r["b"]]
    if reference:
        for path in sorted(out.glob("*.csv")):
            assert sha(path) == sha(reference / path.name), path.name
    print(
        "PASS: verified unique image assignments, group and block integrity, exact quotas, frozen SHA-256, duplicate links, and all",
        len(nn),
        "test nearest-neighbour distances.",
    )
    if reference:
        print("PASS: CSV checksums identical to reference.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--reference", type=Path)
    a = p.parse_args()
    check(a.output, a.reference)
