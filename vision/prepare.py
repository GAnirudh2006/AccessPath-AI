"""Convert Wheelmap CVAT annotations into a group-disjoint YOLO dataset."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from PIL import Image

CLASSES = ("step", "stair", "ramp", "grab_bar")


def prepare(source, out, partial=False):
    xml = next(source.rglob("wm_annotations.xml"), None)
    if not xml:
        raise ValueError("Extract wm_annotations.xml and the images directory first.")
    available = {p.name: p for p in source.rglob("*.jpg")}
    if not available:
        raise ValueError("No JPEG images found.")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose a new output directory.")
    records = []
    counts = {k: Counter() for k in ("train", "val", "test")}
    seen = {}
    for im in ET.parse(xml).findall("image"):
        name = Path(im.get("name")).name
        if name not in available:
            if partial:
                continue
            raise ValueError(
                f"Missing image {name}. Use --partial for a deliberate subset."
            )
        group = im.get("task_id")
        if group not in {"7", "8", "9", "10", "11", "12"}:
            raise ValueError(f"Unexpected task group {group}")
        split = {"11": "val", "12": "test"}.get(group, "train")
        fingerprint = hashlib.sha256(available[name].read_bytes()).hexdigest()
        if fingerprint in seen:
            continue
        seen[fingerprint] = split
        with Image.open(available[name]) as image:
            w, h = image.size
            if (w, h) != (int(im.get("width")), int(im.get("height"))):
                raise ValueError(f"Dimension mismatch for {name}")
            image.thumbnail((512, 512))
            dest = out / "images" / split / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            image.convert("RGB").save(dest, quality=87)
        lines = []
        for box in im.findall("box"):
            kind = box.get("label")
            x, y, X, Y = (float(box.get(k)) for k in ("xtl", "ytl", "xbr", "ybr"))
            x, X = max(0, x), min(w, X)
            y, Y = max(0, y), min(h, Y)
            if X <= x or Y <= y:
                continue
            lines.append(
                f"{CLASSES.index(kind)} {(x + X) / (2 * w):.8f} {(y + Y) / (2 * h):.8f} {(X - x) / w:.8f} {(Y - y) / h:.8f}"
            )
            counts[split][kind] += 1
        label = out / "labels" / split / (Path(name).stem + ".txt")
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("\n".join(lines), encoding="utf8")
        records.append(
            dict(image=name, task=group, split=split, source_sha256=fingerprint)
        )
    if {r["split"] for r in records} != set(counts):
        raise ValueError("Missing one or more split groups.")
    (out / "manifest.json").write_text(
        json.dumps(dict(images=records, boxes=counts), indent=2), encoding="utf8"
    )
    print({k: dict(v) for k, v in counts.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    prepare(a.source, a.output, a.partial)
