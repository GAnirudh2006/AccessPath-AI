"""Validation-only diagnostics. Run with --state PATH --data PREPARED_DATA."""

import argparse
import csv
import hashlib
import json
import os
import random
import tempfile
import zipfile
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
SEED = 1729
SHA = "38090ccf823dc948119c367015b53235d21e0d4c08aa8ae1b8ee8251fadb82b3"
LISTS = {
    "train": "d26b7085159cc975c638df7c8f7fe5013220f53b8f7fcc9c09df09a157c472a0",
    "val": "e9432c21e03e6ccab8ee62a7eee434509fd7cb5044b3515d97e5b745a5a2f768",
}
NAMES = ["step", "stair", "ramp", "grab_bar"]
TAGS = (
    "too_small",
    "occluded_or_truncated",
    "unlabeled_gt",
    "class_confusion",
    "true_model_failure",
)


def labels(data, split):
    manifest = (OUT.parent / "phase0/evidence" / (split + ".txt")).read_text()
    if hashlib.sha256(manifest.encode()).hexdigest() != LISTS[split]:
        raise ValueError("Unexpected frozen manifest: " + split)
    result = {}
    for line in manifest.splitlines():
        name = Path(line).stem
        boxes = []
        for row in (data / "labels" / split / (name + ".txt")).read_text().splitlines():
            k, x, y, w, h = map(float, row.split())
            boxes.append([int(k), 1.0, x - w / 2, y - h / 2, x + w / 2, y + h / 2])
        result[name] = boxes
    return result


def area(box):
    return (box[4] - box[2]) * (box[5] - box[3])


def freeze(data):
    train = labels(data, "train")
    areas = [area(b) for boxes in train.values() for b in boxes]
    cuts = np.quantile(areas, [1 / 3, 2 / 3]).tolist()
    record = {
        "train_images": len(train),
        "train_boxes": len(areas),
        "normalized_area": cuts,
        "seed": SEED,
        "nms_iou": 0.7,
        "match_iou": 0.5,
        "review_conf": 0.25,
        "checkpoint": SHA,
    }
    path = OUT / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError("Protocol differs from frozen run")
    if not path.exists():
        path.write_text(json.dumps(record, indent=2))
    print(record, flush=True)
    return cuts


def infer(args, names):
    os.environ["YOLO_OFFLINE"] = "True"
    os.environ["YOLO_CONFIG_DIR"] = tempfile.gettempdir()
    import torch
    import ultralytics
    from ultralytics import YOLO

    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    print(torch.__version__, ultralytics.__version__, flush=True)
    with zipfile.ZipFile(args.state) as archive:
        raw = archive.read("fits/size_s_cap15/weights/best.pt")
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Wrong checkpoint")
    cache = OUT / "predictions.jsonl"
    with tempfile.TemporaryDirectory() as temp:
        weight = Path(temp) / "best.pt"
        weight.write_bytes(raw)
        model = YOLO(str(weight))
        assert [model.names[i] for i in range(4)] == NAMES
        with cache.with_suffix(".tmp").open("w") as f:
            for start in range(0, len(names), 4):
                batch = names[start : start + 4]
                paths = [str(args.data / "images/val" / (n + ".jpg")) for n in batch]
                results = model.predict(
                    paths,
                    imgsz=960,
                    rect=False,
                    device="cpu",
                    batch=4,
                    conf=0.001,
                    iou=0.7,
                    verbose=False,
                    save=False,
                )
                for name, result in zip(batch, results, strict=True):
                    b = result.boxes
                    boxes = sorted(
                        [
                            [int(k), score, *xy]
                            for k, score, xy in zip(
                                b.cls.tolist(), b.conf.tolist(), b.xyxyn.tolist()
                            )
                        ],
                        key=lambda item: -item[1],
                    )
                    print(json.dumps([name, boxes]), file=f)
                if start % 40 == 0:
                    print(start + len(batch), "of", len(names), flush=True)
                    f.flush()
    cache.with_suffix(".tmp").replace(cache)


def iou(a, b):
    overlap = max(0, min(a[4], b[4]) - max(a[2], b[2])) * max(
        0, min(a[5], b[5]) - max(a[3], b[3])
    )
    return overlap / (area(a) + area(b) - overlap) if overlap else 0.0


def match(gt, predictions, same=True):
    """Greedy one-to-one matching in descending score order."""
    available = set(range(len(gt)))
    pairs = {}
    for j, box in enumerate(predictions):
        candidates = [
            (iou(box, gt[i]), -i) for i in available if (box[0] == gt[i][0]) == same
        ]
        overlap, index = max(candidates, default=(0, 0))
        if overlap >= 0.5:
            pairs[j] = -index
            available.remove(-index)
    return pairs


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def analyze(data, truth, pred, cuts):
    sweep, sizes = [], []
    candidates = {
        key: []
        for key in [
            "background_fp",
            "missed_step",
            "missed_grab_bar",
            "confusion",
            "ramp",
        ]
    }
    for tick in range(1, 13):
        threshold = tick / 20
        counts = np.zeros((4, 3), dtype=int)
        support = np.zeros((4, 3), dtype=int)
        hits = np.zeros_like(support)
        for name, gt in truth.items():
            boxes = [b for b in pred[name] if b[1] >= threshold]
            pairs = match(gt, boxes)
            for i, target in enumerate(gt):
                k = target[0]
                size = int(np.searchsorted(cuts, area(target)))
                support[k, size] += 1
                if i in pairs.values():
                    hits[k, size] += 1
                    counts[k, 0] += 1
                else:
                    counts[k, 2] += 1
            for j, box in enumerate(boxes):
                if j not in pairs:
                    counts[box[0], 1] += 1
            if tick == 5:
                collect(candidates, name, gt, boxes, pairs, pred[name])
        for k in (0, 1, 3, 2):
            tp, fp, fn = map(int, counts[k])
            precision = tp / (tp + fp) if tp + fp else None
            recall = tp / (tp + fn)
            sweep.append(
                [
                    NAMES[k],
                    f"{threshold:.2f}",
                    precision,
                    recall,
                    2 * tp / (2 * tp + fp + fn),
                    tp,
                    fp,
                    fn,
                ]
            )
            for group, n, hit in zip(["small", "medium", "large"], support[k], hits[k]):
                sizes.append(
                    [
                        NAMES[k],
                        f"{threshold:.2f}",
                        group,
                        hit,
                        n,
                        hit / n if n else None,
                    ]
                )
    write_csv(
        OUT / "sweep.csv", ["class", "conf", "P", "R", "F1", "TP", "FP", "FN"], sweep
    )
    write_csv(
        OUT / "size_recall.csv",
        ["class", "conf", "size", "TP", "instances", "recall"],
        sizes,
    )
    summary(sweep, sizes)
    review(data, candidates)


def summary(sweep, sizes):
    lines = [
        "# Phase 2 validation diagnostics",
        "",
        (
            "831 images and 895 annotated boxes. Bold rows mark the requested confidence ranges. "
            "A dash indicates undefined precision (zero predictions) or recall (zero instances)."
        ),
        "",
        "| Class | Confidence | Precision | Recall | F1 | TP | FP | FN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("step", "stair", "grab_bar", "ramp"):
        for kind, conf, p, r, f1, tp, fp, fn in sweep:
            if kind != name:
                continue
            highlight = (
                float(conf) <= 0.15 if name == "ramp" else 0.20 <= float(conf) <= 0.30
            )
            cells = [
                name,
                conf,
                "-" if p is None else f"{p:.4f}",
                f"{r:.4f}",
                f"{f1:.4f}",
                str(tp),
                str(fp),
                str(fn),
            ]
            if highlight:
                cells = [f"**{v}**" for v in cells]
            lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "## Recall by training box-area tertile at confidence 0.25",
            "",
            "| Class | Size | TP | Instances | Recall |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for name, conf, group, hit, n, recall in sizes:
        if conf == "0.25":
            rate = "-" if recall is None else f"{recall:.4f}"
            lines.append(f"| {name} | {group} | {hit} | {n} | {rate} |")
    (OUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def collect(pool, name, gt, boxes, pairs, raw):
    missed = [b for i, b in enumerate(gt) if i not in pairs.values()]
    extra = [b for j, b in enumerate(boxes) if j not in pairs]
    wrong = match(missed, extra, same=False)
    for j, box in enumerate(extra):
        if j in wrong:
            target = missed[wrong[j]]
            if {box[0], target[0]} == {0, 1}:
                pool["confusion"].append((name, target, box))
        elif box[0] == 0 and all(iou(box, g) < 0.1 for g in gt):
            pool["background_fp"].append((name, None, box))
    for i, target in enumerate(missed):
        if target[0] == 2:
            low = next(
                (p for p in raw if p[0] == 2 and p[1] < 0.25 and iou(p, target) >= 0.5),
                None,
            )
            pool["ramp"].append((name, target, low))
        elif i not in wrong.values() and target[0] in (0, 3):
            pool["missed_" + NAMES[target[0]]].append((name, target, None))


def review(data, pool):
    from PIL import Image, ImageDraw, ImageFont

    rng = random.Random(SEED)
    for group in pool.values():
        rng.shuffle(group)
    pool["background_fp"].sort(key=lambda x: -x[2][1])
    pool["ramp"].sort(key=lambda x: x[2] is None)
    print("Eligible instances", {k: len(v) for k, v in pool.items()})
    chosen = []
    used = set()
    for key, limit in [
        ("confusion", 5),
        ("ramp", 5),
        ("background_fp", 10),
        ("missed_step", 10),
        ("missed_grab_bar", 5),
    ]:
        count = 0
        for name, target, box in pool[key]:
            if name in used:
                continue
            used.add(name)
            chosen.append((name, key, target, box))
            count += 1
            if count == limit:
                break
        print(key, count, "of", limit)
    directory = OUT / "review"
    directory.mkdir(exist_ok=True)
    rows = []
    font = ImageFont.load_default(size=22)
    for name, key, target, box in chosen:
        with Image.open(data / "images/val" / (name + ".jpg")) as source:
            image = source.convert("RGB")
        image.thumbnail((1500, 1500))
        canvas = Image.new("RGB", (max(image.width, 760), image.height + 84), "#111827")
        canvas.paste(image, (0, 84))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 6), name + "   " + key, fill="white", font=font)
        for b, label, color, x in [
            (target, "GT", "#31f5ae", 12),
            (box, "Prediction", "#ff9955", 290),
        ]:
            if b is None:
                continue
            title = label + " " + NAMES[b[0]]
            if label == "Prediction":
                title += f" {b[1]:.4f}"
            draw.text((x, 43), title, fill=color, font=font)
            coords = [
                v * image.width if i % 2 == 0 else v * image.height + 84
                for i, v in enumerate(b[2:])
            ]
            draw.rectangle(coords, outline=color, width=4 if label == "GT" else 2)
        canvas.save(directory / (name + ".jpg"), quality=92)
        kind = key
        if key == "confusion":
            kind = NAMES[target[0]] + "_as_" + NAMES[box[0]]
        if key == "ramp":
            kind = "low_conf_ramp" if box else "missed_ramp"
        rows.append(
            [
                name,
                NAMES[(target or box)[0]],
                kind,
                f"{box[1]:.6f}" if box else "",
                "",
                "",
            ]
        )
    path = OUT / "error_review.csv"
    header = ["image_id", "class", "error_type", "conf", "tag", "notes"]
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as f:
            previous = list(csv.reader(f))
        if previous[0] != header or [r[:4] for r in previous[1:]] != [
            r[:4] for r in rows
        ]:
            raise ValueError(
                "Review sample differs. Archive existing labels before regenerating."
            )
    else:
        write_csv(path, header, rows)


def validate_tags():
    with (OUT / "error_review.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if row["tag"] and row["tag"] not in TAGS:
            raise ValueError(
                f"Unknown tag for {row['image_id']}. Allowed values: {TAGS}"
            )
    print("Labeled", sum(bool(r["tag"]) for r in rows), "of", len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--check-tags", action="store_true")
    parser.add_argument("--state", type=Path)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    if args.check_tags:
        validate_tags()
        return
    if not args.data or not (args.reuse or args.state):
        parser.error("Provide --data and either --state or --reuse")
    cuts = freeze(args.data)
    truth = labels(args.data, "val")
    assert len(truth) == 831 and sum(map(len, truth.values())) == 895
    if not args.reuse:
        infer(args, list(truth))
    pred = dict(
        json.loads(line)
        for line in (OUT / "predictions.jsonl").read_text().splitlines()
    )
    assert pred.keys() == truth.keys()
    analyze(args.data, truth, pred, cuts)


if __name__ == "__main__":
    main()
