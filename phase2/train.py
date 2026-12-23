"""Two validation-only YOLOv8s experiments. The packaged data contains only capped training and validation examples."""

import argparse
from contextlib import nullcontext
from zipfile import ZipFile
import hashlib
import json
import os
from pathlib import Path
import time

import yaml
from diagnostics import NAMES, area, match, labels

HERE = Path(__file__).resolve().parent
BASE = json.loads((HERE / "baseline.json").read_text())
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
STAGES = {"seed42": (42, 960), "size_s_cap15_1280": (1729, 1280)}
SUPPORTED = ("step", "stair", "grab_bar")
WEIGHT = HERE / "yolov8s.pt"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def prepare(root, raw):
    source = HERE / "data"
    data = root / "data"
    data.mkdir(exist_ok=True, parents=True)
    if digest(WEIGHT) != BASE["contract"]["initial_sha256"]:
        raise ValueError("Pretrained YOLOv8s hash mismatch")
    index = json.loads((source / "index.json").read_text())
    for split, file, expected in [
        ("train", "cap15.txt", 2796),
        ("val", "val.txt", 831),
    ]:
        names = (source / file).read_text().splitlines()
        if len(set(names)) != expected or len(names) != expected:
            raise ValueError("Unexpected split size")
        if (
            split == "train"
            and digest(source / file) != BASE["contract"]["train_list_sha256"]
        ):
            raise ValueError("Training list differs from Phase 1")
        if split == "val":
            frozen = (HERE.parent / "phase0/evidence/val.txt").read_text().splitlines()
            if names != ["./images/val/" + Path(x).name for x in frozen]:
                raise ValueError("Validation split mismatch")
        for kind in ("images", "labels"):
            (data / kind / split).mkdir(parents=True, exist_ok=True)
        for name in names:
            if (
                name != f"./images/{split}/{Path(name).stem}.jpg"
                or not Path(name).stem.isdigit()
            ):
                raise ValueError(name)
            for relative in [
                name,
                name.replace("/images/", "/labels/").replace(".jpg", ".txt"),
            ]:
                dest = data / relative
                if dest.exists() and digest(dest) == index[relative]:
                    continue
                if relative.endswith(".txt"):
                    content = index["labels"][relative].encode()
                elif (source / relative).exists():
                    content = (source / relative).read_bytes()
                else:
                    member = "images/" + Path(relative).name
                    content = (
                        raw.read(member)
                        if isinstance(raw, ZipFile)
                        else (raw / member).read_bytes()
                    )
                if hashlib.sha256(content).hexdigest() != index[relative]:
                    raise ValueError(relative)
                dest.write_bytes(content)
        (data / file).write_bytes((source / file).read_bytes())
    spec = {"path": str(data), "train": "cap15.txt", "val": "val.txt", "names": NAMES}
    (data / "cap15.yaml").write_text(yaml.safe_dump(spec))
    truth = labels(data, "val")
    if sum(map(len, truth.values())) != 895:
        raise ValueError("Unexpected validation support")
    return truth


def config(root, stage):
    seed, size = STAGES[stage]
    return {
        **BASE["contract"]["config"],
        "seed": seed,
        "imgsz": size,
        "name": stage,
        "data": str(root / "data/cap15.yaml"),
        "project": str(root / "fits"),
    }


def fit(root, stage, options, minutes, yolo):
    weights = root / "fits" / stage / "weights"
    last = weights / "last.pt"
    progress = root / f"{stage}-progress.json"
    if progress.exists():
        record = json.loads(progress.read_text())
        if record["epoch"] == 30:
            if record["updates"] != 20970 or not (weights / "best.pt").exists():
                raise ValueError("Incomplete final checkpoint")
            return True
        if not last.exists() or digest(last) != record["last_sha256"]:
            raise ValueError("Restore the matching last.pt and progress file")
    elif last.exists():
        raise ValueError("Missing progress record for last.pt")
    model = yolo(str(last if last.exists() else WEIGHT))
    started = time.monotonic()

    def check(trainer):
        for key in (
            "batch",
            "imgsz",
            "epochs",
            "seed",
            "name",
            "data",
            "optimizer",
            "nbs",
        ):
            if getattr(trainer.args, key) != options[key]:
                raise RuntimeError("Unexpected setting: " + key)
        if trainer.batch_size != 4 or len(trainer.train_loader) != 699:
            raise RuntimeError("Expected batch 4 and 699 batches per epoch")

    class Pause(Exception):
        pass

    def checkpoint(trainer):
        epoch = trainer.epoch + 1
        updates = int(
            max(
                s["step"].item()
                for s in trainer.optimizer.state.values()
                if "step" in s
            )
        )
        if updates != 699 * epoch:
            raise RuntimeError(f"Unexpected optimizer count {updates}")
        save(
            progress, {"epoch": epoch, "updates": updates, "last_sha256": digest(last)}
        )
        print("AdamW updates", updates, flush=True)
        if minutes and epoch < 30 and time.monotonic() - started >= 60 * minutes:
            raise Pause

    model.add_callback("on_train_start", check)
    model.add_callback("on_model_save", checkpoint)
    try:
        model.train(**({"resume": True} if last.exists() else options))
    except Pause:
        print(
            "Paused after checkpoint. Download phase2-state.zip and restore it to continue."
        )
        return False
    if json.loads(progress.read_text())["updates"] != 20970:
        raise RuntimeError("Incomplete training")
    return True


def small_recall(model, root, truth, size):
    cutoff = PROTOCOL["normalized_area"][0]
    hits = {k: 0 for k in ("step", "stair")}
    support = dict.fromkeys(hits, 0)
    names = list(truth)
    for start in range(0, len(names), 4):
        batch = names[start : start + 4]
        paths = [str(root / "data/images/val" / (i + ".jpg")) for i in batch]
        results = model.predict(
            paths,
            imgsz=size,
            rect=False,
            batch=4,
            device=0,
            conf=0.001,
            iou=0.7,
            save=False,
            verbose=False,
        )
        for name, result in zip(batch, results, strict=True):
            b = result.boxes
            pred = [
                [int(k), p, *xy]
                for k, p, xy in zip(b.cls.tolist(), b.conf.tolist(), b.xyxyn.tolist())
                if p >= 0.25
            ]
            pred.sort(key=lambda box: -box[1])
            gt = truth[name]
            detected = set(match(gt, pred).values())
            for i, box in enumerate(gt):
                label = NAMES[box[0]]
                if label in hits and area(box) <= cutoff:
                    support[label] += 1
                    hits[label] += int(i in detected)
    if support != {"step": 211, "stair": 35}:
        raise ValueError("Small-object support mismatch")
    return {k: hits[k] / support[k] for k in hits}, hits, support


def evaluate(root, stage, truth, options, yolo):
    best = root / "fits" / stage / "weights/best.pt"
    size = options["imgsz"]
    model = yolo(str(best))
    seen = []
    model.add_callback("on_val_end", lambda validator: seen.append(validator.seen))
    metrics = model.val(
        data=options["data"],
        split="val",
        imgsz=size,
        batch=4,
        device=0,
        workers=2,
        conf=0.001,
        iou=0.7,
        plots=True,
        project=str(root / "metrics"),
        name=stage,
        exist_ok=True,
    )
    if seen != [831] or int(metrics.nt_per_class.sum()) != 895:
        raise RuntimeError("Validation counts differ from frozen split")
    box = metrics.box
    per = {
        NAMES[int(k)]: dict(
            zip(
                ("precision", "recall", "AP50", "AP50_95"),
                map(float, box.class_result(i)),
            )
        )
        for i, k in enumerate(box.ap_class_index)
    }
    small, hits, support = small_recall(model, root, truth, size)
    report = dict(
        stage=stage,
        split="val",
        checkpoint_sha256=digest(best),
        images=831,
        instances=895,
        updates=20970,
        conf=0.001,
        iou=0.7,
        mAP50=float(box.map50),
        mAP50_95=float(box.map),
        per_class=per,
        small=small,
        small_hits=hits,
        small_support=support,
    )
    save(root / "metrics" / stage / "metrics.json", report)
    print(json.dumps(report, indent=2))


def score(report):
    return sum(report["per_class"][k]["AP50_95"] for k in SUPPORTED) / 3


def decision(seed42, large):
    base = BASE["validation"]
    threshold = max(0.015, 2 * abs(score(seed42) - score(base)))
    gain = score(large) - score(base)
    checks = {"gain": gain >= threshold}
    for k in ("step", "stair"):
        checks[k + "_recall"] = large["small"][k] > base["small"][k]
        checks[k + "_AP"] = (
            large["per_class"][k]["AP50_95"] >= base["per_class"][k]["AP50_95"] - 0.02
        )
    return dict(
        baseline=score(base),
        seed42=score(seed42),
        size1280=score(large),
        gain=gain,
        required=threshold,
        checks=checks,
        decision="promote 1280 on validation only"
        if all(checks.values())
        else "retain 960; negative finding for 1280",
    )


def run(root, stage, minutes, dry, source):
    import torch
    import ultralytics
    from ultralytics import YOLO

    if ultralytics.__version__ != "8.3.235":
        raise RuntimeError("Install ultralytics==8.3.235")
    with ZipFile(source) if source.is_file() else nullcontext(source) as raw:
        truth = prepare(root, raw)
    options = config(root, stage)
    print(options, flush=True)
    if dry:
        YOLO(str(WEIGHT))
        print(
            "Dry run: 2796 train, 831 val, 895 boxes, 20970 planned updates", flush=True
        )
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU")
    contract = root / f"{stage}-config.json"
    if contract.exists() and json.loads(contract.read_text()) != options:
        raise ValueError("Restored configuration mismatch")
    save(contract, options)
    reports = []
    for tag in STAGES:
        report = root / "metrics" / tag / "metrics.json"
        if tag == stage and not report.exists():
            if not fit(root, stage, options, minutes, YOLO):
                return
            evaluate(root, stage, truth, options, YOLO)
        if report.exists():
            value = json.loads(report.read_text())
            if (
                value["split"] != "val"
                or value["stage"] != tag
                or value["checkpoint_sha256"]
                != digest(root / "fits" / tag / "weights/best.pt")
            ):
                raise ValueError("Restored evaluation mismatch")
            reports.append(value)
    if len(reports) == 2:
        result = decision(*reports)
        save(root / "promotion.json", result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument(
        "--root", type=Path, default=Path("/kaggle/working/accesspath-phase2")
    )
    parser.add_argument("--minutes", type=int, default=240)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_OFFLINE"] = "True"
    (root / "settings").mkdir(exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(root / "settings")
    try:
        run(root, args.stage, args.minutes, args.dry_run, args.source)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            save(
                root / f"{args.stage}-oom.json",
                {"stage": args.stage, "batch": 4, "error": str(exc)},
            )
            print(
                "OOM at batch=4. Run failed. No automatic batch reduction.", flush=True
            )
        raise
