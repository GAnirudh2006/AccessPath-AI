"""Compare matched detections on annotated validation review photos only."""

import hashlib
import json
import os
from PIL import Image
from .data import ROOT
from .detector import Detector, model_path, overlap
from .export import CHECKPOINT


def sample(name):
    with Image.open(ROOT / "phase2/review" / f"{name}.jpg") as image:
        return image.crop((0, 84, image.width, image.height)).convert("RGB")


def compare():
    os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".local")
    os.environ["YOLO_OFFLINE"] = "True"
    from ultralytics import YOLO
    import torch

    torch.set_num_threads(3)
    pt = ROOT / "models/size_s_cap15_best.pt"
    assert hashlib.sha256(pt.read_bytes()).hexdigest() == CHECKPOINT
    original = YOLO(str(pt))
    detector = Detector(model_path({}))
    rows = []
    for name in [
        "000000453",
        "000039299",
        "000091520",
        "000130855",
        "000013859",
        "000037409",
        "000125132",
        "000007452",
    ]:
        image = sample(name)
        prediction = original.predict(
            image,
            conf=0.25,
            iou=0.7,
            device="cpu",
            imgsz=960,
            rect=False,
            verbose=False,
            save=False,
        )[0]
        raw = detector.raw(image)
        pending = raw.copy()
        ious = []
        deltas = []
        for *coords, p, k in prediction.boxes.data.tolist():
            candidates = [r for r in pending if r["name"] == original.names[int(k)]]
            if not candidates:
                continue
            hit = max(candidates, key=lambda r: overlap(coords, r["box"]))
            iou = overlap(coords, hit["box"])
            if iou >= 0.5:
                pending.remove(hit)
                ious.append(iou)
                deltas.append(abs(p - hit["confidence"]))
        public, _ = detector.detect(image)
        assert all(r["name"] != "ramp" for r in public)
        row = dict(
            photo=name,
            torch=len(prediction.boxes),
            onnx=len(raw),
            matched=len(ious),
            min_iou=min(ious, default=None),
            max_delta=max(deltas, default=None),
            classes=[r["name"] for r in raw],
            public=len(public),
        )
        print(row, flush=True)
        rows.append(row)
    return rows


if __name__ == "__main__":
    (ROOT / "reports/parity.json").write_text(json.dumps(compare(), indent=2))
