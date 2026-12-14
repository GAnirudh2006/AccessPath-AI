"""Train, evaluate, or predict with the AccessPath barrier detector."""

import argparse
import json
import os
from pathlib import Path

from .prepare import CLASSES


def run(a):
    import torch
    import yaml
    from ultralytics import YOLO

    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    model = YOLO(str(a.weights))
    if a.action == "predict":
        results = model.predict(
            source=str(a.image),
            imgsz=a.size,
            device=a.device,
            conf=a.conf,
            project=str(out),
            name="predictions",
            save=True,
            verbose=False,
        )
        for i, r in enumerate(results):
            (out / f"detections-{i}.json").write_text(
                json.dumps(r.summary(), indent=2), encoding="utf8"
            )
        return
    dataset = a.data.resolve()
    config = out / "dataset.yaml"
    config.write_text(
        yaml.safe_dump(
            dict(
                path=str(dataset),
                train="images/train",
                val="images/val",
                test="images/test",
                names=dict(enumerate(CLASSES)),
            )
        ),
        encoding="utf8",
    )
    if a.action == "train":
        model.train(
            data=str(config),
            epochs=a.epochs,
            seed=17,
            imgsz=a.size,
            batch=a.batch,
            device=a.device,
            workers=0,
            project=str(out),
            name="fit",
            plots=False,
            amp=False,
            optimizer="AdamW",
            lr0=0.001,
            close_mosaic=0,
            mosaic=0.3,
            cache=False,
        )
        model = YOLO(str(model.trainer.best))
    metrics = model.val(
        data=str(config),
        split="test",
        imgsz=a.size,
        batch=a.batch,
        device=a.device,
        project=str(out),
        name="held-out",
        plots=False,
        workers=0,
    )
    box = metrics.box
    per = {}
    for idx, cls in enumerate(box.ap_class_index):
        p, r, ap50, ap = map(float, box.class_result(idx))
        per[CLASSES[int(cls)]] = dict(
            precision=p,
            recall=r,
            F1=2 * p * r / (p + r) if p + r else 0,
            mAP50=ap50,
            mAP50_95=ap,
        )
    report = dict(
        split="test",
        images=len(list((dataset / "images/test").glob("*.jpg"))),
        precision=float(box.mp),
        recall=float(box.mr),
        mAP50=float(box.map50),
        mAP50_95=float(box.map),
        per_class=per,
        absent_classes=sorted(set(CLASSES) - set(per)),
    )
    (out / "detector-metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["train", "evaluate", "predict"])
    p.add_argument("--weights", default="models/barriers.pt")
    p.add_argument("--data", type=Path, default=Path("data/pilot"))
    p.add_argument("--image", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, default=Path("runs/vision"))
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--size", type=int, default=320)
    p.add_argument("--conf", type=float, default=0.25)
    a = p.parse_args()
    if a.action == "predict" and not a.image:
        p.error("--image is required for prediction")
    run(a)


if __name__ == "__main__":
    main()
