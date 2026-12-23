"""Run from the repository root with the development dependencies."""

import hashlib
import os
from pathlib import Path
from .data import ROOT

CHECKPOINT = "38090ccf823dc948119c367015b53235d21e0d4c08aa8ae1b8ee8251fadb82b3"


def export():
    os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".local")
    os.environ["YOLO_OFFLINE"] = "True"
    os.environ["YOLO_AUTOINSTALL"] = "False"
    from ultralytics import YOLO
    import onnxruntime as ort

    src = ROOT / "models/size_s_cap15_best.pt"
    if hashlib.sha256(src.read_bytes()).hexdigest() != CHECKPOINT:
        raise ValueError("Checkpoint mismatch")
    out = Path(
        YOLO(str(src)).export(
            format="onnx",
            imgsz=960,
            batch=1,
            dynamic=False,
            simplify=True,
            opset=17,
            device="cpu",
        )
    )
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].shape == [1, 3, 960, 960]
    print(session.get_outputs()[0].shape)
    target = src.with_name("accesspath_v8s_960.onnx")
    target.write_bytes(out.read_bytes())
    print(
        hashlib.sha256(target.read_bytes()).hexdigest(),
        target.stat().st_size,
        target.stat().st_size / 2**20,
    )


if __name__ == "__main__":
    export()
