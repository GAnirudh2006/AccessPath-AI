"""Static YOLOv8 CPU inference. Public detections exclude unsupported classes."""

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import quote
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from .data import ROOT

SHA = "d8b6539ef6994db7c2786bfa820289b1a4bb0eead60d97e18c1b8ca092ec4dad"
NAMES = ("step", "stair", "ramp", "grab_bar")
SIZE = 960


def model_path(settings):
    expected = settings.get("ACCESSPATH_MODEL_SHA256") or SHA
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("Invalid ACCESSPATH_MODEL_SHA256.")
    local = Path(
        settings.get("ACCESSPATH_MODEL_PATH") or ROOT / "models/accesspath_v8s_960.onnx"
    )

    def verified(path):
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == expected

    if local.is_file():
        if not verified(local):
            raise ValueError("Local ONNX checksum mismatch.")
        return local
    url = settings.get("ACCESSPATH_MODEL_URL")
    repo = settings.get("ACCESSPATH_HF_REPO")
    filename = settings.get("ACCESSPATH_HF_FILENAME")
    if not url and repo and filename:
        url = f"https://huggingface.co/{quote(repo)}/resolve/main/{quote(filename)}"
    if not url or not url.startswith("https://"):
        raise ValueError(
            "Configure ACCESSPATH_MODEL_PATH or an HTTPS ACCESSPATH_MODEL_URL."
        )
    cache = Path(tempfile.gettempdir()) / "accesspath-models"
    cache.mkdir(exist_ok=True)
    target = cache / (expected + ".onnx")
    if target.is_file() and verified(target):
        return target
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as out:
        tmp = Path(out.name)
    try:
        with urllib.request.urlopen(url, timeout=35) as response, tmp.open("wb") as out:
            if not response.url.startswith("https://"):
                raise ValueError("Model download requires HTTPS.")
            while block := response.read(1024**2):
                if out.tell() + len(block) > 128 * 1024**2:
                    raise ValueError("Unexpected model size.")
                out.write(block)
        if not verified(tmp):
            raise ValueError("Downloaded ONNX checksum mismatch.")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def photo(source):
    from .geo import gps

    with Image.open(source, formats=["JPEG", "PNG"]) as image:
        if image.width * image.height > 65000000:
            raise ValueError("Please resize to under 65 megapixels.")
        location = gps(image)
        image.draft("RGB", (2048, 2048))
        image.thumbnail((2560, 2560))
        return ImageOps.exif_transpose(image).convert("RGB"), location


def letterbox(image):
    w, h = image.size
    ratio = min(SIZE / w, SIZE / h)
    width, height = max(1, round(w * ratio)), max(1, round(h * ratio))
    x, y = (SIZE - width) // 2, (SIZE - height) // 2
    canvas = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
    canvas[y : y + height, x : x + width] = cv2.resize(
        np.asarray(image), (width, height), interpolation=cv2.INTER_LINEAR
    )
    tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32)
    return tensor / 255.0, ratio, x, y


def decode(output, shape, ratio, x, y, conf):
    predictions = output[0].T
    scores = predictions[:, 4:].max(1)
    indices = np.flatnonzero(scores > conf)
    indices = indices[np.argsort(-scores[indices], kind="stable")]
    result = []
    for i in indices:
        cx, cy, w, h = predictions[i, :4]
        k = int(predictions[i, 4:].argmax())
        bounds = [
            float(cx - w / 2),
            float(cy - h / 2),
            float(cx + w / 2),
            float(cy + h / 2),
        ]
        if any(k == j and overlap(bounds, prior) > 0.7 for j, prior, _ in result):
            continue
        result.append((k, bounds, float(scores[i])))
        if len(result) == 300:
            break
    return [
        dict(
            name=NAMES[k],
            confidence=score,
            box=[
                max(0.0, min(shape[i % 2], (v - (x, y)[i % 2]) / ratio))
                for i, v in enumerate(box)
            ],
        )
        for k, box, score in result
    ]


def overlap(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = sum((r[2] - r[0]) * (r[3] - r[1]) for r in (a, b)) - width * height
    return width * height / union if union > 0 else 0.0


class Detector:
    def __init__(self, path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(
            str(path), opts, providers=["CPUExecutionProvider"]
        )
        self.input = self.session.get_inputs()[0]
        if self.input.shape != [1, 3, SIZE, SIZE] or self.session.get_outputs()[
            0
        ].shape != [1, 8, 18900]:
            raise ValueError("Expected a static 960px four-class YOLOv8 export.")

    def raw(self, image, conf=0.25):
        tensor, ratio, x, y = letterbox(image)
        output = self.session.run(None, {self.input.name: tensor})[0]
        return decode(output, image.size, ratio, x, y, conf)

    def detect(self, image, conf=0.25):
        start = perf_counter()
        hits = [b for b in self.raw(image, conf) if b["name"] != "ramp"]
        return hits, (perf_counter() - start) * 1000


def annotate(image, hits):
    result = image.copy()
    draw = ImageDraw.Draw(result)
    size = max(14, image.width // 48)
    font = ImageFont.load_default(size=size)
    for i, hit in enumerate(hits, 1):
        color = "#007768" if hit["name"] == "grab_bar" else "#b43d16"
        x, y, right, bottom = hit["box"]
        draw.rectangle((x, y, right, bottom), outline=color, width=max(3, size // 6))
        text = f"{i} {hit['name']} {hit['confidence']:.0%}"
        x = max(0, min(x, image.width - draw.textlength(text, font=font) - 10))
        y = max(0, y - size - 10)
        draw.rectangle(
            (x, y, x + draw.textlength(text, font=font) + 10, y + size + 9), fill=color
        )
        draw.text((x + 4, y + 2), text, font=font, fill="white")
    return result
