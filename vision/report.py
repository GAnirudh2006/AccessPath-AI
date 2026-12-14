"""Generate an offline image-by-image error analysis for the entire held-out split."""

import base64
import json
from io import BytesIO

from accesspath.data import ROOT
from PIL import Image, ImageDraw
from ultralytics import YOLO

from .prepare import CLASSES


def main():
    dataset = ROOT / "data/pilot"
    model = YOLO(str(ROOT / "models/barriers.pt"))
    score = json.loads((ROOT / "reports/detector.json").read_text(encoding="utf8"))
    cards = []
    for path in sorted((dataset / "images/test").glob("*.jpg")):
        with Image.open(path) as orig:
            image = orig.convert("RGB")
        w, h = image.size
        drawing = ImageDraw.Draw(image)
        truth = []
        predicted = []
        for line in (
            (dataset / "labels/test" / (path.stem + ".txt")).read_text().splitlines()
        ):
            c, cx, cy, bw, bh = map(float, line.split())
            drawing.rectangle(
                (
                    (cx - bw / 2) * w,
                    (cy - bh / 2) * h,
                    (cx + bw / 2) * w,
                    (cy + bh / 2) * h,
                ),
                outline="#61ff89",
                width=3,
            )
            truth.append(CLASSES[int(c)])
        result = model.predict(
            str(path), device="cpu", imgsz=320, conf=0.25, verbose=False
        )[0]
        for hit in result.summary():
            box = hit["box"]
            drawing.rectangle(
                [box[k] for k in ("x1", "y1", "x2", "y2")], outline="#ff9c32", width=3
            )
            predicted.append(f"{hit['name']} {hit['confidence']:.2f}")
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=78)
        encoded = base64.b64encode(buffer.getvalue()).decode()
        gt = ", ".join(truth) or "none"
        pred = ", ".join(predicted) or "none"
        cards.append(
            f'<figure><img loading="lazy" alt="Barrier photo {path.stem}. Annotated: {gt}. Predicted: {pred}." src="data:image/jpeg;base64,{encoded}"><figcaption><b>{path.stem}</b><br>Annotated · {gt}<br>Predicted · {pred}</figcaption></figure>'
        )
    body = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>AccessPath AI · Detector evaluation</title><link rel="stylesheet" href="/ui.css"><style>section.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(260px,100%),1fr));gap:15px}figure{margin:0;background:white;border:1px solid #cbd8ca;border-radius:9px;overflow:hidden}img{width:100%;height:210px;object-fit:contain;background:#26332d}figcaption{padding:12px;line-height:1.5}header a{color:white}</style></head><body>
    <header><div class="brand">AccessPath AI</div><a href="/">Route explorer</a></header><main><h1>Detector evaluation</h1>"""
    body += f"<p>All {score['images']} held-out images · mAP50 {score['mAP50']:.3f} · mAP50–95 {score['mAP50_95']:.3f}.</p>"
    body += "<p>Green boxes show human annotations. Orange boxes show predictions at confidence 0.25. The test images contain steps and stairs. Many annotated barriers were missed.</p><section class='gallery'>"
    body += (
        "".join(cards)
        + "</section><footer>Resized and annotated from Jakob Stolberg, Image Dataset of Accessibility Barriers (2022), CC BY 4.0. <a href='https://doi.org/10.5281/zenodo.6382090'>Dataset and attribution</a></footer></main></body></html>"
    )
    (ROOT / "web/vision.html").write_text(body, encoding="utf8")


if __name__ == "__main__":
    main()
