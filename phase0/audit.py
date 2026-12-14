"""Verify the Zenodo archive, group photos, freeze splits, and measure split leakage."""

import argparse
import csv
import hashlib
import io
import json
import platform
import random
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import PIL
import scipy
from PIL import Image, ImageOps
from scipy.fft import dctn

SEED = 1729
BLOCK = 64
BITS = 64
MAX_DISTANCE = 8
MD5 = "d96051ca1339d1c1afa9ac736eabd058"
CLASSES = ["step", "stair", "ramp", "grab_bar"]
SPLITS = ["train", "val", "test"]


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def quantiles(values):
    return {
        str(q): float(np.percentile(values, q)) for q in (0, 5, 25, 50, 75, 95, 100)
    }


def inspect(path, out):
    archive_md5 = digest(path, "md5")
    print("Archive bytes", path.stat().st_size, "MD5", archive_md5, flush=True)
    if archive_md5 != MD5:
        raise ValueError("Published MD5 mismatch")
    records = []
    boxes = []
    sizes = Counter()
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        assert len(names) == len(set(names))
        root = ET.fromstring(z.read("wm_annotations.xml"))
        imgs = sorted(
            root.findall("image"), key=lambda x: int(Path(x.get("name")).stem)
        )
        assert len(imgs) == len({i.get("name") for i in imgs})
        assert {i.get("name") for i in imgs} == {
            n for n in names if n.lower().endswith(".jpg")
        }
        for i, im in enumerate(imgs):
            name = im.get("name")
            raw = z.read(name)  # verifies member CRC
            count = Counter()
            with Image.open(io.BytesIO(raw)) as photo:
                w, h = photo.size
                assert (w, h) == (int(im.get("width")), int(im.get("height"))), name
                photo.load()
                exif = photo.getexif()
                gps = exif.get_ifd(34853) if 34853 in exif else {}
                gray = (
                    ImageOps.exif_transpose(photo)
                    .convert("L")
                    .resize((32, 32), Image.Resampling.LANCZOS)
                )
                low = dctn(np.asarray(gray, dtype=np.float64), type=2, norm=None)[
                    :8, :8
                ]
                bits = np.packbits((low > np.median(low)).ravel()).tobytes().hex()
            for b in im.findall("box"):
                c = b.get("label")
                assert c in CLASSES, c
                coords = [float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")]
                x, y, X, Y = coords
                boxes.append(
                    dict(
                        image=name,
                        kind=c,
                        xtl=x,
                        ytl=y,
                        xbr=X,
                        ybr=Y,
                        positive_area=X > x and Y > y,
                        in_bounds=0 <= x < X <= w and 0 <= y < Y <= h,
                    )
                )
                count[c] += 1
            records.append(
                dict(
                    image=name,
                    photo_id=int(Path(name).stem),
                    block=int(Path(name).stem) // BLOCK,
                    task=im.get("task_id"),
                    width=w,
                    height=h,
                    bytes=len(raw),
                    sha256=hashlib.sha256(raw).hexdigest(),
                    phash=bits,
                    has_gps=int(bool(gps)),
                    **{c: count[c] for c in CLASSES},
                )
            )
            sizes[w, h] += 1
            if (i + 1) % 500 == 0:
                print("Decoded", i + 1, flush=True)
    table(out / "images.csv", records)
    table(out / "boxes.csv", boxes)
    table(
        out / "dimensions.csv",
        [dict(width=w, height=h, images=n) for (w, h), n in sizes.most_common()],
    )
    return records, boxes


def groups(rows):
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def merge(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)

    for i in range(1, len(rows)):
        if rows[i]["block"] == rows[i - 1]["block"]:
            merge(i, i - 1)
    hashes = [int(r["phash"], 16) for r in rows]
    links = []
    for i, h in enumerate(hashes):
        for j in range(i):
            dist = (h ^ hashes[j]).bit_count()
            if dist <= MAX_DISTANCE:
                merge(i, j)
                links.append(dict(a=rows[i]["image"], b=rows[j]["image"], hamming=dist))
    g = defaultdict(list)
    for i in range(len(rows)):
        g[find(i)].append(i)
    return g, links, hashes


def choose(rows, g, pilot):
    # Search group allocations using labels only, before any new experiment.
    # Exact quota subset through bitset dynamic programming, with deterministic tie order.
    rng = random.Random(SEED)
    eligible = [
        k
        for k, items in g.items()
        if not any(Path(rows[i]["image"]).name in pilot for i in items)
    ]
    n = len(rows)
    quota = round(n * 0.15)

    def subset(keys):
        reachable = 1
        prev = {}
        mask = (1 << (quota + 1)) - 1
        for k in keys:
            size = len(g[k])
            shifted = (reachable << size) & mask
            novel = shifted & ~reachable
            while novel:
                bit = novel & -novel
                v = bit.bit_length() - 1
                prev[v] = (v - size, k)
                novel -= bit
            reachable |= shifted
            if quota in prev:
                break
        if quota not in prev:
            return None
        s = quota
        result = set()
        while s:
            s, k = prev[s]
            result.add(k)
        return result

    counts = {
        k: np.array([sum(rows[i][c] for i in ids) for c in CLASSES])
        for k, ids in g.items()
    }
    expected = sum(counts.values()) * quota / n
    best = None
    rank = float("inf")
    for trial in range(4000):
        rng.shuffle(eligible)
        v = subset(eligible)
        if v is None:
            continue
        t = subset([k for k in eligible if k not in v])
        if t is None:
            continue
        a = sum(counts[k] for k in v)
        b = sum(counts[k] for k in t)
        score = float(
            np.square((a - expected) / expected).sum()
            + np.square((b - expected) / expected).sum()
        )
        if score < rank:
            best = {k: "test" if k in t else "val" if k in v else "train" for k in g}
            rank = score
    if best is None:
        raise ValueError("Group sizes incompatible with requested integer quotas")
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--pilot",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data/pilot/manifest.json",
    )
    a = p.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise ValueError(
            "Refusing to overwrite a completed audit. Compare a fresh output folder."
        )
    rows, boxes = inspect(a.archive, out)
    pilot = {r["image"] for r in json.loads(a.pilot.read_text())["images"]}
    assert pilot <= {Path(r["image"]).name for r in rows}
    g, links, hs = groups(rows)
    assignment = choose(rows, g, pilot)
    if links:
        table(out / "near_duplicate_links.csv", links)
    for k, ids in g.items():
        for i in ids:
            rows[i].update(group=k, split=assignment[k])
    table(
        out / "frozen_split.csv",
        [
            dict(
                image=r["image"],
                sha256=r["sha256"],
                block=r["block"],
                group=r["group"],
                split=r["split"],
            )
            for r in rows
        ],
    )
    result = {}
    for s in SPLITS:
        rr = [r for r in rows if r["split"] == s]
        result[s] = dict(
            images=len(rr),
            groups=len({r["group"] for r in rr}),
            **{c: sum(r[c] for r in rr) for c in CLASSES},
        )
    train = [i for i, r in enumerate(rows) if r["split"] == "train"]
    nearest = []
    for i, r in enumerate(rows):
        if r["split"] != "test":
            continue
        d, j = min(((hs[i] ^ hs[j]).bit_count(), j) for j in train)
        nearest.append(
            dict(
                test=r["image"],
                nearest_train=rows[j]["image"],
                hamming=d,
                similarity=1 - d / BITS,
            )
        )
    table(out / "test_nearest_train.csv", nearest)
    freq = Counter(x["hamming"] for x in nearest)
    table(
        out / "leakage_distribution.csv",
        [
            dict(hamming=d, similarity=1 - d / BITS, images=n)
            for d, n in sorted(freq.items())
        ],
    )
    violations = sum(n for d, n in freq.items() if d <= MAX_DISTANCE)
    lookup = {r["image"]: r["split"] for r in rows}
    cross = sum(lookup[l["a"]] != lookup[l["b"]] for l in links)
    assert violations == cross == 0
    assert all(r["split"] == "train" for r in rows if Path(r["image"]).name in pilot)
    widths = [r["width"] for r in rows]
    heights = [r["height"] for r in rows]
    summary = dict(
        seed=SEED,
        archive_bytes=a.archive.stat().st_size,
        md5=MD5,
        images=len(rows),
        boxes=len(boxes),
        class_counts={c: sum(r[c] for r in rows) for c in CLASSES},
        empty_images=sum(not any(r[c] for c in CLASSES) for r in rows),
        invalid_area=sum(not b["positive_area"] for b in boxes),
        outside_or_invalid=sum(not b["in_bounds"] for b in boxes),
        gps_images=sum(r["has_gps"] for r in rows),
        width_percentiles=quantiles(widths),
        height_percentiles=quantiles(heights),
        portrait=sum(w < h for w, h in zip(widths, heights)),
        landscape=sum(w > h for w, h in zip(widths, heights)),
        square=sum(w == h for w, h in zip(widths, heights)),
        initial_blocks=len({r["block"] for r in rows}),
        merged_groups=len(g),
        max_group=max(map(len, g.values())),
        near_duplicate_pairs=len(links),
        hamming_threshold=MAX_DISTANCE,
        cross_split_near_duplicate_pairs=cross,
        test_train_threshold_violations=violations,
        nearest_similarity_percentiles=quantiles([x["similarity"] for x in nearest]),
        split_counts=result,
        rare_test_classes=[c for c in CLASSES if result["test"][c] < 30],
        prior_pilot_images_in_train=len(pilot),
        split_sha256=digest(out / "frozen_split.csv"),
        environment=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            pillow=PIL.__version__,
        ),
    )
    shares = []
    for c in CLASSES:
        baseline = result["train"][c] / sum(result["train"][x] for x in CLASSES)
        for split in SPLITS:
            share = result[split][c] / sum(result[split][x] for x in CLASSES)
            shares.append(
                dict(
                    split=split,
                    kind=c,
                    boxes=result[split][c],
                    percent=100 * share,
                    percentage_points_vs_train=100 * (share - baseline),
                )
            )
    table(out / "class_balance.csv", shares)
    table(
        out / "group_sizes.csv",
        [
            dict(
                group=k,
                images=len(ids),
                split=assignment[k],
                blocks=len({rows[i]["block"] for i in ids}),
            )
            for k, ids in sorted(g.items())
        ],
    )
    summary["byte_identical_extra_copies"] = len(rows) - len(
        {r["sha256"] for r in rows}
    )
    summary["numeric_id_block_width"] = BLOCK
    print(json.dumps(summary, indent=2), flush=True)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
