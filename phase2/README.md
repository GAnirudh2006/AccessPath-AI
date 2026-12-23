# Phase 2 validation diagnostics

[All 48 confidence rows and the size summary](results.md) · [Sweep CSV](sweep.csv) · [Size recall at all thresholds](size_recall.csv) · [Review sheet](error_review.csv)

## Reproduce

Run from the repo root. The data path points to an already prepared directory with `labels/train`, `labels/val` and `images/val`. The two file lists come from `phase0/evidence/train.txt` and `phase0/evidence/val.txt`. The only archive member read is `fits/size_s_cap15/weights/best.pt`. The script verifies its SHA-256 before loading it.

```powershell
python phase2/diagnostics.py --data "../phase1-prepare-check/data" --state "C:\Users\G Anirudh\VIT\ML\HANDICAP_CV_PROJECT\phase1-state (8).zip"
python phase2/diagnostics.py --data "../phase1-prepare-check/data" --reuse
python phase2/diagnostics.py --check-tags
```

The first command runs the full pipeline. The second regenerates the analysis from cached detections. The third checks the review tags. Local versions were Ultralytics 8.3.235, PyTorch 2.15.0 CPU, torchvision 0.29.2, NumPy 2.5.5, OpenCV 5.1.0.95 and Pillow 13.0.0.

## How to read the numbers

- The script freezes the pooled one-third and two-thirds quantiles of normalized training box area in `protocol.json` before reading validation labels. Area is width times height divided by image area. A box exactly on a cutoff goes in the lower bucket. Buckets use ground-truth area.
- One CPU pass uses square 960-pixel letterboxing, batch 4, seed 1729, confidence floor 0.001 and class-aware NMS at IoU 0.70. Each JSONL record contains an image ID and detections in descending score order. Each detection contains class index, score and normalized left, top, right and bottom coordinates. The index order is step, stair, ramp, grab_bar.
- At each threshold, detections with score at least the threshold compete for unused same-class annotations in descending score order. Each detection gets the highest available IoU at or above 0.50. Unmatched predictions and annotations count as FP and FN respectively. The sweep uses fixed thresholds and square inference. Phase 1 reported interpolated metrics at an F1-optimal threshold.
- Precision is blank when there are zero predictions. Recall is blank when a bucket has zero annotations. Size recall and the review pack use confidence 0.25 as a common reference. All 12 cutoffs appear in the size CSV.

## Review

Open `review/<image_id>.jpg` for each row. Keep leading zeros in image IDs. Green marks the target annotation and orange marks the prediction under review. Only the focal error is drawn. The class column gives the true class when available. Confidence is the prediction score and is blank for a pure miss. Fill in only `tag` and `notes`. Choose one tag per row.

- `too_small`
- `occluded_or_truncated`
- `unlabeled_gt`
- `class_confusion`
- `true_model_failure`

The review uses distinct images. After same-class matching, remaining predictions can pair with a different class at IoU ≥ 0.50. Confusions are sampled first. Ramp misses with a matching prediction below 0.25 receive priority. Background step examples are the highest-scoring remaining step false positives with IoU below 0.10 against every annotation. The remaining miss samples exclude matched class confusions. Seed 1729 fixes the sample order. This targeted sample cannot estimate the prevalence of error causes.
