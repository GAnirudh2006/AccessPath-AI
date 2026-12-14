# Phase 0 · Full-data audit and provisional split

**Geographically unverified.** Test mAP may be optimistic if images from the same location exist across splits. This release has a data audit only. Full-train YOLO and its test mAP are **not run**.

## Reproduce

From the repository root, use Python 3.13 and the exact package versions in phase0/requirements.txt. Download wm_barriers_data.zip from [the dataset record](https://zenodo.org/records/6382090). Keep the archive intact. The script verifies the publisher's MD5, inventories the archive, reads every JPEG (including its ZIP CRC), fully decodes it, checks its dimensions against CVAT, and counts the original boxes before any conversion.

    python -m pip install -r phase0/requirements.txt
    python -u phase0/audit.py path/to/wm_barriers_data.zip --out phase0/reproduced
    python phase0/check.py phase0/reproduced --reference phase0/evidence

## How the split was made

The numeric source photo ID is a proxy for proximity in the ID sequence. Floor-dividing it by 64 puts IDs from each contiguous range in the same block. The six CVAT annotation tasks are not evidence of six locations or six camera sequences.

The image hash uses an EXIF-oriented grayscale image resized to 32 × 32 with Lanczos resampling. It takes the top-left 8 × 8 DCT coefficients, thresholds at their median, and packs the result into 64 bits. Every unordered image pair is compared. A pair is linked at Hamming distance at most 8 (similarity at least 0.875, inclusive). A union-find merges these links and the ID blocks transitively. **Whole merged groups** are the assignment units. The threshold is an operational definition; even a zero crossing count cannot exclude the same entrance from a different angle. Archive order or an annotation task alone would not address that risk.

All images used in the earlier pilot, including its validation and test images, are forced into the new training partition along with their entire groups. The prior experiment is historical and used a different split. Its test scores are not Phase 1 scores.

Validation and test each receive the nearest integer to 15% of images; train receives the remainder. A deterministic group-size subset search uses seed 1729 and 4,000 candidate allocations. Among exact-size candidates it minimizes class-count deviations from the proportional box totals for validation and test. It uses annotation counts at split design time only. It does not evaluate any model. All model selection, confidence-threshold selection and ablation decisions must use validation. Lock model configurations before running final test comparisons.

## Evidence

- audit.log and summary.json contain the measured outputs and runtime versions.
- images.csv contains original dimensions, hashes, block IDs, GPS presence and box counts per image. dimensions.csv gives every observed width-height combination.
- boxes.csv preserves raw CVAT coordinates and flags invalid or out-of-bounds boxes.
- frozen_split.csv is the canonical image-to-group-to-split mapping. Its SHA-256 is recorded in summary.json.
- group_sizes.csv and near_duplicate_links.csv expose group assignments and the links that merge them.
- test_nearest_train.csv records one exact nearest training image per test image, distance and similarity. Ties go to the first numeric photo ID.
- leakage_distribution.csv gives every observed nearest-neighbour distance and frequency. class_balance.csv compares each class as a share of boxes with training, in percentage points.

## Phase 1 data policy

The split is **effectively random with near-duplicate filtering**. The measured mean similarity difference between ID neighbours and shuffled neighbours was negligible (approximately 0.003). Statistical significance does not establish useful geographic grouping. The split remains geographically unverified and test mAP may be optimistic.

The project owner manually inspected 50 randomly selected images without boxes and reported one visible unlabeled barrier (1/50). We retain the original annotations and treat empty images as true negatives for training and evaluation. This is a working assumption subject to label noise. The source sample is recorded in phase1/preflight/sample_manifest.csv. The reviewed image was not identified individually. The cap experiment changes only the training pool.
