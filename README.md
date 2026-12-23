# AccessPath AI

## v1.0 · Photo-assisted routing in Washington, D.C.

[Live Demo URL — add after deploy] · [Deployment guide](DEPLOYMENT.md) · [Model card](MODEL_CARD.md) · [Attribution and licensing](NOTICE.md)

**Research prototype.** A photo can suggest a barrier. You decide whether it belongs on a specific segment of the Golden Triangle map. Locations are user-assigned or suggested from EXIF. This system has not been field-validated with wheelchair users. Do not rely on it for navigation. Ramps are unsupported and excluded.

### Try it in 60 seconds

In a Python 3.13 virtual environment install `python -m pip install -r requirements.txt`. Place the verified export at `models/accesspath_v8s_960.onnx` or configure a [remote model](DEPLOYMENT.md). Start from the repository root.

```sh
python -m streamlit run app.py
```

1. Keep the default endpoints and evidence-aware route. Compare the distances and scores. Choose **Stairs**, check the numbered prediction, select the barrier and press **Attach & Reroute**. Compare the purple previous route with the new one. Reset to clear the scenario.
2. Try **Handrail** or **Ledge FP**. These annotated validation photos demonstrate support features and a known false positive. Their D.C. placements are hypothetical. With your own JPEG or PNG, verify the nearest segment suggested by in-bounds GPS. Otherwise pick a route segment or search all segments. The photo is processed in server memory. Avoid sensitive uploads.
3. Ask “Avoid stairs and prefer verified sidewalks” or “Compare routes”. Inspect segment 4638 and switch to **Street explorer** to try “Simulate closing segment 4638” and “Reopen segment 4638”. Changing networks clears the scenario. Deterministic commands run without keys. For additional preference parsing, set ACCESSPATH_LLM to an installed local Ollama model name or `llama.cpp`. Routing and inspection also work without weights.

```mermaid
flowchart LR
    A[Photo] --> B[960px YOLOv8s on ONNX Runtime]
    B --> C[Filter ramps and display predictions]
    A --> D[EXIF or manual segment]
    C --> E[Confirm step or stair]
    D --> E
    E --> F[Session pins]
    G[Preferences and closures] --> H[A* route comparison]
    F --> H
    I[OSM pedestrian graph or historical street graph] --> H
    H --> J[Map, scores and explanation]
```

### What the scores mean

Shortest minimizes meters and respects closures only. The wheelchair policies also apply profile exclusions and the following costs. A lower score is preferred. These are illustrative weights in meter equivalents, not measured travel times or safety estimates.

| Input | Added cost or restriction |
|---|---|
| Confirmed step / stair | +180 / +400 m by default, adjustable from 0 to 3,000 m, once per class per segment |
| Unconfirmed photo, grab bar, ramp | Zero. Grab bars indicate support. Ramps are filtered before display. |
| Rough OSM surface | +100% of length, or +170% with smooth preference |
| Historical adverse report | Length × severity/5 × 1 if confirmed or 0.65 otherwise. Default severity 3. Max per category, summed across categories. Smooth preference multiplies surface penalties by 1.7. |
| Evidence-aware only | +25% of length per uncertainty flag, including missing observations or unknown grade |
| Exclusions | Wheelchair=no, grade above profile limit, confirmed severity ≥4 obstruction. Step-free also excludes mapped stairs, raised kerbs and reported missing ramps, steps or missing sidewalks. |

**Two separate maps.** The [OSM pedestrian network](data/sidewalk.json) connects consecutive mapped nodes only. Its 2,026 nodes and 2,253 bidirectional segments form components of 2,017, 6 and 3 nodes. Intersection names are approximate. Grades and street reports are unavailable here. Evidence scores reflect missing information and attribute coverage. The original [Project Sidewalk network](data/dc.json) has 112 nodes, 167 street segments, one component and 2,346 historical reports. Street evidence cannot establish which sidewalk is accessible. No links were added to bridge gaps.

### 50-pair routing benchmark

[Raw pairs, outcomes and trials](reports/routing_benchmark.json) · `python -m accesspath.benchmark`. Seed 1729, manual wheelchair, snapshot dates, 50 distinct unordered pairs drawn independently per network across all nodes. Ratios divide physical distance by shortest distance for successful routes. Mean milliseconds include failed queries and vary by machine.

| Network | Policy | Found / unreachable | Mean / median / max ratio | Mean ms |
|---|---|---:|---:|---:|
| Pedestrian | Shortest | 50 / 0 | 1 / 1 / 1 | 10.13 |
| Pedestrian | Barrier-aware | 49 / 1 | 1 / 1 / 1 | 12.82 |
| Pedestrian | Evidence-aware | 49 / 1 | 1.004357 / 1 / 1.082399 | 26.72 |
| Street | Shortest | 50 / 0 | 1 / 1 / 1 | 3.01 |
| Street | Barrier-aware | 43 / 7 | 1.759207 / 1.490909 / 7.809654 | 5.70 |
| Street | Evidence-aware | 43 / 7 | 1.759218 / 1.490909 / 7.801426 | 6.37 |

In separate simulations, adding a confirmed step or stair to the middle segment by index of each shortest path changed 47/49 and 48/49 eligible pedestrian barrier-aware routes respectively, versus 1/43 and 5/43 street routes. The street policy may already bypass that segment. These trials measure response to a simulated pin. They cannot establish real-world barrier avoidance.

### Detector evidence and next steps

* [Frozen Phase 1](#frozen-version-8-results) · 831 held-out images, four-class mAP@50 0.4444 and mAP@50–95 0.2949. Ramp recall was zero on 22 boxes. Its assigned precision of 1 adds 0.25 to macro precision.
* [Phase 2 validation](#phase-2-results-validation-only--test-set-remains-closed) · three supported classes averaged 0.354550 AP@50–95 at 960px and 0.357104 at 1280px. The gain missed the 0.015 threshold. We retained 960px. Small steps and horizontal look-alikes remain difficult. Random splits with perceptual-hash filtering are geographically unverified.
* [ONNX parity](reports/parity.json) · 12 matched boxes across eight annotated validation examples at confidence 0.25 and NMS IoU 0.7. Review outlines remain after header cropping. This checks conversion fidelity only.
* **V2 priorities** include hard-negative mining for steps, more ramp examples or oversampling, location-grouped evaluation and field studies.

© [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) under ODbL. Historical observations by Project Sidewalk. Adapted [Stolberg photos](https://zenodo.org/records/6382090) under CC BY 4.0. Ultralytics YOLOv8s was exported to ONNX. The runtime uses ONNX Runtime without PyTorch or Ultralytics. Review [AGPL and redistribution obligations](NOTICE.md) before publishing.

## Experiment record and original offline explorer

The following sections preserve the experiment history and the separate offline street demonstration. Use the Streamlit entrypoint above for v1.0.

### Phase 1 Model Selection Rule (Fixed Prior to Per-Class Inspection)

- **Primary metric:** Validation `mAP@50-95`, evaluated using each run's best checkpoint (`best.pt`) under identical confidence and IoU settings across all runs.
- **Tie-breaker:** Overall validation **Recall** (since recall is the primary bottleneck for wheelchair barrier detection).
- **Noise margin:** A difference under `~0.01` on single-seed validation (`831` images, `895` instances) is treated as a tie.
- **Held-out test policy:** The single evaluation took place after validation selection and checkpoint registration. Version 8 closes the test set.

- `size_s_cap15` enters as a candidate under the same Phase 1 selection rule.
- Ultralytics reports overall precision and recall at the confidence threshold that maximizes smoothed mean F1 across classes. This threshold can differ between runs, so recall is a weak tie-breaker on single-seed validation.
- For the `train` and `size_s` best checkpoints, ramp recall is 0 at the F1-optimal threshold; AP@50 is ~0.05 (21 val boxes) — ramps are poorly calibrated and rare, not undetectable. The calibration explanation is provisional: these runs measured AP and recall, not calibration error.

### Phase 1 selection for Version 8

- `size_s_cap15` was selected by the rule above (fixed prior to per-class inspection, `size_s_cap15`, and the test) with validation mAP@50-95 of `0.266522` and Recall of `0.382145`. The `+0.0076` mAP@50-95 margin over `size_s` is noise-level on a single seed. Its mAP@50 is slightly lower (`0.3865` vs `0.3897`). The selected `fits/size_s_cap15/weights/best.pt` has SHA-256 `38090ccf823dc948119c367015b53235d21e0d4c08aa8ae1b8ee8251fadb82b3`.
- Macro Precision dropped to `0.450` from `0.717` for `size_s`. One likely contributor is how Ultralytics reports precision at the F1-optimal operating point for a class with zero predictions there. Earlier runs reported ramp P of `1.0` with zero recall, while the combo reported P of `0.0`. The aggregate reports alone cannot establish the cause. F1-optimal Recall is a weak single-seed tie-breaker.
- Ramp AP@50 is `0.004` on 21 validation boxes. Ramp detection remains unsolved and is the top priority for Phase 2.
- `small_steps` was **skipped by decision** (not run) due to the compute budget. Without the equal-update control, the step-count confound remains in the data-scaling comparison.

### Frozen Version 8 results

The selected `size_s_cap15` checkpoint was evaluated once on 831 held-out images. Validation also contained 831 images. Instances count annotated boxes. The overall row reports mAP and macro-averaged precision (P) and recall (R) across four classes.

| Class | Val instances | Val AP@50 | Val AP@50-95 | Val P | Val R | Test instances | Test AP@50 | Test AP@50-95 | Test P | Test R |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Overall | 895 | 0.386518 | 0.266522 | 0.450067 | 0.382145 | 906 | 0.444400 | 0.294877 | 0.759369 | 0.415338 |
| step | 522 | 0.453536 | 0.282685 | 0.537611 | 0.438697 | 519 | 0.531313 | 0.340418 | 0.631479 | 0.491329 |
| stair | 219 | 0.766838 | 0.587674 | 0.778515 | 0.721461 | 224 | 0.761715 | 0.543946 | 0.778546 | 0.723214 |
| grab_bar | 133 | 0.321858 | 0.193291 | 0.484142 | 0.368421 | 141 | 0.457631 | 0.278182 | 0.627450 | 0.446809 |
| ramp | 21 | 0.003839 | 0.002436 | 0.000000 | 0.000000 | 22 | 0.026941 | 0.016963 | 1.000000 | 0.000000 |

- **Interpreting the gap.** The +5.79 percentage-point test advantage in mAP@50 does not establish better generalization. Sampling variation across two 831-image splits, split balancing, or same-location leakage under the random split with perceptual-hash filtering could explain it.
- **Ramp support and precision artifact.** Only 22 test boxes represent ramps, so ramp AP is uncertain. At each split's F1-optimal threshold, ramp recall was zero. Reported ramp precision rose from 0.0 to 1.0, accounting for **+25 percentage points** of the 30.93-point increase in macro precision because each class carries one quarter of the weight. Ramp detection still failed at that operating point.
- **Geographically unverified split.** The split is effectively random with near-duplicate filtering. Photos of the same location may occur across splits, so test mAP may be optimistic.
- **Phase 2 uses validation only.** The Version 8 test benchmark is frozen. All upcoming error analysis, tuning, threshold selection and model comparisons use validation data only. The held-out set stays closed.

The Version 8 archive reports are `metrics/size_s_cap15_best/metrics.json` and `metrics/final/metrics.json`. Instance counts come from `phase0/evidence/frozen_split.csv` and `phase0/evidence/boxes.csv`.

### Phase 2 promotion rule fixed before training

Ramp detection is not supported in v1: insufficient data (100 train boxes) and no reliable detections on val or test (0/11 large val ramps at conf 0.25; 1 TP vs 47 FPs at conf 0.05). Ramp outputs are excluded from any downstream use.

- **Primary criterion.** Compare validation mAP@50-95 against the 960px `size_s_cap15` baseline (seed 1729, published four-class score `0.2665`). Exclude ramp from every term by averaging AP@50-95 over step, stair and grab_bar for each checkpoint. The resulting three-class baseline is `0.354550` (rounded). The 1280px gain must be `>= max(0.015, 2 * abs(seed42 - seed1729))`, where both seed scores use 960px. A two-seed noise estimate is crude.
- **Secondary criterion.** At confidence 0.25, small-bucket recall must strictly improve for both step and stair over the 960px seed-1729 baseline. Neither class's AP@50-95 may fall by more than 0.02. Use the frozen training-area cutoffs and the validation diagnostics matching protocol. Ramp is excluded from both criteria.
- **Decision.** Promote 1280px only if both criteria pass. Report a promoted model on validation only. Otherwise retain 960px and log the completed 1280px comparison as a negative finding. The test set stays closed permanently. Headline test metrics belong to the 960px Phase 1 checkpoint.

**Promotion rule provenance.** This rule was written locally in `README.md` on 2026-12-18 at 11:46:50 IST (06:16:50 UTC), before `seed42` finished and before the 2026-12-21 1280px run. It was not committed to Git before launch. Its first Git commit was recorded in the `phase2-complete` closeout commit (`3132c5b`).

### Phase 2 Results (Validation Only — Test Set Remains Closed)

> The repository contains the [baseline](phase2/baseline.json), [protocol](phase2/protocol.json), [promotion verdict](phase2/promotion.json), [seed42 metrics](phase2/metrics/seed42/metrics.json), [1280px metrics](phase2/metrics/size_s_cap15_1280/metrics.json), [validation diagnostics](phase2/results.md), and [review records](phase2/error_review.csv). Raw training logs, timings, GPU memory, archive checks, and checkpoint tensor comparisons come from the backed-up `phase2-state.zip` archive (and `phase1-state (8).zip` for the baseline).

All Phase 2 evaluations use the 831-image / 895-instance validation split (`conf=0.001, iou=0.7` for AP; `conf=0.25` for size buckets). The held-out test set was evaluated once in Phase 1 (`phase1-complete`, `test-started.json` present once in `phase1-state (8).zip`, zero test artifacts in `phase2-state.zip`).

- **Final retained model:** **`size_s_cap15` (960px, seed 1729)** — SHA-256 `38090ccf823dc948119c367015b53235d21e0d4c08aa8ae1b8ee8251fadb82b3`.
- **Reported verdict (`promotion.json` in the run state):** **`retain 960; negative finding for 1280`.**

#### Run Comparison & Compute Cost (`Tesla T4`, 30 epochs, `batch=4, amp=False, AdamW`)

| Run | `imgsz` | Seed | 4-cls `mAP@50` | 4-cls `mAP@50-95` | 3-cls `AP@50-95` (excl. `ramp`) | `step` / `stair` / `grab_bar` `AP@50-95` | Train Time | `GPU_mem` | Standalone Val Inf |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `size_s_cap15` (baseline) | 960 | 1729 | 0.386518 | 0.266522 | **0.354550** | 0.282685 / 0.587674 / 0.193291 | 3.052 h | 5.52G | 25.4 ms (27.9 ms tot) |
| `seed42` (noise ref) | 960 | 42 | 0.401178 | 0.280479 | **0.360096** | 0.268194 / 0.593767 / 0.218326 | 2.799 h | 5.52G | 23.4 ms (26.0 ms tot) |
| `size_s_cap15_1280` | 1280 | 1729 | 0.408369 | 0.271861 | **0.357104** | 0.280101 / 0.570698 / 0.220513 | 5.246 h | 7.60G | 45.7 ms (49.1 ms tot) |

- **Two-seed noise estimate (960px, `seed42` − baseline):** `0.005546` on 3-class `AP@50-95` (`0.013958` on 4-class `mAP@50-95`). A two-seed estimate is crude and does not bound tail variance.
- **Compute trade-off:** Moving `960 → 1280` (same seed `1729`) cost **1.72×** training wall time (`3.052 h → 5.246 h`), **1.38×** peak training VRAM (`5.52G → 7.60G`), and **1.80×** standalone val inference time (`25.4 ms → 45.7 ms`; end-of-training val `21.2 ms → 35.8 ms`, `1.69×`).
- **Checkpoint hash note:** In `seed42` and `size_s_cap15_1280`, the raw SHA-256 of `best.pt` (`5153c6dc0390...a4ac` and `41f5907e411f...60a1`) differs from the corresponding `<stage>-progress.json` pre-strip `last.pt` hash (`7d1acf83ba0b...4467` and `60ba7cd25d8c...3798`) after Ultralytics stripped and re-saved checkpoint weights on export. The reported `torch.equal` check found identical `state_dict` tensors between `best.pt` and `last.pt` in both runs.
- **Epoch-30 precision artifact:** `size_s_cap15_1280` `results.csv` reports `0.71426` precision at epoch 30 with reported `ramp` recall of `0.0` (0/21) and precision of `1.0` at that operating point.

#### Five Promotion Criteria (`size_s_cap15_1280` vs baseline, same seed `1729`)

| Criterion | Baseline (960) | `1280px` | Delta / Value | Threshold | Result |
| --- | :---: | :---: | :---: | :---: | :---: |
| 1. Primary 3-class `AP@50-95` gain | 0.354550 | 0.357104 | **+0.002554** | `>= max(0.015, 2 × 0.005546) = 0.015000` | **FAIL** |
| 2. Small `step` recall (`conf=0.25`) | 58 / 211 (0.2749) | 64 / 211 (0.3033) | +6 boxes (+0.0284) | strictly `> 0` | PASS |
| 3. Small `stair` recall (`conf=0.25`) | 11 / 35 (0.3143) | 13 / 35 (0.3714) | +2 boxes (+0.0571) | strictly `> 0` | PASS *(low-res)* |
| 4. `step` `AP@50-95` change | 0.282685 | 0.280101 | −0.002584 | `>= −0.020` (margin +0.017416) | PASS |
| 5. `stair` `AP@50-95` change | 0.587674 | 0.570698 | −0.016975 | `>= −0.020` (margin +0.003025) | PASS *(low-res)* |

The reported stair delta and margin may differ by 0.000001 from calculations using the displayed AP values because of rounding.

Two criteria were low-resolution (small `stair` passed by +2 boxes on 35 instances; `stair` `AP@50-95` cleared the −0.020 floor by only +0.003025). The small-object recall gains (+6 `step`, +2 `stair`) are suggestive only; the overall 3-class lift (+0.002554) is smaller than the observed 960px seed variation (+0.005546).

#### Manual Error Review (`phase2/error_review.csv`, 35 Stratified Validation Images)

Counts are reported **per stratum only**—do not pool into overall percentages, because the six strata were hand-selected to inspect specific failure modes. Method caveats: (1) single annotator, (2) not blinded to model predictions, (3) `background_fp` (`n=10`) samples only the 10 highest-confidence `step` false positives (`conf 0.693–0.862`), not a random draw of all 287 `step` FPs at `conf=0.25`.

| Stratum (`error_type`) | Class | `n` | `true_model_failure` | `tiny_object` | `ambiguous_class` | `label_noise` | `occlusion` | Key Finding |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `background_fp` | `step` | 10 | **9** | 0 | 0 | 1 | 0 | 9/10 genuine look-alike edge errors (5 storefront/window ledges, 2 grates/seams, 1 wall plinth, 1 door-frame bar); only 1 unlabeled step (`12461`). Label noise did **not** drive high-conf `step` FPs. |
| `missed_step` | `step` | 10 | 1 | **5** | 0 | 2 | 2 | 7/10 scale/visibility (`tiny_object` + `occlusion`), matching size-bucket drop (`27.5% → 74.1%`). 2 oversized street-curb GT boxes (`79133`, `10917`) left unedited in `val`. |
| `missed_grab_bar` | `grab_bar` | 5 | **3** | 1 | 0 | 0 | 1 | 2 clear unobstructed misses (`13859`, `37409`), 1 lens-flare washout (`95158`). |
| `low_conf_ramp` | `ramp` | 5 | **5** | 0 | 0 | 0 | 0 | All 5 localized (fully or partially) at `conf 0.0010–0.0078`: under-confident, not blind. |
| `stair_as_step` | `stair` | 4 | 0 | 0 | **4** | 0 | 0 | All 4 are 2-step flights (`conf 0.347–0.815`). **`91520` and `91521` are two angles of the same entrance inside `val`.** |
| `step_as_stair` | `step` | 1 | 1 | 0 | 0 | 0 | 0 | Single step misclassified as `stair` (`39299`, `conf=0.301`). |

- **No edits to `val` labels:** `79133`, `10917`, and `12461` are documented above only; modifying evaluation labels post-hoc would invalidate comparisons against earlier runs.
- **Multi-view duplicate within validation:** `91520` and `91521` capture the same 2-step entrance from two angles inside `val`. Perceptual hashing can miss multi-view duplicates, so similar pairs may straddle train and test—making both `val` and `test` potentially optimistic.
- **Tentative operating note (for any future prototype):** Exclude `ramp` completely (`unsupported in v1`). Reference `phase2/results.md` for precision/recall trade-offs (`conf 0.25–0.30` balances F1 on `step`, `stair`, and `grab_bar`).

#### Future Work

- **Hard-negative mining for `step`** targeting horizontal architectural look-alikes (storefront ledges, grates, seams, wall plinths).
- **`ramp` data collection or oversampling** (currently 100 training boxes; model is under-confident rather than blind).
- **Location-aware train/val/test splits** (grouping multi-view photos of the same entrance/venue).

[Model card for the retained 960px detector](MODEL_CARD.md)

### Data-Scaling Baseline Caveat (`small` vs `train`)

A 388-image, 2,910-update run (`small`) reached `0.1043` mAP@50 (`0.0475` mAP@50-95), whereas the full 3,876-image, 29,070-update run (`train`) reached `0.3710` mAP@50 (`0.2485` mAP@50-95). Because `small_steps` (the equal-update control) was skipped due to compute budget, this gap mixes data volume and training length.

Explore how wheelchair and walking-aid preferences change a route across a real Washington, D.C. street network. Compare three routing policies, inspect the observations behind a detour, and close a segment to see the alternatives. The application also includes a trained image detector and its complete held-out image gallery.

## Run the offline demonstration

Extract the ZIP. On Windows with Python 3.10 or newer, open **Start AccessPath.cmd** inside the extracted folder. Alternatively, run the following from the folder containing this README on any platform with Python.

```sh
python -m accesspath.server --open
```

Open http://127.0.0.1:8765 if the browser does not open automatically. Press Ctrl+C in the terminal to stop the app. The explorer and detector results gallery use the Python standard library and the bundled data. They work without keys, external map tiles, a database, or a model download.

### Try the default journey

1. Leave **J107 → J097** and **Manual wheelchair** selected. Compare the shortest route (188 m) with the evidence-aware route (532 m).
2. Select **Shortest**, inspect segment **4638**, and expand the observations. Two missing-curb-ramp reports from November 2016 coexist with curb-ramp observations on this street. Those two reports have no affirmative validation. The default profile conservatively excludes the segment. Street-level matching cannot resolve the exact crossing a traveler would use.
3. Select **Evidence-aware**. Its four segments have their own uncertainty flags. Use **Simulate closure** on a segment, inspect the recalculated alternatives, then **Clear closures** to restore the original network.
4. Open **Detector evaluation** in the header. Compare the green human boxes with orange predictions across the full test split. The gallery uses a display threshold of 0.25. Average precision in the metrics report uses a confidence sweep.

## Implementation

| Part | Files | Behavior |
| --- | --- | --- |
| Data import | `accesspath/data.py`, `data/dc.json` | Joins Project Sidewalk records to OSM-derived streets by source segment ID. Retains label IDs, image dates, validation, side, and estimated street grade. |
| Graph routing | `accesspath/routing.py` | Dijkstra and A* over polyline lengths, hard constraints, profile-adjusted barrier costs, and uncertainty. |
| Explorer | `accesspath/server.py`, `web/` | Compares routes, shows evidence, changes profiles and simulates closures. Browser uses a locally drawn map. |
| Computer vision | `vision/`, `models/barriers.pt`, `data/pilot/` | Converts published CVAT annotations, trains YOLOv8n, evaluates the best validation checkpoint, and exports predictions. |
| Photo review | `accesspath/review.py` | Attaches a verified step or stair detection to a specific segment in a separate map. |
| Optional local assistant | `accesspath/agent.py` | Converts free text into editable preferences. A bounded model-driven loop can compare routes, retrieve segment evidence and simulate a requested closure. |
| Evaluation | `reports/`, `tests/` | Measured routing, vision and language results, training history, test cases and package verification. |

## Routing method and limitations

The street graph contains 112 intersections and 167 bidirectional street segments. Endpoints are joined by coordinate equality at seven decimal places. All retained segments fall entirely inside the study window. The map incorporates 2,346 supported accessibility observations. Historical reports on either side of the street apply to the whole segment. Bridges, crossing connectivity, sidewalk continuity, curb-to-curb transitions and direction-dependent grades require more detailed topology. Use this for research and demonstrations.

The shortest baseline minimizes polyline length. The barrier-aware policy first excludes segments that breach a hard preference, then adds a severity-weighted distance penalty. Each barrier type contributes its maximum penalty on a segment to limit duplicate reports. The evidence-aware policy adds 25% of segment length per uncertainty flag. The flags cover missing observations, stale imagery, old barrier evidence, unconfirmed labels, unknown grade and mixed curb evidence. Flags can overlap. Weights are explicit design choices and remain uncalibrated against mobility-user preferences. Distances are metres. Weighted scores use metre-equivalent units.

A* uses great-circle distance to the destination, a lower bound on the nonnegative traversal cost. A disconnected constrained graph returns an empty result. Both methods respect simulated closures. The input grade is the maximum estimated street grade as a percentage. A street elevation model cannot establish curb height, ramp width, or sidewalk cross-slope.

Refresh the D.C. data with internet access using `python -m accesspath.data --output data/dc-new.json`. To import previously downloaded v3 GeoJSON, add `--streets streets.geojson --labels labels.geojson`. Start the explorer with `--map data/dc-new.json`. The included snapshot, reports and default junction IDs are version specific.

## Reproduce the detector experiment

The pilot contains 144 photos from the published Zenodo archive, resized to fit within 512 × 512. Source archive order determines the subset (first 144 JPEG entries). CVAT tasks 7–10 form training, task 11 forms validation, and task 12 forms test. The manifest records original filenames, task assignment, split and source-image SHA-256. Exact file duplicates are excluded. Geographic independence between annotation tasks has not been established.

The reference run used Python 3.13, Ultralytics 8.3.235, CPU, seed 17, 12 epochs and 320-pixel training resolution. The chosen checkpoint is shipped. For the optional vision commands, create a virtual environment and install the libraries. The exact reference environment is recorded in `reports/vision-environment.txt`.

```sh
python -m venv .venv
```

On Windows, activate with `.venv\Scripts\activate.bat` in Command Prompt. On macOS or Linux run `source .venv/bin/activate`. Then run from the repository root:

```sh
python -m pip install -r requirements-vision.txt
python -m vision.detector evaluate --weights models/barriers.pt --output runs/recheck
python -m vision.detector predict --weights models/barriers.pt --image data/pilot/images/test/000003719.jpg --output runs/predict
python -m vision.detector train --weights yolov8n.pt --epochs 12 --output runs/retrain
python -m vision.report
```

Retraining requires a local copy of the original Ultralytics YOLOv8n COCO checkpoint or internet access to fetch it. The evaluation and inference commands use the shipped, fine-tuned checkpoint. For full-data training, extract the 5,538-image public archive, then run `python -m vision.prepare path/to/extracted-archive data/full` followed by `python -m vision.detector train --data data/full --weights yolov8n.pt --epochs 50 --size 640 --output runs/full`. Full-dataset results are a future experiment. [Original barrier dataset](https://zenodo.org/records/6382090) · [Ultralytics detector documentation](https://docs.ultralytics.com/tasks/detect/)

The held-out pilot contains 24 step boxes and 3 stair boxes. Ramp and grab-bar performance is unknown. The detector's macro recall of 0.021 and mAP50 of 0.037 make automatic barrier decisions inappropriate. The pilot photographs have no verified D.C. segment assignments. A verified user-supplied photo can be reviewed independently, using its known capture date, location and a prediction index. For example, substitute real values in the following command for a reviewed detection:

```sh
python -m accesspath.review runs/predict/detections-0.json --segment SEGMENT_ID --index 0 --date YYYY-MM-DD --side left --photo-id IMAGE_SOURCE_ID --verified-location-and-barrier --output data/reviewed.json
python -m accesspath.server --map data/reviewed.json
```

Prediction alone never removes an existing barrier. The review importer supports the step and stair classes. A ramp box does not resolve ramp width, grade or access to the crossing.

## Offline preference edits

Enter short phrases such as “avoid stairs and maximum grade 5%” under **Preference edits**. Preview the changes and press **Compare routes** to apply them. Each recognized clause edits one field. An explicit profile edit here preserves custom limits. The profile dropdown still loads preset defaults. Unsupported clauses and conflicting values appear for review. This is a limited English rule parser. The optional language model handles route questions separately.

## Optional language assistant

The default explorer uses editable, deterministic profile controls. To enable model-driven route questions, run a local model service and then restart AccessPath with a provider flag.

* **Tested local model**. Start llama.cpp's `llama-server` on port 8080 with `llama-server -m path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf --host 127.0.0.1 --port 8080 -c 4096`. In a second terminal run `python -m accesspath.server --llama --open`. The language-model download is separate from the project ZIP. [Qwen model files](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/main) · [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases)
* **Ollama adapter**. With a local Ollama service listening on 11434 and a downloaded instruction model, run `python -m accesspath.server --ollama-model YOUR_MODEL --open`. This alternate adapter was implemented. The live-model checks in this release used llama.cpp. [Ollama chat API](https://docs.ollama.com/api/chat)

Try “manual wheelchair and maximum grade 5 percent”. Review the proposed form settings, then select **Compare routes**. Try **Inspect route evidence** with “Compare the routes, then inspect a segment on the evidence-aware route.” The route engine supplies every distance, segment ID and observation. The model can choose up to four tool actions. Unknown segment IDs are rejected. A closure request triggers a temporary comparison. Model requests stay on the local machine.

## Run the checks

```sh
python -m unittest discover -s tests -v
python -m accesspath.evaluate --output reports/routing-recheck.json
python -m accesspath.evaluate_agent --model llama.cpp --output reports/language-recheck.json
```

The first two commands run offline. The third needs the local language model. **BUILD_REPORT.md** records the plan audit, measured outcomes and open research questions. **SOURCES.md** records data attribution and changes.


## Full-data experiment

See [Phase 0 audit and frozen splits](phase0/README.md) and [model card](MODEL_CARD.md). The new split is **geographically unverified**. Test mAP may be optimistic if images from the same location exist across splits. See the [frozen Version 8 results](#frozen-version-8-results).

[Phase 1 Kaggle experiment and ID-validity check](phase1/README.md). The ID-adjacent mean pHash similarity exceeded the sampled random mean by about 0.003 (permutation p=0.0004). The geographic split remains unverified.

## Phase 1 data policy

The split is **effectively random with near-duplicate filtering**. The measured mean similarity difference between ID neighbours and shuffled neighbours was negligible (approximately 0.003). Statistical significance does not establish useful geographic grouping. The split remains geographically unverified and test mAP may be optimistic.

The project owner manually inspected 50 randomly selected images without boxes and reported one visible unlabeled barrier (1/50). We retain the original annotations and treat empty images as true negatives for training and evaluation. This is a working assumption subject to label noise. The source sample is recorded in phase1/preflight/sample_manifest.csv. The reviewed image was not identified individually. The cap experiment changes only the training pool.
