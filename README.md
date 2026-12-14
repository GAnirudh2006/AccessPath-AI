# AccessPath AI

### Phase 1 Model Selection Rule (Fixed Prior to Per-Class Inspection)

- **Primary metric:** Validation `mAP@50-95`, evaluated using each run's best checkpoint (`best.pt`) under identical confidence and IoU settings across all runs.
- **Tie-breaker:** Overall validation **Recall** (since recall is the primary bottleneck for wheelchair barrier detection).
- **Noise margin:** A difference under `~0.01` on single-seed validation (`831` images, `895` instances) is treated as a tie.
- **Held-out test policy:** The single evaluation took place after validation selection and checkpoint registration. Version 8 closes the test set.

- `size_s_cap15` enters as a candidate under the same Phase 1 selection rule.
- Ultralytics reports overall precision and recall at the confidence threshold that maximizes smoothed mean F1 across classes. This threshold can differ between runs, so recall is a weak tie-breaker on single-seed validation.
- For the `train` and `size_s` best checkpoints, ramp recall is 0 at the F1-optimal threshold; AP@50 is ~0.05 (21 val boxes) — ramps are poorly calibrated and rare, not undetectable. The calibration explanation is provisional: these runs measured AP and recall, not calibration error.

### Phase 1 selection for Version 8

- `size_s_cap15` was selected by the pre-committed rule with validation mAP@50-95 of `0.266522` and Recall of `0.382145`. The `+0.0076` mAP@50-95 margin over `size_s` is noise-level on a single seed. Its mAP@50 is slightly lower (`0.3865` vs `0.3897`). The selected `fits/size_s_cap15/weights/best.pt` has SHA-256 `38090ccf823dc948119c367015b53235d21e0d4c08aa8ae1b8ee8251fadb82b3`.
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

- **Ramp support and precision artifact.** Only 22 test boxes represent ramps, so ramp AP is uncertain. At each split's F1-optimal threshold, ramp recall was zero. Reported ramp precision rose from 0.0 to 1.0, accounting for **+25 percentage points** of the 30.93-point increase in macro precision because each class carries one quarter of the weight. Ramp detection still failed at that operating point.
- **Geographically unverified split.** The split is effectively random with near-duplicate filtering. Photos of the same location may occur across splits, so test mAP may be optimistic.
- **Phase 2 uses validation only.** The Version 8 test benchmark is frozen. All upcoming error analysis, tuning, threshold selection and model comparisons use validation data only. The held-out set stays closed.

The Version 8 archive reports are `metrics/size_s_cap15_best/metrics.json` and `metrics/final/metrics.json`. Instance counts come from `phase0/evidence/frozen_split.csv` and `phase0/evidence/boxes.csv`.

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
