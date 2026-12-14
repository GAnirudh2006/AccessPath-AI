# AccessPath AI · Phase 1 Kaggle run guide

**Stop after the validation comparison and send validation.csv and the logs.** RUN_FINAL_TEST=False, VALIDATION_CONFIRMED=False and CHOSEN=None. The held-out test is reserved for one chosen checkpoint after the project owner confirms validation is final.

## Launch and recover

1. Import AccessPath-Phase1-v2.ipynb into a new Kaggle notebook. Enable one GPU and internet for the pinned Ultralytics 8.3.235 installation. Attach AccessPath-Phase1-v2-kit.zip and the full original wm_barriers_data.zip or its extracted contents. The source archive is at https://zenodo.org/records/6382090. Use a fresh output folder for this revised protocol. The kit contains both starting weights. Historical pilot weights are separate.
2. Run setup and preparation. Each JPEG is checked against the frozen manifest. Labels are generated from original CVAT coordinates. The validation and held-out lists remain disjoint. The runner uses 960-pixel letterboxing to retain detail from 1350–1800 px images within a fixed batch budget. The 20 short-side outliers below 320 px are centered on a padded canvas that caps nominal pre-augmentation upscaling at 2×.
3. Run the stage cell with STAGE='smoke'. It takes eight training images and eight validation images, runs one epoch at 960 px, checks the AdamW update counter, reloads best.pt and generates evaluation outputs. A successful smoke marker gates the main runs. The local CPU smoke log is supplied separately. Run the smoke cell again on Kaggle to verify the GPU environment.
4. Set STAGE in turn to small, train, small_steps, size_s and cap15. Run each to completion. Choose MINUTES well below your session budget. Pause occurs after the next completed, saved epoch. A 90-minute setting is a pause budget, not a runtime estimate. If a run pauses, persist phase1-state.zip outside the active session before closing. Restore it in a fresh session using RESTORE, regenerate data and rerun that stage. For a ZIP unpacked by Kaggle, point RESTORE at the directory containing fits/ and logs/. Keep the same absolute output path. A hard runtime termination can lose checkpoints since the last external save. Keep your latest known-good state.
5. Run the validation comparison cell. Send validation.csv plus the logs, resolved settings and metrics in phase1-state.zip. A partial table omits unfinished jobs. Do not use training losses to rank final candidates. Validation mAP@50–95 selects the best epoch within each run.
6. Leave the final cell disabled. Once all five runs are verified and validation is confirmed, set CHOSEN to the approved stage name, set both flags true and execute the final cell once. The runner verifies checkpoint hashes and exclusively creates test-started.json before model inference. Always carry that marker forward. This guard applies to the same saved state. If the attempt fails, retain the marker and logs and report the failure. Test ramp AP has only 22 ground-truth boxes.

## Predeclared validation comparisons

| Stage | Starting model | Unique train images | Draws per epoch | Planned updates in 30 epochs |
| --- | --- | ---: | ---: | ---: |
| small | YOLOv8n | 388 | 388 | 2,910 |
| train | YOLOv8n | 3,876 | 3,876 | 29,070 |
| small_steps | YOLOv8n | 388 | 3,876 | 29,070 |
| size_s | YOLOv8s | 3,876 | 3,876 | 29,070 |
| cap15 | YOLOv8n | 2,796 | 2,796 | 20,970 |

The two small runs use exactly the same seeded subset. Compare small versus train at epoch 30 for equal passes over each distinct training pool. Compare small_steps versus train at the final update for equal step budgets. The matched run repeats every subset image nine times, with a deterministic extra draw for 384 of them each epoch. This preserves epoch-based learning-rate and warm-up schedules. It is a separate run with repeated exposure. All five runs use AdamW, initial LR 0.001, final LR factor 0.01, batch 4, nominal batch size 4, one GPU, AMP off, workers 2 and seed 1729. Setting nominal batch size equal to batch size disables implicit gradient accumulation. Every saved epoch checks AdamW's actual step counter against completed batches. Older configurations using default accumulation are incompatible.

Use endpoint_AP (mAP@50–95 of last.pt) for the matched comparisons. Earlier validation-best checkpoints can have different counts. best_AP is for choosing a final checkpoint. size_s versus train isolates model size under the same input schedule. cap15 retains all 2,377 annotated training images and 419 randomly selected empty images (14.99%). Compared with train it changes both background mix and update count. This is an equal-epoch ablation. Validation and test retain their original empty images.

## Evidence and limits

The split is **effectively random with near-duplicate filtering**, geographically unverified. Test mAP may be optimistic. The project owner found one visible unlabeled barrier in 50 manually inspected empty images. We use empties as true negatives with this recorded label-noise caveat. No manual relabeling was applied.

Each fit writes its contract, environment, resolved args.yaml, results.csv, progress.json, best.pt, last.pt and periodic checkpoints. The notebook saves stdout and stderr in logs/. metrics/<stage>/ and metrics/<stage>_endpoint/ contain validation exports. metrics/final/ is reserved for test. Outputs include overall and per-class metrics, checkpoint SHA-256, PR plots, raw operating points and confusion matrices. Matrix rows are predictions and columns are truth, in step, stair, ramp, grab_bar, background order.

**Not run:** Kaggle GPU execution or session restoration, all five 30-epoch fits, full validation comparisons, final checkpoint selection, held-out inference and Phase 2. The local smoke is an execution check only. No navigation field validation has been performed.
