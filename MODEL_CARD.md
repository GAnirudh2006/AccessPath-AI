## Model Card — AccessPath AI Barrier Detector (`size_s_cap15`, 960px)

- **Model:** YOLOv8s (`size_s_cap15`, seed 1729, 960px, 30 epochs, 20,970 AdamW updates), SHA-256 `38090ccf823dc948119c367015b53235d21e0d4c08aa8ae1b8ee8251fadb82b3`.
- **Supported classes:** `step`, `stair`, `grab_bar`.
- **Unsupported class:** `ramp` — **unsupported in v1** (100 train boxes; 0/11 large val ramps at `conf=0.25`). Manual review showed 5/5 sampled ramps were localized at `conf 0.0010–0.0078` (under-confident, not blind); needs more data or oversampling before downstream use.
- **Known failure modes:**
  - **Small objects:** At `conf=0.25`, validation recall drops sharply on small boxes (`step`: 27.5% small vs 74.1% large; `stair`: 31.4% small vs 87.3% large).
  - **`step` false positives:** At `conf=0.25`, `step` has 287 FPs on val; 9 of the 10 highest-confidence FPs reviewed were genuine errors on horizontal look-alikes (storefront ledges, grates/seams, wall plinth, door-frame bar).
  - **2-step boundary ambiguity:** 4/4 reviewed `stair_as_step` cases were 2-step flights.
  - **`grab_bar` misses:** Clear unobstructed handrails and heavy lens flare both caused misses.
- **Unverified split limitation:** Splits used random assignment with perceptual-hash deduplication, which misses multi-view pairs (observed directly in `val`: `91520` and `91521` show two angles of the same entrance). Reported `val` and `test` scores may be optimistic.
- **Intended use limits:** Research/portfolio prototype only. **Not validated for safety-critical or real-world mobility assistance / autonomous navigation.** Do not deploy for live wheelchair routing without location-grouped evaluation, real-world field testing, and barrier-miss fail-safes.

The bundled pilot checkpoint is a separate historical model. The system has not been field-validated with wheelchair users.

## Phase 1 data policy

The split is **effectively random with near-duplicate filtering**. The measured mean similarity difference between ID neighbours and shuffled neighbours was negligible (approximately 0.003). Statistical significance does not establish useful geographic grouping. The split remains geographically unverified and test mAP may be optimistic.

The project owner manually inspected 50 randomly selected images without boxes and reported one visible unlabeled barrier (1/50). We retain the original annotations and treat empty images as true negatives for training and evaluation. This is a working assumption subject to label noise. The source sample is recorded in phase1/preflight/sample_manifest.csv. The reviewed image was not identified individually. The cap experiment changes only the training pool.
