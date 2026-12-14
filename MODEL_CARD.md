# AccessPath barrier detector · Phase 0 model card

Full-dataset detector training, validation and test inference: **not run**. The existing bundled checkpoint is a separate historical pilot. The frozen split is **geographically unverified**. Test mAP may be optimistic if images from the same location exist across splits. During Phase 1 and Phase 2, model selection and tuning use validation only. Full-data metrics will be added after actual runs. The system is not field-validated with real wheelchair users.

## Phase 1 data policy

The split is **effectively random with near-duplicate filtering**. The measured mean similarity difference between ID neighbours and shuffled neighbours was negligible (approximately 0.003). Statistical significance does not establish useful geographic grouping. The split remains geographically unverified and test mAP may be optimistic.

The project owner manually inspected 50 randomly selected images without boxes and reported one visible unlabeled barrier (1/50). We retain the original annotations and treat empty images as true negatives for training and evaluation. This is a working assumption subject to label noise. The source sample is recorded in phase1/preflight/sample_manifest.csv. The reviewed image was not identified individually. The cap experiment changes only the training pool.
