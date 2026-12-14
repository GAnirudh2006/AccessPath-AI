# AccessPath AI · Build and verification report

**Release 1 · 5 December 2026.** The downloadable research prototype includes the offline route explorer, a real Washington, D.C. map and observations, a trained pilot detector, the data used for its evaluation, a local language-model integration, and source code for each experiment.

## Release 1.1 follow-up

The original local model changed an unrequested smooth-surface preference in testing. The preference preview now runs offline and edits recognized fields on top of the current form. Nine regression cases cover isolated edits, conjunctions, decimal slopes, negation, conflicts, unsupported requests, profile changes, grade bounds and conditional wording. The UI still requires Compare routes to commit the preview. These checks measure specified behavior on supported phrases. The six-prompt LLM results below describe the original experiment. Training and routing data carry over from release 1.

## Plan revisited

| Original goal | Delivered | How it was checked |
| --- | --- | --- |
| Build a map from public sources without taking photos | 112 intersections, 167 street segments and 2,346 matched Project Sidewalk observations. | Downloaded source features, filtered open streets in the study window, matched original segment IDs, and checked graph geometry against its distance heuristic. |
| Personalize routes and expose uncertainty | Three mobility profiles, editable preferences, constraints, severity and uncertainty penalties, source inspection, and simulated closures. | Compared all three routing policies for 120 seeded endpoint pairs under each profile. A* and Dijkstra agreed on reachability and cost in all 1,080 checks within the benchmark tolerance. |
| Fine-tune and evaluate a barrier detector | YOLOv8n checkpoint, training history, reproducible three-way split, test metrics and a visual error gallery for every test image. | Trained on CPU for 12 epochs. Selected using validation, then evaluated on the separate test task. Confirmed that the supplied weights load for inference. |
| Test what a language model adds | One local model selects bounded tools and proposes editable parameters. Route calculation remains deterministic. | Ran genuine Qwen inference for preference extraction and a multi-step tool trace. Compared six prompts against a keyword baseline. |
| Deliver reproducible code | Single downloadable ZIP, offline Windows launcher, portable Python entry point, data manifest, sources, commands and tests. | Clean-extraction checks cover server startup, browser actions, data completeness, rerunning the routing benchmark and evaluating the bundled checkpoint. |

## Route experiment

The default journey goes from J107 to J097. The direct 187.7 m segment (4638) carries two missing-curb-ramp reports from 2016 along with ten curb-ramp reports and seven obstacle reports. The default manual-wheelchair settings produce a 532.0 m, four-segment detour. Each of its four segments has uncertain evidence. The example was deliberately chosen to demonstrate a detour. The seeded benchmark below is independent of that choice.

For the manual-wheelchair profile, the shortest baseline returned a route for **120/120** pairs. Evidence-aware routing found a policy-compliant path for **88/120**. Among those 88, **70** differed from the shortest route. The median distance ratio was **1.36**. For 32 pairs, the model returned no compliant route. This can reflect a conservative segment rule, old evidence, disconnected paths after exclusions, or the study boundary. It is not a finding about whether a person could actually make any of those journeys.

The barrier-only and uncertainty-aware policies both obey the same hard constraints. The benchmark does not establish a real-world improvement from uncertainty penalties. Evidence-aware routes for the manual profile accumulated more flagged segment traversals than barrier-only routes (958 versus 923 across returned routes). Flag counts and weighted uncertainty are different quantities. Model agreement checks algorithm implementation. It provides no independent ground truth about access.

## Detector experiment

| Data or metric | Measured result |
| --- | --- |
| Source photos used | 144 public photos. 94 training, 25 validation, 25 held out. |
| Test annotations | 24 steps and 3 stairs. The test split contains zero ramps and grab bars. |
| mAP at IoU 0.50 | 0.037 |
| mAP averaged over IoU 0.50–0.95 | 0.022 |
| Macro recall | 0.021 |
| Per-class recall | Step 0.042, stair 0.000 |

The pilot misses most labeled barriers. Training contained only one ramp box. The checkpoint supports experiments and inspection. No detector output is added to the D.C. snapshot. The separate review importer requires a person to verify both the photo barrier and its street location. Cracked pavement, general obstacles and missing curb ramps have no detector labels in this source dataset. Some of those conditions enter routing through Project Sidewalk observations.

## Language experiment

The tested local Qwen2.5-0.5B model called the route-comparison tool and then retrieved observations for an actual segment. On six hand-written mobility requests it exactly matched the four expected form fields **1/6** times. A simple keyword parser matched **4/6**. On the powered-wheelchair prompt the model incorrectly enabled the smooth-surface preference. It also struggled with the paraphrases about a cane and an electric chair. These six examples are a small diagnostic, written alongside the baseline. They do not establish general performance. The regular form remains the default.

## Departures from the initial concept

* The prototype consumes OSM-derived street geometries through Project Sidewalk and joins observations by the source street ID. A lightweight Python graph replaces the proposed OSMnx/NetworkX dependency. The streets are centerlines. Opposite sides, individual crossings and curb transitions require a finer pedestrian graph.
* The photo pilot uses a bounded subset of one public dataset. The training code also accepts the full published archive. Source annotation tasks separate the splits. Possible shared locations or similar scenes across tasks remain unmeasured.
* One optional local model selects among tools. The four roles in the original proposal are implemented as preference interpretation, observation retrieval, evidence checks and routing functions. This release does not implement four independently reasoning agents.
* The language model runs separately from the offline demo. The Ollama adapter is included. The recorded live-model benchmark used llama.cpp.

## Validation still needed

No wheelchair user or caregiver participated in this build. Before claiming navigation utility, validate crossings against current sidewalk-level data and test the route explanations with users. For a stronger detector experiment, expand the training set, reserve held-out locations with enough positives per class, and establish an independent test set for the next model revision. The current 25-image split has already been inspected in detail.

Machine-readable results are in `reports/routing.json`, `reports/detector.json`, `reports/language.json` and `reports/assistant.json`. The source and redistribution notes are in `SOURCES.md`.

