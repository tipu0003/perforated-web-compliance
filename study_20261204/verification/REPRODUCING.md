# Reproducing the archived study

Run the commands below from the repository root. Keep the published `study_20261204/` directory unchanged and place new reports in a separate directory such as `replay_outputs/`. Use the immutable repository commit associated with the manuscript.

## Integrity before numerical replay

The following check needs only Python's standard library. It verifies the exact allowlist and the dependency/gate records supplied with the release. It does not execute research code, load serialized models, or start ANSYS.

```text
python study_20261204/verification/prepare_research_release_v3.py verify --package study_20261204
```

The original file hashes refer to exact bytes. Preserve CRLF/LF line endings and do not open and resave sealed JSON, Python or response files. A normalized-text APDL hash is a separate quantity; it cannot establish equality of the original Windows bytes.

## Recorded numerical environment

Each full-model lock records Python, NumPy, SciPy, scikit-learn and joblib versions under `environment`. The partial-model lock records the four library versions under `versions`. Inspect them before creating the replay environment:

```text
python -c "import json; print(json.dumps(json.load(open('study_20261204/continuum2d/locked_model_selection.json'))['environment'], indent=2)); print(json.dumps(json.load(open('study_20261204/shell3d/locked_model_selection.json'))['environment'], indent=2))"
```

Install the recorded versions in a dedicated Python environment. Frozen prediction replay checks these versions and refuses a mismatch. It limits OpenMP and BLAS threads to one. Platform details remain part of the new replay report. Load only trusted model files: joblib deserialization and Python imports execute code.

## Reconstruct the raw operators

Create the output directory before running these commands. The compact checker reads raw port-response text, reconstructs its symmetric operator, and compares it exactly with the stored aggregate. It checks the indexed source and worker-status bytes, reciprocity and positive definiteness. It performs no FE solve or model fit.

```text
python study_20261204/verification/compact_research_evidence.py verify --root study_20261204 --index study_20261204/verification/compact_evidence_index.json --output replay_outputs/raw_operator_check.json
```

Shell aggregates contain seven levels. Their original four-level SHELL181 aggregates remain at `shell3d/<stage>/records_p1.json`; the three SHELL281 levels remain at `quadratic_baseline/q8_<stage>/records.json`. The sealed merge metadata binds both. Do not reinterpret a seven-level aggregate as the original four-level file.

## Replay frozen learned models

Each invocation starts in a fresh process. The adapter uses the frozen source functions to construct inputs and predicts the complete archived cohort. It never calls a fit, selection or solver command. The numerical reference is removed from the matrix dictionary before prediction. The complete cohort matters because the Pinti comparator builds a graph using all its unlabeled query anchors.

```text
python study_20261204/verification/replay_locked_predictions.py --package study_20261204 --case continuum2d --stage test --study full --output replay_outputs/plane_predictions.json
python study_20261204/verification/replay_locked_predictions.py --package study_20261204 --case shell3d --stage test --study full --output replay_outputs/shell_predictions.json
python study_20261204/verification/replay_locked_predictions.py --package study_20261204 --case shell3d --stage test --study partial --output replay_outputs/shell_partial_predictions.json
```

The adapter verifies source/model locks, the recorded libraries, compact raw operators, geometry identities, complete cohort order and archived references. It reports exact equality separately from the declared numerical tolerance (`rtol=1e-10`, `atol=1e-12` by default). A mismatch remains visible and causes a nonzero exit. A matching invalid graph prediction remains an invalid prediction; it is not converted to an accepted operator. The adapter covers every learned model named by the relevant lock. Fixed FE/extrapolation controls and manuscript summary statistics require the separate saved-data checks supplied with the release.

Use `--stage calibration` for the two full-model calibration replays. Restricted-label models have a separate test replay and no inherited risk certificate. These commands reproduce predictions, not new calibration claims.

## Regenerate a small APDL example

The following command regenerates the indexed plane test geometry at its archived mesh levels without invoking ANSYS:

```text
python study_20261204/verification/regenerate_public_apdl.py --package study_20261204 --index study_20261204/verification/compact_evidence_index.json --dataset plane_test --ids dec04_test_ID_000 --output replay_outputs/plane_input_example
```

The generator sources must first pass release integrity checks. Output decks use LF line endings. The report compares their normalized hashes with the indexed original inputs. It never treats a tolerance as exact equality and never repairs a mismatch. A successful example demonstrates regeneration for that geometry in the reported environment; it does not establish cross-platform exactness for every campaign input.

ANSYS is required only for new finite-element solves or native field regeneration. It is separately installed and licensed; the repository contains no installation or license configuration. Use a new working project and explicit solver/output paths. A generated input deck is not a record that a new solve has completed. Full solver output, warning review, force/work checks and the frozen acceptance rules must accompany any new solve.

## Source versions and study history

The original shell deployment manifest records its deployment-time source. The later partial-freezer amendment repairs a duplicate keyword in route bookkeeping after all searches and the full primary lock, before partial locking and confirmation. Its old source, before/after receipts and corrected source remain distinct. The partial lock binds the corrected source. This amendment does not revise the search grids or objective.

The original confirmation wrapper and plans remain unchanged. A separately named `generate_confirmation_q8_v2.py` adapts the already frozen P1 driver signature; its amendment and versioned plans retain the same geometry IDs, levels, source driver, target and budgets. Use the version identified by each execution plan. Do not rewrite historical manifests to make every source appear current.

The frozen analysis sources can support a new study in a separate work tree, but archived locks must not be overwritten or silently regenerated. A new full campaign must preserve the ordered roles: design and reference choice; development and model choice; independent calibration; frozen confirmation; then reference/native/cost checks. Its outputs are a new experiment and need new provenance.

## Interpretation limits

Public verification rechecks the retained bytes and calculations. It cannot independently recheck omitted private solver-log text, establish exact continuum accuracy, or turn shifted tests into an IID guarantee. The separate accepted/rejected/superseded census and scientific reports retain warning reviews and unsuccessful attempts. Native stress/displacement plots show their recorded ANSYS field, not a field inferred from the learned port operator.

## Verified release results

The compact index covers 7,776 accepted operators in 12 datasets, representing 36,252 basis right-hand-side solves. Each original response file reconstructs its stored symmetric operator exactly. This count excludes additional adoption, mixed-load, native-rendering and timing computations. Fresh-process replays on the original Windows numerical environment reproduced all saved entries exactly for 24 plane models, 39 full-response shell models and 52 restricted-observation shell models, each across 192 held-out geometries. The separate generalized-eigenvalue review checks all saved complete-response calibration and test metrics; the shell confirmation review also checks 9,984 block rows and 2,544 finer-reference comparisons.

The response-diagnostic replay verifies 4,992 archived rows. A separate matrix-exponential calculation uses SciPy expm instead of the original symmetric spectral implementation. All recorded bounds hold; the tangent cap is inactive throughout this cohort. Full rank of the six-generator Gram design does not establish unique recovery of an unrestricted six-by-six symmetric matrix.

```text
python study_20261204/verification/review_saved_statistics_v1.py --root study_20261204 --output replay_outputs/saved_statistics.json
python study_20261204/verification/replay_response_diagnostics_v2.py --package study_20261204 --manifest study_20261204/release_manifest.json --output replay_outputs/response_diagnostics.json
```

## Complete online timings

The completed timing dataset is `complete_timing_20261204_v8`. Its plans fix selection geometries, workflow order and repetitions. The batch protocol uses 16 geometries, four solver processes and two cores per solver; the isolated-query protocol uses four fixed geometries, one solver process, and three repetitions per geometry. The numerical libraries use one thread. Prediction runs in a fresh process and includes startup, loading, validation and output. Operating-system caches are not flushed. Complete online costs add paired measured acquisition and prediction stages. They are not resident inference latencies or full research-campaign amortization.

The dataset contains 120 plane workflows, 165 shell workflows and 60 policy-completion tasks. All original measurements remain available. Eighteen post-summary elapsed/CPU performance warnings affect five shell batch workflows, including two direct-reference repetitions. The original automatic shell audit remains marked for review; a separately bound review accepts their use with the stated performance limitation. No slower repetition was removed. The policy tasks require zero fallback solves because every timing query was accepted. The graph's query cohort has 16 nodes for a batch and one for an isolated query; the independent accuracy study uses all 192 test anchors together.

The exact V6 timing toolset and source seals are retained. Earlier timing attempts stopped for a process-overlap guard or an ANSYS reporting-shutdown failure and are excluded from timing summaries. The successful run disabled ANSYS product-improvement reporting temporarily, with its original setting restored afterward. This installation workaround is not part of the mechanical model and is not applied automatically by public verification.

## Native field evidence

`native_validation/plane_full_render_v4` contains the reviewed plane panels. `native_validation/shell_final_publication_v1` contains 36 final shell panels from four prescribed held-out geometries. The native source PNG bytes remain unchanged. The accompanying case manifests, APDL inputs, mixed-load responses, reaction/energy extracts and rendering manifests identify the geometry, load, field and source hashes. The final mixed-load reviews cover 24 plane and 24 shell load cases. Shell work balance uses SENE + AENE; it is not checked against SENE alone.

To regenerate fields, first regenerate and solve the relevant archived mixed-load input in a separate ANSYS working directory, then use the supplied rendering source and case manifest with its new result-file location. Installed ANSYS paths and existing result-file paths are execution metadata; adapt them explicitly in a new working copy. Keep published input and result seals unchanged. Full binary solver databases are not distributed.
