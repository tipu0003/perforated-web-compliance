# Timing deployment V5 amendment

V5 changes only the timing idle guard to recognize a late-started sibling by live owner ancestry, creation time, two-core allocation and the sealed job directory. It preserves the failed V4 evidence and repeats the unchanged complete timing design in a new directory. See timing_guard_amendment_v5.json and test_idle_guard_race.py. The following text is the original V4 deployment documentation; paths are superseded by timing_tools_20261204_v5 and complete_timing_20261204_v5.

# Reviewed complete-workflow timing deployment

This bundle is prepared, locally checked and **not run**. It adds no training, model selection, FE source changes, test-label reads or ANSYS execution. The new plane extension is internally named `complete-plane-q8-workflow-timing-v1`; `v4` names this joint deployment bundle, not a renamed frozen scientific study. Shell uses the existing V3 runner. The original V1/V2/V3 runners and all FE/model sources remain unchanged.

## Deployment and commands

Extract this ZIP to a new directory `E:\FEM_ML_Q1_Extension_20261204\timing_tools_20261204_v4`. Keep every bundled file together. Do not replace existing study files. The JSON deployment manifest records each file's byte length and SHA256. The command script checks all files before each stage. Two bundled projection source files are exact byte copies retrieved read-only from the current frozen Windows shell study and independently compared against the partial lock. They are provenance dependencies for the unchanged V2 runner; original model modules and artifacts stay in their existing study directories.

Run preparation only:

```powershell
& 'E:\FEM_ML_Q1_Extension_20261204\timing_tools_20261204_v4\timing_commands.ps1' -Stage prepare
```

This writes fresh plane/shell inference manifests and plans under `complete_timing_20261204_v4`. It hashes the existing trusted archives but does not deserialize or fit them. Shell preparation checks full/partial/scorer/calibration locks and runtime library versions. Every model route is compared with frozen acquisition metadata. Original immutable Windows FE sources are addressed directly: the shell `input_text` signature was independently read and matches the timing worker. The unrelated `execute(tasks,name,workers=4,keep=False)` API is never used by these timing runners. The sealed reference-decision validator also rechecks its historical six-case mesh audit; it does not use final-test errors or timing outcomes.

Inspect both plans and manifest hashes, then wait until every FE campaign, model process and native-rendering job is finished. Execute each stage separately and serially:

```powershell
& 'E:\FEM_ML_Q1_Extension_20261204\timing_tools_20261204_v4\timing_commands.ps1' -Stage plane
& 'E:\FEM_ML_Q1_Extension_20261204\timing_tools_20261204_v4\timing_commands.ps1' -Stage audit-plane
& 'E:\FEM_ML_Q1_Extension_20261204\timing_tools_20261204_v4\timing_commands.ps1' -Stage shell
& 'E:\FEM_ML_Q1_Extension_20261204\timing_tools_20261204_v4\timing_commands.ps1' -Stage audit-shell
```

After the complete shell timing and its evidence review, measure actual policy completion:

```powershell
& 'E:\FEM_ML_Q1_Extension_20261204\timing_tools_20261204_v4\timing_commands.ps1' -Stage fallbacks
```

The fallback runner persists frozen decisions before new reference acquisition, solves only rejected cases and charges routing/output overhead even when none reject. No inference about rejection-ranking savings follows from an all-accepted cohort. `-RunRoot` can select a different fresh experiment directory before preparation; use that exact same value for every later stage. Do not change sources, manifests, process exceptions or run paths between plan installation and execution. A failure preserves its complete output and execution lock; investigate before creating a distinct complete run. Never delete a failed timing or retain only favorable repetitions.

## Fixed acquisition and model budget

Both families inherit exactly 16 randomly fixed selection geometries, four fixed single-query geometries and three repetitions, using the original V1 design rule. There are 48 geometry acquisitions across three 16-case batch repetitions and 12 across four single queries with three repetitions, for 60 per workflow. The expanded workflows receive fixed joint randomized orders before measurements.

| Family | Workflows | Acquisition jobs | Operators | Actual solver RHS | Cold model inferences |
|---|---:|---:|---:|---:|---:|
| Plane with two Q8 controls | 8 | 120 | 720 | 2160 | 75 |
| Shell after sealed Q8 adoption | 11 | 165 | 960 | 5580 | 510 |
| Combined, before policy completion | 19 | 285 | 1680 | 7740 | 585 |

Plane: two two-mesh routes acquire six basis RHS, the three-mesh route acquires nine, and each of five single-mesh controls acquires three. Both PLANE183 controls retain their original positive load/observation sign convention; simultaneous sign reversal relative to PLANE182 preserves the reported compliance coordinates. Physical fields are not compared under different signs.

Shell: two P1 pairs and the Q8 pair each acquire twelve RHS, the P1 three-mesh route eighteen, six single/full-reference routes six each, and the reference mixed-load route three. `reference3mixed` produces six observed channels for each of three actual mixed loads; it is not a reconstructed six-port reference. Its measured cost is not assumed to equal half the six-RHS cost. The shell mixed/full response-pair audit must pass for all matched cohorts/repetitions.

The plane manifest fixes five existing models: Gram, full packed-log, global scalar, three-mesh and full additive. The shell manifest fixes all twelve Q8 full-model families, two P1 three-mesh controls, three P1 middle-fine controls, all sixteen Q8-pair partial routes and the primary with its frozen policy. The 34-entry list depends on model identities, not favorable results. Other P1 routes and the geometry-only baseline receive no complete-cost claim. Each Pinti model pays its one Q8 middle anchor; batch/single graphs use different explicit query cohorts, so equal predictions are not assumed.

Each batch job uses four ANSYS processes with two cores each; each single job uses one process with two cores. Python numerical libraries use one thread. The idle guard rejects other Python and supported solver processes. No blanket PID exception or guard bypass is included. This script never launches plane and shell concurrently.

## Evidence gates and cost interpretation

Complete measured acquisition includes cold Python startup/imports, actual mesh/input generation, disk I/O, ANSYS startup, all actual solves, raw parsing, reciprocal/SPD checks and output writing. Parent preflight/setup stays outside this established timer. Complete cold inference includes process startup, exact archived-model loading, features, prediction, reconstruction, validation and output. Every standalone method pays the **entire** matched acquisition plus its own inference even when records are reused for component measurement. These are measured sequential components, not one monolithic invocation.

The original shared model archive is deliberately loaded for each cold inference. Report that packaging overhead; do not describe these numbers as a minimal individual scalar/model deployment. Offline training and generation costs remain unknown/null because no complete immutable cost evidence has been supplied. No lifecycle amortization, three-RHS whole-study budget or superiority claim follows from online timing alone.

Required gates: complete plans with exact locked cohorts and three repetitions; all source/model/lock hashes match; compatible frozen NumPy/SciPy/scikit-learn/joblib versions; no competing workloads; every planned worker succeeds; complete raw output; zero error/fatal markers and warning summaries; exact expected SOLVE counts; all raw matrices reparse to saved records; reciprocal positive-energy FE inputs; mixed/full checks pass; all declared model timings exist and pay full acquisition. Additive model nonpositive predictions remain recorded rather than projected away.

The inherited V2 runner checks warning summaries and literal errors, but it can miss a late literal warning following a zero summary. The new read-only post-audit explicitly counts **all literal warning markers** and returns `REVIEW_REQUIRED_LITERAL_WARNINGS` if any exist. This status is not a failed result to discard and is not permission to hide a warning. Review the exact hashed traces independently before reporting; neither this bundle nor the post-audit silently accepts them.

Local review passed 42 inherited regression checks and seven new recipe/raw-evidence/cost-gate tests. Existing plane parity covers 32 Q8 operators (16 geometries, two levels). No production model inference or timing has occurred during bundle preparation. Windows preparation and subsequent measurements are remaining execution gates.
