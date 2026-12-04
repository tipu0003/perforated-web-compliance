# Q8-target shell study: adopted reference; pipeline prepared, not deployed

This directory contains a separate staged copy of the model pipeline. Its only case family is `shell3d`, and its target is explicitly `quadratic_reference` (SHELL281 fine). No two-dimensional frozen source is overwritten. The reference was adopted on 4 December 2026 at 07:01 UTC after the maximum six-case fine-to-extra change was 0.0056394868%, below the prespecified 0.025% gate. The authoritative adoption bytes remain on the Windows workstation. The FE generator and decision are owned by `quadratic_campaign_v2.py`; this directory does not modify or run FE code.

The original four SHELL181 levels remain available. `merge_q8_records.py` checks the sealed target decision, generator and geometry hashes, Q8 campaign seals, both sets of accepted solver records, raw completion/error markers, APDL hashes, exact geometry matches, port dimensions, reciprocity and SPD inputs. It preserves the original P1 aggregate byte-for-byte as `<stage>/records_p1.json`, then promotes seven levels to the established `<stage>/records.json` path and seals `<stage>/merge_manifest.json`. Thus existing model/risk/test guards can continue to use the established study root and merged data hash. Raw Q8 campaign directories remain untouched.

The full selector retains the original scalar, spectral, Gram, packed, additive, direct-geometry, three-mesh and inductive graph comparisons. All use the unchanged development split and declared hyperparameter grids. Q8 coarse and middle remain fixed classical competitors and form the new `quadratic_coarse_mid` input pair. The P1 coarse–mid and mid–fine pairs, P1 extra, and the P1 three-mesh candidate remain. The sealed `q8_pair_decision.json` records this addition before any 3D selection; Q8 fine remains exclusively the target. All full and partial pair families use the same declared grids on the new pair. The finite-resolution P1-to-P1 Richardson variants are removed from this Q8-target study because a P1 mesh-size formula does not describe its Q8 target. Fixed-order and observed-order continuum-form P1 extrapolations remain. Q8 coarse–mid receives fixed additive and logarithmic p=2 and p=4 controls. These are nominal order assumptions, not guaranteed convergence rates for curved boundaries and geometry-dependent load supports. Neither form uses Q8 fine as an input.

`add_pinti_baselines.py` runs once after the 128- and 256-center searches merge. It adds three published automatic graph presets (P1 mid, P1 fine and Q8 mid) and a 16-setting tuned posterior per anchor. These raw-coordinate transductive models use only the anchor mesh, preserve any non-SPD output and cannot become the primary for the existing IID per-case risk protocol. A reported numerical failure produces an invalid comparator row instead of aborting or silently repairing the whole experiment. Each final evaluation stage uses one graph over its complete unlabeled query cohort plus the 320 labeled development nodes. The 192 test anchors therefore form one prespecified test cohort; query labels never enter the graph or posterior fit.

The new finalizer binds the model, code, reference decision and sealed development merge manifest. It keeps original 256-fit selections, refits all winners on 320 geometries, and creates fixed four-fold OOF data only after a coordinated primary decision. Pinti costs carry the single required FE level and separate graph-batch metadata. No Pinti canonicalization test is added after selection. The existing independent Gram-versus-packed comparison and its risk procedure remain separate.

The staged partial-supervision scripts now use `quadratic_reference` throughout and verify the same merged development manifest. Their architectures, 16-setting grids, label budgets and selection criteria remain unchanged. The response-model diagnostics additionally account for the shift from the uncapped fitting tangent to the capped prediction tangent when assessing the exponential linearization bound. This is an added diagnostic, not a changed fit.

After root reviews the deployment manifest and the Q8 datasets complete, root can deploy the files in this directory into the unfrozen `shell3d` study directory. Deployment must preserve `run_shell.py`, `development.py`, geometry ledgers, all FE records and all two-dimensional files. The following sequence is prepared but has not been run:

```text
python merge_q8_records.py --stage development --q8-dir <quadratic_baseline/q8_development>
python select_2d_models.py --case shell3d --workers 4 --centers 128 --out-name development_models_128
python select_2d_models.py --case shell3d --workers 4 --centers 256 --out-name development_models_256
python merge_complexity_search.py
python add_pinti_baselines.py --workers 4
```

Each ML invocation must complete before another four-worker study starts. The two partial-supervision searches follow the full selector when root releases the compute slot. Primary locking and each calibration/test phase require separate authorized commands. The included watcher remains inert until explicitly started. It stops after development studies, without selecting a primary, refitting final models, calibrating risk or generating test labels.

Local validation includes Python compilation, the full Pinti algebra checks, and synthetic merge guards covering 2,240 operators, source integrity, original-data preservation, duplicate detection and late ANSYS errors. These checks do not use research test labels, do not fit the research models and do not establish scientific accuracy or runtime gains.

The full-study search contains 880 fit/evaluation trials: 832 center-search trials and 48 tuned Pinti trials. The 48 inductive-graph settings repeat across the two center archives, giving 832 distinct full-study configurations. Three published automatic Pinti presets remain fixed comparisons. The partial-response and projected-port grids contain 416 and 320 trials, respectively. The complete search has 1,616 trial slots and 1,568 distinct configurations. Additional fixed-model fits, fine-target ablations and selected-model refits are recorded separately.

The full-supervision finalizer is the only current primary/risk route. Partial supervision remains a separate information-budget study; it does not make the whole evidence dataset or OOF risk-ranking procedure a three-RHS pipeline. Separate partial-model refit/confirmation adapters must be frozen before those studies access final test labels.

The original P1 calibration watcher must complete `calibration_generation_validation.json` against the original four-level development records before development merging. The merger enforces that dependency. The old `shell_campaign.py` remains unchanged and must not generate future P1 tests after the Q8 target switch, because its reference and level guards intentionally describe the previous study. A separate Q8-aware P1 test wrapper is required, using the new model/risk locks and the immutable FE generator.

## Separate partial-study freeze and confirmation

`freeze_partial_studies.py freeze --root <shell3d>` runs only after root chooses
and freezes the full-supervision primary. It refits all 26 response winners, all
20 projected-port winners and six fixed projected global corrections on 320
development geometries. The original 256-case models remain unchanged. Each
model route names its study, projection, acquisition pair and family explicitly.
The frozen artifact records the restricted objective, original selection files,
source hashes and library versions. No partial model becomes the primary, and no
partial-study OOF risk scorer is created. Its `predict_route` function accepts
only acquired operators and geometry. The separate `evaluate` command writes
full six-port and observed-subspace errors and all cap/remainder diagnostics.

`generate_confirmation_q8.py` has explicit `prepare`, `verify` and `execute`
commands for `--stage p1_test` and `--stage q8_reference_audit`. Both require the
primary model, risk scorer, calibrated policy and partial-study locks. They
validate preserved P1 development/calibration archives rather than passing
seven-level data to the old four-level driver. The old `shell_campaign.py` and
all adopted FE sources remain unchanged. Preparation does not start a solver.
The P1 output remains `shell3d/test`; the additional audit output is
`quadratic_baseline/q8_reference_audit` with SHELL281 at nominal h=0.02. The audit
uses exactly the original index-modulo-eight subset: 16 IID and eight shifted
geometries, chosen before confirmation labels. The test merger later combines
P1 test and Q8 test records as usual. The immutable Q8 test runner already checks
the full-data model and risk locks; the external launch controller must also
verify `locked_partial_studies.json` before starting it.

After both full and partial frozen test evaluations, `generate_confirmation_q8.py
evaluate-audit` compares the saved, unchanged predictions directly with Q8-extra.
It also records the finite-reference bound epsilon*(1+eta)+eta, where epsilon is
the prediction discrepancy from Q8-fine and eta is the Q8-fine/extra discrepancy.
The 24-case check does not establish exact continuum accuracy or a population
bound. Failed/nonfinite raw graph predictions remain visible. The wrapper caps
the audit at two solver workers, records source/lock/solver-log hashes, and
refuses overwritten destinations. Other launchers must reserve its complete
core budget during input preparation; a live capacity check alone cannot see
unlaunched reserved work.

## Acquisition registry and independent block diagnostics

`q8_study_protocol.py` provides the shared pair registry used by full models,
partial models, risk features and cost metadata. Model keys use
`quadratic_coarse_mid__family`; partial keys retain their explicit
`study__strategy__quadratic_coarse_mid__family` routes. Learned corrections
require Q8 coarse plus Q8 mid, whereas a Pinti model at that pair requires Q8 mid
only. No prediction route accepts Q8 fine. The source and decision hashes enter
both full and partial final locks.

`partial_complement_diagnostics.py` is a separate, prespecified analysis after
the partial test predictions are frozen and saved. It computes relative energy
errors in the supervised PP and complementary QQ blocks and a reference-scaled
cross-block spectral error. Response supervision observes PP and cross blocks;
projected-port supervision observes PP only. The QQ block remains unobserved in
both partial experiments. The script reads saved predictions, never fits or
selects models, and reports each test population separately. These diagnostics
do not establish identifiability or certify errors outside the observed loads.
