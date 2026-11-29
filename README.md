# Perforated steel-web compliance: original data and code

Rupesh Kumar Tipu — Department of Civil Engineering, Dayananda Sagar College of Engineering, Bengaluru, India.

This repository contains the original numerical evidence and source code for the study of energy-consistent finite element compliance correction of perforated steel webs using multifidelity learning. The model predicts a reciprocal, positive-definite three-port elastic compliance operator from coarse and intermediate finite element responses. It does not predict the ultimate resistance, buckling strength or nonlinear response of a complete cellular beam.

## Research assets

| Location | Contents |
| --- | --- |
| `Dataset/geometry_mesh_compliance.csv` | 1,746 geometry–resolution operators for 424 geometries, including 50 extra-fine cases; six independent compliance entries in nm/N, geometry and mesh diagnostics. |
| `Dataset/basis_load_responses.csv` | 5,238 basis-response rows derived from the symmetrized compliance matrices. These are derived port responses, not full-field solver results. |
| `Dataset/geometry_catalogue.csv` | Geometry definitions for all 424 cases. |
| `Dataset/confirmation_predictions.npz` and `confirmation_predicted_operators.csv` | Saved reference and predicted operators for the 128 independent confirmation geometries. |
| `Dataset/locked_models.joblib` | Original fitted models, including the selected normalized-residual kernel-ridge model. |
| `Tables/` | Full-precision error summaries and geometry-level errors, bootstrap results, model-selection records, extra-fine comparisons, 24 independent mixed-load solutions and measured computational costs. |
| `Reproducibility/` | Original Python scripts, design files, APDL input/mesh files, raw text port responses, model-selection and fitted-model artifacts. It also includes eight ANSYS model/result databases for independent mixed-load verification. |
| `Figures/` | 23 supplied scientific/conceptual figures in PNG and SVG format. These are the original research-package figures; the submission manuscript may use revised presentation and ordering. |
| `ANSYS_Native_Figures/` | 72 original MAPDL views for four representative geometries. |
| `verify_release.py` and `verification_report.json` | Added independent checks of the archived matrices, splits, predictions, mixed loads and source-asset hashes. The verification script was prepared for this release; it is not the original training or FE generation code. |
| `source_manifest.csv` | SHA-256 hashes and byte sizes of the original assets copied into this release. |

The release preserves the supplied original research files. Solver console/error logs, worker status files and Python caches are excluded. ANSYS executable files, installation files and license configuration are not distributed. The rejected preliminary learning candidate is retained in the reproducibility records so that the development history remains inspectable. The newly written illustrative NumPy implementation prepared before the original files were located is not part of this repository.

## Verified numerical results

The independent release checks recompute the worst-direction energy errors directly from the saved matrices and verify them against the archived CSV records. The final fitting set contains 248 geometries; the independent confirmation set contains 128 geometries, with no overlap with fitting or model selection. The planned final refit reuses 48 within-range selection geometries. Larger-opening cases participated in model selection, so that regime is outside the fitting-radius interval but was not wholly unseen during development.

The proposed fine-reference median energy errors are 0.09260774118% for the 64 within-range geometries and 0.19915305922% for the 64 larger-opening geometries. All 128 predictions improve on the intermediate-mesh operator and remain positive definite. The 24 independent mixed-load cases give a median port-displacement error of 0.03383461110% and a maximum of 0.26715115855%. Extra-fine comparisons on two 13-geometry subsets give corrected median energy errors of 0.67028456352% and 1.72775815130%.

These errors concern finite element reference solutions, not exact continuum values. The complete coarse-plus-intermediate workflow costs 1.350 times the fine-only batch wall time at the tested scale. The study demonstrates an accurate admissible correction when lower-resolution responses are available; it does not demonstrate a complete-workflow speedup. The kernel residual provides only a modest improvement over the calibrated global correction, especially for larger openings.

## Environment and verification

The archived computations use ANSYS Mechanical APDL 2024 R1 and Python 3.12. The `requirements.txt` file records the Python package versions installed on the source workstation when this release was prepared. Those versions provide the current replay environment; the source archive did not contain an independently frozen environment from the original run. Full finite element reproduction requires a separately installed and licensed ANSYS product.

From a repository checkout, install the Python dependencies and run the independent numerical checks:

```bash
python -m pip install -r requirements.txt
python verify_release.py
```

The checks use the existing NPZ and CSV data, verify all basis-response columns, confirm fitting/selection separation, recompute signed-load displacements and matrix-based error measures, and inspect copied-asset hashes. They do not launch ANSYS or rerun training. The saved JSON report records the verified values.

## Original workflow

Use a separate working copy when rerunning the original scripts, because they write their output files. The source scripts and their associated records are together in `Reproducibility/`. In that directory, the original commands for learning and confirmation are:

```bash
python fit_multifidelity.py fit
python fit_multifidelity.py confirm
```

The first command performs the original development search and final fitting; the second evaluates the saved models on the independent confirmation designs. The scripts use the recorded geometry groups and seeds. Matrix entries are in nm/N, geometry lengths in metres, and response error values in the raw analysis tables are fractions unless a header states otherwise.

FE generation is implemented in `generate_fem.py`, `fem_multilevel.py` and `multi_fidelity_fem.py`; independent mixed-load verification is implemented in `verify_mixed_and_native.py`. The archived Python scripts and APDL batch decks retain their original Windows paths. Configure the ANSYS executable and regenerate or update batch paths in the working copy for a different installation. Their original input decks and port-response outputs remain included for inspection. The benchmark scripts measure complete batch workflows; timing depends on hardware, workers, threads and solver startup behavior.

A public repository is an access location, not a claim of journal acceptance or an independently validated physical model. The data and code support the paper's stated linear elastic plane-stress setting. A reuse license has not been selected in this release.
