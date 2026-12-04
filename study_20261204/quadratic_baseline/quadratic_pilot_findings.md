# Quadratic FE pilot findings — 4 December 2026

All 18 planned models completed successfully: 12 PLANE183 models on four development geometries and six SHELL281 models on two existing pilot geometries. Every model returned a finite positive-definite reciprocal operator. The largest reciprocity residual was 2.15e-14. The complete ANSYS log contains zero errors, zero warnings, zero literal error markers, and the completion marker. The two-model preliminary smoke test also passed.

The following error is the maximum relative strain-energy discrepancy over all load vectors. Each table entry gives the mean and maximum across the small, preselected geometry group. The 2D reference is PLANE182 at refined_reference resolution; the shell reference is SHELL181 at ultra resolution. These are numerical references, not exact solutions.

| Model | Resolution | Mean error (%) | Maximum error (%) | Nodes per geometry |
|---|---|---:|---:|---:|
| 2D PLANE183 | coarse | 0.19403 | 0.41207 | 687–925 |
| 2D PLANE183 | middle | 0.05377 | 0.11798 | 1,364–1,824 |
| 2D PLANE183 | fine | 0.04050 | 0.05984 | 2,788–3,652 |
| 2D PLANE182 | coarse | 4.48878 | 5.42515 | 244–328 |
| 2D PLANE182 | middle | 2.37372 | 3.06879 | 476–636 |
| 2D PLANE182 | fine | 1.20564 | 1.56206 | 960–1,257 |
| 3D SHELL281 | coarse | 0.18886 | 0.20420 | 2,316–3,209 |
| 3D SHELL281 | middle | 0.10042 | 0.10125 | 8,608–11,901 |
| 3D SHELL281 | fine | 0.11010 | 0.11223 | 32,798–45,773 |
| 3D SHELL181 | coarse | 3.16249 | 3.84774 | 796–1,100 |
| 3D SHELL181 | middle | 1.57296 | 1.79238 | 2,916–4,026 |
| 3D SHELL181 | fine | 0.71596 | 0.76433 | 11,024–15,374 |

Quadratic FE is a strong competitor and must remain in the final comparison. The results do not support a claim that a learned correction is inherently preferable to ordinary p-refinement. A comparison of complete workflows at matched target accuracy is needed before any efficiency conclusion.

The shell quadratic middle-to-fine changes are only 0.01322% and 0.00701%. The quadratic fine operators differ from the linear ultra references by about 0.11%, while linear extra-to-ultra changes are 0.21314% and 0.21945%. This pattern calls for a reference-accuracy investigation. It does not establish either formulation as exact. The quadratic coarse-to-fine changes are 0.31053% and 0.28037%; therefore, the smaller coarse discrepancies against the linear ultra references partly reflect cancellation. Curved opening edges, interpolation, and differing shell formulations may all contribute. The 2D quadratic middle-to-fine change ranges from 0.04040% to 0.13204%; four development cases cannot establish population-wide accuracy.

The pilot requests three complete basis solves per 2D model and six per shell model. The 18-model batch took 104.64 seconds with one two-core ANSYS process, while other authorized research jobs were active. This number is an execution record only. The APDL per-case wall clock has one-second granularity, returning zero for several short cases; it must not support a runtime or speedup claim. A later controlled benchmark must include all basis solves, startup and output costs, and repeated timings.

`quadratic_baseline.py` contains mesh elevation, signed work-conjugate integration, model generation, and solver validation. `quadratic_mesh_checks.json` records geometric and polynomial moment checks. `quadratic_pilot_records.json` stores all matrices and per-model metadata. `quadratic_pilot_comparison.json` stores the complete per-case error report. `quadratic_pilot_reference_records.json` stores the six reference matrices used for the comparisons. `quadratic_pilot_status.json` records solver completion and validation.

The corresponding Windows evidence is isolated under `E:\FEM_ML_Q1_Extension_20261204\quadratic_baseline`. It includes every generated APDL input, compressed mesh/weight/support arrays, the full solver log, raw operator values, timing outputs, manifests, and summary files. No test-set geometry or label was used, and no original research file was modified.
