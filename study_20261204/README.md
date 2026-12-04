# Retained-compliance study: 4 December 2026 extension

Rupesh Kumar Tipu, Department of Civil Engineering, Dayananda Sagar College of Engineering, Bengaluru, India. Correspondence: tipu0003@gmail.com.

This directory archives the separate two-dimensional continuum and six-port shell studies. The original repository study remains at commit `d0df7540a396d146b3bd96613f08290e805c6411`. Its geometry set, split, model and reported errors describe a different experiment and must not be pooled with this extension. The original repository files remain unchanged.

## Physical scope and units

The calculations concern small-displacement, static, linear-elastic retained compliance of perforated steel-web idealizations. The learned objects map specified work-conjugate loads to retained responses; they do not predict complete displacement or stress fields. Native field plots come from their recorded ANSYS solves or explicitly labelled mechanical reconstructions. The study does not establish yielding, buckling, contact, large-deformation or full-beam resistance predictions.

Geometry is in metres, forces in newtons and displacement in metres. Compliance arrays use nm/N. For a force vector `q` in N and a stored matrix `C`, retained displacement is `1e-9*C@q` metres and elastic work is `0.5e-9*q.T@C@q` joules. The material modulus is 200 GPa and Poisson ratio is 0.3. Basis loads have magnitude 10 kN. The plane problem has three ports; shell ports follow Y1, Y2, Y3, Z1, Z2, Z3. Signed interpolation weights enter both loads and observations; negative Q8 corner weights must be retained. Plane Q4 uses downward forces and negative vertical displacement observations; the plane Q8 comparator uses upward forces and positive observations. Their operator signs agree, while their physical fields have opposite loading directions. Shell basis forces and observations use positive Y or Z components.

Legacy `P1` names in filenames denote four-node PLANE182 or SHELL181 models, not triangular P1 elements. Quadratic models use PLANE183 or SHELL281. The plane primary numerical reference uses nominal mesh size 0.02625 m, with 0.01875 m for its further-refinement audit. The adopted shell reference is SHELL281 at nominal 0.04 m; the final reference audit uses 0.02 m. These are numerical reference solutions, not exact continuum truth. Risk statements concern the declared IID calibration law and fixed numerical target; shifted test cases and partial-label models have no corresponding risk certificate.

## Evidence and reproduction

The exact public file allowlist, byte sizes and SHA-256 hashes are in `release_manifest.json` and `SHA256SUMS`. The package contains 14175 allowlisted research files. The provenance census retains accepted, rejected and superseded research attempts with their reasons; failed runs do not enter accepted operator tables. No uploaded journal PDFs, ANSYS installation files, license configuration or complete solver database collection is included.

Start with [verification/REPRODUCING.md](verification/REPRODUCING.md) for the recorded source layout, Python versions, separately installed ANSYS requirements and explicit commands for verifying data, reproducing analysis, retraining and regenerating selected FE examples. Run expensive stages only in a separate working directory. Preserve stage boundaries and locked designs; freeze selection before calibration and test labels. Limit BLAS threads and reserve complete solver/core budgets before launching jobs. Training or FE commands are never run by the export script.

Verify this directory from its parent with the included exporter:

```text
python study_20261204/verification/prepare_research_release_v3.py verify --package study_20261204
```

Verification hashes files and checks named JSON dependencies without loading models. Joblib artifacts can execute code when deserialized; load only reviewed, trusted project artifacts in the recorded environment. The supplied independent numerical reproduction report separately checks saved operators, predictions, statistics and stated invariants. Export integrity alone does not establish scientific accuracy or general superiority.

## Interpretation

Selection and confirmation results include all prespecified competing methods and retained failures. Read all metrics, reference resolutions and acquisition costs together. A positive result in one metric does not imply superiority in every metric, geometry regime or cost setting. No DOI is assigned by this export. Cite the repository and the eventual immutable release commit when it exists.

The V3 verification profile permits only the exact reviewed `timing_tools_20261204_v6/timing_commands.ps1` reproduction runner; other PowerShell files are excluded. The exporter never executes that runner.
