# Energy-consistent multifidelity retained-compliance models

Rupesh Kumar Tipu, Department of Civil Engineering, Dayananda Sagar College of Engineering, Bengaluru, India. Correspondence: tipu0003@gmail.com.

This study examines learned corrections to finite-element compliance operators for perforated steel-web idealizations. The plane model has three retained ports; the shell model has six. The archived operators, frozen model choices, competing methods, prediction files and validation records allow readers to check the numerical comparisons without rerunning the finite-element campaign.

The new study occupies `study_20261204/`. The earlier repository study remains available at commit `d0df7540a396d146b3bd96613f08290e805c6411`. Its geometries, models and results belong to a separate experiment.

## What the models predict

Each compliance matrix maps the specified work-conjugate port forces to retained displacements. The models do not predict a complete stress or displacement field. Native contour plots come from their identified ANSYS analyses. The mechanical assumptions are static, small-displacement linear elasticity; the results do not establish buckling or ultimate resistance.

Geometry uses metres and forces use newtons. Stored compliance matrices use nm/N. For a load vector `f`, the retained displacement is `1e-9*C@f` metres, and elastic work is `0.5e-9*f.T@C@f` joules. The shell port order is Y1, Y2, Y3, Z1, Z2, Z3. Signed interpolation weights enter both loading and response extraction. The plane Q4 and Q8 implementations use opposite global vertical force/observation signs, which preserve the operator convention; their native fields must therefore be compared under matching physical load directions.

The plane numerical reference uses PLANE182 at nominal mesh size 0.02625 m. Its further-refinement audit uses 0.01875 m. The adopted shell reference uses SHELL281 at 0.04 m, with 0.02 m in the independent refinement audit. These finite-resolution references are not exact continuum solutions. Historical `P1` filenames refer to the four-node elements, not triangular P1 elements.

## Evidence and use

`release_manifest.json` lists the public files and their SHA-256 digests. `verification/REPRODUCING.md` gives the supported integrity, raw-operator and frozen-prediction replay commands. The full saved query cohort is required for the transductive graph comparison. Fitting, reference selection and calibration must remain separate from confirmation.

The compact release retains exact raw port-response files and the original aggregate operators. Regenerable input decks have separate original-byte and normalized-text hashes. Complete solver databases and private full solver logs are omitted. Structured diagnostic records and the original acceptance reports document their review; public replay cannot recheck omitted log text. Selected native images retain their source-record and rendering provenance.

Competing methods, failed runs, warning reviews and versioned implementation amendments remain visible. Comparisons use the stated target, error measure, input meshes, supervision and computational cost. Agreement in one metric does not imply an advantage for every metric or every geometry. Risk statements apply only to the declared IID calibration setting and frozen numerical target; the shifted and partial-supervision studies have no corresponding risk certificate.

## Main findings

For the shell benchmark, the selected physical-Gram correction reduces median worst-direction energy error against the adopted reference by about 76% relative to the intermediate quadratic mesh. It preserves load-coordinate consistency to roundoff and supports separate three-load observation studies. Full packed-log correction has lower median errors on the same full inputs. Intermediate Q8 is both faster and more accurate in the plane energy metric. These comparisons define the method's scope rather than an unrestricted superiority claim.

Matched complete online batch time ratios relative to each numerical reference are 2.84 for the plane Gram model and 2.59 for the shell Gram model on the recorded workstation. Isolated-query ratios are more variable. All performance warnings and repetitions are retained. Initial-data, search and calibration costs are not sufficiently measured under a common protocol to establish a numerical break-even point.
