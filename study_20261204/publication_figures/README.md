# Reproduce the manuscript figures

These original Python programs produced the quantitative figures and the geometry/workflow diagrams in the manuscript. Native ANSYS figures use the separate native-validation sources and are not redrawn here.

Run from the repository root, using Python with NumPy, SciPy, pandas and Matplotlib:

```text
python study_20261204/publication_figures/reproduce_manuscript_figures.py --package study_20261204 --output replay_outputs/manuscript_figures
```

Choose a new output directory outside the archived study. The wrapper validates each named released input against the release manifest, verifies the development-operator subset, and copies only the needed inputs into a separate work layout. It runs the original plotting programs unchanged. No model fitting, test-based selection or ANSYS execution occurs. The shell builder independently recomputes numerical metrics and comparisons from frozen prediction arrays.

The original programs predate this portable wrapper. Their output folders retain their historical names; these names do not signify new model choices. PDF timestamps and Matplotlib/font versions can affect rendered byte hashes. Compare analytical tables and numerical content, not PDF timestamp bytes. All diagrams use numerical plotting code; no generative-image output is used.
