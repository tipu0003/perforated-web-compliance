# Partial-port supervision: development protocol

This experiment asks whether a correction learned from three load directions can predict a six-port compliance operator. It uses only the frozen 256 training and 64 selection geometries from the 3D development set. Calibration and test records are forbidden inputs.

Each geometry receives exactly one rank-three orthonormal matrix P. The vertical strategy chooses the first three physical FY ports. The random strategy obtains P from a seeded QR decomposition, with an identifier-derived seed that remains stable when file ordering changes. Each mesh supplies only PᵀCP to model fitting and projected selection. The physical load Gram transforms to PᵀIP=I₃.

The projected target contains six independent symmetric entries, compared with 21 entries for the full six-port target. Three signed mixed-load solves suffice to recover this projected target. Such solves could also provide the richer block CP if all six response channels were retained; this experiment deliberately does not use that additional information. Existing six-load results provide the projections algebraically, so this experiment cannot establish a measured reduction in data-generation time.

The candidates comprise Gram-aware, spectral, learned scalar, and optional three-mesh correction. The first three families use the coarse/mid and mid/fine input pairs separately. Every family receives a fixed 16-point ridge/bandwidth grid. The projected selection criterion equals median energy error plus one quarter of its 90th percentile. All winning configurations enter a saved lock before the script makes any full six-port prediction. Full six-port errors remain development diagnostics and cannot select hyperparameters within this protocol.

The same fitted coefficient functions then predict the six-port operators without additional fitting. Their matrix formulas accept different port dimensions, but that capability does not guarantee accurate transfer. Projection generally does not commute with matrix logarithms, and spectral features change distribution when the port dimension changes. Any transfer failure must remain visible in the report. A controlled case with proportional operators verifies that a common scalar correction can transfer exactly.

The experiment runs with at most four ML workers and one BLAS thread per worker. The full-supervision 3D selector must finish before this job starts. The command is:

```text
python port_transfer_experiment.py --root E:\FEM_ML_Q1_Extension_20261204\shell3d --workers 4 --centers 128 --include-three-mesh
```

The default configuration evaluates 224 trials and preserves the complete projected grid, projection matrices, configuration lock, fitted models, predictions, per-geometry errors, and a report. Raw coarse, mid, and fine operators and a partial-label global scalar correction provide input baselines. The separate full-supervision selector supplies the corresponding six-label comparison.

Six software tests passed before the research run. They cover stable orthonormal projections, equality of projected and mixed-load energy, refusal of calibration/test rows, exact scalar transfer for proportional operators, explicit physical-Gram handling, and a complete synthetic end-to-end protocol run. These software checks do not establish research accuracy.
