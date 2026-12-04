# Three-load supervision with full response channels

This development experiment retains six-port low- and intermediate-mesh operators, but reference supervision consists only of Y=C_ref P. Every geometry uses the same 6×3 physical load matrix P within a strategy. The first strategy chooses the three FY ports. The second chooses one seeded orthonormal random subspace, shared across training and selection geometries. Each strategy requires three reference load solutions per geometry, if generated directly.

The observed 6×3 response block contains 18 scalar entries and 15 independent combinations of a symmetric 6×6 compliance matrix. Six combinations remain unobserved. The method therefore relies on a structured correction and information shared across geometries. It does not recover an arbitrary full compliance matrix from three loads without assumptions.

Write the anchor as H=LLᵀ. Define q=LᵀP and b=L⁻¹Y. The candidate expresses a symmetric normalized tangent through invariant coefficient functions and covariant matrix generators. The linearized ridge objective fits Tq to b−q, with each geometry weighted by 1/||b||²_F. Prediction always reconstructs L exp(T)Lᵀ, which is symmetric positive definite. Hyperparameter selection evaluates the exact exponential prediction against the observed Y columns, rather than the fitted linear approximation.

Under a physical coordinate change C′=AᵀCA, the loads and responses transform as P′=A⁻¹P and Y′=AᵀY. The physical load Gram transforms as G′=AᵀGA. The whitened response objective remains unchanged. Congruence tests verify this behavior for the Gram-aware, spectral, scalar, and three-mesh families. A coordinate-based 21-generator symmetric tangent model receives the same observed columns, geometry/invariant features, kernel centers, and hyperparameter grid. It provides an equally supervised SPD baseline.

Each family receives 16 fixed ridge/bandwidth combinations and 128 kernel centers. Selection uses median normalized response error plus one quarter of its 90th percentile on the 64 selection geometries. All configurations are locked before full six-port energy diagnostics. No calibration or test record is accepted. The fit uses only the 256 training geometries. The trial grid has 288 configurations when the coordinate and three-mesh controls are included.

The saved diagnostics include the rank and nonzero singular-value condition number of the observed tensor design [vec(B_k q)], tangent Frobenius and spectral norms, cap activation, and exact-versus-linear response errors. The matrix-exponential remainder satisfies ||exp(T)−I−T||₂ ≤ ½ exp(||T||₂)||T||²₂. The corresponding response-error upper bound multiplies this quantity by ||q||_F/||b||_F. The code checks this bound on every diagnostic geometry.

Existing six-load reference operators supply Y algebraically for this experiment. The report therefore establishes restricted supervision, not a measured runtime saving. Three RHS can share an FE factorization with six RHS; a claim about generation time requires a separate measured three-versus-six-load experiment.

Run the full-supervision selector first, then execute this job with at most four ML workers and one BLAS thread per worker:

```text
python partial_response_experiment.py --root E:\FEM_ML_Q1_Extension_20261204\shell3d --workers 4 --centers 128 --include-three-mesh --include-coordinate
```

The separate projected 3×3 experiment uses different information: it discards cross-channel responses and evaluates port-dimension transfer. Its random strategy assigns one independently seeded subspace per geometry. The two protocols must not be combined or described as the same supervision setting.
