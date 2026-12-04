"""Graph-Laplacian multi-fidelity baseline adapted to SPD port compliance.

Source: Pinti, Budd, Hoffmann and Oberai, CMAME 435 (2025) 117647,
doi:10.1016/j.cma.2024.117647; author manuscript arXiv:2409.08211v2.

Faithful ingredients: self-tuned Gaussian graph (Eq. 3), symmetric normalized
Laplacian (Eq. 5, p=q=1/2), Gaussian displacement prior (Eq. 8), Gaussian
observation likelihood, and posterior-mean normal equation (Eqs. 18--20).

Adaptations: port operators are represented by a matrix logarithm relative to
one fixed TRAINING reference; reconstruction enforces SPD. Optional geometry
and second-mesh descriptors match available competitor information. Training
points are supplied by the experiment, not the paper's spectral sampling policy.
The inductive extension is a standard eigenfunction Nystrom extension, NOT the
paper's Section 3.2 finite-graph Nystrom-QR algorithm. No test labels are used.

API matches equivariant_models: fit(low, anchor, target, geometry=None),
predict(low, anchor, geometry=None). anchor is the baseline fidelity whose
log-output receives a graph-learned correction; low is optional extra input.
This model does NOT claim port-basis equivariance or transfer across port count.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial.distance import cdist


def _sym(a):
    return (a + np.swapaxes(a, -1, -2)) / 2.0


def _matrices(a, name):
    a = np.asarray(a, dtype=float)
    if a.ndim == 2:
        a = a[None]
    if a.ndim != 3 or a.shape[1] != a.shape[2] or not len(a):
        raise ValueError(f"{name} must be a nonempty (n,m,m) array")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} has non-finite values")
    rel = np.linalg.norm(a-a.transpose(0, 2, 1), axis=(1, 2)) / np.maximum(
        np.linalg.norm(a, axis=(1, 2)), np.finfo(float).tiny)
    if np.max(rel) > 1e-9:
        raise ValueError(f"{name} is not symmetric")
    a = _sym(a)
    np.linalg.cholesky(a)  # Never silently project input operators to SPD.
    return a


def _log_spd(a):
    w, v = np.linalg.eigh(_sym(a))
    if np.any(w <= 0):
        raise ValueError("Matrix logarithm requires positive eigenvalues")
    return _sym((v * np.log(w)[:, None, :]) @ v.transpose(0, 2, 1))


def _geometry(g, n):
    if g is None:
        return np.empty((n, 0))
    g = np.asarray(g, dtype=float)
    if g.ndim == 1:
        g = g[:, None]
    if g.ndim != 2 or len(g) != n or not np.isfinite(g).all():
        raise ValueError("geometry must be a finite (n,p) array")
    return g


class GraphMultifidelityCorrection:
    """Bayesian graph posterior mean with optional inductive deployment.

    mode='inductive': training graph only; query predictions are batch invariant.
    mode='transductive': rebuild graph over training plus the supplied unlabeled
        query batch. This is close to the paper's finite-dataset formulation;
        predictions MAY change with the composition of the query batch.

    graph_features='anchor' is closest to the original response-only graph.
    'matched' augments the graph with low response and optional geometry. The
    output always corrects anchor toward target in fixed-reference log space.

    ridge is eta=sigma^2*kappa, so the posterior objective is
      ||P Phi-Y||_F^2 + ridge*tr(Phi.T (I+L/tau)^beta Phi).
    It is NOT divided by the number of samples. In Pinti's notation,
    omega=kappa*tau^(-beta). Only the product controls the posterior mean.
    tau=None chooses the smallest numerically positive training/graph eigenvalue.
    max_modes=None uses all modes in transductive mode; inductive mode excludes
    normalized-adjacency eigenvalues <= nystrom_min_eigenvalue for stability.
    All hyperparameters must be chosen on development data, never final tests.
    """
    def __init__(self, mode="inductive", graph_features="matched", ridge=1e-4,
                 beta=1.0, tau=None, neighbors=7, bandwidth_scale=1.0,
                 max_modes=64, nystrom_min_eigenvalue=1e-4,
                 output_scale_floor=1e-3):
        if mode not in {"inductive", "transductive"}:
            raise ValueError("mode must be inductive or transductive")
        if graph_features not in {"anchor", "matched"}:
            raise ValueError("graph_features must be anchor or matched")
        if ridge <= 0 or beta <= 0 or bandwidth_scale <= 0:
            raise ValueError("ridge, beta and bandwidth_scale must be positive")
        if tau is not None and tau <= 0:
            raise ValueError("tau must be positive")
        if neighbors < 1 or (max_modes is not None and max_modes < 1):
            raise ValueError("neighbors and max_modes must be positive")
        if not (0 < nystrom_min_eigenvalue < 1):
            raise ValueError("nystrom_min_eigenvalue must lie in (0,1)")
        if output_scale_floor <= 0:
            raise ValueError("output_scale_floor must be positive")
        self.mode, self.graph_features = mode, graph_features
        self.ridge, self.beta, self.tau = float(ridge), float(beta), tau
        self.neighbors, self.bandwidth_scale = int(neighbors), float(bandwidth_scale)
        self.max_modes = max_modes
        self.nystrom_min_eigenvalue = nystrom_min_eigenvalue
        self.output_scale_floor = output_scale_floor

    def _pack(self, a):
        return a[:, self.ij_[0], self.ij_[1]] * self.pack_weights_

    def _unpack(self, y):
        out = np.zeros((len(y), self.m_, self.m_))
        out[:, self.ij_[0], self.ij_[1]] = y / self.pack_weights_
        out[:, self.ij_[1], self.ij_[0]] = y / self.pack_weights_
        return out

    def _coordinates(self, a):
        vals = []
        for mat in a:
            left = solve_triangular(self.reference_chol_, mat, lower=True,
                                    check_finite=False)
            vals.append(solve_triangular(self.reference_chol_, left.T,
                                         lower=True, check_finite=False).T)
        return self._pack(_log_spd(np.asarray(vals)))

    def _input(self, low, anchor, geometry):
        low, anchor = _matrices(low, "low"), _matrices(anchor, "anchor")
        if low.shape != anchor.shape or low.shape[-1] != self.m_:
            raise ValueError("Input shapes/port count changed")
        g = _geometry(geometry, len(low))
        if g.shape[1] != self.geometry_columns_:
            raise ValueError("Number of geometry columns changed")
        a = self._coordinates(anchor)
        x = a if self.graph_features == "anchor" else np.c_[a, self._coordinates(low), g]
        return x, a

    def _graph(self, z):
        n = len(z)
        if n < 2:
            raise ValueError("Graph requires at least two training samples")
        dist2 = np.maximum(cdist(z, z, metric="sqeuclidean"), 0.0)
        np.fill_diagonal(dist2, 0.0)
        # Self is excluded: index R includes R non-self neighbours after the
        # diagonal zero. Coincident samples use a positive scale to avoid 0/0.
        r = min(self.neighbors, n-1)
        local = np.sqrt(np.partition(dist2, r, axis=1)[:, r])
        positive = local[local > 1e-12]
        fallback = float(np.median(positive)) if len(positive) else 1.0
        local = np.where(local > 1e-12, local, fallback)
        denom = local[:, None] * local[None, :] * self.bandwidth_scale**2
        w = np.exp(-dist2 / denom)
        np.fill_diagonal(w, 0.0)
        degree = w.sum(axis=1)
        if np.min(degree) <= np.finfo(float).tiny:
            raise FloatingPointError("Disconnected zero-degree graph; increase bandwidth")
        adjacency = w / np.sqrt(degree[:, None] * degree[None, :])
        laplacian = _sym(np.eye(n)-adjacency)
        eig, vec = np.linalg.eigh(laplacian)
        if eig.min() < -1e-9:
            raise FloatingPointError("Numerically indefinite graph Laplacian")
        eig = np.maximum(eig, 0.0)  # Only roundoff in a proven PSD graph matrix.
        nz = eig[eig > 1e-9]
        tau = float(self.tau) if self.tau is not None else (float(nz[0]) if len(nz) else 1.0)
        return {"z": z, "local": local, "degree": degree, "L": laplacian,
                "eig": eig, "vec": vec, "tau": tau}

    def _posterior(self, graph, y, n_labeled, inductive=False):
        eig, vec = graph["eig"], graph["vec"]
        keep = np.arange(len(eig))
        if inductive:
            keep = keep[(1.0-eig) > self.nystrom_min_eigenvalue]
        if self.max_modes is not None:
            keep = keep[:min(len(keep), self.max_modes)]
        if not len(keep):
            raise FloatingPointError("No stable graph eigenmodes remain")
        eig, vec = eig[keep], vec[:, keep]
        penalty = self.ridge * (1.0+eig/graph["tau"])**self.beta
        design = vec[:n_labeled]
        normal = design.T @ design + np.diag(penalty)
        coef = cho_solve(cho_factor(_sym(normal), lower=True, check_finite=False),
                         design.T @ y, check_finite=False)
        return eig, vec, coef

    def fit(self, low, anchor, target, geometry=None):
        low = _matrices(low, "low")
        anchor = _matrices(anchor, "anchor")
        target = _matrices(target, "target")
        if low.shape != anchor.shape or target.shape != anchor.shape:
            raise ValueError("Training low, anchor and target shapes differ")
        self.m_ = anchor.shape[-1]
        self.ij_ = np.triu_indices(self.m_)
        self.pack_weights_ = np.where(self.ij_[0] == self.ij_[1], 1., np.sqrt(2.))
        self.reference_chol_ = np.linalg.cholesky(anchor.mean(axis=0))
        self.geometry_columns_ = _geometry(geometry, len(anchor)).shape[1]
        x, abase = self._input(low, anchor, geometry)
        self.feature_mean_ = x.mean(axis=0)
        spread = x.std(axis=0)
        self.feature_active_ = spread > 1e-9 * np.maximum(1., np.max(np.abs(x), axis=0))
        self.feature_scale_ = spread[self.feature_active_]
        # A fully constant LF graph remains well-defined (identical zero nodes).
        z = ((x-self.feature_mean_)[:, self.feature_active_] / self.feature_scale_
             if np.any(self.feature_active_) else np.zeros((len(x), 1)))
        outspread = abase.std(axis=0)
        floor = self.output_scale_floor * max(float(outspread.max()), 1e-8)
        self.output_scale_ = np.maximum(outspread, floor)
        self.y_ = (self._coordinates(target)-abase) / self.output_scale_
        self.training_z_ = z.copy()
        self.graph_ = self._graph(z)
        self.eig_, self.vec_, self.coef_ = self._posterior(
            self.graph_, self.y_, len(z), inductive=(self.mode == "inductive"))
        self.training_metadata_ = {
            "mode": self.mode, "graph_features": self.graph_features,
            "training_samples": len(z), "ports": self.m_,
            "retained_modes": len(self.eig_), "tau_training": self.graph_["tau"],
            "ridge": self.ridge, "beta": self.beta,
            "publication": "10.1016/j.cma.2024.117647",
            "test_labels_used": False, "geometry_columns": self.geometry_columns_,
            "operator_adaptation": "fixed-training-reference log coordinates",
            "uncertainty_claim": "none; posterior mean only",
        }
        return self

    def _query_modes(self, z):
        dist2 = np.maximum(cdist(z, self.training_z_, metric="sqeuclidean"), 0.)
        r = min(self.neighbors, len(self.training_z_))
        local = np.sqrt(np.partition(dist2, r-1, axis=1)[:, r-1])
        fallback = float(np.median(self.graph_["local"]))
        local = np.where(local > 1e-12, local, fallback)
        w = np.exp(-dist2 / (local[:, None]*self.graph_["local"][None, :]
                            * self.bandwidth_scale**2))
        d = w.sum(axis=1)
        # Exact feature matches use the stored eigenfunction row. This both
        # reproduces fitted graph nodes and avoids reintroducing their self-edge.
        nearest = dist2.argmin(axis=1)
        matches = dist2[np.arange(len(z)), nearest] < 1e-24
        modes = np.zeros((len(z), len(self.eig_)))
        connected = d > np.finfo(float).tiny
        if np.any(connected):
            normalized = w[connected] / np.sqrt(d[connected, None]
                                               * self.graph_["degree"][None, :])
            modes[connected] = (normalized @ self.vec_) / (1.0-self.eig_)[None, :]
        modes[matches] = self.vec_[nearest[matches]]
        # A query with no numerically connected neighbours gets zero residual,
        # i.e. its actual anchor FE operator. This is not an accuracy guarantee.
        return modes

    def predict_coordinates(self, low, anchor, geometry=None):
        if not hasattr(self, "y_"):
            raise RuntimeError("Model is not fitted")
        x, abase = self._input(low, anchor, geometry)
        z = ((x-self.feature_mean_)[:, self.feature_active_] / self.feature_scale_
             if np.any(self.feature_active_) else np.zeros((len(x), 1)))
        if self.mode == "inductive":
            residual = self._query_modes(z) @ self.coef_
        else:
            graph = self._graph(np.vstack([self.training_z_, z]))
            _, vec, coef = self._posterior(graph, self.y_, len(self.y_))
            residual = vec[len(self.y_):] @ coef
        return abase + residual * self.output_scale_

    def predict(self, low, anchor, geometry=None):
        coord = self.predict_coordinates(low, anchor, geometry)
        w, v = np.linalg.eigh(self._unpack(coord))
        if not np.isfinite(w).all() or np.max(np.abs(w)) > 600:
            raise FloatingPointError("Unsafe log-operator prediction; no hidden clipping")
        ex = (v * np.exp(w)[:, None, :]) @ v.transpose(0, 2, 1)
        result = _sym(self.reference_chol_[None] @ ex
                      @ self.reference_chol_.T[None])
        np.linalg.cholesky(result)
        return result


# A short alias for callers maintaining a common registry of comparator models.
BayesianGraphCorrection = GraphMultifidelityCorrection
