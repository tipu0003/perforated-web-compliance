"""Port-basis-equivariant log-compliance corrections and matched baselines.

Research candidate, not an established accuracy or speedup claim.  All inputs
must be true symmetric positive-definite compliance matrices in identical
physical port coordinates.  Nothing in predict uses a reference/target matrix.

API: model.fit(low, anchor, target, geometry=None); model.predict(low, anchor,
geometry=None). Matrix arrays have shape (n,m,m); geometry has shape (n,p).
Geometry columns must not depend on an arbitrary load-basis reparameterization.
The same fitted equivariant model supports different port counts.  Such transfer
is an algebraic capability, not a guarantee of prediction accuracy.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import rbf_kernel


def sym(a):
    a = np.asarray(a, dtype=float)
    return (a + a.swapaxes(-1, -2)) / 2


def spectral(a, fn):
    w, v = np.linalg.eigh(sym(a))
    return sym((v * fn(w)[..., None, :]) @ v.swapaxes(-1, -2))


def log_spd(a):
    w, v = np.linalg.eigh(sym(a))
    if np.any(w <= 0) or not np.isfinite(w).all():
        raise ValueError("SPD matrix logarithm requires positive eigenvalues; no eigenvalue clipping is applied")
    return sym((v * np.log(w)[..., None, :]) @ v.swapaxes(-1, -2))


def validate_matrices(a, name):
    a = np.asarray(a, dtype=float)
    if a.ndim == 2:
        a = a[None]
    if a.ndim != 3 or a.shape[-1] != a.shape[-2]:
        raise ValueError(f"{name} must have shape (n,m,m)")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contains a non-finite value")
    relsym = np.linalg.norm(a - a.swapaxes(-1, -2), axis=(-2, -1)) / np.maximum(np.linalg.norm(a, axis=(-2, -1)), np.finfo(float).tiny)
    if np.max(relsym) > 1e-9:
        raise ValueError(f"{name} is not reciprocal (relative asymmetry {relsym.max():g})")
    a = sym(a)
    np.linalg.cholesky(a)  # Fail visibly rather than silently change the operator.
    return a


def whiten(chol, a):
    """Return R^-1 A R^-T for H=R R^T without forming inverses."""
    vals = []
    for r, x in zip(chol, a):
        left = solve_triangular(r, x, lower=True, check_finite=False)
        vals.append(solve_triangular(r, left.T, lower=True, check_finite=False).T)
    return sym(np.asarray(vals))


def contexts(low, anchor, target=None):
    low = validate_matrices(low, "low")
    anchor = validate_matrices(anchor, "anchor")
    if low.shape != anchor.shape:
        raise ValueError("low and anchor shapes differ")
    r = np.linalg.cholesky(anchor)
    dmat = -log_spd(whiten(r, low))
    magnitude = np.maximum(np.linalg.norm(dmat, axis=(-2, -1)), 1e-12)
    out = {"R": r, "D": dmat, "d": magnitude, "m": anchor.shape[-1]}
    if target is not None:
        target = validate_matrices(target, "target")
        if target.shape != low.shape:
            raise ValueError("target shape differs from input")
        out["T"] = log_spd(whiten(r, target))
    return out


def invariant_features(q, geometry=None):
    """No ordinary anchor eigenspectrum: it is not congruence-invariant."""
    n = len(q["D"])
    if geometry is None:
        geometry = np.empty((n, 0))
    geometry = np.asarray(geometry, dtype=float)
    if geometry.ndim == 1:
        geometry = geometry[:, None]
    if geometry.ndim != 2 or len(geometry) != n or not np.isfinite(geometry).all():
        raise ValueError("geometry must be a finite (n,p) array")
    e = np.linalg.eigvalsh(q["D"])
    # Means/rms allow one fixed feature dimension for any number of ports.
    extra = np.c_[np.log(q["d"]), e.mean(1), np.sqrt((e**2).mean(1)),
                  np.cbrt((e**3).mean(1)), e.min(1), e.max(1)]
    return np.c_[geometry, extra]


def tensor_bases(q, kind="quadratic"):
    n, m, _ = q["D"].shape
    z = q["D"] / q["d"][:, None, None]
    if kind == "scalar":
        return z[:, None]
    if kind != "quadratic":
        raise ValueError("basis must be scalar or quadratic")
    eye = np.broadcast_to(np.eye(m) / np.sqrt(m), (n, m, m))
    z2 = z @ z
    z2 = z2 - np.trace(z2, axis1=-2, axis2=-1)[:, None, None] * np.eye(m)[None] / m
    # A smooth floor makes a repeated/near-repeated spectrum harmless. No
    # eigenvector tracking or eigenvalue-gap division is used in fitting.
    scale = np.sqrt(np.linalg.norm(z2, axis=(-2, -1))**2 + 1e-8)
    z2 = z2 / scale[:, None, None]
    return np.stack([z, eye, z2], axis=1)


def reconstruct(q, tangent, cap=None):
    tangent = sym(tangent)
    if cap is not None:
        norm = np.linalg.norm(tangent, axis=(-2, -1))
        fac = np.minimum(1., cap * q["d"] / np.maximum(norm, 1e-30))
        tangent = tangent * fac[:, None, None]
    ev = np.linalg.eigvalsh(tangent)
    if np.max(np.abs(ev)) > 600:
        raise FloatingPointError("unsafe matrix exponential; inspect extrapolation rather than clip silently")
    ans = sym(q["R"] @ spectral(tangent, np.exp) @ q["R"].swapaxes(-1, -2))
    np.linalg.cholesky(ans)
    return ans


class KernelFeatures:
    """Deterministic Nyström RBF features plus an unpenalized intercept."""
    def __init__(self, kernel="rbf", gamma=None, max_centers=64, seed=412):
        self.kernel, self.gamma, self.max_centers, self.seed = kernel, gamma, max_centers, seed

    def fit(self, x):
        self.n_features_in_ = x.shape[1]
        if self.kernel == "constant":
            return self
        if self.kernel != "rbf":
            raise ValueError("kernel must be constant or rbf")
        # Near-constant invariant columns can contain only floating-point
        # whitening noise. Standardizing that noise would destroy numerical
        # equivariance, especially for repeated generalized eigenvalues.
        spread = np.std(x, axis=0)
        scale = np.maximum(1., np.max(np.abs(x), axis=0))
        self.active_ = spread > 1e-9 * scale
        if not np.any(self.active_):
            self.constant_only_ = True
            return self
        self.constant_only_ = False
        self.scaler_ = StandardScaler().fit(x[:, self.active_])
        z = self.scaler_.transform(x[:, self.active_])
        self.gamma_ = self.gamma if self.gamma is not None else 1 / max(1, z.shape[1])
        indices = np.random.default_rng(self.seed).choice(len(z), min(self.max_centers, len(z)), replace=False)
        self.centers_ = z[indices]
        km = rbf_kernel(self.centers_, self.centers_, gamma=self.gamma_)
        w, v = np.linalg.eigh(sym(km))
        keep = w > max(w.max() * 1e-10, 1e-12)
        self.rotation_ = v[:, keep] / np.sqrt(w[keep])
        return self

    def transform(self, x):
        if x.shape[1] != self.n_features_in_:
            raise ValueError("number of geometry/invariant features changed")
        if self.kernel == "constant" or self.constant_only_:
            return np.ones((len(x), 1))
        z = self.scaler_.transform(x[:, self.active_])
        phi = rbf_kernel(z, self.centers_, gamma=self.gamma_) @ self.rotation_
        return np.c_[np.ones(len(x)), phi]


class EquivariantCorrection:
    """Fit full normalized log targets using invariant scalar coefficient maps.

    For m ports: T=d * sum_k b_k(x) B_k(D/d). Each B is a matrix polynomial.
    Scalars use only geometry and discrepancy invariants. For every invertible
    load-basis transform A, predict(A.T L A,A.T H A)=A.T predict(L,H) A
    in exact arithmetic. The ridge objective is the complete Frobenius logtarget
    error, not diagonal targets obtained by potentially unstable eigenpair matching.
    """
    def __init__(self, basis="quadratic", kernel="rbf", ridge=1e-4,
                 gamma=None, max_centers=64, seed=412, cap_factor=2.):
        self.basis, self.ridge, self.cap_factor = basis, float(ridge), cap_factor
        self.features = KernelFeatures(kernel, gamma, max_centers, seed)

    def fit(self, low, anchor, target, geometry=None):
        q = contexts(low, anchor, target)
        x = invariant_features(q, geometry)
        b = tensor_bases(q, self.basis)
        return self._fit_context(q, x, b)

    def _fit_context(self, q, x, b):
        self.features.fit(x)
        phi = self.features.transform(x)
        y = q["T"] / q["d"][:, None, None]
        gram = np.einsum("nkim,nlim->nkl", b, b, optimize=True)
        rhs = np.einsum("np,nkim,nim->pk", phi, b, y, optimize=True)
        normal = np.einsum("np,nq,nkl->pkql", phi, phi, gram, optimize=True)
        p, k = phi.shape[1], b.shape[1]
        normal = normal.reshape(p*k, p*k) / len(phi)
        rhs = rhs.reshape(p*k) / len(phi)
        penalty = np.full((p, k), self.ridge)
        penalty[0] = max(self.ridge * 1e-5, 1e-12)
        normal.flat[::p*k+1] += penalty.ravel()
        self.coef_ = np.linalg.solve(normal, rhs).reshape(p, k)
        self.cap_ = None if self.cap_factor is None else self.cap_factor * max(1., float(np.max(np.linalg.norm(y, axis=(-2, -1)))))
        self.training_ports_ = q["m"]
        return self

    def predict_tangent(self, low, anchor, geometry=None):
        q = contexts(low, anchor)
        phi = self.features.transform(invariant_features(q, geometry))
        coefficients = phi @ self.coef_
        t = q["d"][:, None, None] * np.einsum("nk,nkij->nij", coefficients, tensor_bases(q, self.basis))
        return q, sym(t)

    def predict(self, low, anchor, geometry=None):
        q, t = self.predict_tangent(low, anchor, geometry)
        return reconstruct(q, t, self.cap_)


def two_discrepancy_context(low, middle, anchor, target=None):
    q = contexts(middle, anchor, target)
    low = validate_matrices(low, "low")
    if low.shape != q["R"].shape:
        raise ValueError("three-mesh inputs have different shapes")
    q["D1"] = -log_spd(whiten(q["R"], low))
    q["d1"] = np.maximum(np.linalg.norm(q["D1"], axis=(-2,-1)), 1e-12)
    return q


def two_discrepancy_features(q, geometry=None):
    main = invariant_features(q, geometry)
    e = np.linalg.eigvalsh(q["D1"])
    a, b = q["D1"], q["D"]
    cross = np.einsum("nij,nji->n", a, b) / (q["d1"]*q["d"])
    comm = np.linalg.norm(a@b-b@a, axis=(-2,-1)) / (q["d1"]*q["d"])
    return np.c_[main, np.log(q["d1"]),e.mean(1),np.sqrt((e**2).mean(1)),
                 np.cbrt((e**3).mean(1)),e.min(1),e.max(1),cross,comm]


def two_discrepancy_bases(q):
    m=q["m"];n=len(q["D"])
    a=q["D1"]/q["d1"][:,None,None]
    b=q["D"]/q["d"][:,None,None]
    eye=np.broadcast_to(np.eye(m)/np.sqrt(m),(n,m,m))
    def deviator_normalized(t):
        t=t-np.trace(t,axis1=-2,axis2=-1)[:,None,None]*np.eye(m)[None]/m
        return t/np.sqrt(np.linalg.norm(t,axis=(-2,-1))**2+1e-8)[:,None,None]
    return np.stack([a,b,eye,deviator_normalized(a@a),
                     deviator_normalized(b@b),deviator_normalized(sym(a@b))],axis=1)


class ThreeMeshEquivariantCorrection(EquivariantCorrection):
    """Three-mesh candidate with two generally noncommuting discrepancies.

    fit(low,middle,anchor,target,geometry); predict(low,middle,anchor,geometry).
    Includes both first powers, deviatoric squares, symmetrized product, identity.
    The three FE solve costs must all be charged in any efficiency comparison.
    """
    def fit(self, low, middle, anchor, target, geometry=None):
        q=two_discrepancy_context(low,middle,anchor,target)
        return self._fit_context(q,two_discrepancy_features(q,geometry),two_discrepancy_bases(q))

    def predict_tangent(self, low, middle, anchor, geometry=None):
        q=two_discrepancy_context(low,middle,anchor)
        phi=self.features.transform(two_discrepancy_features(q,geometry))
        t=q["d"][:,None,None]*np.einsum("nk,nkij->nij",phi@self.coef_,two_discrepancy_bases(q))
        return q,sym(t)

    def predict(self, low, middle, anchor, geometry=None):
        q,t=self.predict_tangent(low,middle,anchor,geometry)
        return reconstruct(q,t,self.cap_)


class GlobalScalarCorrection:
    """Original-style median global logdiscrepancy coefficient."""
    def fit(self, low, anchor, target, geometry=None):
        q = contexts(low, anchor, target)
        self.alpha_ = float(np.median(np.einsum("nij,nij->n", q["D"], q["T"]) / q["d"]**2))
        return self

    def predict(self, low, anchor, geometry=None):
        q = contexts(low, anchor)
        return reconstruct(q, self.alpha_ * q["D"])


class PackedLogCorrection:
    """Matched non-equivariant log-KRR baseline, same input features/kernel.

    It fits coordinates of the Cholesky-whitened logtarget; it guarantees SPD but
    does not guarantee load-basis equivariance or transfer to another port count.
    """
    def __init__(self, ridge=1e-4, gamma=None, max_centers=64, seed=412, cap_factor=2.):
        self.ridge, self.cap_factor = float(ridge), cap_factor
        self.features = KernelFeatures("rbf", gamma, max_centers, seed)

    def feature_matrix(self, q, anchor, geometry):
        return invariant_features(q, geometry)

    def fit(self, low, anchor, target, geometry=None):
        q = contexts(low, anchor, target)
        x = self.feature_matrix(q, anchor, geometry)
        self.features.fit(x)
        phi = self.features.transform(x)
        self.m_ = q["m"]
        self.ij_ = np.triu_indices(self.m_)
        self.weights_ = np.where(self.ij_[0] == self.ij_[1], 1., np.sqrt(2))
        yfull = q["T"] / q["d"][:, None, None]
        y = yfull[:, self.ij_[0], self.ij_[1]] * self.weights_
        reg = np.full(phi.shape[1], self.ridge)
        reg[0] = max(self.ridge * 1e-5, 1e-12)
        self.coef_ = np.linalg.solve(phi.T @ phi / len(phi) + np.diag(reg), phi.T @ y / len(phi))
        self.cap_ = None if self.cap_factor is None else self.cap_factor * max(1., float(np.max(np.linalg.norm(yfull, axis=(-2, -1)))))
        return self

    def predict_tangent(self, low, anchor, geometry=None):
        q = contexts(low, anchor)
        if q["m"] != self.m_:
            raise ValueError("packed-coordinate comparator cannot change port count")
        phi = self.features.transform(self.feature_matrix(q, anchor, geometry))
        y = phi @ self.coef_ / self.weights_
        t = np.zeros_like(q["D"])
        t[:, self.ij_[0], self.ij_[1]] = y
        t[:, self.ij_[1], self.ij_[0]] = y
        return q, t * q["d"][:, None, None]

    def predict(self, low, anchor, geometry=None):
        q,t=self.predict_tangent(low,anchor,geometry)
        return reconstruct(q,t,self.cap_)


def relative_energy_error(predicted, reference):
    """Exact maximum relative energy error over all nonzero retained loads."""
    predicted = validate_matrices(predicted, "predicted")
    reference = validate_matrices(reference, "reference")
    w = whiten(np.linalg.cholesky(reference), predicted - reference)
    return np.max(np.abs(np.linalg.eigvalsh(w)), axis=1)


def spectral_expressivity(low, anchor, target):
    """Development-only diagnostic; never call with test labels for selection.

    The best commuting projection is computed only as an expressivity diagnostic.
    Repeated eigenvalues use whole eigenspace blocks, so an arbitrary eigenbasis
    within a degenerate eigenspace cannot create a spurious restriction.
    """
    q = contexts(low, anchor, target)
    relative, commutators = [], []
    for d, t in zip(q["D"], q["T"]):
        w, v = np.linalg.eigh(d)
        tt = v.T @ t @ v
        same = np.abs(w[:, None] - w[None, :]) <= 1e-9 * max(1., np.abs(w).max())
        projection = v @ (tt * same) @ v.T
        relative.append(np.linalg.norm(t - projection) / max(np.linalg.norm(t), 1e-15))
        commutators.append(np.linalg.norm(d @ t - t @ d) / max(np.linalg.norm(d)*np.linalg.norm(t), 1e-15))
    return {"relative_noncommuting_target": np.asarray(relative),
            "normalized_commutator": np.asarray(commutators)}
