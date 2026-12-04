"""Two-mesh, physical-port-Gram-aware equivariant compliance correction.

The Gram matrix is part of the physical input, not a coordinate identity.
For a port change B'=B A, both C'=A.T C A and G'=A.T G A must be supplied.
G=I is a convenience valid up to scalar only for the present equal-area,
non-overlapping patches acting in orthogonal spatial directions. Under an
arbitrary non-orthogonal coordinate change, retaining G=I is incorrect.
"""
from __future__ import annotations

import numpy as np
from equivariant_models import (
    EquivariantCorrection, contexts, invariant_features, validate_matrices,
    whiten, sym, reconstruct, relative_energy_error,
)


def gram_context(low, anchor, target=None, gram=None):
    q = contexts(low, anchor, target)
    n, m, _ = q['D'].shape
    if gram is None:
        gram = np.broadcast_to(np.eye(m), (n, m, m)).copy()
    else:
        gram = np.asarray(gram, dtype=float)
        if gram.ndim == 2:
            gram = np.broadcast_to(gram, (n, m, m)).copy()
        gram = validate_matrices(gram, 'physical port Gram')
        if gram.shape != (n,m,m):
            raise ValueError('Gram array must be (m,m) or (n,m,m)')
    r = whiten(q['R'], gram)
    tr = np.trace(r, axis1=-2, axis2=-1) / m
    if np.any(tr <= 0):
        raise ValueError('whitened Gram must have positive trace')
    q['P'] = r / tr[:,None,None]
    return q


def gram_features(q, geometry=None):
    """Fixed feature count, with no coordinate-dependent ordinary C spectrum."""
    x = invariant_features(q, geometry)
    p = q['P']; z = q['D'] / q['d'][:,None,None]
    m = q['m']; e = np.linalg.eigvalsh(p)
    # All traces, spectral extrema and Frobenius norms below are invariant
    # under the orthogonal transformation induced by simultaneous whitening.
    qp = z @ p
    extra = np.c_[
        e.min(1), e.max(1), np.sqrt((e**2).mean(1)),
        np.cbrt((e**3).mean(1)),
        np.trace(qp,axis1=-2,axis2=-1)/m,
        np.trace(z@z@p,axis1=-2,axis2=-1)/m,
        np.trace(z@p@p,axis1=-2,axis2=-1)/m,
        np.linalg.norm(qp-p@z,axis=(-2,-1))/np.sqrt(m),
    ]
    return np.c_[x,extra]


def gram_tensor_bases(q):
    """Six covariant generators, smoothly scaled to stabilize coefficient fit.

    Span equals {Q,Q^2,I,P,QP+PQ,PQP}, except exact zero/redundant terms.
    The ridge fit handles redundant generators; no eigenvector tracking or
    inverse eigenvalue gaps occur. Scaling is orthogonally invariant.
    """
    n,m,_=q['D'].shape
    z=q['D']/q['d'][:,None,None]; p=q['P']
    eye=np.broadcast_to(np.eye(m)/np.sqrt(m),(n,m,m))
    def deviator_normalized(t):
        t=sym(t)
        dev=t-np.trace(t,axis1=-2,axis2=-1)[:,None,None]*np.eye(m)[None]/m
        return dev/np.sqrt(np.linalg.norm(dev,axis=(-2,-1))**2+1e-8)[:,None,None]
    return np.stack([z,deviator_normalized(z@z),eye,
                     deviator_normalized(p),deviator_normalized(sym(z@p)),
                     deviator_normalized(p@z@p)],axis=1)


class GramEquivariantCorrection(EquivariantCorrection):
    """Learn six scalar coefficient maps from geometry and invariant inputs.

    Fit/predict accept a physical Gram matrix. Arbitrary-basis equivariance
    requires transforming that matrix as well as both compliance matrices.
    No reference/target response enters prediction. A common positive scalar
    multiple of G has no effect because its whitened form is trace-normalized.
    """
    def __init__(self, kernel='rbf', ridge=1e-4, gamma=None,
                 max_centers=64, seed=412, cap_factor=2.):
        super().__init__(basis='quadratic',kernel=kernel,ridge=ridge,gamma=gamma,
                         max_centers=max_centers,seed=seed,cap_factor=cap_factor)

    def fit(self, low, anchor, target, geometry=None, gram=None):
        self.requires_explicit_gram_ = gram is not None
        q=gram_context(low,anchor,target,gram)
        return self._fit_context(q,gram_features(q,geometry),gram_tensor_bases(q))

    def predict_tangent(self, low, anchor, geometry=None, gram=None):
        if self.requires_explicit_gram_ and gram is None:
            raise ValueError('training supplied a physical Gram; prediction must supply it too')
        q=gram_context(low,anchor,gram=gram)
        phi=self.features.transform(gram_features(q,geometry))
        t=q['d'][:,None,None]*np.einsum('nk,nkij->nij',phi@self.coef_,gram_tensor_bases(q))
        return q,sym(t)

    def predict(self, low, anchor, geometry=None, gram=None):
        q,t=self.predict_tangent(low,anchor,geometry,gram)
        return reconstruct(q,t,self.cap_)


def gram_oracle_projection(low, anchor, target, gram=None):
    """Per-case least-squares capacity diagnostic. This is NOT prediction.

    Uses the target to choose a coefficient vector per geometry. Never use
    it as a learned result or tune a final model with confirmation labels.
    """
    q=gram_context(low,anchor,target,gram)
    b=gram_tensor_bases(q); y=q['T']/q['d'][:,None,None]
    coeff=[]; rank=[]; condition=[]
    for bi,yi in zip(b,y):
        mat=bi.reshape(6,-1).T
        c,_,r,s=np.linalg.lstsq(mat,yi.ravel(),rcond=1e-10)
        coeff.append(c);rank.append(int(r))
        condition.append(float(s[0]/s[r-1]) if r else None)
    coeff=np.asarray(coeff)
    t=q['d'][:,None,None]*np.einsum('nk,nkij->nij',coeff,b)
    pred=reconstruct(q,t)
    return dict(prediction=pred,energy_error=relative_energy_error(pred,target),
                coefficients=coeff,rank=rank,nonzero_condition=condition)
