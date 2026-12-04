"""Full transductive Pinti graph posterior for vector quantities of interest.

Primary source: Pinti et al., CMAME 435 (2025) 117647,
doi:10.1016/j.cma.2024.117647, published Eqs. (1),(3)--(5),(18)--(21).
Every training and unlabeled query LF vector is a graph node. No mode truncation
or inductive Nystrom extension is used. The published preset uses beta=2,
tau=the smallest positive graph eigenvalue, seven-neighbor local bandwidths,
and mean posterior SD / observation SD = 3 to determine regularization.

The prescribed experiment supplies labeled IDs instead of the paper's spectral
active-acquisition rule. Optional development tuning is explicitly a departure
from the paper's automatic hyperparameter prescription. The raw compliance
wrapper treats packed matrix entries as a global vector QoI; it does NOT use
matrix logs, repair indefinite predictions, or claim port-basis equivariance.
Only the anchor FE output enters prediction. Lower-mesh and geometry arguments
are accepted to match the experiment API, but do not enter this comparator.

Predictions depend on the complete unlabeled query batch. Charge graph/posterior
construction plus one anchor FE solve per query. This batch-dependent method
does not inherit an IID per-case selective-risk certificate.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import brentq
from scipy.spatial.distance import cdist


def _sym(a):
    return (a + np.swapaxes(a, -1, -2)) / 2


def _vectors(a, name):
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or min(a.shape) < 1 or not np.isfinite(a).all():
        raise ValueError(f'{name} must be a nonempty finite (n,d) array')
    return a


def _operators(a, name):
    a = np.asarray(a, dtype=float)
    if a.ndim == 2:
        a = a[None]
    if a.ndim != 3 or a.shape[-1] != a.shape[-2] or not len(a):
        raise ValueError(f'{name} must have shape (n,m,m)')
    if not np.isfinite(a).all():
        raise ValueError(f'{name} contains non-finite entries')
    asym = np.linalg.norm(a-a.swapaxes(-1,-2), axis=(-2,-1))
    scale = np.maximum(np.linalg.norm(a, axis=(-2,-1)), np.finfo(float).tiny)
    if np.max(asym/scale) > 1e-9:
        raise ValueError(f'{name} is not reciprocal')
    a = _sym(a)
    np.linalg.cholesky(a)
    return a


def normalized_laplacian(z, neighbors=7, bandwidth_scale=1.):
    """Published complete self-tuned Gaussian graph, with p=q=1/2."""
    z = _vectors(z, 'normalized LF vectors')
    n = len(z)
    if n < 2:
        raise ValueError('At least two LF graph nodes are required')
    distances = np.maximum(cdist(z,z,metric='sqeuclidean'),0.)
    np.fill_diagonal(distances,0.)
    r = min(int(neighbors),n-1)
    if r < 1 or bandwidth_scale <= 0:
        raise ValueError('Invalid graph bandwidth parameters')
    local = np.sqrt(np.partition(distances,r,axis=1)[:,r])
    positive = local[local > 0.]
    # The publication does not specify a duplicate-node rule. This explicit
    # extension only handles a zero Rth-neighbor distance; no points are dropped.
    replacement = float(np.median(positive)) if len(positive) else 1.
    duplicate = local == 0.
    local = np.where(duplicate,replacement,local)
    weights = np.exp(-distances/(local[:,None]*local[None,:]*bandwidth_scale**2))
    np.fill_diagonal(weights,0.)
    degree = weights.sum(axis=1)
    if np.any(degree <= np.finfo(float).tiny):
        raise FloatingPointError('Numerically isolated graph node')
    laplacian = _sym(np.eye(n)-weights/np.sqrt(degree[:,None]*degree[None,:]))
    eigenvalues,eigenvectors = np.linalg.eigh(laplacian)
    if eigenvalues.min() < -1e-9:
        raise FloatingPointError('Computed graph Laplacian is not PSD')
    eigenvalues = np.maximum(eigenvalues,0.) # Roundoff only, not QoI repair.
    # A complete graph has exactly one zero mode. Do not silently skip a
    # genuine small positive gap: an unresolved gap is a reported numerical
    # failure, not permission to replace the published tau by a larger mode.
    gap_resolution = 8*n*np.finfo(float).eps*max(float(eigenvalues.max()),1.)
    tau=float(eigenvalues[1])
    if tau <= gap_resolution:
        raise FloatingPointError('Graph spectral gap is numerically unresolved; no higher-mode tau substitution')
    return dict(L=laplacian,eigenvalues=eigenvalues,eigenvectors=eigenvectors,
                tau=tau,gap_resolution=gap_resolution,local=local,degree=degree,
                duplicate_scale_replacements=int(duplicate.sum()))


def full_posterior(graph, displacement, beta=2., ridge=None, sd_ratio=3.):
    """Solve Eq. (20), scaled by sigma^2; first M graph nodes are labeled.

    eta = ridge = sigma^2*kappa, omega=kappa*tau^(-beta), hence
    A = P.T@P + eta*(I+L/tau)^beta. The returned covariance is A^-1,
    i.e. the paper's posterior covariance divided by sigma^2. If ridge is None,
    Eq. (21) chooses eta without using ANY displacement values.
    """
    displacement = _vectors(displacement,'labeled HF-minus-LF displacement')
    eigenvalues = graph['eigenvalues']; v = graph['eigenvectors']
    n = len(eigenvalues); m = len(displacement)
    if not 0 < m <= n or beta <= 0:
        raise ValueError('Invalid number of labels or regularity exponent')
    powers = (1+eigenvalues/graph['tau'])**beta
    if not np.isfinite(powers).all():
        raise FloatingPointError('Graph regularizer overflow')
    # Work in prior-whitened coordinates instead of explicitly forming R,
    # whose large eigenvalues can erase its low modes in dense arithmetic.
    # S=R^-1/2 and B=S P.T P S give A^-1=S(B+eta I)^-1 S.
    inverse_root = _sym((v/np.sqrt(powers))@v.T)
    labeled_factor = inverse_root[:,:m]
    b = _sym(labeled_factor@labeled_factor.T)
    if ridge is None:
        if m == n or sd_ratio <= 1:
            raise ValueError('Published r>1 rule requires unlabeled graph nodes')
        # Full SVD identifies the exact n-m null directions imposed by the
        # observation mask. No positive singular value or graph mode is cut.
        # The covariance formula is algebraically exact; floating-point
        # accuracy is checked against a separate transformed Cholesky solve.
        u,singular,_=np.linalg.svd(labeled_factor,full_matrices=True)
        mu=np.zeros(n);mu[:m]=singular**2
        diagonal_weights = (inverse_root@u)**2
        def equation(log_eta):
            variances = diagonal_weights@(1/(mu+np.exp(log_eta)))
            return float(np.mean(np.sqrt(np.maximum(variances,0.)))-sd_ratio)
        lo,hi = -40.,40.
        if equation(lo) <= 0 or equation(hi) >= 0:
            raise FloatingPointError('Published uncertainty-matching root is not bracketed')
        eta = float(np.exp(brentq(equation,lo,hi,xtol=1e-11)))
    else:
        eta = float(ridge)
        if eta <= 0:
            raise ValueError('ridge must be positive')
    normal = b+eta*np.eye(n)
    factor = cho_factor(_sym(normal),lower=True,check_finite=False)
    rhs = np.zeros((n,displacement.shape[1]));rhs[:m]=displacement
    transformed_rhs=inverse_root@rhs
    transformed_solution=cho_solve(factor,transformed_rhs,check_finite=False)
    correction=inverse_root@transformed_solution
    covariance = _sym(inverse_root@cho_solve(factor,inverse_root,check_finite=False))
    ratio = float(np.mean(np.sqrt(np.maximum(np.diag(covariance),0.))))
    if ridge is None and not np.isclose(ratio,sd_ratio,rtol=2e-6,atol=1e-7):
        raise FloatingPointError('Automatic regularization failed transformed covariance verification')
    residual = np.linalg.norm(normal@transformed_solution-transformed_rhs)/max(np.linalg.norm(transformed_rhs),1.)
    return dict(correction=correction,covariance_over_sigma2=covariance,
                ridge=eta,mean_sd_over_sigma=ratio,transformed_normal_residual=float(residual),
                graph_nodes=n,labeled_nodes=m,retained_modes=n)


class PintiVectorPosterior:
    def __init__(self,beta=2.,ridge=None,bandwidth_scale=1.,neighbors=7,sd_ratio=3.):
        self.beta=float(beta);self.ridge=ridge
        self.bandwidth_scale=float(bandwidth_scale);self.neighbors=int(neighbors)
        self.sd_ratio=float(sd_ratio)

    def fit(self,low,target):
        low=_vectors(low,'training LF');target=_vectors(target,'training HF')
        if target.shape != low.shape:
            raise ValueError('Training LF/HF dimensions differ')
        self.training_low_=low.copy();self.training_target_=target.copy()
        return self

    def predict_with_details(self,query_low):
        query_low=_vectors(query_low,'query LF')
        if query_low.shape[1] != self.training_low_.shape[1]:
            raise ValueError('Query QoI dimension changed')
        all_low=np.vstack([self.training_low_,query_low]);m=len(self.training_low_)
        # Scale before computing moments to avoid variance under/overflow and
        # preserve Eq.(1) under changes of physical units. Only an exactly
        # zero spread is treated as constant; no absolute-unit cutoff is used.
        magnitude=np.max(np.abs(all_low),axis=0)
        unit=np.where(magnitude>0.,magnitude,1.)
        scaled=all_low/unit;mean=scaled.mean(axis=0);spread=scaled.std(axis=0)
        spread=np.where(spread>0.,spread,1.)
        standardized=(scaled-mean)/spread
        scale=unit*spread
        if np.any(scale==0.) or not np.isfinite(scale).all():
            raise FloatingPointError('LF normalization scale outside floating-point range')
        graph=normalized_laplacian(standardized,self.neighbors,self.bandwidth_scale)
        displacement=(self.training_target_-self.training_low_)/scale
        posterior=full_posterior(graph,displacement,self.beta,self.ridge,self.sd_ratio)
        prediction=query_low+posterior['correction'][m:]*scale
        metadata={k:v for k,v in posterior.items() if k not in ['correction','covariance_over_sigma2']}
        metadata.update(tau=graph['tau'],normalization='all training and query LF nodes',
                        duplicate_scale_replacements=graph['duplicate_scale_replacements'],
                        query_labels_used=False,query_count=len(query_low),
                        published_preset=(self.ridge is None and self.beta==2. and self.bandwidth_scale==1.
                                          and self.neighbors==7 and self.sd_ratio==3.),
                        graph_input='anchor QoI only',batch_dependent=True)
        return prediction,metadata,posterior['covariance_over_sigma2']

    def predict(self,query_low):
        answer,metadata,_=self.predict_with_details(query_low)
        self.last_prediction_metadata_=metadata
        return answer


class PintiComplianceCorrection(PintiVectorPosterior):
    """Raw packed-compliance QoI application of the full published posterior."""
    def _pack(self,c):
        return c[:,self.ij_[0],self.ij_[1]]*self.weights_

    def fit(self,low,anchor,target,geometry=None):
        anchor=_operators(anchor,'training anchor');target=_operators(target,'training target')
        if target.shape != anchor.shape:
            raise ValueError('Training anchor/target dimensions differ')
        self.m_=anchor.shape[-1];self.ij_=np.triu_indices(self.m_)
        self.weights_=np.where(self.ij_[0]==self.ij_[1],1.,np.sqrt(2.))
        PintiVectorPosterior.fit(self,self._pack(anchor),self._pack(target))
        self.training_metadata_=dict(publication='10.1016/j.cma.2024.117647',
            source_equations=[1,3,4,5,18,19,20,21],training_samples=len(anchor),ports=self.m_,
            acquisition='prescribed shared training IDs, not spectral active acquisition',
            representation='raw Frobenius-weighted upper-triangle compliance entries',
            lower_mesh_used=False,geometry_used=False,positive_definiteness_guaranteed=False,
            independent_case_risk_guarantee=False)
        return self

    def predict(self,low,anchor,geometry=None):
        anchor=_operators(anchor,'query anchor')
        if anchor.shape[-1] != self.m_:
            raise ValueError('Port dimension changed')
        y=PintiVectorPosterior.predict(self,self._pack(anchor))/self.weights_
        out=np.zeros_like(anchor);out[:,self.ij_[0],self.ij_[1]]=y;out[:,self.ij_[1],self.ij_[0]]=y
        # Deliberately retain any indefinite output for the benchmark audit.
        return out


def development_grid():
    """Sixteen prespecified variants; the automatic published preset is separate."""
    return [dict(beta=b,bandwidth_scale=h,ridge=r)
            for b in [1.,2.] for h in [.7,1.5] for r in [1e-6,1e-4,1e-2,1.]]
