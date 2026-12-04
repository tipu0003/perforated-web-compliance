"""Few-load correction from full response channels, without full target matrices.

For each geometry, the fit consumes Y=C_target P only. Low and anchor inputs
retain all ports. The linearized objective uses L^-1Y - L.T P for H=L L.T.
It approximates exp(T) by I+T during fitting; prediction uses exp(T), hence SPD.
No inversion or completion of a reference compliance matrix occurs.
"""
from __future__ import annotations
import numpy as np
from scipy.linalg import solve_triangular
from equivariant_models import (KernelFeatures, contexts, invariant_features,
    tensor_bases, two_discrepancy_context, two_discrepancy_features,
    two_discrepancy_bases, reconstruct, sym, spectral)
from gram_equivariant import gram_context, gram_features, gram_tensor_bases


def response_coordinates(chol, responses, loads):
    n,m,_=chol.shape
    y=np.asarray(responses,dtype=float);p=np.asarray(loads,dtype=float)
    if p.ndim==2:p=np.broadcast_to(p,(n,*p.shape)).copy()
    if y.ndim!=3 or p.shape!=y.shape or y.shape[:2]!=(n,m):
        raise ValueError('Responses and loads must have matching (n,m,r) shapes')
    if not (1<=p.shape[-1]<=m) or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('Invalid partial load/response arrays')
    if np.any(np.linalg.matrix_rank(p)<p.shape[-1]):
        raise ValueError('Partial load matrices must have full column rank')
    b=np.array([solve_triangular(l,z,lower=True,check_finite=False) for l,z in zip(chol,y)])
    q=chol.swapaxes(-1,-2)@p
    scale=np.linalg.norm(b,axis=(-2,-1))
    if np.any(scale<=np.finfo(float).tiny):raise ValueError('Zero partial target response')
    return b,q,scale,p


def partial_response_error(prediction, anchor, responses, loads):
    """Relative Cholesky-whitened response error, using only target columns."""
    chol=np.linalg.cholesky(anchor)
    b,_,scale,p=response_coordinates(chol,responses,loads)
    pred=np.array([solve_triangular(l,z,lower=True,check_finite=False)
                   for l,z in zip(chol,np.asarray(prediction)@p)])
    return np.linalg.norm(pred-b,axis=(-2,-1))/scale


class PartialResponseCorrection:
    """Linearized, physically basis-consistent response-supervised correction.

    A physical basis change C'=A.T C A requires P'=A^-1 P, Y'=A.T Y,
    and G'=A.T G A. The normalized objective then remains unchanged.
    The fixed tangent cap uses no unobserved target entries.
    """
    def __init__(self,family='gram',ridge=1e-4,gamma=None,max_centers=128,
                 seed=412,cap=2.):
        if family not in ['gram','spectral','learned_scalar','three_mesh','coordinate']:raise ValueError(family)
        self.family=family;self.ridge=float(ridge);self.cap=cap
        self.features=KernelFeatures('rbf',gamma,max_centers,seed)

    def _context(self,low,anchor,geometry,gram,middle):
        if self.family in ['gram','coordinate']:
            q=gram_context(low,anchor,gram=gram)
            if self.family=='gram':basis=gram_tensor_bases(q)
            else:
                # Matched invariant features, but a coordinate-dependent full
                # symmetric tangent basis. This is an equal-RHS SPD baseline.
                m=q['m'];base=[]
                for i in range(m):
                    for j in range(i,m):
                        b=np.zeros((m,m));b[i,j]=b[j,i]=1. if i==j else 1/np.sqrt(2)
                        base.append(b)
                basis=np.broadcast_to(np.asarray(base)[None],(len(q['D']),len(base),m,m))
            return q,gram_features(q,geometry),basis
        if self.family=='three_mesh':
            if middle is None:raise ValueError('Three-mesh fit requires the middle operator')
            q=two_discrepancy_context(low,middle,anchor)
            return q,two_discrepancy_features(q,geometry),two_discrepancy_bases(q)
        q=contexts(low,anchor)
        return q,invariant_features(q,geometry),tensor_bases(q,'scalar' if self.family=='learned_scalar' else 'quadratic')

    def fit(self,low,anchor,responses,loads,geometry=None,gram=None,middle=None):
        q,x,basis=self._context(low,anchor,geometry,gram,middle)
        b,load,scale,p=response_coordinates(q['R'],responses,loads)
        self.requires_explicit_gram_=self.family in ['gram','coordinate'] and gram is not None
        self.features.fit(x);phi=self.features.transform(x)
        observed=np.einsum('nkij,njr->nkir',basis,load,optimize=True)
        observed*=q['d'][:,None,None,None]/scale[:,None,None,None]
        target=(b-load)/scale[:,None,None]
        gram_n=np.einsum('nkim,nlim->nkl',observed,observed,optimize=True)
        rhs=np.einsum('np,nkim,nim->pk',phi,observed,target,optimize=True)
        normal=np.einsum('np,nq,nkl->pkql',phi,phi,gram_n,optimize=True)
        nf,nb=phi.shape[1],basis.shape[1]
        normal=normal.reshape(nf*nb,nf*nb)/len(phi);rhs=rhs.reshape(nf*nb)/len(phi)
        penalty=np.full((nf,nb),self.ridge);penalty[0]=max(self.ridge*1e-5,1e-12)
        normal.flat[::nf*nb+1]+=penalty.ravel()
        self.coef_=np.linalg.solve(normal,rhs).reshape(nf,nb)
        self.training_ports_=q['m'];self.training_loads_=p.shape[-1]
        self.linearized_training_error_=np.linalg.norm(
            np.einsum('nk,nkij->nij',phi@self.coef_,observed)-target,axis=(-2,-1))
        self.cap_=self.cap
        return self

    def predict_tangent(self,low,anchor,geometry=None,gram=None,middle=None):
        if self.requires_explicit_gram_ and gram is None:
            raise ValueError('Training supplied a physical Gram; prediction must supply it too')
        q,x,basis=self._context(low,anchor,geometry,gram,middle)
        coefficients=self.features.transform(x)@self.coef_
        tangent=q['d'][:,None,None]*np.einsum('nk,nkij->nij',coefficients,basis)
        return q,sym(tangent)

    def predict(self,low,anchor,geometry=None,gram=None,middle=None):
        q,tangent=self.predict_tangent(low,anchor,geometry,gram,middle)
        return reconstruct(q,tangent,self.cap_)

    def diagnostics(self,low,anchor,responses,loads,geometry=None,gram=None,middle=None):
        """Development-only observed-design and linearization diagnostics."""
        q,_,basis=self._context(low,anchor,geometry,gram,middle)
        b,load,scale,_=response_coordinates(q['R'],responses,loads)
        observed=np.einsum('nkij,njr->nkir',basis,load,optimize=True)
        design=observed.reshape(len(b),observed.shape[1],-1).swapaxes(-1,-2)
        singular=np.linalg.svd(design,compute_uv=False)
        rank=np.sum(singular>singular[:,:1]*1e-10,axis=1)
        condition=np.array([s[0]/s[r-1] if r else np.inf for s,r in zip(singular,rank)])
        _,t=self.predict_tangent(low,anchor,geometry,gram,middle)
        uncapped=t.copy()
        fro=np.linalg.norm(t,axis=(-2,-1));factor=np.ones(len(t))
        if self.cap_ is not None:factor=np.minimum(1.,self.cap_*q['d']/np.maximum(fro,1e-30))
        t=t*factor[:,None,None]
        op=np.max(np.abs(np.linalg.eigvalsh(t)),axis=1)
        exact=spectral(t,np.exp)@load
        linear=load+t@load
        delta=np.linalg.norm(exact-linear,axis=(-2,-1))/scale
        bound=.5*np.exp(op)*op**2*np.linalg.norm(load,axis=(-2,-1))/scale
        if np.any(delta>bound+1e-10):raise RuntimeError('Matrix-exponential remainder bound failed')
        cap_shift_norm=np.max(np.abs(np.linalg.eigvalsh(t-uncapped)),axis=1)
        cap_shift=cap_shift_norm*np.linalg.norm(load,axis=(-2,-1))/scale
        uncapped_linear=load+uncapped@load
        fit_delta=np.linalg.norm(exact-uncapped_linear,axis=(-2,-1))/scale
        if np.any(fit_delta>bound+cap_shift+1e-10):raise RuntimeError('Combined exponential/cap remainder bound failed')
        return dict(observed_design_rank=rank,observed_design_nullity=observed.shape[1]-rank,
            observed_design_condition=condition,tangent_frobenius_norm=np.linalg.norm(t,axis=(-2,-1)),
            tangent_spectral_norm=op,tangent_cap_active=factor<1.,
            exact_partial_response_error=np.linalg.norm(exact-b,axis=(-2,-1))/scale,
            linear_partial_response_error=np.linalg.norm(linear-b,axis=(-2,-1))/scale,
            exp_minus_linear_relative_response=delta,exp_remainder_relative_response_bound=bound,
            uncapped_tangent_frobenius_norm=np.linalg.norm(uncapped,axis=(-2,-1)),
            uncapped_linear_partial_response_error=np.linalg.norm(uncapped_linear-b,axis=(-2,-1))/scale,
            cap_shift_spectral_norm=cap_shift_norm,cap_shift_frobenius_norm=np.linalg.norm(t-uncapped,axis=(-2,-1)),
            cap_shift_relative_response_bound=cap_shift,
            exp_minus_uncapped_linear_relative_response=fit_delta,combined_remainder_bound=bound+cap_shift)
