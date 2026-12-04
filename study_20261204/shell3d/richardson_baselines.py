"""Deterministic three-mesh observed-order extrapolation without target labels."""
from __future__ import annotations
import numpy as np
from scipy.optimize import brentq
from equivariant_models import contexts,whiten,log_spd,reconstruct

def observed_log_richardson(coarse,middle,fine,h_coarse,h_middle,h_fine,h_target=0.):
    """Return (prediction, diagnostics) in a common fine-mesh Cholesky frame.

    Estimate p from a scalar Frobenius projection of successive log-matrix
    differences. Predeclared bracket [0.5,6]; use p=2 if the ratio lies outside
    the bracket or the initial discrepancy is numerically zero. No clipping,
    training label, target matrix, or final-test error enters this rule.
    h_target=0 gives formal continuum extrapolation; a positive target supplies
    the explicit finite-mesh reference-level coefficient.
    """
    if not (h_coarse>h_middle>h_fine>h_target>=0):
        raise ValueError('Require h_coarse > h_middle > h_fine > h_target >= 0')
    q=contexts(middle,fine)
    d0=-log_spd(whiten(q['R'],coarse));d1=q['D'];previous=d0-d1
    denominator=np.einsum('nij,nij->n',previous,previous)
    ratio=np.einsum('nij,nij->n',previous,d1)/np.maximum(denominator,1e-30)
    def expected(p):
        # Divide all mesh lengths by h_middle to keep the power evaluation
        # stable and make the estimate independent of the length unit.
        return (1-(h_fine/h_middle)**p)/((h_coarse/h_middle)**p-1)
    lower,upper=.5,6.;rlo,rhi=expected(lower),expected(upper)
    orders=np.full(len(ratio),2.);fallback=np.ones(len(ratio),dtype=bool)
    for i,r in enumerate(ratio):
        if denominator[i]>1e-24 and np.isfinite(r) and rhi<=r<=rlo:
            orders[i]=brentq(lambda p:expected(p)-r,lower,upper,xtol=1e-12)
            fallback[i]=False
    factor=(1-(h_target/h_fine)**orders)/((h_middle/h_fine)**orders-1)
    pred=reconstruct(q,factor[:,None,None]*d1)
    return pred,dict(order=orders,fallback=fallback,ratio=ratio,factor=factor,
                     bracket=(lower,upper),fallback_order=2.)
