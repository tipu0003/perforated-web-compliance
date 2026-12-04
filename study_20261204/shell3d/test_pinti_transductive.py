"""Manufactured algebra/implementation checks, not FE performance evidence."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
import json
from pathlib import Path
import numpy as np
from pinti_transductive import (normalized_laplacian,full_posterior,
    PintiVectorPosterior,PintiComplianceCorrection,development_grid)


def run():
    rng=np.random.default_rng(10425);results={}
    z=rng.normal(size=(34,5));y=rng.normal(size=(21,4))
    g=normalized_laplacian(z);p=full_posterior(g,y,beta=2.,ridge=.013)
    r=np.eye(len(z))+g['L']/g['tau'];normal=.013*r@r
    normal[np.arange(len(y)),np.arange(len(y))]+=1.
    rhs=np.zeros((len(z),y.shape[1]));rhs[:len(y)]=y
    exact=np.linalg.solve(normal,rhs)
    results['direct_equation20_relative_difference']=float(np.linalg.norm(p['correction']-exact)/np.linalg.norm(exact))
    assert results['direct_equation20_relative_difference']<1e-11
    assert np.allclose(p['covariance_over_sigma2'],np.linalg.inv(normal),rtol=1e-11,atol=1e-11)
    auto=full_posterior(g,y,beta=2.)
    results['published_mean_sd_ratio']=auto['mean_sd_over_sigma']
    assert abs(auto['mean_sd_over_sigma']-3)<1e-6
    # Eq.21 depends on graph and label locations, never observed HF values.
    other=full_posterior(g,100*y+7,beta=2.)
    assert auto['ridge']==other['ridge']
    low=rng.normal(size=(24,4));query=rng.normal(size=(11,4));high=low+.2*np.sin(low)
    model=PintiVectorPosterior().fit(low,high);pred=model.predict(query)
    ptrain=rng.permutation(len(low));pquery=rng.permutation(len(query))
    shuffled=PintiVectorPosterior().fit(low[ptrain],high[ptrain]).predict(query[pquery])
    results['joint_permutation_relative_difference']=float(np.linalg.norm(shuffled-pred[pquery])/np.linalg.norm(pred))
    assert results['joint_permutation_relative_difference']<1e-10
    assert model.last_prediction_metadata_['query_labels_used'] is False
    # Query batches genuinely participate in the graph; this is not an
    # inductive predictor mislabeled as the original finite-graph method.
    alone=model.predict(query[:1]);batch=model.predict(query)
    results['batch_composition_difference']=float(np.linalg.norm(alone-batch[:1]))
    assert results['batch_composition_difference']>1e-6
    # A raw-coordinate posterior is not silently made SPD by this wrapper.
    anchor=np.repeat((10*np.eye(3))[None],8,axis=0)
    target=.1*anchor;qa=np.repeat((.01*np.eye(3))[None],2,axis=0)
    raw=PintiComplianceCorrection(ridge=1e-8).fit(anchor,anchor,target).predict(qa,qa)
    results['raw_output_minimum_eigenvalue']=float(np.linalg.eigvalsh(raw).min())
    assert results['raw_output_minimum_eigenvalue']<0
    one_anchor=PintiComplianceCorrection(ridge=1e-8).fit(None,anchor,target,None).predict(None,qa,None)
    assert np.array_equal(raw,one_anchor)
    results['one_anchor_api_without_lower_mesh_or_geometry']='PASS'
    assert len(development_grid())==16
    assert np.allclose(model.predict(query),batch)
    # Source/input arrays are copied and predict has no query-target argument.
    saved=model.training_target_.copy();high[:]=999
    assert np.array_equal(saved,model.training_target_)
    # Eq.(1) must not change predictions when a physical unit rescales all
    # LF/HF values, including values far below one in SI units.
    unit_factor=1e-13
    scaled=PintiVectorPosterior().fit(unit_factor*low,unit_factor*saved).predict(unit_factor*query)/unit_factor
    results['physical_unit_scaling_relative_difference']=float(np.linalg.norm(scaled-batch)/np.linalg.norm(batch))
    assert results['physical_unit_scaling_relative_difference']<1e-10
    # A clustered graph can make R=(I+L/tau)^2 extremely ill-conditioned.
    # Prior-whitened coordinates retain the low modes during the solve.
    clustered=np.r_[np.linspace(0,.1,10),.4+np.linspace(0,.1,10)][:,None]
    gc=normalized_laplacian(clustered);pc=full_posterior(gc,np.ones((4,1)))
    results['clustered_mean_sd_ratio']=pc['mean_sd_over_sigma']
    assert abs(pc['mean_sd_over_sigma']-3)<1e-6
    separated=np.r_[np.linspace(0,.1,10),.5+np.linspace(0,.1,10)][:,None]
    gs=normalized_laplacian(separated)
    results['small_resolved_gap_tau']=gs['tau']
    assert gs['tau']<1e-10 # Do not replace a small positive gap by the next mode.
    nonpreset=PintiVectorPosterior(neighbors=2,sd_ratio=4).fit(low,saved)
    nonpreset.predict(query)
    assert nonpreset.last_prediction_metadata_['published_preset'] is False
    results['status']='PASS';results['scope']='synthetic algebra checks only; no finite-element accuracy claim'
    return results


if __name__=='__main__':
    report=run();Path(__file__).with_name('pinti_transductive_checks.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
