"""Prespecified post-freeze diagnostics of observed and unobserved load blocks.

Reads saved six-port predictions only. It never fits, selects or calls a model.
The complement is defined in the fixed canonical physical load basis; rotations
inside either orthonormal subspace do not alter these three error measures.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json
import numpy as np
from equivariant_models import relative_energy_error
from merge_q8_records import require,digest,sealed,seal_new
from port_transfer_experiment import projections,save_csv
from partial_response_experiment import response_projections
from q8_study_protocol import verify as verify_study_protocol

def block_errors(prediction,reference,p):
    pred=np.asarray(prediction,float);ref=np.asarray(reference,float);p=np.asarray(p,float)
    require(pred.shape==ref.shape and ref.shape[-2:]==(6,6),'Expected paired six-port operators')
    require(p.shape==(len(ref),6,3),'Expected three orthonormal loads per geometry')
    require(np.allclose(p.swapaxes(-1,-2)@p,np.eye(3),rtol=1e-10,atol=1e-12),'Loads must be orthonormal')
    q=np.asarray([np.linalg.qr(pi,mode='complete')[0][:,3:] for pi in p])
    pt=p.swapaxes(-1,-2);qt=q.swapaxes(-1,-2)
    a=pt@ref@p;b=qt@ref@q
    observed=relative_energy_error(pt@pred@p,a)
    complement=relative_energy_error(qt@pred@q,b)
    cross=pt@(pred-ref)@q
    left=np.linalg.solve(np.linalg.cholesky(a),cross)
    scaled=np.linalg.solve(np.linalg.cholesky(b),left.swapaxes(-1,-2)).swapaxes(-1,-2)
    cross_error=np.linalg.svd(scaled,compute_uv=False)[:,0]
    return dict(observed_block_energy_error=observed,complement_block_energy_error=complement,cross_block_scaled_error=cross_error)

def evaluate(root):
    import freeze_partial_studies as partial
    import calibrate_and_evaluate_policy as risk
    root=Path(root);lock=partial.verify_lock(root);protocol=verify_study_protocol(root)
    _,frozen=risk.verify_risk_freeze(root);risk.verify_calibration(root,frozen)
    folder=root/'partial_test_evaluation';report=sealed(folder/'evaluation_report.json')
    require(report['partial_lock_sha256']==digest(root/'locked_partial_studies.json'),'Partial predictions use another model lock')
    path=folder/'predictions.npz';require(report['predictions_sha256']==digest(path),'Saved partial predictions changed')
    out=root/'partial_complement_evaluation';require(not out.exists(),'Preserve prior complement diagnostics')
    rows=[];summary=[]
    with np.load(path,allow_pickle=False) as data:
        ids=data['ids'].astype(str);splits=data['splits'].astype(str);reference=data['reference']
        for name,route in lock['routes'].items():
            prediction=data[name];p=(response_projections if route['study']=='response' else projections)(ids,route['strategy'])
            finite=np.isfinite(prediction).all(axis=(1,2));values={k:np.full(len(ids),np.nan) for k in ('observed_block_energy_error','complement_block_energy_error','cross_block_scaled_error')}
            if finite.any():
                for k,v in block_errors(prediction[finite],reference[finite],p[finite]).items():values[k][finite]=v
            for i,gid in enumerate(ids):rows.append(dict(name=name,id=gid,split=splits[i],prediction_finite=bool(finite[i]),**{k:float(v[i]) for k,v in values.items()}))
            for split in sorted(set(splits)):
                mask=splits==split;row=dict(name=name,split=split,n=int(mask.sum()),invalid=int((mask&~finite).sum()),study=route['study'])
                for k,v in values.items():
                    good=v[mask&finite]
                    row[k]=dict(median=float(np.median(good)),p90=float(np.quantile(good,.9)),maximum=float(np.max(good))) if len(good) else None
                summary.append(row)
    out.mkdir();save_csv(out/'per_geometry_block_errors.csv',rows)
    result=dict(evaluated_utc=datetime.now(timezone.utc).isoformat(),acquisition_protocol=protocol,
        partial_lock_sha256=digest(root/'locked_partial_studies.json'),saved_prediction_sha256=digest(path),results=summary,
        information_roles={'response':'Observed PP and cross QP; unobserved QQ.','projected':'Observed PP only; cross and QQ are unobserved.'},
        interpretation='Post-freeze block diagnostics in the fixed physical load basis. No fitting, retuning, identifiability claim or risk certificate.',
        units='All error values are fractions, not percentages.')
    seal_new(out/'report.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);a=p.parse_args()
    print(json.dumps(evaluate(a.root),indent=2))
