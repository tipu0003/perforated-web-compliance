"""Development-only three-RHS/full-channel supervision experiment.

This experiment uses all six low/anchor ports but only Y=C_reference P for
reference supervision. It tunes on exact exponential-prediction response
errors; unprojected reference operators enter diagnostics only after locking.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import argparse, json, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import joblib
import numpy as np
from partial_response_models import PartialResponseCorrection, partial_response_error
from port_transfer_experiment import (load_development,projections,stats,save_csv,
    sha256,PAIRS,FEATURES,RIDGES,GAMMA_MULTIPLIERS,PROJECTION_SEED)
from equivariant_models import relative_energy_error
from q8_study_protocol import verify as verify_study_protocol


def model_for(family,ridge,gm,centers):
    nf=22 if family in ['gram','coordinate','three_mesh'] else 14
    return PartialResponseCorrection(family=family,ridge=ridge,gamma=gm/nf,max_centers=centers,cap=2.)


def response_projections(ids,strategy):
    """One common physical three-load subspace for every geometry."""
    if strategy=='vertical_three':return projections(ids,strategy)
    p=projections(['common_random_subspace'],strategy)[0]
    return np.broadcast_to(p,(len(ids),6,3)).copy()


def summarize_diagnostics(values):
    out={}
    for name,a in values.items():
        if name.endswith('rank') or name.endswith('nullity'):
            unique,counts=np.unique(a,return_counts=True)
            out[name]={str(int(k)):int(v) for k,v in zip(unique,counts)}
        elif name=='tangent_cap_active':out[name]=int(np.sum(a))
        else:out[name]=stats(a)
    return out


def inputs(pair,family,mat,idx):
    if family=='three_mesh':
        return mat['coarse'][idx],mat['fine'][idx],{'middle':mat['mid'][idx]}
    lo,hi=PAIRS[pair]
    return mat[lo][idx],mat[hi][idx],{}


def fit_predict(model,pair,family,mat,x,responses,loads,fit,val):
    low,anchor,kw=inputs(pair,family,mat,fit)
    model.fit(low,anchor,responses[fit],loads[fit],x[fit],gram=np.eye(6),**kw)
    low,anchor,kw=inputs(pair,family,mat,val)
    prediction=model.predict(low,anchor,x[val],gram=np.eye(6),**kw)
    error=partial_response_error(prediction,anchor,responses[val],loads[val])
    return prediction,error


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--centers',type=int,default=128)
    ap.add_argument('--out-name',default='partial_response_development')
    ap.add_argument('--include-three-mesh',action='store_true')
    ap.add_argument('--include-coordinate',action='store_true')
    a=ap.parse_args()
    if not 1<=a.workers<=4:raise ValueError('At most four ML workers are authorized')
    source=a.root/'development'/'records.json';out=a.root/a.out_name
    if out.exists():raise FileExistsError('Preserve previous experiment; choose a fresh output directory')
    ids,sp,x,mat=load_development(source)
    study_protocol=verify_study_protocol(a.root)
    fit=np.flatnonzero(sp=='fit');val=np.flatnonzero(sp=='selection')
    if len(fit)!=256 or len(val)!=64:raise ValueError('Unexpected frozen development split sizes')
    reference=mat.pop('quadratic_reference')
    strategies=['vertical_three','random_three'];loads={};responses={}
    for s in strategies:
        loads[s]=response_projections(ids,s);responses[s]=reference@loads[s]
    out.mkdir()
    protocol=dict(acquisition_protocol=study_protocol,input_pairs=PAIRS,reference_level='quadratic_reference',source_sha256=sha256(source),projection_seed=PROJECTION_SEED,
        fit_ids=ids[fit].tolist(),selection_ids=ids[val].tolist(),geometry_features=FEATURES,
        strategies=strategies,one_projection_per_geometry=True,input_ports=6,reference_loads=3,
        identical_physical_projection_across_geometries=True,
        random_projection_identifier='common_random_subspace',
        response_entries_per_geometry=18,independent_response_combinations_per_geometry=15,
        full_target_entries_per_geometry=21,training_target='C_reference P only; full response channels',
        objective='linearized normalized whitened response ridge fit',
        selection_metric='median + 0.25 P90 of exact exponential-prediction whitened response error',
        full_target_used_for_fitting=False,full_target_used_for_selection=False,
        source_basis_load_solves_per_mesh=6,partial_label_information_basis_loads=3,
        cost_claim='Restricted existing six-load data; actual three-RHS generation time has not been measured',
        fixed_normalized_tangent_cap=2.,ridges=RIDGES,gamma_multipliers=GAMMA_MULTIPLIERS,
        centers=a.centers,workers=a.workers,blas_threads=1,
        coordinate_control=a.include_coordinate,three_mesh=a.include_three_mesh)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    np.savez_compressed(out/'partial_observations.npz',ids=ids,
        **{s+'_P':loads[s] for s in strategies},**{s+'_Y':responses[s] for s in strategies})
    families=['gram','spectral','learned_scalar']+(['coordinate'] if a.include_coordinate else [])
    jobs=[]
    for s in strategies:
        for pair in PAIRS:
            for fam in families:
                for ridge in RIDGES:
                    for gm in GAMMA_MULTIPLIERS:jobs.append((s,pair,fam,ridge,gm))
        if a.include_three_mesh:
            for ridge in RIDGES:
                for gm in GAMMA_MULTIPLIERS:jobs.append((s,'three_mesh','three_mesh',ridge,gm))
    def trial(job):
        s,pair,fam,ridge,gm=job
        row=dict(strategy=s,pair=pair,family=fam,ridge=ridge,gamma_multiplier=gm,centers=a.centers)
        try:
            mdl=model_for(fam,ridge,gm,a.centers)
            _,error=fit_predict(mdl,pair,fam,mat,x,responses[s],loads[s],fit,val)
            row.update(stats(error),status='valid')
        except Exception as exc:row.update(score=float('inf'),status='failed',error=repr(exc))
        return row
    start=time.perf_counter();grid=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(trial,j) for j in jobs]
        for i,future in enumerate(as_completed(futures),1):
            grid.append(future.result())
            if i%16==0:print('RESPONSE_GRID',i,len(jobs),flush=True)
    save_csv(out/'partial_response_selection_grid.csv',grid)
    winners={}
    for row in grid:
        key='__'.join(row[k] for k in ['strategy','pair','family']);old=winners.get(key)
        rank=(row['score'],row['ridge'],row['gamma_multiplier'])
        if row['status']=='valid' and (old is None or rank<(old['score'],old['ridge'],old['gamma_multiplier'])):
            winners[key]=row
    (out/'response_selection_lock.json').write_text(json.dumps(winners,indent=2))
    lock_hash=sha256(out/'response_selection_lock.json')
    results=[];models={};predictions={};details=[];diagnostic_rows=[]
    for name,row in sorted(winners.items()):
        s,pair,fam=row['strategy'],row['pair'],row['family']
        mdl=model_for(fam,row['ridge'],row['gamma_multiplier'],a.centers)
        pred,error=fit_predict(mdl,pair,fam,mat,x,responses[s],loads[s],fit,val)
        # Full operator target first enters a metric only after all locks exist.
        full_error=relative_energy_error(pred,reference[val])
        models[name]=mdl;predictions[name]=pred
        entry=dict(name=name,partial_response_selection=stats(error),
            full_six_port_diagnostic=stats(full_error),training_loads=3,
            linearized_training_residual=stats(mdl.linearized_training_error_))
        for split,idx in [('fit',fit),('selection',val)]:
            low,anchor,kw=inputs(pair,fam,mat,idx)
            values=mdl.diagnostics(low,anchor,responses[s][idx],loads[s][idx],x[idx],gram=np.eye(6),**kw)
            entry[split+'_diagnostics']=summarize_diagnostics(values)
            for j,k in enumerate(idx):
                diagnostic_rows.append(dict(name=name,id=ids[k],split=split,
                    **{key:val[j].item() for key,val in values.items()}))
        results.append(entry);print('RESPONSE_RESULT',json.dumps(entry),flush=True)
        for j,k in enumerate(val):
            details.append(dict(name=name,id=ids[k],response_error=error[j],full_six_error=full_error[j]))
    for lev in ['coarse','mid','fine']:
        pred=mat[lev][val];error=relative_energy_error(pred,reference[val]);name='uncorrected_'+lev
        predictions[name]=pred;results.append(dict(name=name,full_six_port_diagnostic=stats(error)))
        for j,k in enumerate(val):details.append(dict(name=name,id=ids[k],full_six_error=error[j]))
    assert sha256(out/'response_selection_lock.json')==lock_hash
    save_csv(out/'per_geometry_response_errors.csv',details)
    save_csv(out/'per_geometry_identifiability_linearization.csv',diagnostic_rows)
    np.savez_compressed(out/'six_port_diagnostic_predictions.npz',ids=ids[val],reference=reference[val],**predictions)
    joblib.dump(models,out/'partial_response_models.joblib')
    report=dict(protocol=protocol,grid_trials=len(jobs),selection_lock_sha256=lock_hash,
        status='development_diagnostics_only_not_final_test',elapsed_seconds=time.perf_counter()-start,results=results,
        limitation='Fit linearizes exp(T); selection and diagnostic predictions evaluate the full exponential. No actual three-RHS cost measurement is included.')
    (out/'response_report.json').write_text(json.dumps(report,indent=2))
    print('PARTIAL_RESPONSE_COMPLETE',len(results),flush=True)


if __name__=='__main__':main()
