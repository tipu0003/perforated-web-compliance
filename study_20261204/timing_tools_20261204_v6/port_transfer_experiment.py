"""Development-only partial-port supervision and dimension-transfer experiment.

Exactly one rank-three orthonormal projection is assigned to each geometry.
Hyperparameters use projected 3x3 selection labels only. After selection, the
same fitted model predicts the full six-port selection operators. Those errors
are a development diagnostic and never select hyperparameters in this script.

Projected targets are algebraically extracted from existing six-load ANSYS
solutions. They represent the information obtained from three mixed loads, but
this experiment alone does not establish a measured training-data cost saving.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import argparse, csv, hashlib, json, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import joblib
from equivariant_models import (EquivariantCorrection, GlobalScalarCorrection,
    ThreeMeshEquivariantCorrection, relative_energy_error, validate_matrices)
from gram_equivariant import GramEquivariantCorrection

from q8_study_protocol import PARTIAL_PAIRS as PAIRS,verify as verify_study_protocol
FEATURES=['L','cx/L','ry','rx/ry','cy','B','tw','tf']
RIDGES=(1e-6,1e-4,1e-2,1.)
GAMMA_MULTIPLIERS=(.1,.4,1.6,6.4)
PROJECTION_SEED=412061

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_development(path):
    from merge_q8_records import verify_merged
    import select_2d_models as selection
    path=Path(path);verify_merged(path.parent.parent,'development')
    return selection.load_records(path)

def projections(ids,strategy,seed=PROJECTION_SEED):
    ans=[]
    for gid in ids:
        if strategy=='vertical_three':
            p=np.eye(6)[:,:3]
        elif strategy=='random_three':
            # Hashing an identifier avoids projection changes when row ordering
            # or unrelated geometries are added. One projection per geometry.
            digest=hashlib.sha256(f'{seed}|{gid}'.encode()).digest()
            rng=np.random.default_rng(int.from_bytes(digest[:8],'little'))
            q,r=np.linalg.qr(rng.normal(size=(6,3)),mode='reduced')
            signs=np.where(np.diag(r)>=0,1.,-1.)
            p=q*signs[None,:]
        else:raise ValueError(strategy)
        if not np.allclose(p.T@p,np.eye(3),atol=1e-12):raise RuntimeError('Non-orthonormal projection')
        ans.append(p)
    return np.asarray(ans)

def project(matrices,p):
    return {level:np.einsum('nki,nkl,nlj->nij',p,mat,p,optimize=True)
            for level,mat in matrices.items()}

def stats(error):
    return dict(n=len(error),median=float(np.median(error)),p90=float(np.quantile(error,.9)),
                maximum=float(np.max(error)),score=float(np.median(error)+.25*np.quantile(error,.9)))

def model_for(family,ridge,gamma_multiplier,centers):
    # Dimensions of all three-dimensional invariant feature sets match those
    # used by the same family at six ports. Normalize gamma by feature count.
    feature_count=8+6+(8 if family=='gram' else 0)
    if family=='three_mesh':feature_count=8+6+8
    kw=dict(ridge=ridge,gamma=gamma_multiplier/feature_count,max_centers=centers)
    if family=='gram':return GramEquivariantCorrection(**kw)
    if family=='spectral':return EquivariantCorrection(**kw)
    if family=='learned_scalar':return EquivariantCorrection(basis='scalar',**kw)
    if family=='three_mesh':return ThreeMeshEquivariantCorrection(**kw)
    raise ValueError(family)

def fit_predict(model,pair,m,x,fit,selection,family):
    if family=='three_mesh':
        model.fit(m['coarse'][fit],m['mid'][fit],m['fine'][fit],m['quadratic_reference'][fit],x[fit])
        return model.predict(m['coarse'][selection],m['mid'][selection],m['fine'][selection],x[selection])
    low,anchor=PAIRS[pair]
    if family=='gram':
        g=np.broadcast_to(np.eye(3),(len(fit),3,3)).copy()
        model.fit(m[low][fit],m[anchor][fit],m['quadratic_reference'][fit],x[fit],gram=g)
        return model.predict(m[low][selection],m[anchor][selection],x[selection],gram=np.eye(3))
    model.fit(m[low][fit],m[anchor][fit],m['quadratic_reference'][fit],x[fit])
    return model.predict(m[low][selection],m[anchor][selection],x[selection])

def predict_full(model,pair,m,x,idx,family):
    if family=='three_mesh':return model.predict(m['coarse'][idx],m['mid'][idx],m['fine'][idx],x[idx])
    lo,hi=PAIRS[pair]
    if family=='gram':return model.predict(m[lo][idx],m[hi][idx],x[idx],gram=np.eye(6))
    return model.predict(m[lo][idx],m[hi][idx],x[idx])

def save_csv(path,rows):
    fields=sorted(set().union(*(r.keys() for r in rows)))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--centers',type=int,default=128)
    ap.add_argument('--out-name',default='partial_port_development')
    ap.add_argument('--include-three-mesh',action='store_true')
    a=ap.parse_args()
    if not 1<=a.workers<=4:raise ValueError('At most four ML workers are authorized')
    root=a.root;source=root/'development'/'records.json';out=root/a.out_name
    if out.exists():raise FileExistsError('Preserve previous experiment; choose a fresh output directory')
    ids,sp,x,full=load_development(source)
    study_protocol=verify_study_protocol(root)
    fit=np.flatnonzero(sp=='fit');val=np.flatnonzero(sp=='selection')
    if len(fit)!=256 or len(val)!=64:raise ValueError('Unexpected frozen development split sizes')
    out.mkdir()
    settings=dict(acquisition_protocol=study_protocol,input_pairs=PAIRS,reference_level='quadratic_reference',projection_seed=PROJECTION_SEED,strategies=['vertical_three','random_three'],
        fit_ids=ids[fit].tolist(),selection_ids=ids[val].tolist(),geometry_features=FEATURES,
        one_projection_per_geometry=True,training_ports=3,evaluation_ports=6,
        independent_target_entries_per_geometry=6,full_target_entries_per_geometry=21,
        selection_ports=3,grid_selection_metric='median(e_E)+0.25*P90(e_E) on projected three-port selection targets ONLY',
        full_six_port_errors_used_for_selection=False,source_sha256=sha256(source),
        source_basis_load_solves_per_mesh=6,partial_label_information_basis_loads=3,
        cost_claim='Algebraic information restriction only; no measured three-RHS generation saving is established',
        workers=a.workers,blas_threads=1,centers=a.centers,ridges=RIDGES,gamma_multipliers=GAMMA_MULTIPLIERS)
    (out/'protocol.json').write_text(json.dumps(settings,indent=2))
    subset={};projects={}
    for strategy in settings['strategies']:
        p=projections(ids,strategy);projects[strategy]=p;subset[strategy]=project(full,p)
    np.savez_compressed(out/'projections.npz',ids=ids,**projects)
    jobs=[]
    for strategy in settings['strategies']:
        for pair in PAIRS:
            for family in ['gram','spectral','learned_scalar']:
                for ridge in RIDGES:
                    for gm in GAMMA_MULTIPLIERS:jobs.append((strategy,pair,family,ridge,gm))
        if a.include_three_mesh:
            for ridge in RIDGES:
                for gm in GAMMA_MULTIPLIERS:jobs.append((strategy,'three_mesh','three_mesh',ridge,gm))
    def trial(job):
        strategy,pair,family,ridge,gm=job
        row=dict(strategy=strategy,pair=pair,family=family,ridge=ridge,gamma_multiplier=gm,centers=a.centers)
        try:
            mdl=model_for(family,ridge,gm,a.centers)
            pred=fit_predict(mdl,pair,subset[strategy],x,fit,val,family)
            error=relative_energy_error(pred,subset[strategy]['quadratic_reference'][val])
            row.update(stats(error));row['status']='valid'
        except Exception as exc:
            row.update(score=float('inf'),status='failed',error=repr(exc))
        return row
    start=time.perf_counter();grid=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(trial,j) for j in jobs]
        for i,f in enumerate(as_completed(futures),1):
            grid.append(f.result())
            if i%16==0:print('PARTIAL_GRID',i,len(jobs),flush=True)
    save_csv(out/'projected_selection_grid.csv',grid)
    winners={}
    for row in grid:
        key='__'.join(row[k] for k in ['strategy','pair','family'])
        rank=(row['score'],row['ridge'],row['gamma_multiplier'])
        old=winners.get(key)
        if row['status']=='valid' and (old is None or rank<(old['score'],old['ridge'],old['gamma_multiplier'])):
            winners[key]=row
    # Lock all configurations before computing any full six-port prediction.
    (out/'projected_selection_lock.json').write_text(json.dumps(winners,indent=2))
    locked_hash=sha256(out/'projected_selection_lock.json')
    models={};predictions={};summaries=[];details=[]
    for key,row in sorted(winners.items()):
        strategy,pair,family=row['strategy'],row['pair'],row['family']
        mdl=model_for(family,row['ridge'],row['gamma_multiplier'],a.centers)
        pred3=fit_predict(mdl,pair,subset[strategy],x,fit,val,family)
        e3=relative_energy_error(pred3,subset[strategy]['quadratic_reference'][val])
        ans=dict(name=key,projected_three_port=stats(e3),training_label_size=3,
                 selection_label_size=3,unprojected_six_port_target_used_for_fitting=False)
        models[key]=mdl
        try:
            pred6=predict_full(mdl,pair,full,x,val,family)
            e6=relative_energy_error(pred6,full['quadratic_reference'][val])
            predictions[key]=pred6
            ans.update(full_six_port_diagnostic=stats(e6),transfer_status='valid')
            for i in range(len(val)):
                details.append(dict(name=key,id=ids[val[i]],projected_error=e3[i],full_six_error=e6[i]))
        except Exception as exc:
            ans.update(transfer_status='failed',transfer_error=repr(exc))
        summaries.append(ans);print('TRANSFER_RESULT',json.dumps(ans),flush=True)
    for strategy in settings['strategies']:
        for pair,(lo,hi) in PAIRS.items():
            part=subset[strategy]
            mdl=GlobalScalarCorrection().fit(part[lo][fit],part[hi][fit],part['quadratic_reference'][fit],x[fit])
            pred=mdl.predict(full[lo][val],full[hi][val],x[val])
            e=relative_energy_error(pred,full['quadratic_reference'][val])
            pred3=mdl.predict(part[lo][val],part[hi][val],x[val])
            e3=relative_energy_error(pred3,part['quadratic_reference'][val])
            key=strategy+'__'+pair+'__global_scalar'
            models[key]=mdl;predictions[key]=pred
            summaries.append(dict(name=key,global_alpha=mdl.alpha_,projected_three_port=stats(e3),
                                  full_six_port_diagnostic=stats(e),transfer_status='valid'))
            for i in range(len(val)):
                details.append(dict(name=key,id=ids[val[i]],projected_error=e3[i],full_six_error=e[i]))
    for lev in ['coarse','mid','fine','extra','quadratic_coarse','quadratic_mid']:
        pred=full[lev][val];e=relative_energy_error(pred,full['quadratic_reference'][val]);key='uncorrected_'+lev
        predictions[key]=pred
        summaries.append(dict(name=key,full_six_port_diagnostic=stats(e),transfer_status='input_baseline'))
        for i in range(len(val)):
            details.append(dict(name=key,id=ids[val[i]],full_six_error=e[i]))
    assert sha256(out/'projected_selection_lock.json')==locked_hash
    save_csv(out/'per_geometry_transfer_errors.csv',details)
    np.savez_compressed(out/'six_port_diagnostic_predictions.npz',ids=ids[val],reference=full['quadratic_reference'][val],**predictions)
    joblib.dump(models,out/'partial_models.joblib')
    report=dict(protocol=settings,grid_trials=len(jobs),selection_lock_sha256=locked_hash,
        status='development_diagnostics_only_not_final_test',elapsed_seconds=time.perf_counter()-start,results=summaries,
        benchmark_note='Different matrix dimensions induce different invariant-feature distributions; dimension-compatible code does not guarantee dimension-transfer accuracy.')
    (out/'transfer_report.json').write_text(json.dumps(report,indent=2))
    print('PARTIAL_TRANSFER_COMPLETE',len(summaries),flush=True)

if __name__=='__main__':main()
