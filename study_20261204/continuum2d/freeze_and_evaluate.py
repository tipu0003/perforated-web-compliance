"""Freeze selected model families before generating new labels; evaluate read-only.

The freeze command requires an explicit coordinated primary model decision.
It refuses to overwrite an existing lock or run after test records exist.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import argparse,json,hashlib,time,copy,platform
from datetime import datetime,timezone
import numpy as np
import joblib
import scipy,sklearn
import select_2d_models as selection
from equivariant_models import contexts,reconstruct,invariant_features,whiten,log_spd,relative_energy_error
from sklearn.model_selection import KFold

MODULES=['equivariant_models.py','select_2d_models.py','graph_multifidelity.py',
         'gram_equivariant.py','freeze_and_evaluate.py','beam_anchor_baseline.py','richardson_baselines.py']
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def geometry_fingerprints(x):
    return [hashlib.sha256(np.asarray(np.round(row,12),dtype='<f8').tobytes()).hexdigest() for row in x]

def inputs(key,m,x,idx):
    if key.startswith('three_mesh__'):
        return (m['coarse'][idx],m['mid'][idx],m['fine'][idx],x[idx])
    pair=key.split('__')[0]
    lo,hi=selection.PAIRS[pair][:2] if pair in selection.PAIRS else ('coarse','mid')
    return (m[lo][idx],m[hi][idx],x[idx])

def risk_features(key,m,x,idx,prediction):
    if key.startswith('geometry__'):
        eig=np.linalg.eigvalsh(prediction)
        return np.c_[x[idx],np.log(np.trace(prediction,axis1=-2,axis2=-1)),
                     np.log(eig).mean(1),np.log(eig[:,-1]/eig[:,0])]
    xx=inputs(key,m,x,idx)
    low,anchor=(xx[1],xx[2]) if key.startswith('three_mesh__') else (xx[0],xx[1])
    q=contexts(low,anchor)
    t=log_spd(whiten(q['R'],prediction))
    norm=np.linalg.norm(t,axis=(-2,-1))
    z=invariant_features(q,x[idx])
    return np.c_[z,norm,norm/q['d'],np.max(abs(np.linalg.eigvalsh(t)),axis=1)]

def oof_primary(root,models,primary,ids,x,m,target):
    """Four geometry folds, fixed selected hyperparameters, for UQ ranking only."""
    predicted=np.empty_like(target);fold=np.full(len(ids),-1)
    for i,(train,val) in enumerate(KFold(n_splits=4,shuffle=True,random_state=812041).split(ids)):
        mdl=copy.deepcopy(models[primary]);xx=inputs(primary,m,x,train)
        if primary.startswith('three_mesh__'):mdl.fit(xx[0],xx[1],xx[2],target[train],xx[3])
        else:mdl.fit(xx[0],xx[1],target[train],xx[2])
        predicted[val]=mdl.predict(*inputs(primary,m,x,val));fold[val]=i
        print('UQ_OOF_FOLD',i,len(train),len(val),flush=True)
    error,invalid=selection.errors(predicted,target)
    if invalid:raise RuntimeError('Primary model generated invalid OOF operators')
    features=risk_features(primary,m,x,np.arange(len(ids)),predicted)
    cols=selection.GEOMETRY_COLUMNS+(['log_predicted_trace','mean_log_predicted_eigenvalue','log_predicted_condition'] if primary.startswith('geometry__') else
        ['log_discrepancy_frob','D_eigen_mean','D_eigen_rms','D_eigen_cubic_root_mean',
        'D_eigen_min','D_eigen_max','predicted_log_correction_frob','correction_to_discrepancy_ratio','predicted_log_correction_spectral'])
    np.savez_compressed(root/'uq_development_oof.npz',ids=ids,fold=fold,error=error,
        features=features,feature_columns=np.array(cols),predictions=predicted)
    return dict(path='uq_development_oof.npz',sha256=digest(root/'uq_development_oof.npz'),
        folds=4,seed=812041,feature_columns=cols,hyperparameters_reselected=False,
        caveat='OOF labels support a future independently calibrated error-ranking model; no risk guarantee is created by this step')

def freeze(a):
    root=a.root;lockpath=root/'locked_model_selection.json'
    if lockpath.exists():raise RuntimeError('A final lock already exists; refusing to overwrite it')
    if (root/'test'/'records.json').exists():raise RuntimeError('Test labels already exist; freeze must precede their generation')
    report=json.loads((root/'development_models'/'selection_summary.json').read_text())
    if digest(root/'development'/'records.json')!=report['data_sha256']:
        raise RuntimeError('Development data changed since model selection')
    selection.configure_case(report['case_family'])
    ids,sp,x,m=selection.load_records(root/'development'/'records.json')
    models=joblib.load(root/'development_models'/'development_best_models.joblib')
    allowed_baselines=set(models)|{r['name'] for r in report['fixed']}
    if a.primary not in models or a.primary_baseline not in allowed_baselines:
        raise ValueError('Primary must be a stored model; primary baseline must be a stored model or recorded fixed comparator')
    if report['best_by_family'].get(a.primary,{}).get('invalid',0)>0:
        raise ValueError('An indefinite selection candidate cannot become the primary admissible model')
    if not a.reason or len(a.reason.strip())<30:
        raise ValueError('Supply a concrete development/cost-based selection rationale')
    allidx=np.arange(len(ids));target=m[selection.REFERENCE_LEVEL]
    for key,model in models.items():
        xx=inputs(key,m,x,allidx)
        if key.startswith('three_mesh__'):model.fit(xx[0],xx[1],xx[2],target,xx[3])
        else:model.fit(xx[0],xx[1],target,xx[2])
        print('REFIT',key,len(ids),flush=True)
    uq=oof_primary(root,models,a.primary,ids,x,m,target)
    modelpath=root/'locked_models.joblib';joblib.dump(models,modelpath)
    lock=dict(schema_version=1,locked_utc=datetime.now(timezone.utc).isoformat(),
        case_family=selection.CASE_FAMILY,reference_level=selection.REFERENCE_LEVEL,
        primary_model=a.primary,primary_baseline=a.primary_baseline,selection_rationale=a.reason,
        all_model_keys=sorted(models),refit_ids=ids.tolist(),refit_n=len(ids),
        refit_geometry_fingerprints=geometry_fingerprints(x),
        selection_ids=report['selection_ids'],calibration_used=False,test_used=False,
        target_claim='agreement with the stated numerical reference; not exact continuum truth',
        geometry_columns=selection.GEOMETRY_COLUMNS,
        best_hyperparameters=report['best_by_family'],
        model_file=modelpath.name,model_sha256=digest(modelpath),
        development_data_sha256=report['data_sha256'],
        source_sha256={name:digest(root/name) for name in MODULES},
        environment=dict(python=platform.python_version(),platform=platform.platform(),
            numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,joblib=joblib.__version__,blas_threads=1),
        risk_policy='not yet calibrated; separate calibration required before deployment risk claims',
        uq_development_oof=uq,
        gram_convention='identity for equal-area disjoint orthogonal patch ports; transform Gram under any load-coordinate change')
    lockpath.write_text(json.dumps(lock,indent=2));(root/'locked_model_selection.sha256').write_text(digest(lockpath))
    print('LOCKED',json.dumps(lock),flush=True)

def evaluate(a):
    root=a.root;lock=json.loads((root/'locked_model_selection.json').read_text())
    if digest(root/lock['model_file'])!=lock['model_sha256']:raise RuntimeError('Locked model hash mismatch')
    for name,sha in lock['source_sha256'].items():
        if digest(root/name)!=sha:raise RuntimeError('Locked source hash mismatch: '+name)
    selection.configure_case(lock['case_family'])
    stage=a.stage;recordpath=root/stage/'records.json'
    allowed=('test_ID','test_shift','calibration') if stage=='calibration' else ('test_ID','test_shift','test_OOD')
    ids,sp,x,m=selection.load_records(recordpath,allowed_splits=allowed)
    overlap=set(ids)&set(lock['refit_ids'])
    if overlap:raise RuntimeError('Evaluation/fitting geometry overlap')
    if set(geometry_fingerprints(x))&set(lock['refit_geometry_fingerprints']):
        raise RuntimeError('Evaluation/fitting geometry values overlap despite distinct IDs')
    if stage=='calibration' and not np.all(sp=='calibration'):raise RuntimeError('Calibration stage contains other splits')
    models=joblib.load(root/lock['model_file']);predictions={};inference={};caps={}
    idx=np.arange(len(ids));target=m[selection.REFERENCE_LEVEL]
    for key,model in models.items():
        xx=inputs(key,m,x,idx);start=time.perf_counter()
        predictions[key]=model.predict(*xx)
        inference[key]=dict(batch_seconds=time.perf_counter()-start,case_count=len(ids),
                            caveat='inference only, excludes FE inputs; not complete-workflow speedup')
        if hasattr(model,'cap_') and model.cap_ is not None and hasattr(model,'predict_tangent'):
            q,t=model.predict_tangent(*xx)
            caps[key]=np.linalg.norm(t,axis=(-2,-1))>model.cap_*q['d']
    # A fixed load-coordinate transformation assesses representation consistency
    # on actual operators. It does not use reference labels or change any fit.
    rng=np.random.default_rng(6120499);ports=target.shape[-1];transforms=[]
    for _ in ids:
        qq,_=np.linalg.qr(rng.normal(size=(ports,ports)))
        transforms.append(qq@np.diag(np.geomspace(.5,2.,ports)))
    aa=np.asarray(transforms);mt={k:aa.swapaxes(-1,-2)@v@aa for k,v in m.items()}
    gram=aa.swapaxes(-1,-2)@aa;basis_report={}
    inva=np.linalg.inv(aa)
    back={k:inva.swapaxes(-1,-2)@v@inva for k,v in mt.items()}
    gram_back=inva.swapaxes(-1,-2)@gram@inva
    for key,model in models.items():
        # Coordinate-sensitive baselines are retained as explicit comparators.
        try:
            xx=inputs(key,mt,x,idx)
            pt=model.predict(*xx,gram=gram) if 'gram_equivariant' in key else model.predict(*xx)
            expected=aa.swapaxes(-1,-2)@predictions[key]@aa
            ee=relative_energy_error(pt,expected)
            back_inputs=inputs(key,back,x,idx)
            canonical=model.predict(*back_inputs,gram=gram_back) if 'gram_equivariant' in key else model.predict(*back_inputs)
            wrapped=aa.swapaxes(-1,-2)@canonical@aa
            control=relative_energy_error(wrapped,expected)
            basis_report[key]=dict(median=float(np.median(ee)),maximum=float(np.max(ee)),
                canonicalized_known_A_maximum=float(np.max(control)),
                basis_condition=4.,transformed_gram=('gram_equivariant' in key),
                interpretation='Raw changes measure intrinsic representation sensitivity, not universal model failure; a known-coordinate canonicalization control is included')
        except Exception as ex:basis_report[key]=dict(error=repr(ex))
    for level in ['coarse','mid','fine','extra']:
        if level!=selection.REFERENCE_LEVEL:predictions[level+'_FEM']=m[level]
    if selection.CASE_FAMILY=='continuum2d':
        from beam_anchor_baseline import beam_operators
        predictions['analytical_beam']=beam_operators(x)
    for pair,(lo,hi,hl,hh) in selection.PAIRS.items():
        q=contexts(m[lo],m[hi]);factor=hh**2/(hl**2-hh**2)
        predictions[pair+'__Richardson_linear_p2']=m[hi]+factor*(m[hi]-m[lo])
        predictions[pair+'__Richardson_log_p2']=reconstruct(q,factor*q['D'])
        reference_factor=(hh**2-selection.REFERENCE_H**2)/(hl**2-hh**2)
        predictions[pair+'__Richardson_linear_ref_p2']=m[hi]+reference_factor*(m[hi]-m[lo])
        predictions[pair+'__Richardson_log_ref_p2']=reconstruct(q,reference_factor*q['D'])
    from richardson_baselines import observed_log_richardson
    hc,hm=selection.PAIRS['coarse_mid'][2:];hf=selection.PAIRS['mid_fine'][3]
    observed_diagnostics={}
    for label,htarget in [('continuum',0.),('ref',selection.REFERENCE_H)]:
        prediction,meta=observed_log_richardson(m['coarse'],m['mid'],m['fine'],hc,hm,hf,htarget)
        predictions['three_mesh__Richardson_log_observed_'+label]=prediction
        observed_diagnostics[label]=dict(order=meta['order'].tolist(),fallback=meta['fallback'].tolist(),
            ratio=meta['ratio'].tolist(),fallback_count=int(meta['fallback'].sum()),bracket=[.5,6.],fallback_order=2.)
    out=root/(stage+'_evaluation');out.mkdir(exist_ok=True)
    geometry_rows=[];metrics=[];ee={}
    for key,pp in predictions.items():
        err,invalid=selection.errors(pp,target);ee[key]=err
        for split in sorted(set(sp)):
            ii=np.flatnonzero(sp==split);e,bad=selection.errors(pp[ii],target[ii])
            metrics.append(dict(model=key,split=str(split),**selection.summary(e,bad),
                cap_activations=int(caps[key][ii].sum()) if key in caps else 0))
        for i,id_ in enumerate(ids):geometry_rows.append(dict(id=str(id_),split=str(sp[i]),model=key,error=float(err[i]),
            positive_definite=bool(np.linalg.eigvalsh(pp[i]).min()>0),cap_active=bool(caps[key][i]) if key in caps else False))
    selection.write_csv(out/'metrics.csv',metrics);selection.write_csv(out/'geometry_errors.csv',geometry_rows)
    np.savez_compressed(out/'predictions.npz',ids=ids,splits=sp,geometry=x,reference=target,**predictions)
    primary_features=risk_features(lock['primary_model'],m,x,idx,predictions[lock['primary_model']])
    np.savez_compressed(out/'primary_risk_features.npz',ids=ids,splits=sp,features=primary_features,
                        feature_columns=np.array(lock['uq_development_oof']['feature_columns']))
    paired={}
    for split in sorted(set(sp)):
        ii=np.flatnonzero(sp==split)
        paired[str(split)]=selection.paired_gain(ee[lock['primary_baseline']][ii],ee[lock['primary_model']][ii])
    report=dict(stage=stage,case_family=lock['case_family'],reference_level=lock['reference_level'],
        lock_sha256=digest(root/'locked_model_selection.json'),data_sha256=digest(recordpath),
        count=len(ids),split_counts={str(k):int(np.sum(sp==k)) for k in set(sp)},
        primary_model=lock['primary_model'],primary_baseline=lock['primary_baseline'],
        paired_primary_gain=paired,inference_timing=inference,
        actual_operator_basis_change=basis_report,
        observed_order_Richardson=observed_diagnostics,
        caveat='Paired bootstrap intervals are descriptive unadjusted95% intervals; no claim of simultaneous comparison coverage or OOD risk guarantee.')
    (out/'evaluation_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','evaluate'])
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--primary');p.add_argument('--primary-baseline');p.add_argument('--reason')
    p.add_argument('--stage',choices=['test','calibration'],default='test')
    a=p.parse_args();freeze(a) if a.action=='freeze' else evaluate(a)
