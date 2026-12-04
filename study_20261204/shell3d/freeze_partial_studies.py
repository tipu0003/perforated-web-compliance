"""Freeze restricted-label shell studies separately from the full-data primary.

No risk scorer is fitted here. Training receives either P^T C_ref P or C_ref P;
full six-port references serve only as archived source and confirmation labels.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,time
import joblib,scipy,sklearn
import numpy as np
import port_transfer_experiment as projected
import partial_response_experiment as response
from equivariant_models import GlobalScalarCorrection,relative_energy_error
from partial_response_models import partial_response_error
from q8_study_protocol import required_fe_levels,verify as verify_study_protocol
from merge_q8_records import digest,read,sealed,seal_new,require,verify_merged,verify_decision

SOURCES=['freeze_partial_studies.py','port_transfer_experiment.py','partial_response_experiment.py',
         'partial_response_models.py','equivariant_models.py','gram_equivariant.py',
         'select_2d_models.py','merge_q8_records.py','q8_study_protocol.py',
         'q8_pair_decision.json','q8_pair_decision.json.sha256','partial_complement_diagnostics.py']
STUDIES={'projected':('partial_port_development','projected_selection_lock.json','partial_models.joblib','transfer_report.json'),
         'response':('partial_response_development','response_selection_lock.json','partial_response_models.joblib','response_report.json')}

def stamp():return datetime.now(timezone.utc).isoformat()
def versions():return {name:module.__version__ for name,module in [('numpy',np),('scipy',scipy),('sklearn',sklearn),('joblib',joblib)]}
def load_stage(root,stage):
    import select_2d_models as selection
    verify_merged(root,stage)
    allowed={'development':('train','fit','selection'),'test':('test_ID','test_OOD'),'calibration':('calibration',)}[stage]
    return selection.load_records(Path(root)/stage/'records.json',allowed_splits=allowed)

def winner_routes(root):
    routes={};artifacts={}
    for study,(folder,selection,models,report) in STUDIES.items():
        out=Path(root)/folder;protocol=read(out/'protocol.json');winners=read(out/selection);rep=read(out/report)
        require(rep['selection_lock_sha256']==digest(out/selection),'Partial selection lock changed')
        require(protocol['reference_level']=='quadratic_reference','Wrong partial target')
        require(protocol['acquisition_protocol']==verify_study_protocol(root),'Partial selection used another acquisition protocol')
        require(protocol['input_pairs']=={k:list(v) for k,v in projected.PAIRS.items()},'Partial acquisition pairs changed')
        require(protocol['source_sha256']==digest(Path(root)/'development'/'records.json'),'Partial study used another development dataset')
        if study=='response':
            require(not protocol['full_target_used_for_fitting'] and not protocol['full_target_used_for_selection'], 'Partial label protocol changed')
        else:
            require(protocol['training_ports']==3 and protocol['selection_ports']==3 and protocol['full_six_port_errors_used_for_selection'] is False,'Projected label protocol changed')
        old=joblib.load(out/models)
        expected=set(winners)
        if study=='projected':
            expected|={s+'__'+pair+'__global_scalar' for s in protocol['strategies'] for pair in projected.PAIRS}
        require(set(old)==expected,'Recovered partial model keys differ from the fixed comparison plan')
        for key in sorted(expected):
            if key in winners:row=winners[key]
            else:
                s,pair,family=key.split('__');row=dict(strategy=s,pair=pair,family=family)
            require(key=='__'.join(row[k] for k in ('strategy','pair','family')),'Ambiguous partial model route')
            require(row['strategy'] in ('vertical_three','random_three'),'Unknown projection strategy')
            require(row['pair'] in (*projected.PAIRS,'three_mesh'),'Unknown acquisition pair')
            if row['family']=='three_mesh':require(row['pair']=='three_mesh','Invalid three-mesh route')
            require(row.get('centers',protocol['centers'])==protocol['centers'],'Winner and protocol centre counts differ')
            routes[study+'__'+key]=dict(row,study=study,selection_key=key,centers=protocol['centers'],required_FE_levels=required_fe_levels(row))
        for name in (selection,models,report,'protocol.json'):
            artifacts[str((out/name).relative_to(root))]=digest(out/name)
    return routes,artifacts

def refit_route(route,ids,x,mat):
    study,s,pair,fam=(route[k] for k in ('study','strategy','pair','family'))
    idx=np.arange(len(ids));centers=route['centers']
    if study=='response':
        loads=response.response_projections(ids,s);observations=mat['quadratic_reference']@loads
        model=response.model_for(fam,route['ridge'],route['gamma_multiplier'],centers)
        lo,hi,kw=response.inputs(pair,fam,mat,idx)
        model.fit(lo,hi,observations,loads,x,gram=np.eye(6),**kw)
    else:
        p=projected.projections(ids,s);part=projected.project(mat,p)
        if fam=='global_scalar':
            lo,hi=projected.PAIRS[pair]
            model=GlobalScalarCorrection().fit(part[lo],part[hi],part['quadratic_reference'],x)
        else:
            model=projected.model_for(fam,route['ridge'],route['gamma_multiplier'],centers)
            # fit_predict accepts an empty selection and some predictors reject
            # it, so fit each existing API directly without touching any labels.
            if fam=='three_mesh':model.fit(part['coarse'],part['mid'],part['fine'],part['quadratic_reference'],x)
            else:
                lo,hi=projected.PAIRS[pair];kw={'gram':np.eye(3)} if fam=='gram' else {}
                model.fit(part[lo],part[hi],part['quadratic_reference'],x,**kw)
    return model

def predict_route(model,route,mat,x,ids=None):
    """Label-free explicit adapter; accepts only acquired inputs and geometry."""
    idx=np.arange(len(x));pair=route['pair'];fam=route['family']
    if route['study']=='response':
        lo,hi,kw=response.inputs(pair,fam,mat,idx)
        return model.predict(lo,hi,x,gram=np.eye(6),**kw)
    return projected.predict_full(model,pair,mat,x,idx,fam)

def freeze(root):
    root=Path(root).resolve();verify_merged(root,'development');decision,_=verify_decision(root)
    import calibrate_and_evaluate_policy as risk
    primary=risk.verify_primary(root)
    acquisition_protocol=verify_study_protocol(root)
    require(primary['reference_level']=='quadratic_reference','Wrong primary reference')
    require(not (root/'locked_partial_studies.json').exists() and not (root/'locked_partial_models.joblib').exists(),'Partial studies are already frozen')
    require(not (root/'test').exists() and not (root.parent/'quadratic_baseline'/'q8_test').exists(),'Freeze partial studies before any confirmation labels are generated')
    ids,sp,x,mat=load_stage(root,'development')
    require(len(ids)==320 and set(ids)==set(primary['refit_ids']),'Partial refit IDs differ from full-data refit IDs')
    routes,artifacts=winner_routes(root);models={};start=time.perf_counter()
    for key,route in routes.items():
        models[key]=refit_route(route,ids,x,mat);print('PARTIAL_REFIT',key,flush=True)
    path=root/'locked_partial_models.joblib';joblib.dump(models,path)
    lock=dict(schema_version=1,locked_utc=stamp(),reference_level='quadratic_reference',
        reference_decision_sha256=digest(decision),primary_lock_sha256=digest(root/'locked_model_selection.json'),
        model_file=path.name,model_sha256=digest(path),versions=versions(),development_data_sha256=digest(root/'development'/'records.json'),
        refit_ids=ids.tolist(),refit_n=len(ids),routes=routes,acquisition_protocol=acquisition_protocol,selection_artifact_sha256=artifacts,
        source_sha256={name:digest(root/name) for name in SOURCES},
        calibration_used=False,test_used=False,no_automatic_partial_primary=True,risk_policy='none',
        label_roles={'projected':'3x3 P^T C_reference P only','response':'6x3 C_reference P only',
                     'full_reference':'Archived source of restrictions and confirmation labels; not a fit objective'},
        projection_seed=projected.PROJECTION_SEED,projection_rule={'projected':'ID-seeded random or fixed vertical',
            'response':'One common random subspace or fixed vertical across all geometries'},
        production_training_reference_loads=3,archived_benchmark_reference_loads=6,
        caveat='Restricted training information is not a claim that the entire research campaign used only three right-hand sides.',
        elapsed_seconds=time.perf_counter()-start)
    seal_new(root/'locked_partial_studies.json',lock)
    return verify_lock(root)

def verify_lock(root):
    root=Path(root);lock=sealed(root/'locked_partial_studies.json');decision,_=verify_decision(root)
    require(lock['acquisition_protocol']==verify_study_protocol(root),'Partial acquisition protocol changed')
    require(lock['reference_level']=='quadratic_reference' and lock['reference_decision_sha256']==digest(decision),'Partial reference changed')
    require(lock['primary_lock_sha256']==digest(root/'locked_model_selection.json'),'Primary lock changed after partial freeze')
    require(lock['calibration_used'] is False and lock['test_used'] is False and lock['no_automatic_partial_primary'] is True,'Invalid partial label roles')
    require(lock['risk_policy']=='none','Partial studies have no calibrated risk policy')
    require(lock['versions']==versions(),'Partial numerical-library versions changed')
    require(digest(root/lock['model_file'])==lock['model_sha256'],'Partial model changed')
    require(digest(root/'development'/'records.json')==lock['development_data_sha256'],'Partial development data changed')
    for group in ('source_sha256','selection_artifact_sha256'):
        for name,sha in lock[group].items():require(digest(root/name)==sha,'Partial artifact changed: '+name)
    verify_merged(root,'development')
    return lock

def evaluate(root):
    root=Path(root);lock=verify_lock(root)
    import calibrate_and_evaluate_policy as risk
    _,frozen=risk.verify_risk_freeze(root);cal=risk.verify_calibration(root,frozen)
    ids,sp,x,mat=load_stage(root,'test');forbidden=set(lock['refit_ids'])|set(cal['calibration_ids'])
    require(not set(ids)&forbidden,'Partial confirmation IDs overlap fitting/calibration')
    out=root/'partial_test_evaluation';require(not out.exists(),'Preserve prior partial confirmation outputs');out.mkdir()
    reference=mat.pop('quadratic_reference');models=joblib.load(root/lock['model_file']);predictions={};rows=[];summaries=[];diagnostics=[]
    for key,route in lock['routes'].items():
        model=models[key];pred=predict_route(model,route,mat,x,ids)
        error=relative_energy_error(pred,reference);predictions[key]=pred
        p=(response.response_projections if route['study']=='response' else projected.projections)(ids,route['strategy'])
        if route['study']=='response':
            lo,hi,kw=response.inputs(route['pair'],route['family'],mat,np.arange(len(ids)))
            observed=partial_response_error(pred,hi,reference@p,p)
            diag=model.diagnostics(lo,hi,reference@p,p,x,gram=np.eye(6),**kw)
            for j,gid in enumerate(ids):diagnostics.append(dict(name=key,id=str(gid),split=str(sp[j]),**{k:v[j].item() for k,v in diag.items()}))
        else:
            pp=projected.project({'pred':pred,'ref':reference},p)
            observed=relative_energy_error(pp['pred'],pp['ref'])
        mineig=np.linalg.eigvalsh((pred+pred.swapaxes(-1,-2))/2).min(axis=-1)
        for j,gid in enumerate(ids):rows.append(dict(name=key,id=str(gid),split=str(sp[j]),energy_error=float(error[j]),observed_error=float(observed[j]),minimum_eigenvalue=float(mineig[j])))
        for split in sorted(set(sp)):
            keep=sp==split;summaries.append(dict(name=key,split=str(split),energy=projected.stats(error[keep]),observed=projected.stats(observed[keep]),nonpositive_eigenvalues=int(np.sum(mineig[keep]<=0))))
    np.savez_compressed(out/'predictions.npz',ids=ids,splits=sp,reference=reference,**predictions)
    projected.save_csv(out/'per_geometry_errors.csv',rows)
    if diagnostics:projected.save_csv(out/'response_diagnostics.csv',diagnostics)
    report=dict(reference_level='quadratic_reference',partial_lock_sha256=digest(root/'locked_partial_studies.json'),
        test_data_sha256=digest(root/'test'/'records.json'),predictions_sha256=digest(out/'predictions.npz'),
        results=summaries,selection='Hyperparameters selected using restricted labels only; no retuning on full-operator diagnostic or confirmation results.',
        risk_policy='No risk certificate for these separate partial-label studies.')
    seal_new(out/'evaluation_report.json',report);verify_lock(root)
    return report

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['freeze','verify','evaluate']);ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    a=ap.parse_args();result={'freeze':freeze,'verify':verify_lock,'evaluate':evaluate}[a.command](a.root)
    print(json.dumps(result,indent=2,default=str))
