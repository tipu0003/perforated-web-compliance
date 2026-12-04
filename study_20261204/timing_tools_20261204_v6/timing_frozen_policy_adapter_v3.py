"""Label-free inference and timing for one frozen primary/scorer/policy chain.

The optional prepare command writes a v3 shell timing manifest. Neither
preparation nor prediction opens development/calibration/test label archives.
Only trained artifacts, sealed policy metadata and source files are read.
"""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import joblib
import numpy as np
import scipy
import sklearn


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def encode(value):return (json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
def require(condition,message):
    if not condition:raise RuntimeError(message)


def sealed(path,checksum=None):
    path=Path(path);check=Path(checksum) if checksum else Path(str(path)+'.sha256')
    require(sha(path)==check.read_text().strip(),'Policy/primary JSON seal changed: '+path.name)
    return json.loads(path.read_text())


def module(path,name):
    path=Path(path).resolve();sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj


def verify_chain(root,model_file=None):
    """Verify deployable locks only; deliberately do not hash raw label files."""
    root=Path(root).resolve();paths={}
    def add(path):
        path=Path(path).resolve();paths[str(path)]=sha(path);return path
    primary_path=add(root/'locked_model_selection.json')
    add(root/'locked_model_selection.sha256')
    lock=sealed(primary_path,root/'locked_model_selection.sha256')
    require(lock.get('calibration_used') is False and lock.get('test_used') is False,'Primary selection used evaluation labels')
    key=lock['primary_model'];pair=key.split('__')[0]
    require(pair in ['coarse_mid','mid_fine','three_mesh','quadratic_coarse_mid'] and '__' in key,'Unknown primary key: freeze an explicit prediction/feature adapter first')
    require('pinti' not in key.lower(),'A batch-dependent graph cannot inherit the existing independent-query risk policy')
    family={'continuum2d':'2d','shell3d':'shell3d'}.get(lock['case_family'])
    require(family=='shell3d','V3 policy timing is shell-only; preserve the frozen 2D adapter')
    model=add(root/lock['model_file'])
    require(sha(model)==lock['model_sha256'],'Frozen primary model changed')
    if model_file is not None:require(Path(model_file).resolve()==model,'Timing adapter supplied another model artifact')
    for name,expected in lock['source_sha256'].items():
        path=(root/name).resolve()
        # A source lock may include a development merge manifest or Q8 decision,
        # but it must not turn online provenance checks into label-file reads.
        require(path.suffix.lower() in ['.py','.json','.sha256'],'Unexpected non-source dependency in online primary lock')
        require(path.name not in ['records.json','predictions.json'],'Raw response data are not an online source dependency')
        require(sha(add(path))==expected,'Frozen primary source changed: '+name)
        cached=sys.modules.get(path.stem)
        if path.suffix=='.py' and cached is not None and getattr(cached,'__file__',None):
            require(sha(cached.__file__)==expected,'A conflicting model module is already loaded: '+name)
    for name in ['freeze_and_evaluate.py','select_2d_models.py']:
        require(name in lock['source_sha256'],'Frozen primary must bind the original prediction/feature implementation')
    risk_path=add(root/'risk_policy/risk_freeze.json');add(Path(str(risk_path)+'.sha256'))
    frozen=sealed(risk_path)
    require(frozen['primary_lock_sha256']==sha(primary_path),'Scorer belongs to a different primary lock')
    require(frozen['primary_model']==key and frozen['correction_model_sha256']==lock['model_sha256'],'Scorer/primary model mismatch')
    require(frozen['case_family']==lock['case_family'] and frozen['reference_level']==lock['reference_level'],'Scorer reference or family mismatch')
    require(frozen['correction_source_sha256']==lock['source_sha256'],'Scorer/primary source hashes differ')
    scorer_path=add(root/'risk_policy'/frozen['scorer_file'])
    require(sha(scorer_path)==frozen['scorer_sha256'],'Frozen risk scorer changed')
    for name,expected in frozen['risk_source_sha256'].items():
        require(sha(add(root/name))==expected,'Frozen policy implementation changed: '+name)
    driver=module(root/'calibrate_and_evaluate_policy.py','timing_policy_driver')
    require(frozen['scorer_parameters']==driver.SCORER_PARAMETERS,'Frozen scorer specification changed')
    require(frozen['versions']==dict(numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,joblib=joblib.__version__),'Numerical-library versions differ from scorer freeze')
    require(frozen['tolerances']==list(driver.sr.DEFAULT_TOLERANCES) and frozen['threshold_quantiles']==list(driver.sr.DEFAULT_THRESHOLD_QUANTILES),'Fixed policy grid changed')
    require(frozen['alpha']==driver.ALPHA and frozen['delta']==driver.DELTA and frozen['total_hypotheses']==32,'Risk specification changed')
    thresholds=np.asarray(frozen['thresholds'],dtype=float)
    require(thresholds.shape==(8,) and np.isfinite(thresholds).all() and np.all(thresholds>=0),'Malformed frozen threshold grid')
    calibrated_path=add(root/'risk_policy/calibration/calibrated_policies.json');add(Path(str(calibrated_path)+'.sha256'))
    calibrated=sealed(calibrated_path)
    require(calibrated['risk_freeze_sha256']==sha(risk_path) and calibrated['primary_model']==key,'Calibration belongs to another frozen scorer')
    require(calibrated.get('test_labels_read') is False and calibrated.get('cost_timing_used_for_threshold_selection') is False,'Calibration used test labels or timing')
    require([p['eps'] for p in calibrated['policies']]==frozen['tolerances'],'Calibrated tolerances differ from freeze')
    for policy in calibrated['policies']:
        require(policy['status'] in ['certified_selective','always_fallback'],'Unknown frozen policy status')
        if policy['status']=='certified_selective':
            require(policy['threshold'] in frozen['thresholds'],'Calibrated threshold is outside the locked grid')
        else:require(policy['threshold'] is None,'Always-fallback policy has a threshold')
    target=dict(case_family=lock['case_family'],reference_level=lock['reference_level'],
                development_data_sha256=lock.get('development_data_sha256',lock.get('data_sha256')),
                development_hash_source='Frozen primary lock; raw response archives deliberately not reopened',
                raw_response_archives_opened=False)
    if lock['reference_level']=='quadratic_reference':
        candidates=[(root/name).resolve() for name in lock['source_sha256'] if Path(name).name=='target_decision.json']
        require(len(candidates)==1,'Q8 primary must bind one explicit target decision')
        dp=candidates[0];decision=sealed(dp);add(Path(str(dp)+'.sha256'))
        require(sha(dp)==lock.get('reference_decision_sha256'),'Q8 target decision differs from frozen primary')
        require(decision['reference_level']=='quadratic_reference' and decision['element']=='SHELL281' and decision['mesh_level']=='fine','Unexpected Q8 reference target')
        require(decision.get('model_selection_started') is False and decision.get('test_labels_used') is False,'Q8 adoption occurred after selection/test use')
        cases=decision['audit_results']
        require(decision['threshold_pct']==.025 and len(cases)==6 and len({r['id'] for r in cases})==6,'Invalid Q8 adoption audit')
        require(all(0<=r['fine_to_extra_worst_energy_pct']<=.025 for r in cases),'Q8 reference audit gate failed')
        target.update(reference_decision_path=str(dp),reference_decision_sha256=sha(dp),
                      element='SHELL281',mesh_level='fine',nominal_h=decision['nominal_h'],
                      model_data_input_hashes=decision.get('model_data_input_hashes'))
    elif family=='shell3d':
        require(lock['reference_level']=='extra','Unknown shell numerical reference')
        target.update(element='SHELL181',mesh_level='extra')
    else:
        require(lock['reference_level']=='refined_reference','Frozen 2D reference changed')
        target.update(element='PLANE182',mesh_level='refined_reference')
    return dict(root=root,lock=lock,frozen=frozen,calibrated=calibrated,driver=driver,
                paths=paths,model_file=model,scorer_file=scorer_path,pair=pair,family=family,target=target)


def predict(model_file,records,geometries,config):
    """V3 shell adapter. Return correction, all policy actions and phase seconds."""
    started=time.perf_counter();chain=verify_chain(config['case_root'],model_file)
    timing={'lock_verification_seconds':time.perf_counter()-started};root=chain['root']
    ids=[g['id'] for g in geometries]
    require(len(ids)>0 and len(set(ids))==len(ids),'Unique nonempty query IDs required')
    from timing_locked_model_adapter_v3 import PAIRS,canonical_level
    pair=chain['pair'];levels=['coarse','mid','fine'] if pair=='three_mesh' else list(PAIRS[pair])
    by={}
    for original in records:
        r=dict(original,level=canonical_level(original))
        k=(r['id'],r['level'])
        require(r['id'] in ids and r['level'] in levels and k not in by and 'C' in r and r.get('rhs','basis')=='basis','Unexpected, duplicate, reference or partial input record')
        by[k]=r
    require(set(by)=={(gid,level) for gid in ids for level in levels},'Incomplete primary-input acquisition')
    for g in geometries:
        for level in levels:
            require(all(by[g['id'],level].get(k)==v for k,v in g.items()),'Input operator geometry differs from requested geometry')
    t=time.perf_counter()
    from timing_locked_model_adapter import geometry_features
    finalizer=module(root/'freeze_and_evaluate.py','timing_frozen_finalizer')
    finalizer.selection.configure_case(chain['lock']['case_family'])
    require(list(finalizer.selection.GEOMETRY_COLUMNS)==chain['lock']['geometry_columns'],'Frozen geometry feature schema changed')
    x=geometry_features(geometries,chain['family']);idx=np.arange(len(ids))
    matrices={level:np.asarray([by[gid,level]['C'] for gid in ids],dtype=float) for level in levels}
    n=3 if chain['family']=='2d' else 6
    for level,a in matrices.items():
        require(a.shape==(len(ids),n,n) and np.isfinite(a).all(),'Invalid input operator dimensions or values')
        require(np.all(np.linalg.eigvalsh((a+a.swapaxes(-1,-2))/2)>0),'Input operators must be SPD')
    models=joblib.load(model_file);primary=models[chain['lock']['primary_model']]
    timing['model_load_and_input_features_seconds']=time.perf_counter()-t
    t=time.perf_counter()
    correction=np.asarray(primary.predict(*finalizer.inputs(chain['lock']['primary_model'],matrices,x,idx)))
    require(correction.shape==(len(ids),n,n) and np.isfinite(correction).all(),'Frozen primary returned invalid predictions')
    require(np.all(np.linalg.eigvalsh((correction+correction.swapaxes(-1,-2))/2)>0),'Frozen primary returned a nonpositive operator')
    timing['primary_prediction_seconds']=time.perf_counter()-t
    t=time.perf_counter()
    features=finalizer.risk_features(chain['lock']['primary_model'],matrices,x,idx,correction)
    driver=chain['driver'];frozen=chain['frozen']
    expected_columns=list(finalizer.selection.GEOMETRY_COLUMNS)+[
        'log_discrepancy_frob','D_eigen_mean','D_eigen_rms','D_eigen_cubic_root_mean',
        'D_eigen_min','D_eigen_max','predicted_log_correction_frob',
        'correction_to_discrepancy_ratio','predicted_log_correction_spectral']
    require(chain['lock']['uq_development_oof']['feature_columns']==frozen['feature_columns'],'OOF/scorer feature schema changed')
    features=driver.feature_array(features,expected_columns,frozen['feature_columns'])
    require(features.shape[0]==len(ids),'Risk feature batch size changed')
    timing['fixed_risk_features_seconds']=time.perf_counter()-t
    t=time.perf_counter();scorer=joblib.load(chain['scorer_file'])
    scores=driver.positive_scores(scorer,features)
    timing['scorer_load_and_score_seconds']=time.perf_counter()-t
    t=time.perf_counter()
    accepted=np.stack([driver.sr.acceptance_mask(policy,scores) for policy in chain['calibrated']['policies']])
    timing['threshold_decisions_seconds']=time.perf_counter()-t
    timing['adapter_complete_seconds']=time.perf_counter()-started
    # JSON uses null plus an explicit mask for infinite rejection scores.
    score_values=[float(v) if np.isfinite(v) else None for v in scores]
    decision_payload=dict(ids=ids,tolerances=frozen['tolerances'],scores=score_values,
        nonfinite_scores=(~np.isfinite(scores)).tolist(),accepted=accepted.tolist(),needs_refinement=(~accepted).tolist(),
        correction_sha256=hashlib.sha256(np.asarray(correction,dtype='<f8').tobytes()).hexdigest(),
        input_records_sha256=hashlib.sha256(encode(records)).hexdigest(),
        geometry_sha256=hashlib.sha256(encode(geometries)).hexdigest(),
        primary_lock_sha256=sha(root/'locked_model_selection.json'),risk_freeze_sha256=sha(root/'risk_policy/risk_freeze.json'),
        calibrated_policies_sha256=sha(root/'risk_policy/calibration/calibrated_policies.json'))
    metadata=dict(policy_decisions=decision_payload,decision_sha256=hashlib.sha256(encode(decision_payload)).hexdigest(),
        phase_timings=timing,timing_unit='seconds',target=chain['target'],
        query_reference_labels_read=False,calibration_label_archives_read=False,development_label_archives_read=False,
        inference_scope='Primary prediction, fixed risk features, scorer and all four calibrated threshold decisions',
        numerical_risk_scope='Numerical-reference risk only; timing cohorts do not establish acceptance or OOD guarantees',
        policy_ranking_savings_inferred=False)
    return {'C':correction,'metadata':metadata}


def prepare(root,output,offline_evidence=None):
    """Generate dependency names/hashes for the V3 shell timing contract."""
    chain=verify_chain(root);output=Path(output).resolve();output.parent.mkdir(parents=True,exist_ok=True)
    require(not output.exists(),'Preserve the existing inference manifest')
    adapter=Path(__file__).resolve();helper=adapter.with_name('timing_locked_model_adapter_v3.py')
    basehelper=adapter.with_name('timing_locked_model_adapter.py')
    dependencies={**chain['paths'],str(adapter):sha(adapter),str(helper):sha(helper),str(basehelper):sha(basehelper)}
    cost_evidence={}
    if offline_evidence:
        supplied=json.loads(Path(offline_evidence).read_text())
        for name,item in supplied.items():
            require(name in ['data_generation','training_and_selection'],'Unknown offline cost category')
            required={'data_generation':{'development_inputs_and_full_reference','calibration_inputs_and_reference'},
                      'training_and_selection':{'model_selection','full_development_refit','oof_primary_predictions','risk_scorer_fit','threshold_calibration'}}[name]
            require(required<=set(item.get('covers',[])),'Offline policy evidence omits required phases for '+name)
            path=(Path(offline_evidence).resolve().parent/item['file']).resolve()
            require(sha(path)==item['sha256'],'Offline evidence hash changed')
            cost_evidence[name]={**item,'file':str(path)}
    content=dict(schema='complete-fem-inference-manifest-v1',models=[dict(
        name='frozen_primary_policy',workflow=chain['pair'],adapter=str(adapter),adapter_sha256=sha(adapter),
        model_file=str(chain['model_file']),model_file_sha256=sha(chain['model_file']),source_hashes=dependencies,
        config=dict(case_root=str(chain['root'])),offline_evidence=cost_evidence)],
        target=chain['target'],query_labels_read=False,
        offline_budget_scope='The existing OOF error scorer uses full reference operators; partial correction supervision alone does not establish an entirely three-RHS development budget.')
    with output.open('xb') as stream:stream.write(encode(content))
    Path(str(output)+'.sha256').write_text(sha(output)+'\n')
    return content


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--offline-evidence',type=Path)
    a=p.parse_args();prepare(a.root,a.output,a.offline_evidence)
    print(json.dumps(dict(manifest=str(a.output),solver_launched=False,query_labels_read=False)))
