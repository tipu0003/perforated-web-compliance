"""Bind completed, independently reviewed shell results for read-only figures.

Only metadata and byte hashes are read. No trained archive is required, no
prediction or fitting occurs, and incomplete or unreviewed results are refused.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json

FULL_LOCK_SHA256='b0835fe1d5dca29afed95cb979572d8ee520c265fc01151edcea79be52d27597'
PARTIAL_LOCK_SHA256='f9eaa59c140b3fed128b66a4b86ceabfc24868bb8bea4ada7350d737606b9a5e'
SCHEMA='final-shell-figure-input-v1'
PATHS={
 'full_predictions':'test_evaluation/predictions.npz',
 'full_metrics':'test_evaluation/metrics.csv',
 'full_geometry':'test_evaluation/geometry_errors.csv',
 'full_report':'test_evaluation/evaluation_report.json',
 'partial_predictions':'partial_test_evaluation/predictions.npz',
 'partial_geometry':'partial_test_evaluation/per_geometry_errors.csv',
 'partial_report':'partial_test_evaluation/evaluation_report.json',
 'block_errors':'partial_complement_evaluation/per_geometry_block_errors.csv',
 'block_report':'partial_complement_evaluation/report.json',
 'audit_errors':'q8_reference_audit_evaluation/direct_frozen_prediction_errors.csv',
 'audit_report':'q8_reference_audit_evaluation/report.json',
 'audit_plan':'confirmation_q8_reference_audit_plan_v2.json',
 'completion':'q8_confirmation_evaluations_complete_v1.json',
 'full_lock':'locked_model_selection.json',
 'partial_lock':'locked_partial_studies.json',
 'selection_summary':'development_models/selection_summary.json',
}
AUDIT_IDS=[f'shell_test_ID_{i:04d}' for i in range(0,128,8)]+[f'shell_test_OOD_{i:04d}' for i in range(0,64,8)]

def require(ok,message):
    if not ok:raise ValueError(message)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def relative(root,name):
    parts=str(name).replace('\\','/').split('/')
    require(parts and not any(p in ('','.','..') for p in parts) and ':' not in parts[0], 'Unsafe evidence-relative path: '+str(name))
    return Path(root).joinpath(*parts)
def sealed(path,checksum=None):
    path=Path(path);check=Path(checksum) if checksum else Path(str(path)+'.sha256')
    require(check.is_file() and check.read_text().strip()==sha(path),'Missing or changed seal: '+str(path))
    return read(path)
def same(mapping,key,value,message):
    require(mapping.get(key)==value,message)

def verify(root,review):
    root=Path(root).resolve();review=Path(review).resolve()
    paths={role:root/name for role,name in PATHS.items()}
    auditroot=root.parent/'quadratic_baseline/q8_reference_audit'
    paths.update(audit_records=auditroot/'records.json',audit_validation=auditroot/'confirmation_validation.json',full_review=review)
    require(all(p.is_file() and not p.is_symlink() for p in paths.values()),'Missing final result, lock, completion, audit acceptance or independent review file')
    hashes={role:sha(path) for role,path in paths.items()}
    require(hashes['full_lock']==FULL_LOCK_SHA256,'Unexpected full model lock; preserve the frozen study')
    require(hashes['partial_lock']==PARTIAL_LOCK_SHA256,'Unexpected partial model lock; preserve the frozen study')
    full=sealed(paths['full_lock'],root/'locked_model_selection.sha256')
    partial=sealed(paths['partial_lock'])
    require(full.get('case_family')=='shell3d' and full.get('reference_level')=='quadratic_reference','Wrong full study or numerical reference')
    require(full.get('primary_model')=='quadratic_coarse_mid__gram_equivariant','Frozen primary differs')
    require(full.get('calibration_used') is False and full.get('test_used') is False,'Full model selection used evaluation labels')
    require(partial.get('primary_lock_sha256')==hashes['full_lock'] and partial.get('reference_level')=='quadratic_reference','Partial/full lock linkage differs')
    require(partial.get('calibration_used') is False and partial.get('test_used') is False and partial.get('risk_policy')=='none','Partial label roles or risk scope changed')
    require(len(full.get('all_model_keys',[]))==39 and len(partial.get('routes',{}))==52,'Incomplete frozen model membership')
    completion=sealed(paths['completion'])
    require(completion.get('status')=='all_frozen_evaluations_complete','Final evaluations are not complete')
    require(completion.get('refitting_performed') is False and completion.get('solver_launches')==0,'Finalization changed models or launched new solves')
    output_hashes=completion.get('output_sha256',{})
    required_outputs={PATHS[k] for k in ('full_predictions','full_report','partial_predictions','partial_report','block_report','audit_report')}
    require(required_outputs<=set(output_hashes),'Completion marker omits required evaluated outputs')
    for name,expected in output_hashes.items():
        path=relative(root,name);require(path.is_file() and sha(path)==expected,'Completed output changed: '+name)
    full_report=read(paths['full_report']);partial_report=sealed(paths['partial_report'])
    block_report=sealed(paths['block_report']);audit_report=sealed(paths['audit_report'])
    same(full_report,'stage','test','Full output is not final test evaluation')
    same(full_report,'case_family','shell3d','Wrong full evaluation family')
    same(full_report,'reference_level','quadratic_reference','Wrong full evaluation reference')
    same(full_report,'lock_sha256',hashes['full_lock'],'Full evaluation uses another model lock')
    same(full_report,'count',192,'Full confirmation is incomplete')
    same(full_report,'split_counts',{'test_ID':128,'test_OOD':64},'Full confirmation populations differ')
    same(full_report,'reference_decision_sha256',full.get('reference_decision_sha256'),'Full numerical-reference decision differs')
    for obj in (partial_report,block_report):same(obj,'partial_lock_sha256',hashes['partial_lock'],'Partial diagnostics use another route lock')
    same(partial_report,'reference_level','quadratic_reference','Wrong partial numerical reference')
    same(partial_report,'predictions_sha256',hashes['partial_predictions'],'Partial prediction archive changed')
    same(partial_report,'test_data_sha256',full_report.get('data_sha256'),'Full and partial test data hashes differ')
    same(block_report,'saved_prediction_sha256',hashes['partial_predictions'],'Complement diagnostics use another prediction archive')
    require(len(partial_report.get('results',[]))==104 and len(block_report.get('results',[]))==104,'Incomplete partial summaries')
    plan=sealed(paths['audit_plan']);validation=sealed(paths['audit_validation']);sealed(paths['audit_records'])
    require(plan.get('schema_version')==2 and plan.get('stage')=='q8_reference_audit','Use the current sealed reference-audit plan')
    require(plan.get('selected_ids')==AUDIT_IDS and plan.get('split_counts')=={'test_ID':16,'test_OOD':8},'Audit identities or fixed index rule changed')
    require(plan.get('geometry_count')==plan.get('operator_count')==24 and plan.get('basis_loads_per_operator')==6,'Incomplete reference audit budget')
    require(plan.get('levels')==['quadratic_audit_reference'] and plan.get('audit_mesh_level')=='extra' and plan.get('audit_nominal_h')==.02,'Wrong finer audit reference')
    require(plan.get('guard',{}).get('primary_lock_sha256')==hashes['full_lock'] and plan.get('guard',{}).get('partial_lock_sha256')==hashes['partial_lock'],'Audit belongs to different frozen models')
    require(validation.get('status')=='accepted' and validation.get('stage')=='q8_reference_audit','Reference-audit solver evidence is not accepted')
    same(validation,'plan_sha256',hashes['audit_plan'],'Audit validation uses another plan')
    same(validation,'records_sha256',hashes['audit_records'],'Accepted audit records changed')
    same(validation,'operator_count',24,'Accepted reference audit is incomplete')
    require(bool(validation.get('evidence_sha256')),'Audit validation omits solver evidence hashes')
    same(audit_report,'audit_records_sha256',hashes['audit_records'],'Reference comparison uses another audit')
    same(audit_report,'selected_ids',AUDIT_IDS,'Reference comparison omits fixed audit identities')
    same(audit_report,'rows',24*(54+52),'Reference comparison omits frozen methods')
    expected_prediction_hashes={PATHS[k]:hashes[k] for k in ('full_predictions','partial_predictions')}
    stored_prediction_hashes=audit_report.get('prediction_sha256',{})
    normalized_prediction_hashes={str(k).replace('\\','/'):v for k,v in stored_prediction_hashes.items()}
    require(len(stored_prediction_hashes)==len(normalized_prediction_hashes) and normalized_prediction_hashes==expected_prediction_hashes,
            'Reference audit changed frozen predictions')
    independent=read(paths['full_review'])
    require(independent.get('complete_without_mismatch') is True and independent.get('issues')==[],'Independent confirmation review is missing or failed')
    require(independent.get('confirmation_geometries')==192 and independent.get('split_counts')=={'test_ID':128,'test_OOD':64},'Independent review populations differ')
    require(independent.get('full_model_count')==54 and independent.get('partial_model_count')==52,'Independent review model counts differ')
    review_hashes=independent.get('evidence_sha256',{})
    for role in ('full_lock','partial_lock','full_report','full_predictions','partial_report','partial_predictions','selection_summary'):
        same(review_hashes,PATHS[role],hashes[role],'Independent review does not bind current '+role)
    for name,expected in review_hashes.items():
        path=relative(root,name);require(path.is_file() and sha(path)==expected,'Independently reviewed evidence changed: '+name)
    selection=read(paths['selection_summary'])
    expected=set(selection.get('best_by_family',{}))|{x['name'] for x in selection.get('fixed',[])}
    require(set(full['all_model_keys'])<=expected and len(expected)==54,'Full comparison membership differs from development record')
    files={role:dict(path=str(p),sha256=hashes[role]) for role,p in sorted(paths.items())}
    return dict(schema=SCHEMA,prepared_utc=datetime.now(timezone.utc).isoformat(),status='ready_for_read_only_final_figures',
        files=files,reference_level='quadratic_reference',full_model_count=54,partial_model_count=52,
        population_counts={'test_ID':128,'test_OOD':64},audit_counts={'test_ID':16,'test_OOD':8},
        scientific_warnings=independent.get('scientific_warnings',[]),
        source_mutations=0,model_archives_loaded=0,models_fitted=0,solver_launches=0,
        acceptance_scope='Completed frozen outputs and independent numerical review, plus sealed accepted fixed reference-audit evidence. Raw solver logs remain on the workstation and are not rereviewed here.',
        numerical_scope='All errors are numerical-reference relative. The initial six-case adoption threshold is not imposed on the separate final 24-case audit.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True,type=Path);p.add_argument('--review',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    result=verify(a.root,a.review)
    require(not a.output.exists() and not Path(str(a.output)+'.sha256').exists(),'Preserve prior figure input manifest')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    with Path(str(a.output)+'.sha256').open('x') as f:f.write(sha(a.output)+'\n')
    print(json.dumps(dict(manifest=str(a.output),sha256=sha(a.output),roles=len(result['files']),status=result['status'])))
if __name__=='__main__':main()
