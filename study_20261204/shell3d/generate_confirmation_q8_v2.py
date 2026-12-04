"""Version 2 API-compatible P1 confirmation and unchanged fixed Q8-extra audit.

The adopted FE generators and legacy shell_campaign remain unchanged. Each
prepare/execute command is explicit; no solver launches during preparation.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
import argparse,importlib,inspect,json,sys,time
import numpy as np
from merge_q8_records import (digest,read,sealed,seal_new,require,verify_decision,verify_merged,
                              verify_workers,validate_records,P1_LEVELS,GEOMETRY)

STAGES=('p1_test','q8_reference_audit')
ORIGINAL_WRAPPER_SHA256='28f10edaf6218a4d6ac42c0712e9a62069468ced3e4f772af1ba63b80d9bf3c3'
ACTUAL_P1_SOURCE_SHA256='efdd84d941975a75de6fc46e9b97f68eeb488d0ee2602f7a2d4dc8018a97cfba'


def p1_contract(workers,cores,fe=None):
    require(1<=workers<=4 and cores==2,'The immutable P1 runner supports at most four workers and exactly two cores per worker')
    if fe is not None:
        require(digest(Path(fe.__file__))==ACTUAL_P1_SOURCE_SHA256,'Immutable P1 runner changed')
        signature=inspect.signature(fe.execute)
        require(tuple(signature.parameters)==('tasks','name','workers','keep'),'Unexpected P1 execute signature')
        signature.bind([], 'test', workers=workers, keep=False)


def predecessor_path(root,stage):return Path(root)/('confirmation_'+stage+'_plan.json')

def verify_predecessor(root,plan):
    path=predecessor_path(root,plan['stage']);old=sealed(path)
    require(digest(Path(root)/'generate_confirmation_q8.py')==ORIGINAL_WRAPPER_SHA256,'Preserved original confirmation wrapper changed')
    require(old['wrapper_sha256']==ORIGINAL_WRAPPER_SHA256,'Wrong predecessor wrapper')
    require(plan['supersedes_plan_sha256']==digest(path),'Preserved predecessor plan changed')
    require(plan['supersedes_plan_file']==path.name,'Unexpected predecessor plan name')
    for key in old:
        if key not in ('schema_version','prepared_utc','wrapper_sha256'):
            require(plan.get(key)==old[key],'Compatibility amendment changed planned field: '+key)
    return old


def stamp():return datetime.now(timezone.utc).isoformat()
def designs(root,stage):
    data=read(Path(root)/'designs_locked_v2.json');allrows=data['designs']
    require(data['version']==2 and len(allrows)==612 and len({g['id'] for g in allrows})==612,'Invalid design ledger')
    rows=[g for g in allrows if g['split'] in ('test_ID','test_OOD')]
    require(len(rows)==192,'Wrong confirmation count')
    if stage=='q8_reference_audit':rows=[g for g in rows if int(g['id'].rsplit('_',1)[-1])%8==0]
    counts={s:sum(g['split']==s for g in rows) for s in ('test_ID','test_OOD')}
    require(counts==({'test_ID':16,'test_OOD':8} if stage=='q8_reference_audit' else {'test_ID':128,'test_OOD':64}),'Fixed audit-index rule changed')
    # Duplicate geometries across data roles also violate independence, even if
    # their IDs differ. Coordinates are rounded only for this equality guard.
    def token(g):return tuple(round(float(g[k]),12) for k in GEOMETRY)
    previous={token(g) for g in allrows if g['split'] in ('train','selection','calibration')}
    require(not any(token(g) in previous for g in rows),'Confirmation geometry duplicates a development/calibration geometry')
    return rows

def guards(root,selected):
    root=Path(root);decision,_=verify_decision(root)
    verify_merged(root,'development');verify_merged(root,'calibration')
    import calibrate_and_evaluate_policy as risk
    import freeze_partial_studies as partial
    lock,frozen=risk.verify_risk_freeze(root);cal=risk.verify_calibration(root,frozen);plock=partial.verify_lock(root)
    require(lock['reference_level']=='quadratic_reference','Wrong full-data reference')
    require(set(plock['refit_ids'])==set(lock['refit_ids']),'Full and restricted-label refit identities differ')
    require(not {g['id'] for g in selected}&(set(lock['refit_ids'])|set(cal['calibration_ids'])),'Confirmation identity overlaps development/calibration')
    ledger={g['id']:g for g in read(root/'designs_locked_v2.json')['designs']}
    p1={}
    for stage in ('development','calibration'):
        path=root/stage/'records_p1.json';validate_records(read(path),P1_LEVELS,stage,ledger)
        statuses=verify_workers(root/stage)
        require(sum(s['successful'] for _,s in statuses)==len(read(path)),'P1 archived matrix/solver count mismatch')
        p1[stage]=digest(path)
    return dict(reference_decision_sha256=digest(decision),primary_lock_sha256=digest(root/'locked_model_selection.json'),
        primary_model_sha256=lock['model_sha256'],partial_lock_sha256=digest(root/'locked_partial_studies.json'),
        partial_model_sha256=plock['model_sha256'],risk_freeze_sha256=digest(root/'risk_policy'/'risk_freeze.json'),
        calibration_sha256=digest(root/'risk_policy'/'calibration'/'calibrated_policies.json'),
        archived_p1_sha256=p1,development_data_sha256=lock['development_data_sha256'])

def destination(root,stage):
    return Path(root)/'test' if stage=='p1_test' else Path(root).parent/'quadratic_baseline'/'q8_reference_audit'

def plan_path(root,stage):return Path(root)/('confirmation_'+stage+'_plan_v2.json')

def prepare(root,stage,workers,cores,gate,other_reserved):
    root=Path(root).resolve();require(stage in STAGES,'Unknown confirmation stage')
    require(1<=workers<=(2 if stage=='q8_reference_audit' else 8) and cores in (1,2) and workers*cores<=8,'Invalid confirmation core budget')
    require(0<=other_reserved<=20-workers*cores,'Invalid external core reservation')
    if stage=='p1_test':p1_contract(workers,cores)
    selected=designs(root,stage);guard=guards(root,selected)
    dest=destination(root,stage);require(not dest.exists(),'Refuse an existing confirmation destination')
    require(Path(gate).resolve().is_relative_to(root.parent),'Capacity gate must belong to the research project')
    plan=dict(schema_version=2,stage=stage,prepared_utc=stamp(),case_family='shell3d',reference_level='quadratic_reference',
        selected_ids=[g['id'] for g in selected],split_counts={s:sum(g['split']==s for g in selected) for s in ('test_ID','test_OOD')},
        levels=['coarse','mid','fine','extra'] if stage=='p1_test' else ['quadratic_audit_reference'],
        audit_mesh_level='extra' if stage=='q8_reference_audit' else None,audit_nominal_h=.02 if stage=='q8_reference_audit' else None,
        geometry_count=len(selected),operator_count=len(selected)*(4 if stage=='p1_test' else 1),basis_loads_per_operator=6,
        reference_index_rule='Index modulo eight equals zero separately within each frozen test split; same 16 IID and eight shifted IDs as the original shell protocol.',
        workers=workers,cores_per_worker=cores,campaign_reserved_cores=workers*cores,other_reserved_cores=other_reserved,total_core_limit=20,
        gate=str(Path(gate).resolve()),destination=str(dest),ledger_sha256=digest(root/'designs_locked_v2.json'),
        wrapper_sha256=digest(Path(__file__)),legacy_protocol_sha256=digest(root/'shell_campaign.py'),guard=guard,
        note='Reference audit evaluates unchanged frozen predictions against a finer numerical Q8 reference; it does not estimate exact continuum error or alter model selection.')
    prior=predecessor_path(root,stage)
    plan.update(supersedes_plan_file=prior.name,supersedes_plan_sha256=digest(prior),
        compatibility_amendment='Only the P1 execute API binding changes; the immutable runner fixes two cores per worker. All original planned scientific and resource fields remain identical.',
        actual_p1_source_sha256=ACTUAL_P1_SOURCE_SHA256)
    verify_predecessor(root,plan)
    seal_new(plan_path(root,stage),plan);return plan

def verify_plan(root,path):
    root=Path(root).resolve();plan=sealed(path);selected=designs(root,plan['stage'])
    require(plan['schema_version']==2 and plan['actual_p1_source_sha256']==ACTUAL_P1_SOURCE_SHA256,'Wrong compatibility amendment')
    verify_predecessor(root,plan)
    if plan['stage']=='p1_test':p1_contract(plan['workers'],plan['cores_per_worker'])
    require(plan['selected_ids']==[g['id'] for g in selected],'Prescribed confirmation IDs changed')
    require(plan['ledger_sha256']==digest(root/'designs_locked_v2.json'),'Geometry ledger changed after confirmation planning')
    require(plan['wrapper_sha256']==digest(Path(__file__)),'Confirmation driver changed after planning')
    require(plan['legacy_protocol_sha256']==digest(root/'shell_campaign.py'),'Original audit-index protocol changed')
    require(plan['guard']==guards(root,selected),'Model/scorer/policy/partial study changed after planning')
    require(Path(plan['destination']).resolve()==destination(root,plan['stage']).resolve(),'Confirmation destination changed')
    return plan,selected

def fe_modules(root):
    root=Path(root).resolve();qroot=root.parent/'quadratic_baseline'
    for path in (root,qroot):
        if str(path) not in sys.path:sys.path.insert(0,str(path))
    fe=importlib.import_module('run_shell');q8=importlib.import_module('quadratic_campaign_v2');qb=importlib.import_module('quadratic_baseline')
    require(Path(fe.__file__).resolve()==root/'run_shell.py','Imported another shell generator')
    require(Path(q8.__file__).resolve()==qroot/'quadratic_campaign_v2.py','Imported another Q8 driver')
    return fe,q8,qb

def execute(root,path):
    root=Path(root).resolve();plan,selected=verify_plan(root,path);dest=Path(plan['destination'])
    require(not dest.exists(),'Refuse overwrite/resume of existing confirmation outputs')
    fe,q8,qb=fe_modules(root);workers=plan['workers'];cores=plan['cores_per_worker']
    if plan['stage']=='p1_test':p1_contract(workers,cores,fe)
    # Parent reserves this whole campaign budget during input preparation; the
    # live process guard is repeated before every Q8 solver launch.
    check=lambda:q8.admission(plan['gate'],workers,cores,20,plan['other_reserved_cores'],False,exclude_dest=dest)
    admission=check();start=time.perf_counter()
    if plan['stage']=='p1_test':
        fe.execute([(g,lev) for g in selected for lev in ('coarse','mid','fine','extra')],'test',workers=workers,keep=False)
        rows=read(dest/'records.json');ledger={g['id']:g for g in read(root/'designs_locked_v2.json')['designs']}
        validate_records(rows,P1_LEVELS,'test',ledger)
    else:
        dest.mkdir();src2,src3=qb.sources();groups=[selected[i::workers] for i in range(workers)]
        def worker(arg):
            i,gs=arg;folder=dest/f'worker_{i:02d}'
            qb.run([('3d',g,'extra') for g in gs],folder,src2,src3,cores_per_worker=cores,keep_mesh=False,before_solver=check)
            ans=[]
            for r in read(folder/'records.json'):
                source=folder/(r['tag']+'.inp')
                require(digest_normalized(source)==r['input_sha256'],'Q8 audit APDL hash mismatch')
                ans.append(dict(**{k:v for k,v in r.items() if k!='level'},mesh_level='extra',level='quadratic_audit_reference',element='SHELL281',source_file=str(source.relative_to(dest))))
            return ans
        with ThreadPoolExecutor(max_workers=workers) as pool:rows=sum(pool.map(worker,enumerate(groups)),[])
        validate_audit(rows,selected)
        seal_new(dest/'records.json',rows)
    statuses=verify_workers(dest);require(sum(s['successful'] for _,s in statuses)==plan['operator_count'],'Confirmation worker count mismatch')
    verify_plan(root,path)
    report=dict(stage=plan['stage'],completed_utc=stamp(),records_sha256=digest(dest/'records.json'),
        plan_sha256=digest(path),guard=plan['guard'],operator_count=len(rows),wall_seconds=time.perf_counter()-start,
        workers=workers,cores_per_worker=cores,admission=admission,status='accepted',
        evidence_sha256={str(p.relative_to(dest)):digest(p) for status,_ in statuses for p in (status,status.parent/'batch.out')})
    seal_new(dest/'confirmation_validation.json',report)
    (dest/'confirmation_complete.flag').write_text(stamp()+'\n')
    return report

def digest_normalized(path):
    import hashlib
    return hashlib.sha256(Path(path).read_text().encode()).hexdigest()

def validate_audit(rows,selected):
    byid={g['id']:g for g in selected};seen=set()
    for r in rows:
        require(r['id'] in byid and r['id'] not in seen,'Wrong or duplicate Q8 audit identity');seen.add(r['id'])
        require(r['level']=='quadratic_audit_reference' and r['mesh_level']=='extra' and r['element']=='SHELL281','Wrong audit element/level')
        require(all(r[k]==byid[r['id']][k] for k in GEOMETRY),'Audit geometry differs from ledger')
        c=np.asarray(r['C']);require(c.shape==(6,6) and np.isfinite(c).all(),'Invalid Q8 audit matrix')
        require(np.linalg.norm(c-c.T)/np.linalg.norm(c)<1e-9,'Audit matrix is nonreciprocal');np.linalg.cholesky(c)
    require(seen==set(byid),'Incomplete Q8 audit')

def evaluate_audit(root):
    """Read saved frozen predictions; never call fit or predict for the audit."""
    from equivariant_models import relative_energy_error
    from port_transfer_experiment import save_csv
    root=Path(root);path=plan_path(root,'q8_reference_audit');plan,selected=verify_plan(root,path);dest=destination(root,'q8_reference_audit')
    validation=sealed(dest/'confirmation_validation.json');require(validation['records_sha256']==digest(dest/'records.json'),'Audit data changed')
    for name,sha in validation['evidence_sha256'].items():require(digest(dest/name)==sha,'Audit solver evidence changed')
    rows=sealed(dest/'records.json');validate_audit(rows,selected);byid={r['id']:r for r in rows};errors=[];sources={}
    for folder in ('test_evaluation','partial_test_evaluation'):
        predpath=root/folder/'predictions.npz';require(predpath.exists(),'Complete frozen prediction evaluation before reference audit comparison')
        sources[str(predpath.relative_to(root))]=digest(predpath)
        with np.load(predpath,allow_pickle=False) as data:
            ids=data['ids'].astype(str);indices=[int(np.flatnonzero(ids==g['id'])[0]) for g in selected]
            audit=np.asarray([byid[g['id']]['C'] for g in selected]);target=data['reference'][indices]
            eta=relative_energy_error(target,audit)
            for name in data.files:
                if name in ('ids','splits','reference','geometry'):continue
                value=data[name]
                if value.shape!=(len(ids),6,6):continue
                pred=value[indices];valid=np.isfinite(pred).all(axis=(1,2))
                eps=np.full(len(indices),np.nan);actual=eps.copy()
                if valid.any():
                    eps[valid]=relative_energy_error(pred[valid],target[valid]);actual[valid]=relative_energy_error(pred[valid],audit[valid])
                bound=eps*(1+eta)+eta
                require(np.all(actual[valid]<=bound[valid]+2e-9),'Numerical-reference triangle bound failed')
                for j,g in enumerate(selected):errors.append(dict(study=folder,name=name,id=g['id'],split=g['split'],
                    prediction_finite=bool(valid[j]),error_to_q8_fine=float(eps[j]),q8_fine_to_extra=float(eta[j]),error_to_q8_extra=float(actual[j]),reference_change_bound=float(bound[j])))
    out=root/'q8_reference_audit_evaluation';require(not out.exists(),'Preserve prior reference-audit evaluation');out.mkdir()
    save_csv(out/'direct_frozen_prediction_errors.csv',errors)
    report=dict(evaluated_utc=stamp(),audit_records_sha256=digest(dest/'records.json'),prediction_sha256=sources,
        selected_ids=plan['selected_ids'],index_rule=plan['reference_index_rule'],rows=len(errors),
        interpretation='Prescribed finite-reference audit of unchanged predictions; no continuum or population-wide bound is claimed.')
    seal_new(out/'report.json',report);return report

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['prepare','execute','verify','evaluate-audit']);ap.add_argument('--stage',choices=STAGES,default='p1_test')
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--cores',type=int,choices=[1,2],default=2)
    ap.add_argument('--gate',type=Path);ap.add_argument('--other-reserved-cores',type=int,default=0);a=ap.parse_args()
    if a.command=='prepare':
        require(a.gate is not None,'Provide an explicit capacity gate');result=prepare(a.root,a.stage,a.workers,a.cores,a.gate,a.other_reserved_cores)
    elif a.command=='execute':result=execute(a.root,plan_path(a.root,a.stage))
    elif a.command=='verify':result=verify_plan(a.root,plan_path(a.root,a.stage))[0]
    else:result=evaluate_audit(a.root)
    print(json.dumps(result,indent=2,default=str))
