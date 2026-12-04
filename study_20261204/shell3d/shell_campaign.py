"""Guarded generation of independent shell calibration/test/reference labels."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import argparse,json,time,hashlib
from datetime import datetime,timezone
import numpy as np
import run_shell as fe

ROOT=Path(__file__).resolve().parent
LEDGER_SHA256='1007d9a44d90e2e08dff7287a0c3323e2425d11e0a1683fee024ca2496c15aba'
LEVELS=['coarse','mid','fine','extra']
GEOMETRY=['L','cx','ry','rx','cy','B','tw','tf','hole','eccentric']
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_ledger(root=ROOT):
    path=root/'designs_locked_v2.json'
    # The frozen generator records SHA-256 of UTF-8 text with LF newlines;
    # Windows writes CRLF bytes. Normalize only line endings, never JSON values.
    if hashlib.sha256(path.read_text(encoding='utf-8').encode('utf-8')).hexdigest()!=LEDGER_SHA256:
        raise RuntimeError('Authoritative geometry ledger text hash changed')
    obj=json.loads(path.read_text());rows=obj['designs']
    if obj['version']!=2 or len(rows)!=612 or len({r['id'] for r in rows})!=612:
        raise RuntimeError('Unexpected ledger version/count/duplicate IDs')
    counts={s:sum(r['split']==s for r in rows) for s in ['train','selection','calibration','test_ID','test_OOD']}
    if counts!=dict(train=256,selection=64,calibration=100,test_ID=128,test_OOD=64):raise RuntimeError(counts)
    return rows

def check_worker(folder):
    status=json.loads((folder/'status.json').read_text())
    log=(folder/'batch.out').read_text(errors='replace')
    if status['returncode']!=0 or status['requested']!=status['successful']:
        raise RuntimeError('Worker exit/count check failed: '+str(folder))
    if not status.get('errors') or any(int(x) for x in status['errors']):
        raise RuntimeError('Worker ANSYS error-count check failed: '+str(folder))
    if 'RUN COMPLETED' not in log or '*** ERROR ***' in log:
        raise RuntimeError('Worker completion/literal error-marker check failed: '+str(folder))
    if status.get('failed'):raise RuntimeError('Worker data failures: '+str(folder))
    return status

def validate_stage(root,stage,expected,levels):
    folder=root/stage
    report=json.loads((folder/'summary.json').read_text())
    statuses=[check_worker(p) for p in sorted(folder.glob('worker_*'))]
    if not statuses or len(statuses)!=report['workers']:raise RuntimeError('Missing worker status evidence')
    rows=json.loads((folder/'records.json').read_text())
    want={(g['id'],lev) for g in expected for lev in levels}
    have={(r['id'],r['level']) for r in rows}
    if have!=want or len(rows)!=len(want) or report['requested']!=len(want) or report['successful']!=len(want):
        raise RuntimeError('Campaign matrix identities/counts differ from frozen design plan')
    geometry={g['id']:g for g in expected}
    for r in rows:
        if any(r[k]!=geometry[r['id']][k] for k in GEOMETRY):raise RuntimeError('Geometry changed: '+r['id'])
        c=np.array(r['C'],float)
        if c.shape!=(6,6) or not np.isfinite(c).all() or np.linalg.eigvalsh((c+c.T)/2).min()<=0:
            raise RuntimeError('Invalid compliance: '+r['id'])
    return dict(records=len(rows),sha256=digest(folder/'records.json'),worker_count=len(statuses),warnings=[s['warnings'] for s in statuses])

def wait_development(root,seconds):
    deadline=time.monotonic()+seconds
    while not all((root/'development'/name).exists() for name in ['records.json','summary.json']):
        for path in (root/'development').glob('worker_*/status.json'):
            check_worker(path.parent)
        if time.monotonic()>deadline:raise TimeoutError('Development completion not observed before deadline')
        time.sleep(10)

def verify_model_lock(root,selected):
    path=root/'locked_model_selection.json'
    if not path.exists():raise RuntimeError('Final model selection must be locked before test labels are generated')
    lock=json.loads(path.read_text())
    if lock.get('case_family')!='shell3d' or lock.get('reference_level')!='extra':raise RuntimeError('Wrong model family/reference lock')
    if lock.get('test_used') is not False or lock.get('calibration_used') is not False:
        raise RuntimeError('Model fitting lock indicates evaluation-label use')
    if digest(root/lock['model_file'])!=lock['model_sha256']:raise RuntimeError('Locked model hash mismatch')
    for name,sha in lock['source_sha256'].items():
        if digest(root/name)!=sha:raise RuntimeError('Locked training source changed: '+name)
    if digest(root/'development'/'records.json')!=lock['development_data_sha256']:
        raise RuntimeError('Development data changed after final model lock')
    overlap={g['id'] for g in selected}&set(lock['refit_ids'])
    if overlap:raise RuntimeError('Evaluation/fitting identity overlap')
    return dict(path=path.name,sha256=digest(path),locked_utc=lock['locked_utc'],primary_model=lock['primary_model'])

def make_plan(stage,root=ROOT,workers=None):
    allrows=load_ledger(root)
    if stage=='calibration':selected=[g for g in allrows if g['split']=='calibration'];levels=LEVELS;maxworkers=4
    else:
        selected=[g for g in allrows if g['split'] in ['test_ID','test_OOD']];levels=LEVELS;maxworkers=4
        if stage=='reference_audit':
            selected=[g for g in selected if int(g['id'].split('_')[-1])%8==0]
            levels=['ultra'];maxworkers=2
            if len(selected)!=24:raise RuntimeError('Reference audit requires exactly 16 IID and 8 shifted cases')
    workers=maxworkers if workers is None else workers
    if not 1<=workers<=maxworkers:raise RuntimeError(f'Worker limit for {stage} is {maxworkers}')
    plan=dict(stage=stage,created_utc=datetime.now(timezone.utc).isoformat(),ledger_normalized_sha256=LEDGER_SHA256,ledger_file_sha256=digest(root/'designs_locked_v2.json'),
              geometry_count=len(selected),operator_count=len(selected)*len(levels),basis_solutions=6*len(selected)*len(levels),
              levels=levels,workers=workers,solver_cores_per_worker=2,selected_ids=[g['id'] for g in selected],
              split_counts={s:sum(g['split']==s for g in selected) for s in sorted({g['split'] for g in selected})},
              reference_index_rule=('index modulo 8 equals zero within each test split; fixed before labels' if stage=='reference_audit' else None),
              generator_sha256=digest(root/'run_shell.py'),driver_sha256=digest(root/'shell_campaign.py'))
    return plan,selected

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['calibration','test','reference_audit']);p.add_argument('--workers',type=int)
    p.add_argument('--wait-development',action='store_true');p.add_argument('--independent-calibration',action='store_true');p.add_argument('--wait-seconds',type=int,default=10800);p.add_argument('--plan-only',action='store_true');a=p.parse_args()
    plan,selected=make_plan(a.stage,workers=a.workers)
    if a.plan_only:print(json.dumps(plan,indent=2));return
    dest=ROOT/a.stage;planpath=ROOT/(a.stage+'_generation_plan.json')
    if dest.exists() or planpath.exists():raise RuntimeError('Refusing to overwrite or resume an existing stage; inspect it explicitly')
    if a.independent_calibration and (a.stage!='calibration' or a.wait_development):
        raise RuntimeError('Independent generation is available only for calibration without a development wait')
    if a.wait_development:
        if a.stage!='calibration':raise RuntimeError('Automatic waiting is allowed only for calibration generation')
        wait_development(ROOT,a.wait_seconds)
    ledger=load_ledger()
    development_designs=[g for g in ledger if g['split'] in ['train','selection']]
    development_complete=all((ROOT/'development'/name).exists() for name in ['records.json','summary.json'])
    if a.independent_calibration and not development_complete:
        plan['development_validation']=dict(status='pending; independent labels generated without fitting, evaluating or selecting models')
        plan['calibration_use_restriction']='Do not inspect model errors/predictions or use labels for fitting/selection; final acceptance requires clean development validation and frozen model'
    else:plan['development_validation']=validate_stage(ROOT,'development',development_designs,LEVELS)
    if a.stage!='calibration':plan['model_lock']=verify_model_lock(ROOT,selected)
    # Exclusive creation protects against two independently launched duplicate commands.
    with planpath.open('x') as stream:json.dump(plan,stream,indent=2)
    print('START '+json.dumps(plan),flush=True)
    fe.execute([(g,level) for g in selected for level in plan['levels']],a.stage,workers=plan['workers'],keep=False)
    result=validate_stage(ROOT,a.stage,selected,plan['levels'])
    result.update(stage=a.stage,completed_utc=datetime.now(timezone.utc).isoformat(),generation_plan_sha256=digest(planpath))
    # Solver validity can be recorded immediately; publication/evaluation readiness
    # remains pending until the separate development campaign passes its audit.
    (ROOT/(a.stage+'_solver_validation.json')).write_text(json.dumps(result,indent=2));print('SOLVER_VALIDATED '+json.dumps(result),flush=True)
    if a.independent_calibration:wait_development(ROOT,a.wait_seconds)
    result['development_validation']=validate_stage(ROOT,'development',development_designs,LEVELS)
    result['accepted_utc']=datetime.now(timezone.utc).isoformat()
    (ROOT/(a.stage+'_generation_validation.json')).write_text(json.dumps(result,indent=2));print('VALIDATED '+json.dumps(result),flush=True)

if __name__=='__main__':main()
