"""Sealed Q8 datasets; the already-running reference audit remains untouched.

No solver runs by default. Prepare a sealed plan, inspect it, then run it in a
separate invocation. The shell reference decision must precede every dataset;
test generation also requires the frozen model, scorer and calibrated policy.
"""
import os
for _key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[_key] = '1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse, hashlib, importlib.util, json, multiprocessing, sys, time
from datetime import datetime, timezone
import numpy as np
import quadratic_baseline as qb
import quadratic_campaign as audit

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent if ROOT.name == 'quadratic_baseline' else ROOT
LEVELS = {'coarse':'quadratic_coarse', 'mid':'quadratic_mid', 'fine':'quadratic_reference'}

def require(condition, message):
    if not condition: raise RuntimeError(message)

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def text_sha(path): return hashlib.sha256(Path(path).read_text().encode()).hexdigest()
def read(path): return json.loads(Path(path).read_text())
def stamp(): return datetime.now(timezone.utc).isoformat()

def write_new(path, value):
    path = Path(path)
    require(not path.exists() and not path.with_suffix(path.suffix+'.sha256').exists(), 'Preserve prior sealed file: '+str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2)+'\n')
    path.with_suffix(path.suffix+'.sha256').write_text(sha(path)+'\n')

def sealed(path):
    path = Path(path); side = path.with_suffix(path.suffix+'.sha256')
    require(side.exists() and side.read_text().strip() == sha(path), 'Missing or changed seal: '+str(path))
    return read(path)

def source_files():
    p2 = BASE/'continuum2d'/'continuum_fem.py'
    if not p2.exists(): p2 = BASE/'continuum_fem.py'
    return [Path(__file__), ROOT/'quadratic_campaign.py', ROOT/'quadratic_baseline.py',
            ROOT/'quadratic_baseline_report.py', p2, BASE/'shell3d'/'run_shell.py']

def source_hashes():
    return {str(p.resolve().relative_to(BASE.resolve())):sha(p) for p in source_files()}

def verify_sources(expected):
    require(expected == source_hashes(), 'Q8 generator or underlying FE source changed after plan/decision')

def ledger(family):
    path = BASE/family/('designs_locked_v2.json' if family=='shell3d' else 'campaign_designs_v2.json')
    side = path.with_suffix('.sha256')
    require(side.exists() and side.read_text().split()[0] == text_sha(path), 'Geometry ledger checksum mismatch')
    data = read(path); rows = data['designs'] if isinstance(data,dict) else data
    require(len({g['id'] for g in rows}) == len(rows), 'Duplicate geometry identity')
    # Equality of coordinates is checked independently of the split/ID labels.
    coords = [json.dumps({k:v for k,v in g.items() if k not in ['id','split']}, sort_keys=True) for g in rows]
    require(len(set(coords)) == len(coords), 'Duplicate geometry coordinates across splits')
    counts = {s:sum(g['split']==s for g in rows) for s in set(g['split'] for g in rows)}
    expected = ({'train':256,'selection':64,'calibration':100,'test_ID':128,'test_OOD':64} if family=='shell3d'
                else {'fit':256,'selection':64,'calibration':100,'test_ID':128,'test_shift':64})
    require(counts == expected, 'Unexpected geometry partition')
    if family=='shell3d':
        require(text_sha(path)==read(ROOT/'quadratic_audit_designs_locked.json')['ledger_sha256'], 'Shell geometry audit lock changed')
    return path, rows

def verify_audit(path):
    """Recompute the numerical gate from the archived operators and fixed plan."""
    path=Path(path); plan=read(path/'plan.json'); rows=read(path/'records.json')
    require((path/'complete.flag').exists(), 'Reference audit is incomplete')
    require(plan==read(ROOT/'quadratic_audit_plan.json'), 'Executed audit plan differs from the original frozen plan')
    require(plan['threshold_pct']==.025 and len(plan['tasks'])==18, 'Audit gate or task count differs')
    require(plan['design_lock_sha256']==text_sha(ROOT/'quadratic_audit_designs_locked.json'), 'Geometry audit lock differs')
    require(len(rows)==18 and len({(r['id'],r['level']) for r in rows})==18, 'Audit operators missing or duplicated')
    summary=read(path/'summary.json')
    require(summary['total']==18 and summary['new']==14 and summary['reused']==4, 'Audit provenance differs')
    for status in summary['worker_status']:
        require(status['solver_ok'] and status['returncode']==0 and status['literal_error_markers']==0,
                'Audit solver failure')
        require(status['errors'] and not any(map(int,status['errors'])), 'Audit ANSYS error')
        require(status['warnings'] and not any(map(int,status['warnings'])), 'Audit warning needs explicit resolution')
    bykey={(r['id'],r['level']):r for r in rows}; results=[]
    for gid in dict.fromkeys(t['geometry']['id'] for t in plan['tasks']):
        for level in ['mid','fine','extra']:
            record=bykey[gid,level]
            task=next(t for t in plan['tasks'] if t['geometry']['id']==gid and t['level']==level)
            require(record['input_sha256']==task['input_sha256'], 'Archived APDL hash differs from frozen audit plan')
            require(all(record[k]==v for k,v in task['geometry'].items()), 'Audit geometry differs')
            files=([ROOT/record['reused_from']] if record.get('reused_from')
                   else list(path.glob('worker_*/'+task['tag']+'.inp')))
            require(len(files)==1 and text_sha(files[0])==task['input_sha256'], 'Archived normalized APDL text differs or is missing')
        error=audit.metrics(bykey[gid,'fine']['C'], bykey[gid,'extra']['C'])['worst_energy_pct']
        results.append({'id':gid,'fine_to_extra_worst_energy_pct':error})
    require(len(results)==6 and max(r['fine_to_extra_worst_energy_pct'] for r in results)<=.025,
            'Prespecified Q8 reference-quality gate did not pass')
    report=read(path/'audit_report.json')
    require(report['passed'] and abs(report['max_fine_to_extra_energy_pct']-max(r['fine_to_extra_worst_energy_pct'] for r in results))<1e-12,
            'Stored audit report does not match recomputation')
    return results

def adopt_reference(audit_path, decision_path, reason):
    """Root invokes only after inspecting the six-case audit; never automatic."""
    require(len(reason.strip())>=30, 'Record the concrete reference-quality reason')
    results=verify_audit(audit_path)
    require(not (BASE/'shell3d'/'locked_model_selection.json').exists(), 'Do not change a frozen shell reference')
    previous_selection=list((BASE/'shell3d').glob('development_models*/oracle_summary.json'))
    previous_selection+=list((BASE/'shell3d').glob('development_models*/selection_summary.json'))
    require(not previous_selection, 'Do not change the shell target after model-selection output exists')
    require(not (BASE/'shell3d'/'test').exists() and not (ROOT/'q8_test').exists(),
            'Do not change reference after any final-test generation has started')
    ledger_path,_=ledger('shell3d')
    data=dict(schema_version=2,decided_utc=stamp(),case_family='shell3d',reference_level='quadratic_reference',
        element='SHELL281',mesh_level='fine',nominal_h=.04,reason=reason,threshold_pct=.025,
        scope='Six fixed mesh-convergence checks, not a population-wide or exact-solution guarantee.',
        audit_path=str(Path(audit_path).resolve().relative_to(BASE.resolve())),
        audit_hashes={n:sha(Path(audit_path)/n) for n in ['plan.json','records.json','summary.json','audit_report.json']},
        audit_results=results,ledger_sha256=sha(ledger_path),source_sha256=source_hashes(),
        model_data_input_hashes=dict(geometry_ledger=sha(ledger_path),audit_records=sha(Path(audit_path)/'records.json'),
            generator_sources=source_hashes()),
        model_selection_started=False,test_labels_used=False,
        richardson_scope='Finite-h P1 Richardson factors do not extrapolate to this Q8 target; retain continuum-form extrapolation or an explicitly labelled P1 target.')
    write_new(decision_path,data);return data

def verify_decision(path):
    decision=sealed(path)
    require(decision['case_family']=='shell3d' and decision['reference_level']=='quadratic_reference', 'Wrong reference decision')
    require(decision['model_selection_started'] is False and decision['test_labels_used'] is False, 'Reference was not decided before model selection')
    verify_sources(decision['source_sha256'])
    ap=BASE/decision['audit_path']
    for name,digest in decision['audit_hashes'].items():require(sha(ap/name)==digest, 'Reference audit artifact changed')
    verify_audit(ap)
    ledger_path,_=ledger('shell3d');require(sha(ledger_path)==decision['ledger_sha256'], 'Reference ledger changed')
    return decision

def test_guard(family, selected, decision_path=None):
    root=BASE/family; lockpath=root/'locked_model_selection.json'
    require(lockpath.exists(), 'Freeze the model before any Q8 test labels are generated')
    # Import the exact risk verifier beside this family's frozen model. It checks
    # model, model sources, scorer, risk implementation, library versions and all
    # calibration artifacts without inspecting final test errors.
    driver=root/'calibrate_and_evaluate_policy.py'
    require(driver.exists(), 'Missing frozen risk-policy verifier')
    sys.path.insert(0,str(root))
    try:
        spec=importlib.util.spec_from_file_location('q8_guard_'+family,driver)
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        lock,frozen=mod.verify_risk_freeze(root);cal=mod.verify_calibration(root,frozen)
    finally:sys.path.pop(0)
    target='quadratic_reference' if family=='shell3d' else 'refined_reference'
    require(lock['case_family']==family and lock['reference_level']==target, 'Wrong model family/reference')
    require(sha(root/'development'/'records.json')==lock['development_data_sha256'], 'Development labels changed after freezing')
    ids={g['id'] for g in selected}
    require(not ids & (set(lock['refit_ids'])|set(cal['calibration_ids'])), 'Evaluation identities overlap development/calibration')
    if family=='shell3d':verify_decision(decision_path)
    return dict(model_lock_sha256=sha(lockpath),model_sha256=lock['model_sha256'],
        risk_freeze_sha256=sha(root/'risk_policy'/'risk_freeze.json'),
        calibrated_policy_sha256=sha(root/'risk_policy'/'calibration'/'calibrated_policies.json'),
        development_data_sha256=lock['development_data_sha256'],reference_level=target)

def prepare_plan(family,stage,levels,decision_path):
    require(len(levels)==len(set(levels)) and levels and set(levels)<=set(LEVELS), 'Invalid or duplicate Q8 mesh levels')
    if family=='shell3d':verify_decision(decision_path)
    else:
        require(stage=='test' and levels==['coarse','mid'], '2D extension is fixed to classical coarse/mid test comparators')
    ledger_path,allrows=ledger(family)
    splits={'development':['train','fit','selection'],'calibration':['calibration'],'test':['test_ID','test_OOD','test_shift']}[stage]
    gs=[g for g in allrows if g['split'] in splits]
    require(len(gs)=={'development':320,'calibration':100,'test':192}[stage], 'Wrong stage count')
    guard=test_guard(family,gs,decision_path) if stage=='test' else None
    kind='3d' if family=='shell3d' else '2d'
    return dict(schema_version=2,prepared_utc=stamp(),family=family,stage=stage,levels=levels,
        ledger_path=str(ledger_path.relative_to(BASE)),ledger_sha256=sha(ledger_path),
        source_sha256=source_hashes(),reference_decision_path=str(Path(decision_path).resolve().relative_to(BASE.resolve())) if family=='shell3d' else None,
        reference_decision_sha256=sha(decision_path) if family=='shell3d' else None,
        geometry_count=len(gs),operators=len(gs)*len(levels),basis_solves=(6 if kind=='3d' else 3)*len(gs)*len(levels),
        test_guard=guard, level_names=LEVELS,
        tasks=[dict(kind=kind,geometry=g,mesh_level=l,output_level=LEVELS[l],tag=kind+'_'+g['id']+'_'+l) for g in gs for l in levels],
        note='Classical Q8 labels do not modify frozen 2D models or its refined_reference target.' if family=='continuum2d'
             else 'SHELL281 Q8 reference and explicit classical Q8 comparators; retain all prior P1 data.')

def verify_plan(path):
    plan=sealed(path);verify_sources(plan['source_sha256'])
    require(sha(BASE/plan['ledger_path'])==plan['ledger_sha256'], 'Dataset ledger changed after plan')
    _,allrows=ledger(plan['family']);byid={g['id']:g for g in allrows}
    tasks=plan['tasks'];require(len(tasks)==plan['operators'] and len({t['tag'] for t in tasks})==len(tasks), 'Plan count or duplicate task')
    for task in tasks:
        require(task['geometry']==byid[task['geometry']['id']], 'Planned coordinates differ from ledger')
        require(task['output_level']==LEVELS[task['mesh_level']], 'Output label changed')
    dp=BASE/plan['reference_decision_path'] if plan['reference_decision_path'] else None
    if dp:
        require(sha(dp)==plan['reference_decision_sha256'], 'Reference decision changed after planning');verify_decision(dp)
    if plan['stage']=='test':
        gs=list({t['geometry']['id']:t['geometry'] for t in tasks}.values())
        require(test_guard(plan['family'],gs,dp)==plan['test_guard'], 'Model/scorer/policy changed after test plan')
    return plan

def admission(gate,workers,cores,total_limit,other_reserved,watch,exclude_dest=None):
    require(1<=workers<=8 and cores in [1,2] and workers*cores<=8, 'Dataset budget is at most eight solver cores')
    require(1<=total_limit<=20 and other_reserved>=0, 'Invalid workstation core budget')
    while True:
        state=audit.process_groups(project=BASE)
        other=[g for g in state['groups'] if exclude_dest is None or not Path(g['cwd']).resolve().is_relative_to(Path(exclude_dest).resolve())]
        used=sum(g['cores'] for g in other)
        ready=Path(gate).exists() and not state['issues'] and used+other_reserved+workers*cores<=total_limit
        report=dict(ready=ready,gate_exists=Path(gate).exists(),other_solver_cores=used,
                    other_reserved_cores=other_reserved,campaign_reserved_cores=workers*cores,
                    total_core_limit=total_limit,observed=state)
        if ready:return report
        if not watch:raise RuntimeError('No capacity; no solver started: '+json.dumps(report))
        print('WAIT_CAPACITY',json.dumps(report),flush=True);time.sleep(20)

def worker(payload):
    """Top-level callable supports Windows spawn and parallel mesh construction."""
    plan_path,dest,index,tasks,workers,cores,gate,limit,other=payload
    verify_plan(plan_path)
    folder=Path(dest)/f'worker_{index:02d}';src2,src3=qb.sources()
    def check_before_solver():
        verify_plan(plan_path)
        admission(gate,workers,cores,limit,other,True,exclude_dest=dest)
    qb.run([(t['kind'],t['geometry'],t['mesh_level']) for t in tasks],folder,src2,src3,
           cores_per_worker=cores,keep_mesh=False,before_solver=check_before_solver)
    status=read(folder/'status.json')
    require(status['solver_ok'] and status['literal_error_markers']==0, 'Unaccepted worker output')
    require(status['warnings'] and not any(map(int,status['warnings'])), 'ANSYS warning needs review before dataset acceptance')
    rows=read(folder/'records.json')
    for row in rows:
        require(text_sha(folder/(row['tag']+'.inp'))==row['input_sha256'], 'APDL changed after solving')
        row['mesh_level']=row['level'];row['level']=LEVELS[row['mesh_level']]
        row['element']='SHELL281' if row['kind']=='3d' else 'PLANE183'
        row['source_file']=str((folder/(row['tag']+'.inp')).relative_to(Path(dest)))
    return rows,status

def execute(plan_path,dest,workers,cores,gate,total_limit=20,other_reserved=0,watch=False):
    plan=verify_plan(plan_path);dest=Path(dest)
    require(not dest.exists(), 'Preserve existing dataset directory: '+str(dest))
    state=admission(gate,workers,cores,total_limit,other_reserved,watch)
    dest.mkdir(parents=True);write_new(dest/'execution_plan.json',plan)
    write_new(dest/'admission.json',state)
    chunks=[[] for _ in range(workers)];load=np.zeros(workers);groups={}
    for t in plan['tasks']:groups.setdefault(t['geometry']['id'],[]).append(t)
    for group in sorted(groups.values(),key=lambda g:(-g[0]['geometry']['L'],g[0]['geometry']['id'])):
        i=int(np.argmin(load));chunks[i]+=group
        load[i]+=sum(t['geometry']['L']*{'coarse':1,'mid':4,'fine':16}[t['mesh_level']] for t in group)
    payloads=[(str(Path(plan_path).resolve()),str(dest.resolve()),i,c,workers,cores,str(Path(gate).resolve()),total_limit,other_reserved)
              for i,c in enumerate(chunks) if c]
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        output=list(pool.map(worker,payloads))
    verify_plan(plan_path)
    rows=sum([r for r,s in output],[])
    require(len(rows)==plan['operators'] and len({(r['id'],r['level']) for r in rows})==len(rows), 'Dataset incomplete or duplicated')
    write_new(dest/'records.json',rows)
    summary=dict(family=plan['family'],stage=plan['stage'],operators=len(rows),basis_solves=plan['basis_solves'],
        workers=workers,cores_per_worker=cores,elapsed_seconds=time.perf_counter()-start,
        plan_sha256=sha(plan_path),record_sha256=sha(dest/'records.json'),worker_status=[s for r,s in output],
        timing_scope='Campaign elapsed time under the recorded workstation load, not an idle matched speedup benchmark.')
    write_new(dest/'summary.json',summary);(dest/'complete.flag').write_text('All requested Q8 operators passed acceptance.\n')
    print(json.dumps(summary),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['adopt-reference','prepare','run'])
    p.add_argument('--family',choices=['shell3d','continuum2d'],default='shell3d')
    p.add_argument('--stage',choices=['development','calibration','test'])
    p.add_argument('--levels',nargs='+',default=['coarse','mid','fine'])
    p.add_argument('--decision',type=Path,default=ROOT/'target_decision.json')
    p.add_argument('--audit',type=Path,default=ROOT/'audit_reference');p.add_argument('--reason')
    p.add_argument('--plan',type=Path);p.add_argument('--dest',type=Path)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--cores',type=int,choices=[1,2],default=2)
    p.add_argument('--gate',type=Path,default=BASE/'continuum2d'/'confirmation_complete.flag')
    p.add_argument('--total-core-limit',type=int,default=20);p.add_argument('--other-reserved-cores',type=int,default=0)
    p.add_argument('--watch',action='store_true');a=p.parse_args()
    if a.action=='adopt-reference':
        require(a.reason is not None,'--reason is required');print(json.dumps(adopt_reference(a.audit,a.decision,a.reason),indent=2));return
    require(a.plan is not None,'--plan is required')
    if a.action=='prepare':
        require(a.stage is not None,'--stage is required');plan=prepare_plan(a.family,a.stage,a.levels,a.decision);write_new(a.plan,plan)
        print(json.dumps({k:plan[k] for k in ['family','stage','geometry_count','operators','basis_solves']}));return
    require(a.dest is not None,'--dest is required')
    execute(a.plan,a.dest,a.workers,a.cores,a.gate,a.total_core_limit,a.other_reserved_cores,a.watch)

if __name__=='__main__':main()
