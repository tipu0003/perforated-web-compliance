"""Explicitly started, development-only sequence; never selects the primary.

This prepared watcher is inert until root starts it. It waits for accepted P1
and Q8 development artifacts, checks the sealed adoption decision and a four-CPU
ML admission budget, then runs the declared searches sequentially. Other FE
campaign launchers must reserve these four ML cores while the sequence is active.
No calibration/test records, reference targets or generators are modified.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import argparse,importlib.util,json,subprocess,sys,time
from datetime import datetime,timezone
from merge_q8_records import verify_decision,verify_merged,digest,sealed

def stamp():return datetime.now(timezone.utc).isoformat()
def verify_deployment(root):
    manifest=sealed(root/'q8_model_deployment_manifest.json')
    if manifest['case_family']!='shell3d' or manifest['reference_level']!='quadratic_reference':
        raise RuntimeError('Wrong model deployment manifest')
    for item in manifest['files']:
        if digest(root/item['target_relative_path'])!=item['sha256']:
            raise RuntimeError('Reviewed model source changed: '+item['target_relative_path'])
    for item in manifest['protected_2d_sources']:
        if digest(root.parent/'continuum2d'/item['filename'])!=item['sha256']:
            raise RuntimeError('A frozen 2D source changed; stop before research execution')
    decision,_=verify_decision(root)
    if digest(decision)!=manifest['reference_decision_sha256']:
        raise RuntimeError('Reference decision differs from the reviewed deployment')
    return manifest
def capacity(root,other_reserved):
    base=root.parent;module_path=base/'quadratic_baseline'/'quadratic_campaign.py'
    spec=importlib.util.spec_from_file_location('q8_resource_audit',module_path)
    module=importlib.util.module_from_spec(spec)
    sys.path.insert(0,str(module_path.parent))
    try:spec.loader.exec_module(module)
    finally:sys.path.pop(0)
    state=module.process_groups(project=base)
    used=sum(g['cores'] for g in state['groups'])
    return dict(ready=not state['issues'] and used+other_reserved+4<=20,
                active_solver_cores=used,other_reserved_cores=other_reserved,
                ml_reserved_cores=4,total_limit=20,issues=state['issues'])

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--q8-development',type=Path,required=True);p.add_argument('--other-reserved-cores',type=int,default=0)
    p.add_argument('--watch',action='store_true');a=p.parse_args();root=a.root.resolve();q8=a.q8_development.resolve()
    if root.name!='shell3d':raise RuntimeError('Only the unfrozen shell3d study root is permitted')
    if not 0<=a.other_reserved_cores<=16:raise ValueError('Invalid other-core reservation')
    if (root/'locked_model_selection.json').exists():raise RuntimeError('Model already frozen')
    deployment=verify_deployment(root);decision,_=verify_decision(root)
    statepath=root/'q8_development_sequence.json'
    if statepath.exists():raise RuntimeError('Prior sequence exists; inspect it and resume manually without overwriting evidence')
    for n in ['development_models_128','development_models_256','development_models','partial_response_development','partial_port_development']:
        if (root/n).exists():raise RuntimeError('Prior development output exists: '+n)
    state=dict(started_utc=stamp(),pid=os.getpid(),status='waiting',steps=[],
               reference_decision_sha256=digest(decision),workers=4,blas_threads=1,
               primary_selection='none; root reviews results separately',calibration_or_test_labels_used=False)
    with statepath.open('x') as f:json.dump(state,f,indent=2)
    while True:
        ready=all(p.exists() for p in [root/'development'/'records.json',root/'development'/'summary.json',q8/'records.json',q8/'complete.flag'])
        if (root/'calibration').exists():ready=ready and (root/'calibration_generation_validation.json').exists()
        budget=capacity(root,a.other_reserved_cores)
        if ready and budget['ready']:break
        print('WAIT_DEVELOPMENT',json.dumps(dict(data_ready=ready,budget=budget)),flush=True)
        if not a.watch:raise RuntimeError('Development artifacts or CPU capacity are not ready')
        time.sleep(20)
    commands=[
        ['merge_q8_records.py','--stage','development','--q8-dir',str(q8)],
        ['select_2d_models.py','--case','shell3d','--workers','4','--centers','128','--out-name','development_models_128'],
        ['select_2d_models.py','--case','shell3d','--workers','4','--centers','256','--out-name','development_models_256'],
        ['merge_complexity_search.py'],
        ['add_pinti_baselines.py','--workers','4'],
        ['partial_response_experiment.py','--root',str(root),'--workers','4','--centers','128','--include-three-mesh','--include-coordinate'],
        ['port_transfer_experiment.py','--root',str(root),'--workers','4','--centers','128','--include-three-mesh'],
    ]
    logdir=root/'q8_development_logs';logdir.mkdir(exist_ok=False)
    for i,command in enumerate(commands):
        verify_deployment(root)
        verify_decision(root)
        while True:
            budget=capacity(root,a.other_reserved_cores)
            if budget['ready']:break
            print('WAIT_CAPACITY',json.dumps(budget),flush=True);time.sleep(20)
        if i>0:verify_merged(root,'development')
        entry=dict(index=i,command=command,started_utc=stamp(),admission=budget)
        state['status']='running';state['steps'].append(entry);statepath.write_text(json.dumps(state,indent=2))
        logpath=logdir/f'{i:02d}_{Path(command[0]).stem}.log'
        with logpath.open('w') as stream:
            result=subprocess.run([sys.executable,'-u',*command],cwd=root,stdout=stream,stderr=subprocess.STDOUT)
        entry.update(finished_utc=stamp(),returncode=result.returncode,log=str(logpath.relative_to(root)))
        state['status']='failed' if result.returncode else 'running';statepath.write_text(json.dumps(state,indent=2))
        if result.returncode:raise RuntimeError('Development step failed; preserve evidence and inspect '+str(logpath))
    state.update(status='complete_pending_primary_review',finished_utc=stamp())
    statepath.write_text(json.dumps(state,indent=2));(root/'q8_development_complete.flag').write_text('All declared development studies completed; no primary was selected.\n')
    print('Q8_DEVELOPMENT_COMPLETE_PRIMARY_NOT_SELECTED',flush=True)

if __name__=='__main__':main()
