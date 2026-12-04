"""Run the predeclared 2D confirmation and reference audit after immutable locks.

Two solver workers, each with two cores. Intended alongside 16 other FE cores.
The risk calibration must finish first, so no active fitting shares that budget.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import subprocess,sys,time,json
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parent
def run(args,logname):
    print('START',datetime.now(timezone.utc).isoformat(),args,flush=True)
    with (ROOT/logname).open('x',encoding='utf-8') as stream:
        result=subprocess.run([sys.executable,'-u',*args],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError((args,result.returncode,logname))
    print('FINISHED',args,flush=True)

if __name__=='__main__':
    deadline=time.monotonic()+7200
    ready=ROOT/'risk_policy'/'calibration'/'calibrated_policies.json.sha256'
    while not (ready.exists() and len(ready.read_text().strip())==64):
        if time.monotonic()>deadline:raise TimeoutError('Model/scorer/calibration locks not ready')
        time.sleep(10)
    import calibrate_and_evaluate_policy as risk
    _,frozen=risk.verify_risk_freeze(ROOT)
    risk.verify_calibration(ROOT,frozen)
    for name in ['test','reference_audit']:
        if (ROOT/name).exists():raise FileExistsError('Refusing duplicate confirmation stage: '+name)
    (ROOT/'confirmation_scheduler_lock.json').write_text(json.dumps(dict(
        started_utc=datetime.now(timezone.utc).isoformat(),workers=2,cores_per_worker=2,
        rule='Immutable correction/scorer and successful fixed-grid calibration before confirmation labels',
        stages=['test','reference_audit']),indent=2))
    run(['continuum_campaign.py','test','--workers','2'],'test_execution.log')
    run(['continuum_campaign.py','reference_audit','--workers','2'],'reference_audit_execution.log')
    run(['freeze_and_evaluate.py','evaluate','--root',str(ROOT),'--stage','test'],'test_evaluation_execution.log')
    run(['calibrate_and_evaluate_policy.py','evaluate','--root',str(ROOT)],'test_risk_execution.log')
    (ROOT/'confirmation_complete.flag').write_text(datetime.now(timezone.utc).isoformat())
