"""Retry one failed solver batch without evaluating calibration ML errors."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
from pathlib import Path
import argparse, hashlib, json, re, time
import numpy as np
import continuum_fem as fem
import continuum_campaign as campaign

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,indent=2),encoding='utf-8')

def inspect_worker(folder,worker,tasks,metadata_folder,require_clean=True):
    job=folder/f'worker_{worker:02d}'
    status=json.loads((job/'worker_status.json').read_text())
    log=(job/'batch.out').read_text(errors='replace')
    errors=[int(x) for x in re.findall(r'NUMBER OF ERROR\s+MESSAGES ENCOUNTERED=\s*(\d+)',log)]
    warnings=[int(x) for x in re.findall(r'NUMBER OF WARNING MESSAGES ENCOUNTERED=\s*(\d+)',log)]
    literal_error='*** ERROR ***' in log
    complete='RUN COMPLETED' in log
    clean=status['exit']==0 and bool(errors) and not any(errors) and not literal_error and complete
    if require_clean and not clean:raise RuntimeError(f'Unclean solver evidence: {job}')
    if status['requested']!=len(tasks) or status['successful']!=len(tasks):raise RuntimeError('Incomplete worker status')
    rows=[];case_hashes=[]
    for g,level in tasks:
        tag=g['id']+'_'+level
        commands,md=fem.inp(g,level,metadata_folder,tag)
        expected='\n'.join(commands)+'\n'
        actual=(job/(tag+'.inc')).read_text()
        if actual!=expected:raise RuntimeError(f'Input does not match the frozen geometry and generator: {tag}')
        if f'CASE_END_{tag}' not in log:raise RuntimeError(f'Missing completed case marker: {tag}')
        a=np.loadtxt(job/(tag+'.txt')).T
        if a.shape!=(3,3) or not np.isfinite(a).all():raise RuntimeError(f'Invalid matrix data: {tag}')
        sym=(a+a.T)/2;rec=float(np.linalg.norm(a-a.T)/np.linalg.norm(a));eig=np.linalg.eigvalsh(sym)
        if rec>1e-6 or eig[0]<=0:raise RuntimeError(f'Invalid reciprocity or definiteness: {tag}')
        hashes=dict(tag=tag,input_sha256=sha(job/(tag+'.inc')),result_sha256=sha(job/(tag+'.txt')))
        rows.append(dict(**g,level=level,tag=tag,**md,worker=worker,C=sym.tolist(),reciprocity=rec,min_eigen=float(eig[0]),
                         solver_source_attempt=folder.name,solver_input_sha256=hashes['input_sha256'],
                         solver_result_sha256=hashes['result_sha256']))
        case_hashes.append(hashes)
    report=dict(worker=worker,attempt=folder.name,clean=clean,exit=status['exit'],errors=errors,warnings=warnings,
                literal_error=literal_error,complete=complete,operators=len(rows),
                original_status=status,log_sha256=sha(job/'batch.out'),batch_input_sha256=sha(job/'batch.inp'),
                case_hashes=case_hashes)
    return rows,report

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);args=p.parse_args()
    root=args.root.resolve();original=root/'calibration';retry=root/'calibration_retry_worker03'
    if retry.exists():raise FileExistsError('Preserve existing recovery attempts; do not overwrite '+str(retry))
    if (original/'records.json').exists():raise FileExistsError('Do not overwrite existing aggregate records')
    retry.mkdir();metadata_folder=retry/'input_validation'
    ledger=root/'campaign_designs_v2.json';designs=json.loads(ledger.read_text())
    selected=[g for g in designs if g['split']=='calibration']
    tasks=[(g,level) for g in selected for level in campaign.LEVELS]
    if len(selected)!=100 or len(tasks)!=500:raise RuntimeError('Unexpected calibration campaign dimensions')
    plans=[tasks[i::4] for i in range(4)]
    manifest=dict(status='PREFLIGHT',task='Recover failed calibration solver batch only',
                  design_sha256=sha(ledger),generator_sha256=sha(root/'continuum_fem.py'),
                  recovery_script_sha256=sha(Path(__file__)),campaign_script_sha256=sha(root/'continuum_campaign.py'),
                  original_attempt=original.name,retry_attempt=retry.name,retry_worker=3,retry_operators=len(plans[3]),
                  workers=1,processors_per_worker=2,no_calibration_model_error_evaluated=True,
                  calibration_prediction_and_risk_analysis_performed=False)
    save(retry/'recovery_status.json',manifest)
    try:
        original_rows=[];reports=[]
        for worker in range(4):
            rows,report=inspect_worker(original,worker,plans[worker],metadata_folder,require_clean=worker!=3)
            original_rows.append(rows);reports.append(report)
        manifest['original_workers']=reports
        manifest['status']='RETRY_RUNNING';save(retry/'recovery_status.json',manifest)
        print(json.dumps(dict(status='RETRY_RUNNING',operators=len(plans[3]),processors=2,
                              original_clean_workers=[r['worker'] for r in reports if r['clean']]),separators=(',',':')),flush=True)
        start=time.perf_counter()
        fem.batch((3,plans[3],retry))
        retry_rows,retry_report=inspect_worker(retry,3,plans[3],metadata_folder,require_clean=True)
        differences=[]
        for old,new in zip(original_rows[3],retry_rows):
            if old['tag']!=new['tag']:raise RuntimeError('Retry ordering mismatch')
            a=np.asarray(old['C']);b=np.asarray(new['C'])
            differences.append(float(np.linalg.norm(a-b)/np.linalg.norm(b)))
        # The failed-run results are diagnostic only. They are never substituted
        # into the accepted dataset, regardless of the agreement below.
        accepted=[*original_rows[0],*original_rows[1],*original_rows[2],*retry_rows]
        lookup={r['tag']:r for r in accepted}
        accepted=[lookup[g['id']+'_'+level] for g,level in tasks]
        if len(lookup)!=500 or len(accepted)!=500:raise RuntimeError('Aggregate has missing or duplicate operators')
        save(retry/'records.json',retry_rows)
        save(original/'records.json',accepted)
        manifest.update(status='PASS',retry=retry_report,aggregate_operators=500,aggregate_geometries=100,
            aggregate_records_sha256=sha(original/'records.json'),retry_records_sha256=sha(retry/'records.json'),
            original_vs_retry_comparison=dict(metric='Frobenius norm difference divided by retry Frobenius norm',
                maximum_relative_difference=max(differences),mean_relative_difference=float(np.mean(differences)),
                count=len(differences),meaning='repeatability diagnostic only; not prediction or reference error'),
            retry_elapsed_seconds=time.perf_counter()-start,
            accepted_sources=['calibration/worker_00','calibration/worker_01','calibration/worker_02',
                              'calibration_retry_worker03/worker_03'],failed_attempt_preserved='calibration/worker_03')
        save(retry/'recovery_status.json',manifest);save(original/'recovery_provenance.json',manifest)
        save(root/'calibration_recovered_summary.json',dict(status='PASS',geometries=100,operators=500,basis_solves=1500,
            design_sha256=manifest['design_sha256'],aggregate_records_sha256=manifest['aggregate_records_sha256'],
            recovery_provenance=str(original/'recovery_provenance.json'),no_calibration_model_error_evaluated=True))
        print(json.dumps(dict(status='PASS',operators=500,geometries=100,aggregate_sha256=manifest['aggregate_records_sha256'],
                              maximum_original_retry_relative_difference=max(differences)),separators=(',',':')),flush=True)
    except Exception as ex:
        manifest.update(status='FAILED',failure_type=type(ex).__name__,failure=str(ex))
        save(retry/'recovery_status.json',manifest)
        raise

if __name__=='__main__':main()
