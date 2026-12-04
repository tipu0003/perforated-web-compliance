"""Fixed Q8 core-allocation pilot, with no automatic dataset launch.

Default invocation prepares and seals a plan only. A separate --run invocation
requires a completed Q8 audit, declared absence of ML jobs, an eight-core budget
within the 20-core workstation limit, and fresh output paths.
"""
import os
for _key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[_key]='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse, json, multiprocessing, sys, threading, time
from datetime import datetime, timezone
import numpy as np
import psutil
import quadratic_baseline as qb
import quadratic_campaign_v2 as q

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent if ROOT.name=='quadratic_baseline' else ROOT
IDS=tuple(f'shell_selection_{i:04d}' for i in range(0,64,8))
GIB=1024**3
FRO_TOL=1e-9
ENERGY_TOL=1e-7
MIN_B_GAIN=.05
MAX_REPEAT_SPREAD=.15
PHASES=(('A1',4,2),('B1',8,1),('B2',8,1),('A2',4,2))
ML_MARKERS=('select_2d_models','select_shell','select_3d','partial_response_experiment',
            'port_transfer_experiment','freeze_and_evaluate','calibrate_and_evaluate_policy')

def timestamp():return datetime.now(timezone.utc).isoformat()
def same_geometry(a,b):return all(a[k]==v for k,v in b.items())

def own_tree():
    p=psutil.Process();return {p.pid}|{c.pid for c in p.children(recursive=True)}

def project_python_jobs():
    """Record script names, avoiding command arguments that could hold secrets."""
    own=own_tree();rows=[]
    for p in psutil.process_iter(['pid','name','cmdline']):
        if p.pid in own or 'python' not in (p.info['name'] or '').lower():continue
        args=p.info['cmdline'] or []
        script=next((Path(a).name for a in args if str(a).lower().endswith('.py')),None)
        try:cwd=p.cwd()
        except (psutil.NoSuchProcess,psutil.AccessDenied):cwd=None
        known=bool(script and any(x in script.lower() for x in ML_MARKERS))
        rows.append(dict(pid=p.pid,script=script,cwd=cwd,known_learning_job=known))
    return rows

def no_learning_jobs():
    jobs=project_python_jobs()
    q.require(not any(j['known_learning_job'] for j in jobs), 'Known learning job is active; reserve a separate interval')
    return jobs

def source_seal():
    return dict(generator_sources=q.source_hashes(),pilot_source_sha256=q.sha(__file__))

def prepare(plan_path,audit_path):
    ledger_path,rows=q.ledger('shell3d');byid={g['id']:g for g in rows}
    q.require(all(gid in byid for gid in IDS), 'Missing fixed selection geometry')
    # Preparation can precede audit completion; execution must verify it.
    plan=dict(schema_version=1,prepared_utc=timestamp(),case_family='shell3d',element='SHELL281',
        mesh_level='fine',nominal_h=.04,geometry_ids=list(IDS),geometries=[byid[gid] for gid in IDS],
        geometry_selection='Every eighth selection index; no model errors or test labels used.',
        ledger_path=str(ledger_path.resolve().relative_to(BASE.resolve())),ledger_sha256=q.sha(ledger_path),
        source_seal=source_seal(),audit_path=str(Path(audit_path).resolve().relative_to(BASE.resolve())),
        repeatability_geometry=IDS[0],repeatability_cores=[1,2],rhs_per_operator=6,
        phases=[dict(name=n,workers=w,cores_per_worker=c,operators=8) for n,w,c in PHASES],
        total_operators=34,total_basis_solves=204,
        frobenius_relative_tolerance=FRO_TOL,energy_relative_tolerance=ENERGY_TOL,
        minimum_B_median_gain=MIN_B_GAIN,maximum_within_config_repeat_spread=MAX_REPEAT_SPREAD,
        minimum_available_GiB_before_B=24,maximum_workstation_memory_fraction=.90,
        maximum_solver_cores=20,campaign_core_reservation=8,
        recommendation='Suggest eight by one only after all numerical, log, memory, background and timing gates pass; never launch another campaign.')
    q.write_new(plan_path,plan);return plan

def verify_plan(plan_path,require_audit=True):
    plan=q.sealed(plan_path)
    q.require(plan['source_seal']==source_seal(),'Pilot or FE sources changed after preparation')
    q.require(q.sha(BASE/plan['ledger_path'])==plan['ledger_sha256'],'Geometry ledger changed')
    ledger_path,rows=q.ledger('shell3d');byid={g['id']:g for g in rows}
    q.require(plan['geometry_ids']==list(IDS) and all(g==byid[g['id']] for g in plan['geometries']), 'Fixed geometry plan changed')
    q.require(plan['phases']==[dict(name=n,workers=w,cores_per_worker=c,operators=8) for n,w,c in PHASES], 'ABBA allocation changed')
    q.require(plan['frobenius_relative_tolerance']==FRO_TOL and plan['energy_relative_tolerance']==ENERGY_TOL,
              'Repeatability limits changed')
    q.require(plan['minimum_B_median_gain']==MIN_B_GAIN and plan['maximum_within_config_repeat_spread']==MAX_REPEAT_SPREAD,
              'Timing decision thresholds changed')
    if require_audit:q.verify_audit(BASE/plan['audit_path'])
    return plan

def background(exclude_dest):
    state=q.audit.process_groups(project=BASE)
    other=[g for g in state['groups'] if not Path(g['cwd']).resolve().is_relative_to(Path(exclude_dest).resolve())]
    return dict(groups=other,total_cores=sum(g['cores'] for g in other),issues=state['issues'])

def signature(state):
    return sorted((g['root_pid'],g['cores'],str(Path(g['cwd']).resolve()).lower()) for g in state['groups'])

class Monitor:
    def __init__(self,dest,interval=1.):
        self.dest=Path(dest);self.interval=interval;self.stop=threading.Event();self.samples=[];self.error=None
        self.thread=threading.Thread(target=self.run,name='q8-pilot-monitor',daemon=True)
    def start(self):self.thread.start()
    def finish(self):self.stop.set();self.thread.join();return self.samples
    def run(self):
        last_cpu=None;last_t=None
        try:
            while not self.stop.is_set():
                now=time.perf_counter();vm=psutil.virtual_memory();state=background(self.dest)
                rss=0
                for pid in own_tree():
                    try:rss+=psutil.Process(pid).memory_info().rss
                    except (psutil.NoSuchProcess,psutil.AccessDenied):pass
                cpu=0.
                for group in state['groups']:
                    for pid in group['pids']:
                        try:
                            ct=psutil.Process(pid).cpu_times();cpu+=ct.user+ct.system
                        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
                rate=None
                if last_cpu is not None and cpu>=last_cpu and now>last_t:rate=(cpu-last_cpu)/(now-last_t)
                self.samples.append(dict(utc=timestamp(),monotonic_seconds=now,available_bytes=vm.available,
                    total_physical_bytes=vm.total,physical_used_fraction=1-vm.available/vm.total,
                    pilot_process_tree_rss_bytes=rss,background=state,background_cpu_used_cores=rate,
                    python_jobs=project_python_jobs()))
                last_cpu,last_t=cpu,now;self.stop.wait(self.interval)
        except Exception as ex:self.error=repr(ex)

def audit_stamp(plan):
    ap=BASE/plan['audit_path']
    return {n:q.sha(ap/n) for n in ['plan.json','records.json','summary.json','audit_report.json']}

def worker(payload):
    plan_path,dest,index,gs,workers,cores,audit_hashes=payload
    plan=verify_plan(plan_path,require_audit=False)
    q.require(audit_stamp(plan)==audit_hashes,'Reference audit changed during pilot')
    folder=Path(dest)/f'worker_{index:02d}'
    src2,src3=qb.sources()
    def before_solver():
        verify_plan(plan_path,require_audit=False)
        q.require(audit_stamp(plan)==audit_hashes,'Reference audit changed before solve')
        no_learning_jobs()
        # Reserve the entire eight-core pilot envelope, including the initial
        # single-case repeatability runs, so other ANSYS work stays at <=12.
        q.admission(BASE/plan['audit_path']/'complete.flag',4,2,20,0,True,exclude_dest=dest)
    qb.run([('3d',g,'fine') for g in gs],folder,src2,src3,cores_per_worker=cores,
           keep_mesh=False,before_solver=before_solver)
    rows=q.read(folder/'records.json');status=q.read(folder/'status.json')
    q.require(status['solver_ok'] and status['returncode']==0 and status['literal_error_markers']==0,'Worker failed')
    q.require(status['warnings'] and not any(map(int,status['warnings'])),'Pilot worker warnings require review')
    for r in rows:
        q.require(q.text_sha(folder/(r['tag']+'.inp'))==r['input_sha256'],'APDL changed after solving')
    return rows,status

def phase(plan_path,dest,phase_name,gs,workers,cores,audit_hashes,watch):
    plan=verify_plan(plan_path,require_audit=False);dest=Path(dest)
    q.require(not dest.exists(),'Preserve prior phase: '+str(dest))
    no_learning_jobs()
    state=q.admission(BASE/plan['audit_path']/'complete.flag',4,2,20,0,watch,exclude_dest=dest)
    vm=psutil.virtual_memory()
    if workers==8:q.require(vm.available>=24*GIB,'Eight-worker trial requires 24 GiB available before preparation')
    q.require(1-vm.available/vm.total<.90,'Insufficient memory headroom before phase')
    dest.mkdir(parents=True);q.write_new(dest/'admission.json',dict(**state,available_memory_bytes=vm.available,
        phase=phase_name,python_jobs=no_learning_jobs(),root_no_ml_jobs_assertion=True))
    print('PHASE_START',json.dumps(dict(utc=timestamp(),name=phase_name,workers=workers,
        cores_per_worker=cores,operators=len(gs))),flush=True)
    # Identical deterministic case order; A has two cases per worker, B one.
    chunks=[gs[i::workers] for i in range(workers)]
    monitor=Monitor(dest);monitor.start();start=time.perf_counter();failure=None;outputs=[]
    try:
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
            outputs=list(pool.map(worker,[(str(Path(plan_path).resolve()),str(dest.resolve()),i,c,workers,cores,audit_hashes)
                for i,c in enumerate(chunks) if c]))
    except Exception as ex:failure=repr(ex)
    elapsed=time.perf_counter()-start;samples=monitor.finish()
    (dest/'monitor.json').write_text(json.dumps(samples,indent=2)+'\n')
    rows=sum([r for r,s in outputs],[])
    result=dict(name=phase_name,workers=workers,cores_per_worker=cores,operators=len(rows),
        requested_operators=len(gs),rhs_per_operator=6,elapsed_seconds=elapsed,
        timing_scope='Complete Python process-pool startup, mesh and APDL preparation, ANSYS six-RHS solves, parsing and worker return; excludes pre-admission waiting.',
        worker_status=[s for r,s in outputs],failure=failure,monitor_failure=monitor.error,
        monitor_samples=len(samples),minimum_available_bytes=min((s['available_bytes'] for s in samples),default=0),
        monitor_sha256=q.sha(dest/'monitor.json'),
        maximum_physical_used_fraction=max((s['physical_used_fraction'] for s in samples),default=1.),
        peak_pilot_process_tree_rss_bytes=max((s['pilot_process_tree_rss_bytes'] for s in samples),default=0),
        memory_scope='Process-tree RSS sums can count shared pages more than once; physical-memory occupancy is recorded separately.',
        background_signatures=[signature(s['background']) for s in samples],
        background_issues=any(s['background']['issues'] for s in samples),
        known_learning_job_seen=any(any(j['known_learning_job'] for j in s['python_jobs']) for s in samples),
        allocated_cores_exceeded=any(s['background']['total_cores']+8>20 for s in samples))
    q.write_new(dest/'records.json',rows);q.write_new(dest/'phase_summary.json',result)
    q.require(failure is None,'Pilot phase failed; all evidence preserved: '+str(failure))
    q.require(monitor.error is None and samples,'Resource monitor failed')
    q.require(len(rows)==len(gs) and {r['id'] for r in rows}=={g['id'] for g in gs},'Incomplete or duplicated phase outputs')
    q.require(result['maximum_physical_used_fraction']<.90,'Memory headroom fell below 10%; stop further phases')
    q.require(not result['background_issues'] and not result['known_learning_job_seen'] and not result['allocated_cores_exceeded'],
              'Resource/background conflict observed; stop further phases')
    print('PHASE_COMPLETE',json.dumps(dict(name=phase_name,elapsed_seconds=elapsed,operators=len(rows),
        peak_pilot_process_tree_rss_bytes=result['peak_pilot_process_tree_rss_bytes'])),flush=True)
    return rows,result

def compare(rows,reference,label):
    rb={r['id']:r for r in reference};out=[]
    q.require({r['id'] for r in rows}==set(rb),'Repeatability case identities differ')
    for row in rows:
        ref=rb[row['id']]
        q.require(row['input_sha256']==ref['input_sha256'],'One-core/two-core APDL differs')
        mm=q.audit.metrics(row['C'],ref['C'])
        fro=mm['frobenius_pct']/100;energy=mm['worst_energy_pct']/100
        out.append(dict(comparison=label,id=row['id'],relative_frobenius=fro,worst_relative_energy=energy,
                        passed=bool(fro<FRO_TOL and energy<ENERGY_TOL)))
    return out

def recommend(phases,repeatability):
    q.require([p['name'] for p in phases]==[n for n,w,c in PHASES],'Incomplete ABBA phases')
    aa=[p['elapsed_seconds'] for p in phases if p['name'].startswith('A')]
    bb=[p['elapsed_seconds'] for p in phases if p['name'].startswith('B')]
    a=float(np.median(aa));b=float(np.median(bb));gain=1-b/a
    signatures=[sig for p in phases for sig in p['background_signatures']]
    stable=bool(signatures) and all(sig==signatures[0] for sig in signatures)
    clean=all(p['failure'] is None and p['monitor_failure'] is None and p['operators']==8
        and not p['background_issues'] and not p['known_learning_job_seen'] and not p['allocated_cores_exceeded']
        and p['maximum_physical_used_fraction']<.90 for p in phases)
    numeric=bool(repeatability) and all(r['passed'] for r in repeatability)
    spread_a=(max(aa)-min(aa))/a;spread_b=(max(bb)-min(bb))/b
    repeats_stable=spread_a<=MAX_REPEAT_SPREAD and spread_b<=MAX_REPEAT_SPREAD
    eligible=clean and numeric and stable and repeats_stable
    choose_b=eligible and gain>=MIN_B_GAIN
    reasons=[]
    if not numeric:reasons.append('Numerical repeatability did not pass')
    if not clean:reasons.append('Solver, monitoring, core or memory acceptance did not pass')
    if not stable:reasons.append('Background solver identities or core allocations changed during ABBA')
    if not repeats_stable:reasons.append('Within-configuration timing spread exceeded 15%')
    if eligible and not choose_b:reasons.append('Eight by one did not improve the matched median by at least 5%')
    if choose_b:reasons.append('All declared gates passed and eight by one improved the matched median by at least 5%')
    return dict(median_A_seconds=a,median_B_seconds=b,B_relative_time_reduction=gain,
        A_repeat_spread=spread_a,B_repeat_spread=spread_b,background_stable=stable,
        numerical_repeatability_passed=numeric,all_clean=clean,eligible_for_configuration_comparison=eligible,
        suggested_workers=8 if choose_b else 4,suggested_cores_per_worker=1 if choose_b else 2,
        suggestion_validated=eligible,reason=reasons,full_campaign_started=False,
        interpretation='Operational throughput pilot under recorded background load; not an idle, generalizable manuscript speedup benchmark.')

def run(plan_path,dest,watch,no_ml_jobs_confirmed):
    q.require(no_ml_jobs_confirmed,'Root must confirm no ML jobs are active with --no-ml-jobs-confirmed')
    plan=verify_plan(plan_path,require_audit=True);dest=Path(dest)
    q.require(not dest.exists(),'Preserve earlier pilot evidence: '+str(dest))
    no_learning_jobs();dest.mkdir(parents=True)
    q.write_new(dest/'execution_plan.json',plan);astamp=audit_stamp(plan)
    q.write_new(dest/'audit_hashes.json',astamp)
    gs=plan['geometries'];reports=[];allchecks=[]
    try:
        one,r1=phase(plan_path,dest/'repeat_one_core','repeat_one_core',gs[:1],1,1,astamp,watch)
        two,r2=phase(plan_path,dest/'repeat_two_cores','repeat_two_cores',gs[:1],1,2,astamp,watch)
        checks=compare(two,one,'one_vs_two_cores');allchecks+=checks
        q.write_new(dest/'single_case_repeatability.json',checks)
        q.require(all(r['passed'] for r in checks),'Single-case core repeatability failed; no ABBA trial starts')
        phase_rows=[]
        for name,workers,cores in PHASES:
            rows,report=phase(plan_path,dest/name,name,gs,workers,cores,astamp,watch)
            phase_rows.append(rows);reports.append(report)
            if len(phase_rows)>1:
                checks=compare(rows,phase_rows[0],name+'_vs_A1');allchecks+=checks
                q.write_new(dest/(name+'_repeatability.json'),checks)
                q.require(all(r['passed'] for r in checks),'ABBA numerical repeatability failed; stop subsequent trials')
        verify_plan(plan_path,require_audit=False)
        q.require(audit_stamp(plan)==astamp,'Audit changed during pilot')
        result=recommend(reports,allchecks)
        result.update(completed_utc=timestamp(),plan_sha256=q.sha(plan_path),audit_hashes=astamp,
                      repeatability=allchecks,phases=reports)
        q.write_new(dest/'recommendation.json',result)
        (dest/'complete.flag').write_text('Core-allocation pilot complete; no full campaign launched.\n')
        print('PILOT_COMPLETE',json.dumps({k:result[k] for k in ['median_A_seconds','median_B_seconds',
            'B_relative_time_reduction','background_stable','suggested_workers','suggested_cores_per_worker',
            'suggestion_validated','reason','full_campaign_started']}),flush=True)
    except Exception as ex:
        q.write_new(dest/'failure.json',dict(utc=timestamp(),error=repr(ex),completed_ABBA_phases=[r['name'] for r in reports],
            full_campaign_started=False,action='Review preserved evidence; no remaining phase is automatically retried.'))
        raise

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='store_true');p.add_argument('--watch',action='store_true')
    p.add_argument('--no-ml-jobs-confirmed',action='store_true')
    p.add_argument('--plan',type=Path,default=ROOT/'q8_core_pilot_plan.json')
    p.add_argument('--audit',type=Path,default=ROOT/'audit_reference')
    p.add_argument('--dest',type=Path,default=ROOT/'q8_core_pilot_results')
    a=p.parse_args()
    if a.run:run(a.plan,a.dest,a.watch,a.no_ml_jobs_confirmed)
    else:
        plan=prepare(a.plan,a.audit)
        print(json.dumps({k:plan[k] for k in ['geometry_ids','total_operators','total_basis_solves','phases']},indent=2))

if __name__=='__main__':main()
