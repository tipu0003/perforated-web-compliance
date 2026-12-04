"""Gated Q8 reference audit and separately authorized dataset generation.

Preparation never starts ANSYS. Audit execution is fixed at two workers x two
cores; future datasets allow four x two or eight x one, never over eight cores.
"""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse, hashlib, json, re, threading, time
import numpy as np
import quadratic_baseline as qb
from quadratic_baseline_report import metrics

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent if ROOT.name=='quadratic_baseline' else ROOT
DEFAULT_GATE=BASE/'continuum2d'/'confirmation_complete.flag'
STATUS_LOCK=threading.Lock()

def digest_text(text):return hashlib.sha256(text.encode()).hexdigest()
def read_json(path):return json.loads(path.read_text())

def audit_designs():
    lock=read_json(ROOT/'quadratic_audit_designs_locked.json')
    ledger=BASE/'shell3d'/'designs_locked_v2.json'
    assert digest_text(ledger.read_text())==lock['ledger_sha256']
    _,src3=qb.sources()
    gs=[src3.pilot_designs()[i] for i in [0,3]]+[r['geometry'] for r in lock['selected_extremes']]
    assert len({g['id'] for g in gs})==6
    return gs,lock

def prepare_audit():
    """Run mesh checks locally and freeze the exact APDL strings, not results."""
    gs,lock=audit_designs();_,src3=qb.sources();rows=[]
    for g in gs:
        for level in ['mid','fine','extra']:
            tag='3d_'+g['id']+'_'+level
            q,md=qb.input_text(g,level,'3d',src3,tag,ROOT,keep_mesh=False)
            rows.append(dict(geometry=g,kind='3d',level=level,tag=tag,
                input_sha256=digest_text('\n'.join(q)+'\n'),metadata=md,
                reuse_pilot=g['id'].startswith('pilot_') and level in ['mid','fine']))
            print('PREPARED',tag,md['nnodes'],flush=True)
    out=dict(stage='audit',design_lock_sha256=digest_text((ROOT/'quadratic_audit_designs_locked.json').read_text()),
        workers=2,cores_per_worker=2,total=18,reuse=4,new=14,threshold_pct=lock['fine_to_extra_max_energy_target_pct'],tasks=rows)
    path=ROOT/'quadratic_audit_plan.json'
    if path.exists():assert read_json(path)==out,'Frozen audit plan differs; preserve prior plan.'
    else:path.write_text(json.dumps(out,indent=2)+'\n')
    return out

def dataset_plan(stage,levels):
    ledger_path=BASE/'shell3d'/'designs_locked_v2.json';ledger=read_json(ledger_path)
    ledger_hash=digest_text(ledger_path.read_text())
    assert ledger_hash==read_json(ROOT/'quadratic_audit_designs_locked.json')['ledger_sha256']
    splits={'development':['train','selection'],'calibration':['calibration'],'test':['test_ID','test_OOD']}[stage]
    gs=[g for g in ledger['designs'] if g['split'] in splits]
    expected={'development':320,'calibration':100,'test':192}[stage];assert len(gs)==expected
    assert set(levels)<=set(['coarse','mid','fine'])
    return dict(stage=stage,ledger_sha256=ledger_hash,geometry_count=len(gs),levels=levels,required_solves=6*len(gs)*len(levels),
        tasks=[dict(geometry=g,kind='3d',level=l,tag='3d_'+g['id']+'_'+l,reuse_pilot=False) for g in gs for l in levels])

def process_groups(project=BASE):
    """Count each ANSYS241 wrapper/ANSYS child tree once; inspect real cwd and -np."""
    import psutil
    found={};issues=[]
    for p in psutil.process_iter(['pid','ppid','name','cmdline']):
        if (p.info['name'] or '').lower() not in ['ansys241.exe','ansys.exe']:continue
        try:
            row=dict(p.info,cwd=p.cwd());args=row['cmdline'] or []
            idx=[i for i,s in enumerate(args) if s.lower()=='-np']
            if len(idx)!=1:raise ValueError('Missing or ambiguous -np')
            row['cores']=int(args[idx[0]+1]);assert row['cores'] in [1,2]
            if not Path(row['cwd']).resolve().is_relative_to(project.resolve()):raise ValueError('Solver outside authorized project')
            found[row['pid']]=row
        except psutil.NoSuchProcess:continue
        except Exception as ex:issues.append(dict(pid=p.pid,problem=repr(ex)))
    groups={}
    for pid,row in found.items():
        ancestor=pid;seen=set()
        while found[ancestor]['ppid'] in found:
            assert ancestor not in seen,'Process cycle';seen.add(ancestor);ancestor=found[ancestor]['ppid']
        groups.setdefault(ancestor,[]).append(row)
    result=[]
    for pid,rows in groups.items():
        counts={r['cores'] for r in rows};cwds={str(Path(r['cwd']).resolve()).lower() for r in rows}
        if len(counts)!=1 or len(cwds)!=1:issues.append(dict(pid=pid,problem='Wrapper/child core or cwd disagreement'))
        result.append(dict(root_pid=pid,pids=[r['pid'] for r in rows],cores=max(counts),cwd=rows[0]['cwd']))
    return dict(groups=result,group_count=len(result),total_cores=sum(r['cores'] for r in result),issues=issues)

def wait_gate(stage,gate,authorization,workers,cores,watch,exclude_dest=None):
    reserved=workers*cores;limit=20 if stage=='audit' else 16
    while True:
        state=process_groups()
        other=[g for g in state['groups'] if exclude_dest is None or not Path(g['cwd']).resolve().is_relative_to(exclude_dest.resolve())]
        other_cores=sum(g['cores'] for g in other)
        ready=(gate.exists() and authorization.exists() and not state['issues'] and len(other)<=8
            and other_cores+reserved<=limit)
        report=dict(ready=ready,gate_exists=gate.exists(),authorization_exists=authorization.exists(),
            reserved_cores=reserved,total_solver_core_limit=limit,other_group_count=len(other),other_cores=other_cores,**state)
        with STATUS_LOCK:(ROOT/('gate_status_'+stage+'.json')).write_text(json.dumps(report,indent=2))
        if ready:return report
        print('WAIT_GATE',json.dumps(report),flush=True)
        if not watch:raise RuntimeError('Launch gate not satisfied; no solver started.')
        time.sleep(30)

def verify_reused(plan):
    prior=read_json(ROOT/'pilot'/'records.json');bytag={r['tag']:r for r in prior}
    status=read_json(ROOT/'pilot'/'status.json');assert status['solver_ok'] and status['literal_error_markers']==0
    log=(ROOT/'pilot'/'batch.out').read_text(errors='replace')
    assert not re.search(r'\*\*\*\s+ERROR\s+\*\*\*',log)
    reused=[]
    for task in plan['tasks']:
        if not task.get('reuse_pilot'):continue
        tag=task['tag'];actual=digest_text((ROOT/'pilot'/(tag+'.inp')).read_text())
        assert actual==task['input_sha256'],('Prior input differs',tag)
        r=bytag[tag]
        for k,v in task['geometry'].items():assert r[k]==v,(tag,k)
        assert r['level']==task['level'] and r['nports']==6
        reused.append({**r,'input_sha256':actual,'reused_from':'pilot/'+tag+'.inp'})
    return reused

def audit_report(rows,plan,dest):
    bykey={(r['id'],r['level']):r for r in rows};out=[]
    for id in dict.fromkeys(t['geometry']['id'] for t in plan['tasks']):
        fine=bykey[id,'fine'];extra=bykey[id,'extra'];mid=bykey[id,'mid']
        out.append(dict(id=id,fine_to_extra=metrics(fine['C'],extra['C']),
            mid_to_fine=metrics(mid['C'],fine['C']),mid_to_extra=metrics(mid['C'],extra['C']),
            fine_nodes=fine['nnodes'],extra_nodes=extra['nnodes']))
    maximum=max(r['fine_to_extra']['worst_energy_pct'] for r in out)
    report=dict(threshold_pct=plan['threshold_pct'],max_fine_to_extra_energy_pct=maximum,
        passed=bool(maximum<=plan['threshold_pct']),rows=out,
        interpretation='Six prespecified mesh audits, not a population-wide or exact-solution guarantee.')
    (dest/'audit_report.json').write_text(json.dumps(report,indent=2));print('AUDIT_RESULT',json.dumps(report),flush=True)
    return report

def execute(stage,plan,dest,workers,cores,gate,authorization,watch=False):
    required_authorization=ROOT/('audit_authorized.flag' if stage=='audit' else 'q8_'+stage+'_authorized.flag')
    assert authorization.resolve()==required_authorization.resolve(),'Use the separate stage-specific root authorization file.'
    if stage=='audit':
        assert workers==2 and cores==2
        _,lock=audit_designs()
        assert plan['design_lock_sha256']==digest_text((ROOT/'quadratic_audit_designs_locked.json').read_text())
        assert plan['threshold_pct']==lock['fine_to_extra_max_energy_target_pct']
    else:assert 1<=workers<=8 and cores in [1,2] and workers*cores<=8
    if dest.exists():raise FileExistsError('Preserve existing stage evidence: '+str(dest))
    reused=verify_reused(plan) if stage=='audit' else []
    admission=wait_gate(stage,gate,authorization,workers,cores,watch)
    # Each worker re-checks immediately before starting its actual solver.
    dest.mkdir(parents=True);(dest/'plan.json').write_text(json.dumps(plan,indent=2))
    (dest/'admission.json').write_text(json.dumps(admission,indent=2))
    fresh=[r for r in plan['tasks'] if not r.get('reuse_pilot')]
    groups={}
    for row in fresh:groups.setdefault(row['geometry']['id'],[]).append(row)
    chunks=[[] for _ in range(workers)]
    # Largest geometric spans first, deterministically balancing high-cost groups.
    loads=np.zeros(workers)
    for group in sorted(groups.values(),key=lambda g:(-g[0]['geometry']['L'],-len(g),g[0]['geometry']['id'])):
        i=int(np.argmin(loads));chunks[i]+=group
        loads[i]+=sum(r['geometry']['L']*{'coarse':1,'mid':4,'fine':16,'extra':64}[r['level']] for r in group)
    src2,src3=qb.sources();start=time.perf_counter()
    def worker(arg):
        i,chunk=arg;folder=dest/f'worker_{i:02d}'
        tasks=[('3d',r['geometry'],r['level']) for r in chunk]
        expected={r['tag']:r['input_sha256'] for r in chunk} if stage=='audit' else None
        qb.run(tasks,folder,src2,src3,cores_per_worker=cores,keep_mesh=(stage=='audit'),expected_hashes=expected,
            before_solver=lambda:wait_gate(stage,gate,authorization,workers,cores,True,exclude_dest=dest))
        return read_json(folder/'records.json'),read_json(folder/'status.json')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        outputs=list(pool.map(worker,[(i,c) for i,c in enumerate(chunks) if c]))
    rows=reused+sum([r for r,s in outputs],[])
    assert len(rows)==len(plan['tasks']) and len({(r['id'],r['level']) for r in rows})==len(rows)
    summary=dict(stage=stage,total=len(rows),new=len(fresh),reused=len(reused),workers=workers,
        cores_per_worker=cores,wall_seconds=time.perf_counter()-start,worker_status=[s for r,s in outputs])
    (dest/'records.json').write_text(json.dumps(rows,indent=2));(dest/'summary.json').write_text(json.dumps(summary,indent=2))
    if stage=='audit':audit_report(rows,plan,dest)
    (dest/'complete.flag').write_text('All requested operators passed validation.\n')
    print('CAMPAIGN_COMPLETE',json.dumps(summary),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['audit','development','calibration','test','process-check'])
    p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');p.add_argument('--watch',action='store_true')
    p.add_argument('--levels',nargs='+',default=['fine']);p.add_argument('--workers',type=int,default=2);p.add_argument('--cores',type=int,default=2)
    p.add_argument('--gate',type=Path,default=DEFAULT_GATE);p.add_argument('--authorization',type=Path)
    p.add_argument('--dest',type=Path);a=p.parse_args()
    if a.stage=='process-check':print(json.dumps(process_groups(),indent=2));raise SystemExit
    if a.prepare:
        plan=prepare_audit() if a.stage=='audit' else dataset_plan(a.stage,a.levels)
        if a.stage!='audit':(ROOT/('quadratic_'+a.stage+'_plan.json')).write_text(json.dumps(plan,indent=2))
        print('PLAN',a.stage,len(plan['tasks']),flush=True)
    if a.run:
        assert not a.prepare,'Prepare and run in separate invocations for a reviewable frozen plan.'
        assert a.authorization is not None,'Explicit root-controlled stage authorization file required.'
        plan=read_json(ROOT/'quadratic_audit_plan.json') if a.stage=='audit' else dataset_plan(a.stage,a.levels)
        execute(a.stage,plan,a.dest or ROOT/('audit_reference' if a.stage=='audit' else 'q8_'+a.stage),
            a.workers,a.cores,a.gate,a.authorization,a.watch)
    if not a.prepare and not a.run:p.error('Choose --prepare or --run; no solver started by default.')
