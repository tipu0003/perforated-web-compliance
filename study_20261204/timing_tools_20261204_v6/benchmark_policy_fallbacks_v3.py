"""Decision-first, actual FE fallback completion for frozen v3 shell timings.

Plans by default. With --run, solves only the already rejected geometry subset
and assembles the actual returned operator. Prior measured input acquisition and
policy-inference stages are charged in full. This is explicit component timing,
not a claim that the three separate stages were one monolithic cold invocation.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
import hashlib
import json
import multiprocessing
from pathlib import Path
import random
import time
import traceback
import numpy as np
import benchmark_complete_workflows_v2 as fem
import timing_frozen_policy_adapter_v3 as policy

SCHEMA='frozen-policy-actual-fallback-timing-v3'


def decision_evidence(path,expected_ids,root):
    """No reference label, reference operator or cost affects this check."""
    result=json.loads(Path(path).read_text());meta=result['model_metadata'];d=meta['policy_decisions']
    policy.require(result['ids']==expected_ids and d['ids']==expected_ids,'Policy query identities changed')
    policy.require(hashlib.sha256(policy.encode(d)).hexdigest()==meta['decision_sha256'],'Decision payload changed')
    chain=policy.verify_chain(root)
    for name,file in [('primary_lock_sha256','locked_model_selection.json'),('risk_freeze_sha256','risk_policy/risk_freeze.json'),
                      ('calibrated_policies_sha256','risk_policy/calibration/calibrated_policies.json')]:
        policy.require(d[name]==policy.sha(Path(root)/file),'Decision used different policy locks')
    policy.require(meta['query_reference_labels_read'] is False,'Decision metadata indicates query-label use')
    values=np.array([np.inf if value is None else value for value in d['scores']],dtype=float)
    policy.require(values.shape==(len(expected_ids),),'Score vector size differs from query IDs')
    policy.require(np.array_equal(~np.isfinite(values),d['nonfinite_scores']),'Nonfinite score flags differ')
    accepted=np.stack([chain['driver'].sr.acceptance_mask(p,values) for p in chain['calibrated']['policies']])
    policy.require(d['tolerances']==chain['frozen']['tolerances'],'Policy tolerance order changed')
    policy.require(np.array_equal(accepted,np.asarray(d['accepted'],dtype=bool)),'Saved actions differ from the frozen thresholds')
    policy.require(np.array_equal(~accepted,np.asarray(d['needs_refinement'],dtype=bool)),'Saved fallback flags differ')
    c=np.asarray(result['C'],dtype=float);n=3 if chain['family']=='2d' else 6
    policy.require(c.shape==(len(expected_ids),n,n) and np.isfinite(c).all(),'Invalid saved primary predictions')
    policy.require(hashlib.sha256(np.asarray(c,dtype='<f8').tobytes()).hexdigest()==d['correction_sha256'],'Saved correction differs from the decision-bound prediction')
    policy.require(np.all(np.linalg.eigvalsh((c+c.swapaxes(-1,-2))/2)>0),'Saved primary prediction is nonpositive')
    return result,chain


def build_plan(benchmark,model_name='frozen_primary_policy'):
    benchmark=Path(benchmark).resolve();bp=json.loads((benchmark/'benchmark_plan.json').read_text())
    policy.require(bp['schema']=='complete-fem-workflow-timing-v3' and bp['family']=='shell3d','V3 completion requires the fixed V3 shell benchmark')
    summary=json.loads((benchmark/'summary.json').read_text())
    policy.require(summary['status']=='complete','Finish the fixed v3 shell timing before composing policy stages')
    policy.require(summary['plan_sha256']==fem.sha(benchmark/'benchmark_plan.json'),'Benchmark plan changed')
    policy.require(len(summary['jobs'])==len(bp['jobs']),'Completed benchmark omits a planned job')
    expected_jobs={j['index']:j for j in bp['jobs']}
    policy.require(len(expected_jobs)==len(bp['jobs']) and len({r['index'] for r in summary['jobs']})==len(bp['jobs']),'Duplicate benchmark job identifiers')
    for row in summary['jobs']:
        policy.require(row.get('status')=='complete' and row['index'] in expected_jobs,'Incomplete benchmark job')
        policy.require(all(row[key]==expected_jobs[row['index']][key] for key in ['mode','repetition','workflow','geometry_ids','acquisition']),'Measured job differs from frozen benchmark plan')
    fem.verify_frozen_sources(bp)
    matches=[m for m in bp['models'] if m['name']==model_name]
    policy.require(len(matches)==1,'Expected one declared frozen policy model')
    model=matches[0];root=Path(model['config']['case_root']);chain=policy.verify_chain(root,model['model_file'])
    ref=bp['workflows']['referenceonly']
    if chain['target']['reference_level']=='quadratic_reference':
        policy.require(ref['formulation']=='q8' and ref['levels']==['fine'],'Fallback does not use the adopted Q8 target')
        policy.require(bp['target_adoption'] and bp['target_adoption']['sha256']==chain['target']['reference_decision_sha256'],'Benchmark and policy Q8 decisions differ')
    else:
        policy.require(ref['formulation']=='p1' and ref['levels']==[chain['target']['mesh_level']],'Fallback target differs from calibration target')
    tasks=[];files={str(benchmark/'benchmark_plan.json'):fem.sha(benchmark/'benchmark_plan.json'),
                   str(benchmark/'summary.json'):fem.sha(benchmark/'summary.json')}
    for row in summary['jobs']:
        if row.get('status')!='complete' or model_name not in row.get('inference',{}):continue
        path=benchmark/row['directory']/(model_name+'_predictions.json')
        result,_=decision_evidence(path,row['geometry_ids'],root);files[str(path)]=fem.sha(path)
        input_path=benchmark/row['directory']/'records.json'
        policy.require(result['model_metadata']['policy_decisions']['input_records_sha256']==fem.sha(input_path),'Decisions used different input-acquisition records')
        files[str(input_path)]=fem.sha(input_path)
        baseline=[r for r in summary['jobs'] if r.get('status')=='complete' and r['workflow']=='referenceonly'
                  and r['mode']==row['mode'] and r['repetition']==row['repetition'] and r['geometry_ids']==row['geometry_ids']]
        policy.require(len(baseline)==1,'Missing same-cohort/repetition direct-reference timing')
        for i,eps in enumerate(result['model_metadata']['policy_decisions']['tolerances']):
            accepted=result['model_metadata']['policy_decisions']['accepted'][i]
            tasks.append(dict(mode=row['mode'],repetition=row['repetition'],geometry_ids=row['geometry_ids'],
                tolerance=eps,tolerance_index=i,accepted=accepted,rejected_ids=[gid for gid,flag in zip(row['geometry_ids'],accepted) if not flag],
                prediction_file=str(path),prediction_sha256=fem.sha(path),
                decision_sha256=result['model_metadata']['decision_sha256'],
                input_workflow_wall_seconds=row['fem_workflow_wall_seconds'],
                policy_inference_wall_seconds=row['inference'][model_name]['complete_inference_wall_seconds'],
                direct_reference_wall_seconds=baseline[0]['fem_workflow_wall_seconds']))
    policy.require(bool(tasks),'No completed frozen-policy inference jobs found')
    random.Random(fem.v1.SEED+301).shuffle(tasks)
    for i,task in enumerate(tasks):task['index']=i
    dependencies={**chain['paths'],**files}
    for filename in [Path(__file__),Path(fem.__file__),Path(policy.__file__)]:dependencies[str(filename.resolve())]=fem.sha(filename)
    return dict(schema=SCHEMA,benchmark=str(benchmark),benchmark_plan=bp,model_name=model_name,case_root=str(root),
        target=chain['target'],dependencies=dependencies,tasks=tasks,
        timing_unit='seconds',mode='measured_sequential_component_composition_with_actual_fallback_subset',
        decision_source='Already persisted primary/scorer/threshold outputs; no reference errors or timing-based retuning',
        cohort_scope='The original fixed selection timing geometries. These acceptance counts are not independent test results.',
        cost_rule='Every case pays measured input acquisition and complete policy inference; actual rejected cases pay actual fallback FE. Completion includes routing, output assembly and writes.',
        three_rhs_development_budget_claimed=False,selective_ranking_savings_inferred=False)


def verify_plan(plan):
    for path,expected in plan['dependencies'].items():policy.require(fem.sha(path)==expected,'Frozen policy-stage dependency changed: '+Path(path).name)
    fem.verify_frozen_sources(plan['benchmark_plan'])


def complete_task(plan,task,destination,executable,worker_callable=None):
    """Execute the actual post-decision path. Tests inject a solver-free worker."""
    worker_callable=worker_callable or fem.worker_run
    bp=plan['benchmark_plan'];destination=Path(destination)
    policy.require(fem.sha(task['prediction_file'])==task['prediction_sha256'],'Decision/prediction evidence changed')
    # Persist the fixed decisions before any rejected-case reference acquisition.
    destination.mkdir(exist_ok=False);fem.save_json(destination/'decisions_before_reference.json',task)
    started=time.perf_counter()
    result,_=decision_evidence(task['prediction_file'],task['geometry_ids'],plan['case_root'])
    decision=result['model_metadata']['policy_decisions']
    accepted=np.asarray(decision['accepted'][task['tolerance_index']],dtype=bool)
    policy.require(accepted.tolist()==task['accepted'],'Policy actions changed since planning')
    rejected=[gid for gid,flag in zip(task['geometry_ids'],accepted) if not flag]
    policy.require(rejected==task['rejected_ids'],'Rejected subset changed')
    by={g['id']:g for g in bp['selection_geometries']};records=[];statuses=[]
    actual_fe=0.;failures=[];workers=4 if len(rejected)>=4 else 1
    if rejected:
        fem.preflight(workers,bp['allowed_idle_processes'])
        sources={k:v['path'] for k,v in bp['source_files'].items()}
        geometries=[by[gid] for gid in rejected]
        payloads=[dict(source=sources['generator'],family=bp['family'],quadratic=sources.get('quadratic'),adapter=sources.get('adapter'),
            destination=str(destination),worker=i,workers=workers,executable=executable,geometries=geometries[i::workers],
            acquisition=bp['workflows']['referenceonly'],projection=None,allowed=bp['allowed_idle_processes'],owner_pid=os.getpid()) for i in range(workers)]
        t=time.perf_counter()
        if worker_callable is not fem.worker_run:
            # Only the synthetic test injection uses this serial route.
            outputs=[worker_callable(payload) for payload in payloads]
            for rr,ss in outputs:records.extend(rr);statuses.append(ss)
        else:
            with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
                for future in as_completed([pool.submit(fem.worker_run,p) for p in payloads]):
                    try:rr,ss=future.result();records.extend(rr);statuses.append(ss)
                    except BaseException as error:failures.append(repr(error))
        fem.save_json(destination/'fallback_records.json',records);fem.save_json(destination/'worker_statuses.json',statuses)
        actual_fe=time.perf_counter()-t
        policy.require(not failures and len(records)==len(rejected),'Failed actual fallback acquisition; evidence preserved')
        policy.require({r['id'] for r in records}==set(rejected),'Fallback acquired the wrong geometry subset')
    else:
        fem.save_json(destination/'fallback_records.json',[])
    final=np.asarray(result['C'],dtype=float).copy();lookup={r['id']:r for r in records}
    for i,gid in enumerate(task['geometry_ids']):
        if not accepted[i]:final[i]=np.asarray(lookup[gid]['C'])
    policy.require(np.isfinite(final).all(),'Invalid returned policy operator')
    fem.save_json(destination/'policy_returned_operators.json',dict(ids=task['geometry_ids'],C=final.tolist(),
        accepted=accepted.tolist(),tolerance=task['tolerance'],reference_level=plan['target']['reference_level'],
        decision_sha256=task['decision_sha256'],returned_reference_for_rejected_only=True))
    completion=time.perf_counter()-started
    total=task['input_workflow_wall_seconds']+task['policy_inference_wall_seconds']+completion
    out={**task,'status':'complete','accepted_count':int(accepted.sum()),'fallback_count':len(rejected),
        'fallback_workers':workers if rejected else 0,'actual_reference_FE_wall_seconds':actual_fe,
        'policy_completion_wall_seconds':completion,'complete_composed_policy_wall_seconds':total,
        'direct_reference_to_policy_time_ratio':task['direct_reference_wall_seconds']/total,
        'timing_unit':'seconds','query_reference_labels_read_before_decisions':False,
        'operator_accuracy_comparison_performed':False,'selective_ranking_savings_inferred':False,
        'interpretation':'Measured timing-cohort component cost; any accuracy/superiority claim requires the separate frozen error study.'}
    fem.save_json(destination/'completion_timing.json',out);return out


def execute(plan,output,executable):
    reserved=4 if any(len(t['rejected_ids'])>=4 for t in plan['tasks']) else 1
    verify_plan(plan);fem.preflight(reserved,plan['benchmark_plan']['allowed_idle_processes'])
    policy.require(Path(executable).is_file(),'Missing ANSYS executable')
    with (output/'execution.lock').open('x') as stream:stream.write(datetime.now(timezone.utc).isoformat())
    report=dict(schema=SCHEMA,status='running',plan_sha256=fem.sha(output/'benchmark_plan.json'),tasks=[])
    try:
        for task in plan['tasks']:
            verify_plan(plan);fem.preflight(4 if len(task['rejected_ids'])>=4 else 1,plan['benchmark_plan']['allowed_idle_processes'])
            name=f"{task['index']:03d}_{task['mode']}_r{task['repetition']}_eps{task['tolerance']}"
            report['active_task']=dict(index=task['index'],directory=name,geometry_ids=task['geometry_ids'],tolerance=task['tolerance'])
            fem.save_json(output/'summary.json',report)
            report['tasks'].append(complete_task(plan,task,output/name,executable))
            fem.save_json(output/'summary.json',report)
        report['status']='complete'
        report.pop('active_task',None)
    except BaseException as error:
        report.update(status='failed',failure=repr(error),traceback=traceback.format_exc());raise
    finally:fem.save_json(output/'summary.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--benchmark',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--model-name',default='frozen_primary_policy')
    p.add_argument('--ansys');p.add_argument('--run',action='store_true');a=p.parse_args()
    plan=build_plan(a.benchmark,a.model_name);output=a.output.resolve();seal=fem.v1.install_plan(output,plan)
    print(json.dumps(dict(plan=str(output/'benchmark_plan.json'),sha256=seal,tasks=len(plan['tasks']),solver_launched=False)))
    if a.run:
        generator=fem.load_module(plan['benchmark_plan']['source_files']['generator']['path'],'policy_fallback_generator')
        exe=a.ansys or getattr(generator,'exe' if plan['benchmark_plan']['family']=='2d' else 'EXE')
        execute(plan,output,str(exe))
