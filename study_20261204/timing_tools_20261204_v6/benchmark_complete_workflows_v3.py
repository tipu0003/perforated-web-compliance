"""Plan-first shell timing with P1 and Q8 correction-input routes.

The fixed 16 selection geometries, four single-query IDs and three repetitions
are inherited from the existing anchored plan. V1/v2 and frozen 2D artifacts are
not modified. No solver starts without --run. Fine Q8 is reference-only.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
import json
import multiprocessing
import os
from pathlib import Path
import random
import time
import traceback
import benchmark_complete_workflows_v2 as v2
import timing_locked_model_adapter_v3 as model_api

SCHEMA='complete-fem-workflow-timing-v3'
ROOT=Path(__file__).resolve().parent
sha=v2.sha
save_json=v2.save_json


def build_plan(family,ledger,source,mode='both',*,quadratic=None,adapter=None,decision=None,
               validator=None,anchor_plan=None,projection_archive=None,inference_manifest=None,allowed_idle_pids=()):
    if family!='shell3d':raise ValueError('V3 is shell-only; preserve the frozen 2D timing workflow')
    if anchor_plan is None:raise ValueError('V3 requires the existing fixed selection timing plan')
    plan=v2.build_plan(family,ledger,source,mode,quadratic=quadratic,adapter=adapter,decision=decision,
        validator=validator,anchor_plan=anchor_plan,projection_archive=projection_archive,
        inference_manifest=None,allowed_idle_pids=allowed_idle_pids)
    workflows=plan['workflows']
    workflows['quadratic_coarse_mid']=dict(formulation='q8',levels=['coarse','mid'],rhs='basis',
        purpose='two_Q8_input_correction_acquisition',nominal_h_m=[.16,.08])
    workflows['q8_midonly']['purpose']='classical_control_and_one_anchor_graph_input'
    plan['workflow_aliases']['quadratic_midonly']='q8_midonly'
    for workflow,spec in workflows.items():
        spec['actual_rhs_per_geometry']=len(spec['levels'])*(6 if spec['rhs']=='basis' else 3)
        spec['model_input_levels']=(['quadratic_'+s for s in spec['levels']] if spec['formulation']=='q8' else list(spec['levels']))
        if any(x not in ('coarse','mid','fine','quadratic_coarse','quadratic_mid') for x in spec['model_input_levels']):
            spec['model_input_levels']=[]
        if spec['formulation']=='q8' and 'fine' in spec['levels']:spec['model_input_levels']=[]
        if spec['rhs']!='basis':spec['model_input_levels']=[]
    models=v2.locked_models(inference_manifest)
    for model in models:
        if not plan['target_adoption']:
            raise ValueError('Frozen Q8-target model timing requires the explicit adopted reference decision')
        if model_api.frozen_reference_hash(model.get('config',{}))!=plan['target_adoption']['sha256']:
            raise ValueError('Frozen model reference differs from the timing reference adoption')
        workflow=plan['workflow_aliases'].get(model['workflow'],model['workflow'])
        if workflow not in workflows:raise ValueError('Unknown measured acquisition workflow')
        levels=model_api.required_levels(model.get('config',{}))
        if levels!=workflows[workflow]['model_input_levels']:
            raise ValueError('Inference input route does not match its measured FE acquisition: '+model['name'])
        if not levels or 'quadratic_fine' in levels or 'quadratic_reference' in levels:
            raise ValueError('Reference and partial-label acquisitions cannot be inference inputs')
        model['workflow']=workflow;model['required_FE_levels']=levels
        model['actual_input_rhs_per_geometry']=6*len(levels)
    rng=random.Random(v2.v1.SEED+200);jobs=[];ids=[g['id'] for g in plan['selection_geometries']]
    for which in (['batch','single'] if mode=='both' else [mode]):
        for repetition in range(1,4):
            combinations=[(w,None) for w in workflows] if which=='batch' else [(w,gid) for gid in plan['single_query_ids'] for w in workflows]
            rng.shuffle(combinations)
            for name,gid in combinations:
                jobs.append(dict(index=len(jobs),mode=which,repetition=repetition,workflow=name,
                    levels=workflows[name]['levels'],workers=4 if which=='batch' else 1,
                    geometry_ids=ids if gid is None else [gid],acquisition=workflows[name]))
    sources=plan['source_files']
    sources['benchmark_v3']=dict(path=str(Path(__file__).resolve()),sha256=sha(__file__))
    sources['model_adapter_v3']=dict(path=str(Path(model_api.__file__).resolve()),sha256=sha(model_api.__file__))
    sources['model_adapter_base']=dict(path=str(ROOT/'timing_locked_model_adapter.py'),sha256=sha(ROOT/'timing_locked_model_adapter.py'))
    sources['anchor_timing_plan']=dict(path=str(Path(anchor_plan).resolve()),sha256=sha(anchor_plan))
    if inference_manifest:sources['inference_manifest']=dict(path=str(Path(inference_manifest).resolve()),sha256=sha(inference_manifest))
    plan.update(schema=SCHEMA,jobs=jobs,models=models,benchmark_script_sha256=sha(__file__),
        model_inference_measured_separately=bool(models),
        v3_extension=dict(pair='quadratic_coarse_mid',input_levels=['quadratic_coarse','quadratic_mid'],
            input_nominal_h_m=[.16,.08],reference_not_input='quadratic_reference (SHELL281 fine, h=0.04 m)',
            q8_pair_actual_solver_rhs_per_geometry=12,graph_q8_mid_actual_solver_rhs_per_geometry=6,
            q8_pair_complete_batch_acquisition_measured=True,standalone_timings_summed_as_pair_estimate=False,
            fixed_cases_and_repetitions=True,no_test_informed_timing_case_selection=True),
        q8_scope='SHELL281 coarse/mid fixed controls and explicitly declared two-input correction route. Q8 mid alone supports the transductive graph anchor. Fine is reference-only and requires the unchanged adoption gate for reference aliasing.')
    return plan


def execute_plan(plan,output,executable,plan_sha):
    """V3 schema wrapper with unchanged guarded V2 worker/inference semantics."""
    v2.verify_frozen_sources(plan);v2.preflight(4 if plan['mode']!='single' else 1,plan['allowed_idle_processes'])
    if not Path(executable).is_file():raise FileNotFoundError(executable)
    with (output/'execution.lock').open('x') as stream:stream.write(datetime.now(timezone.utc).isoformat())
    summary=dict(schema=SCHEMA,plan_sha256=plan_sha,status='running',hardware=v2.v1.hardware_metadata(),jobs=[],started_utc=datetime.now(timezone.utc).isoformat())
    byid={g['id']:g for g in plan['selection_geometries']};sources={k:v['path'] for k,v in plan['source_files'].items()}
    try:
        for job in plan['jobs']:
            v2.verify_frozen_sources(plan);v2.preflight(job['workers'],plan['allowed_idle_processes'])
            name='%03d_%s_r%d_%s'%(job['index'],job['mode'],job['repetition'],job['workflow'])
            dest=output/name;dest.mkdir(exist_ok=False);geometries=[byid[k] for k in job['geometry_ids']]
            row=dict(job,status='running',directory=name,inference={});summary['jobs'].append(row);save_json(output/'summary.json',summary)
            print('START',name,flush=True)
            payloads=[dict(source=sources['generator'],family=plan['family'],quadratic=sources.get('quadratic'),
                adapter=sources.get('adapter'),destination=str(dest),worker=i,workers=job['workers'],executable=executable,
                geometries=geometries[i::job['workers']],acquisition=job['acquisition'],projection=plan['projection']['P'],
                allowed=plan['allowed_idle_processes'],owner_pid=os.getpid()) for i in range(job['workers'])]
            records,statuses,failures=[],[],[];started=time.perf_counter()
            with ProcessPoolExecutor(max_workers=job['workers'],mp_context=multiprocessing.get_context('spawn')) as pool:
                for future in as_completed([pool.submit(v2.worker_run,p) for p in payloads]):
                    try:rr,ss=future.result();records.extend(rr);statuses.append(ss)
                    except BaseException as error:failures.append(repr(error))
            save_json(dest/'records.json',sorted(records,key=lambda r:(r['id'],r['level'])))
            save_json(dest/'worker_statuses.json',sorted(statuses,key=lambda s:s['worker']))
            row['fem_workflow_wall_seconds']=time.perf_counter()-started
            row['amortized_wall_seconds_per_geometry']=row['fem_workflow_wall_seconds']/len(geometries)
            requested=len(geometries)*len(job['levels'])
            row.update(requested_records=requested,successful_records=len(records),failures=failures,
                actual_rhs_requested=len(geometries)*job['acquisition']['actual_rhs_per_geometry'])
            row['status']='failed' if failures or len(records)!=requested else 'complete';save_json(dest/'timing_summary.json',row)
            if row['status']!='complete':raise RuntimeError('Failed timing job preserved: '+name)
            for model in [m for m in plan['models'] if m['workflow']==job['workflow']]:
                v2.preflight(1,plan['allowed_idle_processes']);start=time.perf_counter()
                with ProcessPoolExecutor(max_workers=1,mp_context=multiprocessing.get_context('spawn')) as pool:
                    measured=pool.submit(v2.inference_worker,dict(model=model,geometries=geometries,
                        records_file=str(dest/'records.json'),output_file=str(dest/(model['name']+'_predictions.json')),family=plan['family'])).result()
                measured['complete_inference_wall_seconds']=time.perf_counter()-start
                measured['sequential_complete_method_seconds']=row['fem_workflow_wall_seconds']+measured['complete_inference_wall_seconds']
                row['inference'][model['name']]=measured
            save_json(dest/'timing_summary.json',row)
            summary['grouped_fem']=v2.v1.grouped_summary(summary['jobs'])
            summary['method_amortization']=v2.summarize_methods(plan,summary['jobs'])
            summary['actual_mixed_basis_checks']=v2.verify_partial_pairs(plan,summary['jobs'],output)
            save_json(output/'summary.json',summary);print('END',name,row['fem_workflow_wall_seconds'],flush=True)
        summary['status']='complete'
    except BaseException as error:
        if summary['jobs']:
            summary['jobs'][-1].update(status='failed',post_acquisition_failure=repr(error))
            save_json(output/summary['jobs'][-1]['directory']/'timing_summary.json',summary['jobs'][-1])
        summary.update(status='failed',failure=repr(error),traceback=traceback.format_exc());raise
    finally:
        summary['ended_utc']=datetime.now(timezone.utc).isoformat();save_json(output/'summary.json',summary)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--family',choices=['shell3d'],default='shell3d')
    for name in ('ledger','source','output','quadratic-source','q8-adapter','anchor-plan'):ap.add_argument('--'+name,type=Path,required=True)
    for name in ('q8-decision','decision-validator','projection-archive','inference-manifest'):ap.add_argument('--'+name,type=Path)
    ap.add_argument('--mode',choices=['both','batch','single'],default='both');ap.add_argument('--ansys');ap.add_argument('--run',action='store_true')
    ap.add_argument('--allow-idle-pid',action='append',type=int,default=[])
    a=ap.parse_args();import psutil
    allowed=[dict(pid=p,create_time=psutil.Process(p).create_time()) for p in a.allow_idle_pid]
    plan=build_plan(a.family,a.ledger,a.source,a.mode,quadratic=a.quadratic_source,adapter=a.q8_adapter,
        decision=a.q8_decision,validator=a.decision_validator,anchor_plan=a.anchor_plan,
        projection_archive=a.projection_archive,inference_manifest=a.inference_manifest,allowed_idle_pids=allowed)
    output=a.output.resolve();plan_sha=v2.v1.install_plan(output,plan)
    print(json.dumps(dict(plan=str(output/'benchmark_plan.json'),sha256=plan_sha,jobs=len(plan['jobs']),solver_launched=False)),flush=True)
    if a.run:
        source=v2.load_module(a.source,'timing_v3_cli_source');execute_plan(plan,output,str(a.ansys or source.EXE),plan_sha)


if __name__=='__main__':main()
