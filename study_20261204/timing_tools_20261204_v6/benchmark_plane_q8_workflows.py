"""New plan-first plane timing extension with both strong quadratic controls.

Retains the original sixteen selection and four single-query geometries and
three repetitions. All eight workflows receive one new sealed joint randomized
order before any measurements. The unchanged V2 executor measures complete FE
acquisition and separate cold frozen-model inference; planning starts no solver.
"""
from pathlib import Path
import argparse,json,random
import benchmark_complete_workflows_v2 as v2
import timing_locked_plane_model_adapter as model_api

SCHEMA='complete-plane-q8-workflow-timing-v1'
ORDER_SEED=v2.v1.SEED+400

def build_plan(ledger,source,mode='both',*,quadratic,adapter,anchor_plan,inference_manifest=None,allowed_idle_pids=()):
    if anchor_plan is None:raise ValueError('An anchored original V1 timing plan is required')
    if v2.sha(source)!='58c00dddae14a006c6790ac9d43adccf01fb774c4552ce2b90aa49ebeed05343':raise ValueError('Frozen plane FE generator changed')
    if v2.sha(quadratic)!='3697b6dfa03e5ff29c01e00487caa50c8f3e2d7addd9d6bff3cfb5ddde05df17':raise ValueError('Audited quadratic FE generator changed')
    plan=v2.build_plan('2d',ledger,source,mode,anchor_plan=anchor_plan,allowed_idle_pids=allowed_idle_pids)
    workflows=plan['workflows']
    for level,h in [('coarse',.22),('mid',.15)]:
        workflows['q8_'+level+'only']=dict(formulation='q8',levels=[level],rhs='basis',
            purpose='fixed_PLANE183_classical_comparator',nominal_corner_h_m=h)
    for spec in workflows.values():spec['actual_rhs_per_geometry']=3*len(spec['levels'])
    models=v2.locked_models(inference_manifest)
    for model in models:
        if Path(model['adapter']).resolve()!=Path(model_api.__file__).resolve():raise ValueError('Use the lock-bound plane inference adapter')
        levels=model_api.required_levels(model['config']);workflow=model['workflow']
        if workflow not in workflows or workflows[workflow]['formulation']!='p1' or workflows[workflow]['levels']!=levels:
            raise ValueError('Frozen model inputs do not match the measured charged workflow')
        model['required_FE_levels']=levels;model['actual_input_rhs_per_geometry']=3*len(levels)
    rng=random.Random(ORDER_SEED);jobs=[];ids=[g['id'] for g in plan['selection_geometries']]
    for mode_name in (['batch','single'] if mode=='both' else [mode]):
        for rep in range(1,4):
            combinations=[(name,None) for name in workflows] if mode_name=='batch' else [(name,gid) for gid in plan['single_query_ids'] for name in workflows]
            rng.shuffle(combinations)
            for name,gid in combinations:
                jobs.append(dict(index=len(jobs),mode=mode_name,repetition=rep,workflow=name,levels=workflows[name]['levels'],
                    workers=4 if mode_name=='batch' else 1,geometry_ids=ids if gid is None else [gid],acquisition=workflows[name]))
    for name,path in [('plane_extension',__file__),('quadratic',quadratic),('adapter',adapter),
            ('anchor_timing_plan',anchor_plan),('model_adapter_plane',model_api.__file__),
            ('model_adapter_base',Path(model_api.__file__).parent/'timing_locked_model_adapter.py')]:
        plan['source_files'][name]=dict(path=str(Path(path).resolve()),sha256=v2.sha(path))
    if inference_manifest:plan['source_files']['inference_manifest']=dict(path=str(Path(inference_manifest).resolve()),sha256=v2.sha(inference_manifest))
    plan.update(schema=SCHEMA,executor_schema=v2.SCHEMA,jobs=jobs,models=models,benchmark_script_sha256=v2.sha(__file__),
        model_inference_measured_separately=bool(models),joint_workflow_order_seed=ORDER_SEED,
        reference_alias='PLANE182 refined_reference h=0.02625 m; unchanged frozen plane target',
        q8_scope='PLANE183 coarse and middle classical controls, each with three actual basis-load solves; no new plane learned model or target.',
        sign_convention='PLANE183 positive FY/positive observation and PLANE182 negative FY/negative observation produce the same compliance coordinates. No physical field-sign comparison is made.',
        extension_claim='Original cases, repetitions, source files and frozen models remain unchanged. All eight workflows are jointly ordered before timing; prior measurements are not spliced into this comparison.')
    return plan

def execute_plan(plan,output,executable,plan_sha):
    # V2's exact idle, solver, reciprocity/SPD, cold-process and failure semantics
    # are retained. Only the newly created summary records this wrapper schema.
    try:return v2.execute_plan(plan,output,executable,plan_sha)
    finally:
        path=Path(output)/'summary.json'
        if path.exists():
            summary=json.loads(path.read_text());summary['executor_schema']=summary['schema'];summary['schema']=SCHEMA
            summary['joint_workflow_order_seed']=ORDER_SEED;v2.save_json(path,summary)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['ledger','source','quadratic-source','q8-adapter','anchor-plan','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--mode',choices=['both','batch','single'],default='both');p.add_argument('--inference-manifest',type=Path)
    p.add_argument('--ansys');p.add_argument('--run',action='store_true');p.add_argument('--allow-idle-pid',action='append',type=int,default=[])
    a=p.parse_args();import psutil
    allowed=[dict(pid=pid,create_time=psutil.Process(pid).create_time()) for pid in a.allow_idle_pid]
    plan=build_plan(a.ledger,a.source,a.mode,quadratic=a.quadratic_source,adapter=a.q8_adapter,anchor_plan=a.anchor_plan,inference_manifest=a.inference_manifest,allowed_idle_pids=allowed)
    output=a.output.resolve();seal=v2.v1.install_plan(output,plan)
    print(json.dumps(dict(plan=str(output/'benchmark_plan.json'),sha256=seal,jobs=len(plan['jobs']),solver_launched=False)),flush=True)
    if a.run:
        source=v2.load_module(a.source,'timing_plane_cli_source')
        execute_plan(plan,output,str(a.ansys or source.exe),seal)
if __name__=='__main__':main()
