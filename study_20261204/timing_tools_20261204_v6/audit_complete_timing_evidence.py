"""Read-only post-run gate for complete costs, actual RHS and preserved raw evidence."""
from pathlib import Path
import argparse,json,re
import numpy as np
import benchmark_complete_workflows_v2 as engine

def require(ok,message):
    if not ok:raise ValueError(message)

def audit(root):
    root=Path(root);plan=json.loads((root/'benchmark_plan.json').read_text());summary=json.loads((root/'summary.json').read_text())
    require(plan['schema'] in ('complete-fem-workflow-timing-v3','complete-plane-q8-workflow-timing-v1'),'Unsupported timing plan')
    require(summary['status']=='complete','Timing is incomplete or failed; preserve the run')
    require(summary['plan_sha256']==engine.sha(root/'benchmark_plan.json'),'Timing plan changed')
    engine.verify_frozen_sources(plan)
    expected={j['index']:j for j in plan['jobs']};seen=set();operators=rhs=0;warning_logs=[];prediction_flags=[]
    require(len(summary['jobs'])==len(expected),'Missing or extra jobs')
    for row in summary['jobs']:
        require(row['index'] in expected and row['index'] not in seen,'Duplicate/unknown job');seen.add(row['index']);job=expected[row['index']]
        require(row['status']=='complete' and all(row[k]==job[k] for k in ('mode','repetition','workflow','geometry_ids','acquisition')),'Measured job differs from sealed plan')
        dest=root/row['directory'];merged=json.loads((dest/'records.json').read_text());actual=[];spec=job['acquisition']
        required={(gid,l) for gid in job['geometry_ids'] for l in spec['levels']}
        require(len(merged)==len(required) and {(r['id'],r['level']) for r in merged}==required,'Incomplete/duplicate input operators')
        for w in range(job['workers']):
            worker=dest/('worker_%02d'%w);status=json.loads((worker/'status.json').read_text());require(status['success'] and status['passed'],'Worker failed')
            log=(worker/'batch.out').read_text(errors='replace');require(engine.inspect_solver_log(log,0)['passed'],'Raw solver trace fails inherited guards')
            literals=len(re.findall(r'\*\*\*\s+WARNING\s+\*\*\*',log,re.I))
            if literals:warning_logs.append(dict(file=str(worker/'batch.out'),sha256=engine.sha(worker/'batch.out'),literal_warnings=literals,summary_counts=status['warning_counts']))
            manifest=json.loads((worker/'manifest.json').read_text());local=json.loads((worker/'records.json').read_text())
            require(len(manifest)==len(local),'Worker raw request/record counts differ');by={r['tag']:r for r in local}
            for req in manifest:
                require(req['tag'] in by,'Missing worker response');record=by[req['tag']]
                inp=worker/(req['tag']+'.inp');require(engine.sha(inp)==req['input_sha256']==record['input_sha256'],'APDL input changed')
                solves=sum(line.strip().upper()=='SOLVE' for line in inp.read_text().splitlines())
                n=3 if plan['family']=='2d' else 6;expected_rhs=n if spec['rhs']=='basis' else 3
                require(solves==expected_rhs,'Actual solver RHS count differs from charged workflow')
                require(record['rhs']==spec['rhs'] and record['formulation']==spec['formulation'],'Formulation/RHS identity changed')
                checked=engine.validate_response(np.loadtxt(worker/(req['tag']+'.txt')),n,spec['rhs'],None if plan['projection'] is None else plan['projection']['P'])
                for key in ('C',) if spec['rhs']=='basis' else ('Y','P','projected_C'):
                    require(np.array_equal(np.asarray(checked[key]),np.asarray(record[key])),'Recorded response differs from unchanged raw output')
                operators+=1;rhs+=solves;actual.append(record)
        require(sorted(actual,key=lambda r:(r['id'],r['level']))==merged,'Worker/merged records differ')
        require(row['fem_workflow_wall_seconds']>0,'Missing measured FE acquisition cost')
        declared={m['name']:m for m in plan['models'] if m['workflow']==job['workflow']}
        require(set(row['inference'])==set(declared),'Missing/extra model timings')
        for name,result in row['inference'].items():
            require(result['complete_inference_wall_seconds']>0,'Missing complete cold inference cost')
            total=row['fem_workflow_wall_seconds']+result['complete_inference_wall_seconds']
            require(abs(result['sequential_complete_method_seconds']-total)<=1e-9*max(total,1),'Standalone method does not pay full measured acquisition')
            pred=json.loads((dest/(name+'_predictions.json')).read_text());require(pred['ids']==job['geometry_ids'],'Prediction cohort changed')
            require(np.isfinite(np.asarray(pred['C'])).all(),'Nonfinite model predictions')
            if pred['nonpositive_operator_count'] or pred['nonsymmetric_operator_count']:
                prediction_flags.append(dict(job=row['index'],model=name,nonpositive=pred['nonpositive_operator_count'],nonsymmetric=pred['nonsymmetric_operator_count']))
    expected_ops=sum(len(j['geometry_ids'])*len(j['levels']) for j in plan['jobs'])
    expected_rhs=sum(len(j['geometry_ids'])*j['acquisition']['actual_rhs_per_geometry'] for j in plan['jobs'])
    require((operators,rhs)==(expected_ops,expected_rhs),'Complete actual acquisition budget differs')
    return dict(status='REVIEW_REQUIRED_LITERAL_WARNINGS' if warning_logs else 'PASS',plan_sha256=engine.sha(root/'benchmark_plan.json'),
        jobs=len(seen),operators=operators,actual_rhs=rhs,literal_warning_logs=warning_logs,competing_prediction_flags=prediction_flags,
        all_actual_inputs_hashed=True,all_raw_responses_reparsed=True,standalone_full_acquisition_charged=True,
        unknown_offline_costs_remain_null=True,accuracy_or_superiority_claim=False,
        warning_rule='Inherited runner checks warning summaries, not late literal warning markers. Any literal warning needs explicit independent review before reporting; this audit neither removes warnings nor accepts them.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    report=audit(a.root)
    with a.output.open('xb') as f:f.write(engine.encoded(report))
    print(json.dumps(report))
if __name__=='__main__':main()
