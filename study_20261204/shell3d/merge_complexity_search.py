"""Merge two pre-test kernel complexities without modifying either archive."""
from pathlib import Path
import argparse,json,csv,shutil
import numpy as np,joblib
import select_2d_models as selection

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);a=p.parse_args();root=a.root
    if (root/'locked_model_selection.json').exists():raise RuntimeError('Refuse selection changes after final lock')
    sources=[root/'development_models_128',root/'development_models_256'];out=root/'development_models';out.mkdir(exist_ok=True)
    reports=[json.loads((d/'selection_summary.json').read_text()) for d in sources]
    if len({r['data_sha256'] for r in reports})!=1:raise RuntimeError('Complexity searches used different data')
    if len({r['acquisition_protocol']['sha256'] for r in reports})!=1:raise RuntimeError('Complexity searches used different acquisition protocols')
    artifacts=[joblib.load(d/'development_best_models.joblib') for d in sources]
    predictions=[]
    for d in sources:
        with np.load(d/'development_selection_predictions.npz') as ar:predictions.append({k:ar[k] for k in ar.files})
    models={k:v for k,v in artifacts[0].items() if k not in reports[0]['best_by_family']}
    merged=dict(predictions[0]);winning={};selections={}
    keys=set().union(*(r['best_by_family'] for r in reports))
    for key in keys:
        available=[i for i,r in enumerate(reports) if key in r['best_by_family']]
        def rank(i):
            z=reports[i]['best_by_family'][key];return z['invalid']>0,z['invalid'],z['score']
        winner=min(available,key=rank);winning[key]=reports[winner]['best_by_family'][key]
        models[key]=artifacts[winner][key];merged[key]=predictions[winner][key];selections[key]=reports[winner]['centers']
    joblib.dump(models,out/'development_best_models.joblib');np.savez_compressed(out/'development_selection_predictions.npz',**merged)
    report=dict(reports[0]);report['best_by_family']=winning;report['centers']=[128,256]
    report['selected_centers_by_family']=selections;report['complexity_sources']=[d.name for d in sources]
    report['grid_trials']=sum(r['grid_trials'] for r in reports)
    report['elapsed_seconds']=sum(r['elapsed_seconds'] for r in reports)
    report['complexity_grid_note']='Both 128 and 256 kernel centers were compared on the same 64 selection geometries before final locking; no calibration/test labels used.'
    report['paired_gains_over_global']={}
    for pair in selection.PAIRS:
        base=selection.errors(merged[pair+'__global_scalar'],merged['reference'])[0]
        for key in winning:
            if key.startswith(pair+'__') or key=='geometry__beam_anchor_spd':
                e=selection.errors(merged[key],merged['reference'])[0]
                report['paired_gains_over_global'][key if key.startswith(pair) else pair+'__beam_anchor_spd']=selection.paired_gain(base,e)
    (out/'selection_summary.json').write_text(json.dumps(report,indent=2))
    allsearch=[]
    for d in sources:
        for name in ['selection_search.csv','beam_baseline_grid.csv']:
            if (d/name).exists():
                with (d/name).open(newline='') as f:allsearch.extend(list(csv.DictReader(f)))
    selection.write_csv(out/'selection_search.csv',allsearch)
    rows=[]
    for key,pp in merged.items():
        if key in ['ids','geometry','reference']:continue
        e=selection.errors(pp,merged['reference'])[0]
        rows.extend(dict(id=str(i),model=key,error=float(v)) for i,v in zip(merged['ids'],e))
    selection.write_csv(out/'selection_geometry_errors.csv',rows)
    for name in ['fixed_comparators.csv','oracle_expressivity.csv','oracle_summary.json','observed_order_Richardson.csv']:
        if (sources[0]/name).exists():shutil.copy2(sources[0]/name,out/name)
    selected_ablation=[]
    for d,r in zip(sources,reports):
        with (d/'fine_target_ablation.csv').open(newline='') as f:
            for row in csv.DictReader(f):
                if selections.get(row['name'])==r['centers']:
                    row['centers']=r['centers'];selected_ablation.append(row)
    selection.write_csv(out/'fine_target_ablation.csv',selected_ablation)
    print(json.dumps({'status':'merged_pretest_selection','trials':report['grid_trials'],'best_by_family':winning},indent=2))

if __name__=='__main__':main()
