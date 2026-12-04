"""Append a prespecified stronger analytical-anchor comparator to development.

Only fit/selection records are read. Existing fitted candidates are not changed.
Run after the main model-selection grid, before final locking.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,time,hashlib,argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np,joblib
import select_2d_models as selection
from beam_anchor_baseline import BeamAnchoredSPD,beam_operators

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--out-name',default='development_models');a=p.parse_args()
    root=a.root;out=root/a.out_name;report=json.loads((out/'selection_summary.json').read_text())
    if (root/'locked_model_selection.json').exists():raise RuntimeError('Cannot add/tune baseline after final lock')
    selection.configure_case('continuum2d');ids,sp,x,m=selection.load_records(root/'development'/'records.json')
    if hashlib.sha256((root/'development'/'records.json').read_bytes()).hexdigest()!=report['data_sha256']:raise RuntimeError('Development data changed')
    fit=np.flatnonzero(sp=='fit');val=np.flatnonzero(sp=='selection');target=m['refined_reference'];rows=[]
    def task(c):
        ridge,gm=c;start=time.perf_counter();mdl=BeamAnchoredSPD(ridge=ridge,gamma=gm/x.shape[1],max_centers=report['centers'])
        mdl.fit(None,None,target[fit],x[fit]);pred=mdl.predict(None,None,x[val]);e,invalid=selection.errors(pred,target[val])
        return dict(pair='geometry',family='beam_anchor_spd',ridge=ridge,gamma_multiplier=gm,centers=report['centers'],eligible_primary=(invalid==0),**selection.summary(e,invalid),elapsed_s=time.perf_counter()-start),mdl,pred
    configs=[(r,g) for r in [1e-6,1e-4,1e-2,1.] for g in [.1,.4,1.6,6.4]]
    best=None
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row,mdl,pred in pool.map(task,configs):
            rows.append(row)
            if best is None or row['score']<best[0]['score']:best=(row,mdl,pred)
    key='geometry__beam_anchor_spd';models=joblib.load(out/'development_best_models.joblib');models[key]=best[1]
    joblib.dump(models,out/'development_best_models.joblib')
    with np.load(out/'development_selection_predictions.npz') as ar:preds={k:ar[k] for k in ar.files}
    preds[key]=best[2];preds['analytical_beam']=beam_operators(x[val]);np.savez_compressed(out/'development_selection_predictions.npz',**preds)
    selection.write_csv(out/'beam_baseline_grid.csv',rows)
    report['best_by_family'][key]=best[0];report['grid_trials']+=len(configs)
    timing=[]
    for _ in range(5):
        t0=time.perf_counter();beam_operators(x[val]);quad=time.perf_counter()-t0
        t0=time.perf_counter();best[1].predict(None,None,x[val]);total=time.perf_counter()-t0
        timing.append(dict(analytical_quadrature_seconds=quad,analytical_plus_model_seconds=total,n=len(val)))
    report['beam_anchor_timing']=dict(repeats=timing,notes='Prediction includes fresh 2401-point section quadrature; timings under concurrent other research workloads, not final isolated benchmark')
    for pair in selection.PAIRS:
        global_e=selection.errors(preds[pair+'__global_scalar'],target[val])[0]
        report['paired_gains_over_global'][pair+'__beam_anchor_spd']=selection.paired_gain(global_e,selection.errors(best[2],target[val])[0])
    e,invalid=selection.errors(preds['analytical_beam'],target[val]);report['fixed'].append(dict(name='analytical_beam',pair='none',**selection.summary(e,invalid)))
    (out/'selection_summary.json').write_text(json.dumps(report,indent=2))
    selection.write_csv(out/'fixed_comparators.csv',report['fixed'])
    import csv
    with (out/'selection_geometry_errors.csv').open(newline='') as f:allrows=list(csv.DictReader(f))
    for name in [key,'analytical_beam']:
        ee=selection.errors(preds[name],target[val])[0]
        allrows.extend(dict(id=str(i),model=name,error=float(v)) for i,v in zip(ids[val],ee))
    selection.write_csv(out/'selection_geometry_errors.csv',allrows)
    print('BEAM_COMPARATOR',json.dumps(best[0]),flush=True)
    print('BASELINE_COMPLETE',json.dumps(report['beam_anchor_timing']),flush=True)

if __name__=='__main__':main()
