"""Append target-independent observed-order three-mesh comparators pre-lock."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,csv,numpy as np
import select_2d_models as s
from richardson_baselines import observed_log_richardson
root=Path(__file__).resolve().parent
if (root/'locked_model_selection.json').exists():raise RuntimeError('Cannot alter selection after lock')
for name in ['development_models_128','development_models_256','development_models']:
    out=root/name
    if not (out/'selection_summary.json').exists():continue
    report=json.loads((out/'selection_summary.json').read_text());s.configure_case(report['case_family'])
    with np.load(out/'development_selection_predictions.npz') as ar:p={k:ar[k] for k in ar.files}
    hc,hm=s.PAIRS['coarse_mid'][2:];hf=s.PAIRS['mid_fine'][3];adds=[];rows=[]
    for label,ht in [('continuum',0.),('ref',s.REFERENCE_H)]:
        pred,meta=observed_log_richardson(p['coarse_FEM'],p['mid_FEM'],p['fine_FEM'],hc,hm,hf,ht)
        key='three_mesh__Richardson_log_observed_'+label;p[key]=pred;e,bad=s.errors(pred,p['reference'])
        adds.append(dict(name=key,pair='three_mesh',**s.summary(e,bad)))
        rows.extend(dict(id=str(i),model=key,error=float(v)) for i,v in zip(p['ids'],e))
    keys={a['name'] for a in adds};report['fixed']=[r for r in report['fixed'] if r['name'] not in keys]+adds
    report['observed_order_Richardson']=dict(fallback_count=int(meta['fallback'].sum()),n=len(meta['order']),order_min=float(meta['order'].min()),order_median=float(np.median(meta['order'])),order_max=float(meta['order'].max()),bracket=[.5,6.],fallback_order=2.)
    s.write_csv(out/'observed_order_Richardson.csv',[dict(id=str(i),order=float(v),fallback=bool(f),ratio=float(r)) for i,v,f,r in zip(p['ids'],meta['order'],meta['fallback'],meta['ratio'])])
    (out/'selection_summary.json').write_text(json.dumps(report,indent=2));s.write_csv(out/'fixed_comparators.csv',report['fixed'])
    np.savez_compressed(out/'development_selection_predictions.npz',**p)
    with (out/'selection_geometry_errors.csv').open(newline='') as f:old=[r for r in csv.DictReader(f) if r['model'] not in keys]
    s.write_csv(out/'selection_geometry_errors.csv',old+rows)
    if name=='development_models':print(json.dumps(dict(metrics=adds,diagnostics=report['observed_order_Richardson']),indent=2))
