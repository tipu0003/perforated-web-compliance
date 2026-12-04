"""Add deterministic finite-reference Richardson comparators before locking."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,csv
import numpy as np
import select_2d_models as s
from equivariant_models import contexts,reconstruct

root=Path(__file__).resolve().parent
if (root/'locked_model_selection.json').exists():raise RuntimeError('Cannot change selection comparators after lock')
for name in ['development_models_128','development_models_256','development_models']:
    out=root/name
    if not (out/'selection_summary.json').exists():continue
    report=json.loads((out/'selection_summary.json').read_text());s.configure_case(report['case_family'])
    with np.load(out/'development_selection_predictions.npz') as ar:p={k:ar[k] for k in ar.files}
    additions=[];geometry_rows=[]
    for pair,(lo,hi,hl,hh) in s.PAIRS.items():
        L,H=p[lo+'_FEM'],p[hi+'_FEM'];q=contexts(L,H)
        factor=(hh*hh-s.REFERENCE_H*s.REFERENCE_H)/(hl*hl-hh*hh)
        for form,P in [('linear',H+factor*(H-L)),('log',reconstruct(q,factor*q['D']))]:
            key=pair+'__Richardson_'+form+'_ref_p2';p[key]=P;e,bad=s.errors(P,p['reference'])
            additions.append(dict(name=key,pair=pair,**s.summary(e,bad)))
            geometry_rows.extend(dict(id=str(i),model=key,error=float(v)) for i,v in zip(p['ids'],e))
    keys={r['name'] for r in additions};report['fixed']=[r for r in report['fixed'] if r['name'] not in keys]+additions
    report['Richardson_targets']='Both formal h→0 p=2 extrapolation and exact stated finite-reference mesh-level p=2 extrapolation are reported; neither is calibrated from labels.'
    (out/'selection_summary.json').write_text(json.dumps(report,indent=2));s.write_csv(out/'fixed_comparators.csv',report['fixed'])
    np.savez_compressed(out/'development_selection_predictions.npz',**p)
    with (out/'selection_geometry_errors.csv').open(newline='') as f:old=[r for r in csv.DictReader(f) if r['model'] not in keys]
    s.write_csv(out/'selection_geometry_errors.csv',old+geometry_rows)
    if name=='development_models':print(json.dumps(additions,indent=2))
