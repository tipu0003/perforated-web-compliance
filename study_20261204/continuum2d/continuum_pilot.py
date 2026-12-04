import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
from pathlib import Path
import json, time
import numpy as np
from scipy.stats import qmc
import continuum_fem as fem

ROOT=Path(__file__).resolve().parent
fem.root=ROOT

def energy(P,T):
    l,V=np.linalg.eigh(T)
    W=(V*(1/np.sqrt(l)))@V.T
    return float(np.max(np.abs(np.linalg.eigvalsh(W@(P-T)@W))))

if __name__=='__main__':
    x=qmc.LatinHypercube(5,seed=2026120401).random(12)
    designs=[]
    for i,v in enumerate(x):
        L=5+5*v[0];ry=.12+.28*v[2]
        designs.append(dict(id=f'pilot_{i:03d}',split='pilot',L=float(L),cx=float((.24+.52*v[1])*L),ry=float(ry),rx=float(ry*(.75+.65*v[3])),cy=float((2*v[4]-1)*min(.09,.475-ry))))
    (ROOT/'pilot_designs.json').write_text(json.dumps(designs,indent=2))
    levels=['coarse','mid','fine','extra','reference','refined_reference']
    t=time.perf_counter()
    rows=fem.execute([(g,l) for g in designs for l in levels],'pilot',workers=4)
    grouped={}
    for row in rows:grouped.setdefault(row['id'],{})[row['level']]=row
    errors={l:[] for l in levels[:-1]}
    for gid,r in grouped.items():
        if len(r)!=len(levels):raise RuntimeError(('incomplete',gid,list(r)))
        T=np.array(r['refined_reference']['C'])
        for l in levels[:-1]:errors[l].append(energy(np.array(r[l]['C']),T))
    report=dict(total_seconds=time.perf_counter()-t,operators=len(rows),basis_solves=3*len(rows),errors={l:dict(median_percent=100*float(np.median(e)),max_percent=100*float(max(e)),all_percent=(100*np.array(e)).tolist()) for l,e in errors.items()},median_elements={l:float(np.median([r['nelems'] for r in rows if r['level']==l])) for l in levels})
    (ROOT/'pilot_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
