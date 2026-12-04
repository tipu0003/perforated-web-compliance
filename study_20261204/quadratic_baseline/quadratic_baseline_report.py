"""Compare the preregistered quadratic pilot against existing linear FE records."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parent

def metrics(pred,ref):
    pred=np.asarray(pred);ref=np.asarray(ref)
    eig,V=np.linalg.eigh(ref);assert eig.min()>0
    W=(V/np.sqrt(eig))@V.T
    D=W@(pred-ref)@W;D=(D+D.T)/2
    de=np.linalg.eigvalsh(D)
    return dict(frobenius_pct=float(np.linalg.norm(pred-ref)/np.linalg.norm(ref)*100),
        worst_energy_pct=float(abs(de).max()*100),energy_min_pct=float(de.min()*100),energy_max_pct=float(de.max()*100))

def make_report(root=ROOT):
    base=root.parent
    p2=json.loads((root/'pilot'/'records.json').read_text())
    linear2=json.loads((base/'continuum2d'/'development'/'records.json').read_text())
    linear3=[]
    for name in ['pilot','extra','ultra']:
        linear3 += json.loads((base/'shell3d'/name/'records.json').read_text())
    source={'2d':linear2,'3d':linear3}
    out=[];targets=[]
    ids={kind:sorted({r['id'] for r in p2 if r['kind']==kind}) for kind in ['2d','3d']}
    for kind,linear in source.items():
        reflevel='refined_reference' if kind=='2d' else 'ultra'
        bykey={(r['id'],r['level']):r for r in linear}
        for id in ids[kind]:
            ref=bykey[id,reflevel];targets.append(dict(kind=kind,**ref))
            for order,data in [('quadratic',p2),('linear',linear)]:
                for r in data:
                    if r['id']!=id or r['level'] not in ['coarse','mid','fine']:continue
                    out.append(dict(kind=kind,id=id,order=order,level=r['level'],reference_level=reflevel,
                        nnodes=r['nnodes'],nelems=r['nelems'],ndof_total=r['nnodes']*(2 if kind=='2d' else 6),
                        nports=3 if kind=='2d' else 6,case_wall_seconds=r.get('case_wall_seconds'),
                        reciprocity=r['reciprocity'],**metrics(r['C'],ref['C'])))
            before='extra'
            out.append(dict(kind=kind,id=id,order='reference_change',level=before,reference_level=reflevel,
                nnodes=bykey[id,before]['nnodes'],nelems=bykey[id,before]['nelems'],
                **metrics(bykey[id,before]['C'],ref['C'])))
    groups=[]
    for kind in ids:
        for order in ['quadratic','linear','reference_change']:
            for level in ['coarse','mid','fine','extra']:
                sub=[r for r in out if (r['kind'],r['order'],r['level'])==(kind,order,level)]
                if not sub:continue
                groups.append(dict(kind=kind,order=order,level=level,n=len(sub),
                    mean_energy_pct=float(np.mean([r['worst_energy_pct'] for r in sub])),
                    max_energy_pct=max(r['worst_energy_pct'] for r in sub),
                    mean_frobenius_pct=float(np.mean([r['frobenius_pct'] for r in sub])),
                    min_nodes=min(r['nnodes'] for r in sub),max_nodes=max(r['nnodes'] for r in sub)))
    report=dict(groups=groups,rows=out,timing_caveat='Concurrent pilot, not a formal runtime benchmark.',
        geometry_caveat='Quadratic ellipse mids are projected; linear references retain small polygonal geometry bias.')
    (root/'pilot_comparison.json').write_text(json.dumps(report,indent=2))
    (root/'pilot_reference_records.json').write_text(json.dumps(targets,indent=2))
    print(json.dumps(dict(groups=groups),indent=2))
    return report

if __name__=='__main__':make_report()
