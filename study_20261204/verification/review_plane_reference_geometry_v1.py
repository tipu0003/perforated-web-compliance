"""Check the complete bilinear reference meshes without solving or fitting."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import argparse,json,hashlib,sys,importlib.util
from pathlib import Path
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();root=a.root.resolve();source=root/'continuum2d/continuum_fem.py'
    assert sha(source)=='58c00dddae14a006c6790ac9d43adccf01fb774c4552ce2b90aa49ebeed05343'
    spec=importlib.util.spec_from_file_location('fem_reference_geometry_source',source);fem=importlib.util.module_from_spec(spec);spec.loader.exec_module(fem)
    path=root/'continuum2d/reference_audit/records.json';rows=json.loads(path.read_text());assert len(rows)==24;out=[]
    for r in rows:
        p,el,w,g=fem.mesh(r,r['level']);p=np.asarray([[float(f'{v:.11g}') for v in q] for q in p]);coords=p[el-1]
        def dj(x,y):
            grad=np.asarray([[-(1-y),-(1-x)],[(1-y),-(1+x)],[(1+y),(1+x)],[-(1+y),(1-x)]])/4
            return np.linalg.det(np.einsum('eni,nj->eij',coords,grad))
        corners=np.stack([dj(x,y) for x,y in [(-1,-1),(1,-1),(1,1),(-1,1)]],axis=1);minimum=float(corners.min());assert minimum>0
        assert len(el)==r['nelems'] and len(p)==r['nnodes']
        assert np.max(abs(w.sum(1)-1))<1e-12
        orig=dj(0,0);dx=(corners[:,1]-corners[:,0])/2;dy=(corners[:,3]-corners[:,0])/2
        residual=max(float(np.max(abs(dj(x,y)-(orig+x*dx+y*dy)))) for x,y in [(.123,.789),(-.487,.321),(.913,-.694)])
        assert residual<1e-12
        out.append(dict(id=r['id'],elements=len(el),minimum_corner_detJ=minimum,affine_identity_maximum_absolute_error=residual))
    report=dict(status='passed',operators=len(rows),elements=sum(x['elements'] for x in out),all_positive_mapping=True,minimum_corner_detJ=min(x['minimum_corner_detJ'] for x in out),cases=out,evidence_sha256={'continuum2d/continuum_fem.py':sha(source),'continuum2d/reference_audit/records.json':sha(path)},scope='Positive corner Jacobian determinants cover the bilinear cell because det J is affine in parent coordinates. Floating-point geometric verification; no FE solve and no claim that aspect-ratio warnings are absent.')
    with a.output.open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k not in ['cases','evidence_sha256']}))
if __name__=='__main__':main()
