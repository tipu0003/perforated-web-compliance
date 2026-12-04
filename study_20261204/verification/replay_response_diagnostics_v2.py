"""Recompute all archived response diagnostics without fitting or FE solves."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import argparse,json,csv,sys,hashlib,importlib
from pathlib import Path
import numpy as np
import scipy.linalg as la
import joblib
from replay_locked_predictions import BoundFiles,BoundProjectImports,require_versions,normalize_dependency

def main():
    a=argparse.ArgumentParser();a.add_argument('--package',type=Path,required=True);a.add_argument('--manifest',type=Path,required=True);a.add_argument('--output',type=Path,required=True);args=a.parse_args()
    r=args.package.resolve();b=BoundFiles(r,json.loads(args.manifest.read_text()));lk=b.seal('shell3d/locked_partial_studies.json');require_versions(lk,True);b.source_map('shell3d',lk['source_sha256'])
    mp=b.check(normalize_dependency('shell3d',lk['model_file']),lk['model_sha256'])
    rp=b.check('shell3d/test/records.json');dp=b.check('shell3d/partial_test_evaluation/response_diagnostics.csv')
    data=list(csv.DictReader(dp.open()));saved={(x['name'],x['id']):x for x in data};assert len(saved)==len(data)==4992
    hook=BoundProjectImports(b);sys.meta_path.insert(0,hook);sys.path.insert(0,str(r/'shell3d'))
    try:
        sel=importlib.import_module('select_2d_models');sel.configure_case('shell3d')
        res=importlib.import_module('partial_response_experiment')
        ids,sp,x,mat=sel.load_records(rp,allowed_splits=('test_ID','test_OOD'));ref=mat.pop('quadratic_reference');models=joblib.load(mp)
        count=0;exact=True;all_bound=True;active=0;max_expm_delta=0.;summary=[]
        for key,route in lk['routes'].items():
            if route['study']!='response':continue
            m=models[key];p=res.response_projections(ids,route['strategy']);lo,hi,kw=res.inputs(route['pair'],route['family'],mat,np.arange(len(ids)))
            diag=m.diagnostics(lo,hi,ref@p,p,x,gram=np.eye(6),**kw)
            for i,gid in enumerate(ids):
                row=saved[(key,str(gid))];assert row['split']==sp[i]
                for name,val in diag.items():
                    v=val[i].item();old=row[name]
                    expected=(old=='True') if isinstance(v,bool) else float(old)
                    exact=exact and v==expected
                    assert v==expected if isinstance(v,bool) else np.isclose(v,expected,rtol=1e-10,atol=1e-12),(key,gid,name)
                count+=1
            # Independent exponential evaluation uses scipy.linalg.expm rather than
            # the frozen diagnostic routine's symmetric spectral implementation.
            q,t=m.predict_tangent(lo,hi,x,gram=np.eye(6),**kw)
            fro=np.linalg.norm(t,axis=(-2,-1));fac=np.minimum(1.,m.cap_*q['d']/np.maximum(fro,1e-30)) if m.cap_ is not None else np.ones(len(t))
            t=t*fac[:,None,None];loads=q['R'].swapaxes(-1,-2)@p;responses=np.linalg.solve(q['R'],ref@p)
            scale=np.linalg.norm(responses,axis=(-2,-1));deltas=[]
            for j in range(len(t)):
                delta=np.linalg.norm((la.expm(t[j])-np.eye(6)-t[j])@loads[j])/scale[j];deltas.append(delta)
            deltas=np.asarray(deltas)
            assert np.allclose(deltas,diag['exp_minus_linear_relative_response'],rtol=1e-5,atol=1e-12)
            max_expm_delta=max(max_expm_delta,float(np.max(abs(deltas-diag['exp_minus_linear_relative_response']))))
            assert np.all(deltas<=diag['exp_remainder_relative_response_bound']+1e-12)
            all_bound &= bool(np.all(diag['exp_minus_linear_relative_response']<=diag['exp_remainder_relative_response_bound']+1e-12))
            active+=int(diag['tangent_cap_active'].sum())
            summary.append(dict(name=key,n=len(ids),ranks=sorted(set(diag['observed_design_rank'].tolist())),nullities=sorted(set(diag['observed_design_nullity'].tolist())),median_condition=float(np.median(diag['observed_design_condition'])),maximum_condition=float(max(diag['observed_design_condition'])),maximum_spectral_tangent=float(max(diag['tangent_spectral_norm'])),maximum_relative_remainder=float(max(diag['exp_minus_linear_relative_response'])),maximum_relative_bound=float(max(diag['exp_remainder_relative_response_bound']))))
        assert count==4992 and all_bound
        report=dict(status='passed',diagnostic_rows=count,all_exact=exact,all_within_declared_tolerance=True,all_remainder_bounds_satisfied=all_bound,tangent_cap_active_count=active,independent_expm_maximum_difference=max_expm_delta,models=summary,evidence_sha256=b.observed,scope='Frozen-model diagnostic replay plus independent matrix-exponential evaluation; no fitting, selection or FE solves. Rank refers to each finite-dimensional observed generator family.')
        with args.output.open('x') as f:json.dump(report,f,indent=2)
        print(json.dumps({k:v for k,v in report.items() if k not in ['evidence_sha256','models']}))
    finally:sys.meta_path.remove(hook);sys.path.remove(str(r/'shell3d'))
if __name__=='__main__':main()
