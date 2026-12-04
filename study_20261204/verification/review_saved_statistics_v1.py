"""Independent generalized-eigenvalue checks of saved predictions and references."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import argparse,json,csv,hashlib
from pathlib import Path
import numpy as np
from scipy.linalg import eigvalsh

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();root=a.root.resolve();hashes={};reports=[];issues=[]
    def track(name):
        p=root/name;hashes[name]=hashlib.sha256(p.read_bytes()).hexdigest();return p
    def js(name):return json.loads(track(name).read_text(encoding='utf-8-sig'))
    def err(P,R):
        return np.asarray([max(abs(eigvalsh((p+p.T-r-r.T)/2,(r+r.T)/2))) if np.isfinite(p).all() else np.inf for p,r in zip(P,R)])
    def close(x,y):return bool(np.allclose(x,y,rtol=3e-8,atol=3e-12,equal_nan=True))
    for case in ['continuum2d','shell3d']:
        for stage in ['calibration','test']:
            folder=f'{case}/{stage}_evaluation';ar=np.load(track(folder+'/predictions.npz'),allow_pickle=False);saved=list(csv.DictReader(track(folder+'/metrics.csv').open()));ix={(r['model'],r['split']):r for r in saved}
            keys=sorted(set(ar.files)-{'ids','splits','geometry','reference'});sp=ar['splits'].astype(str);by={}
            for name in keys:
                ee=err(ar[name],ar['reference']);by[name]=ee
                finite=np.isfinite(ar[name]).all(axis=(1,2));positive=np.zeros(len(ee),dtype=bool);positive[finite]=np.linalg.eigvalsh(ar[name][finite])[:,0]>0
                for s in sorted(set(sp)):
                    z=ee[sp==s];stats=dict(n=len(z),median=float(np.median(z)),p90=float(np.quantile(z,.9)),maximum=float(max(z)),invalid=int((~positive[sp==s]).sum()));stats['score']=stats['median']+.25*stats['p90'];old=ix[(name,s)]
                    for k,v in stats.items():
                        if not close(v,float(old[k])):issues.append(f'{folder}:{name}:{s}:{k}')
            assert len(ix)==len(keys)*len(set(sp))
            reports.append(dict(case=case,stage=stage,models=len(keys),geometries=len(sp),metric_rows=len(ix)))
            if stage=='test':
                lock=js(case+'/locked_model_selection.json');cal=js(case+'/risk_policy/calibration/calibrated_policies.json');test=js(case+'/risk_policy/test_evaluation/policy_test_report.json');da=np.load(track(case+'/risk_policy/test_evaluation/decisions_before_labels_and_timings.npz'))
                assert np.array_equal(da['ids'],ar['ids'])
                for i,p in enumerate(cal['policies']):
                    predicted=np.isfinite(da['scores'])&(da['scores']<=p['threshold']) if p['status']=='certified_selective' else np.zeros(len(sp),bool)
                    assert np.array_equal(predicted,da['accepted'][i])
                    for s in set(sp):
                        m=sp==s;r=next(v for v in test['metrics'] if v['eps']==p['eps'] and v['split']==s)
                        assert r['accepted']==int(sum(predicted&m)) and r['accepted_failures']==int(sum(predicted&m&(by[lock['primary_model']]>p['eps'])))
                if case=='continuum2d':
                    audit=js('continuum2d/reference_audit/records.json');idx=[int(np.flatnonzero(ar['ids']==r['id'])[0]) for r in audit];extra=np.asarray([r['C'] for r in audit]);ref=ar['reference'][idx];eta=err(ref,extra);violations=0
                    for name in keys:
                        ep=by[name][idx];actual=err(ar[name][idx],extra);violations+=int(sum(actual>ep*(1+eta)+eta+2e-9))
                    assert len(audit)==24 and violations==0
                    reports.append(dict(case=case,check='finer_reference',models=len(keys),geometries=24,comparisons=len(keys)*24,bound_violations=violations))
                    q=js('quadratic_baseline/q8_2d_classical_test_reviewed/records.json');qby={(r['id'],r['level']):r['C'] for r in q};levels=sorted({r['level'] for r in q});assert len(levels)==2 and len(qby)==384
                    qm={}
                    for lev in levels:
                        e=err(np.asarray([qby[str(g),lev] for g in ar['ids']]),ar['reference']);qm[lev]={s:dict(median_percent=float(np.median(e[sp==s])*100),p90_percent=float(np.quantile(e[sp==s],.9)*100),maximum_percent=float(max(e[sp==s])*100)) for s in set(sp)}
                    reports.append(dict(case=case,check='quadratic_controls',geometries=192,operators=384,metrics=qm))
                da.close()
            ar.close()
    report=dict(status='passed' if not issues else 'failed',issues=issues,all_saved_metrics_match=not issues,method='Independent scipy.linalg generalized symmetric eigenvalues; no frozen metric-function import, fitting or FE solves.',checks=reports,evidence_sha256=hashes)
    with a.output.open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k not in ['evidence_sha256','checks']}));raise SystemExit(2 if issues else 0)
if __name__=='__main__':main()
