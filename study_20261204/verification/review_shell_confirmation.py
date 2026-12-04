"""Independent saved-output audit, to run only after frozen evaluation completes.

No fitting, model deserialization, selection, solver launch or source mutation.
All scientific outcomes are retained; completeness is not an accuracy-win test.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
import argparse,csv,hashlib,json
import numpy as np

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):return list(csv.DictReader(Path(p).open(newline='')))
def close(a,b):return bool(np.allclose(a,b,rtol=3e-8,atol=3e-12,equal_nan=True))
def sanitize(a):
    if isinstance(a,dict):return {str(k):sanitize(v) for k,v in a.items()}
    if isinstance(a,(list,tuple)):return [sanitize(v) for v in a]
    if isinstance(a,np.ndarray):return sanitize(a.tolist())
    if isinstance(a,(float,np.floating)) and not np.isfinite(a):return str(a)
    if isinstance(a,np.generic):return a.item()
    return a
def energy(pred,ref):
    pred=np.asarray(pred);ref=np.asarray(ref);finite=np.isfinite(pred).all(axis=(1,2))
    errors=np.full(len(ref),np.inf);positive=np.zeros(len(ref),bool)
    if finite.any():
        q=(pred[finite]+pred[finite].swapaxes(-1,-2))/2;target=ref[finite]
        L=np.linalg.cholesky(target);v=np.linalg.solve(L,q-target)
        v=np.linalg.solve(L,v.swapaxes(-1,-2)).swapaxes(-1,-2)
        errors[finite]=np.max(abs(np.linalg.eigvalsh((v+v.swapaxes(-1,-2))/2)),axis=1)
        positive[finite]=np.linalg.eigvalsh(q)[:,0]>0
    return errors,positive
def stat(e):
    med=float(np.median(e));p90=float(np.quantile(e,.9))
    return dict(n=len(e),median=med,p90=p90,maximum=float(np.max(e)),score=med+.25*p90)
def projection(ids,strategy,response):
    result=[]
    for gid in ids:
        if strategy=='vertical_three':p=np.eye(6)[:,:3]
        else:
            label='common_random_subspace' if response else str(gid)
            h=hashlib.sha256(('412061|'+label).encode()).digest()
            rng=np.random.default_rng(int.from_bytes(h[:8],'little'))
            q,r=np.linalg.qr(rng.normal(size=(6,3)),mode='reduced');p=q*np.where(np.diag(r)>=0,1.,-1.)[None,:]
        result.append(p)
    return np.asarray(result)
def projected(a,p):return p.swapaxes(-1,-2)@a@p
def observed_response(pred,ref,anchor,p):
    L=np.linalg.cholesky(anchor);actual=np.linalg.solve(L,ref@p)
    residual=np.linalg.solve(L,(pred-ref)@p)
    return np.linalg.norm(residual,axis=(1,2))/np.linalg.norm(actual,axis=(1,2))

def inspect(root):
    root=Path(root);issues=[];warnings=[];hashes={};metrics={};partial_metrics={}
    def check(ok,msg):
        if not ok:issues.append(msg)
    def tracked(name,sealed=False):
        path=root/name;hashes[name]=digest(path)
        if sealed:check(Path(str(path)+'.sha256').read_text().strip()==hashes[name],name+' checksum mismatch')
        return read(path)
    marker=tracked('q8_confirmation_evaluations_complete_v1.json',True)
    if marker['status']!='all_frozen_evaluations_complete' or marker['refitting_performed']:
        raise RuntimeError('Wait for all frozen evaluations and the immutable completion marker')
    for name,sha in marker['output_sha256'].items():check(digest(root/name)==sha,'Completed evaluation changed: '+name)
    full=tracked('locked_model_selection.json');check((root/'locked_model_selection.sha256').read_text().strip()==hashes['locked_model_selection.json'],'Full lock checksum mismatch')
    part=tracked('locked_partial_studies.json',True);risk=tracked('risk_policy/risk_freeze.json',True);cal=tracked('risk_policy/calibration/calibrated_policies.json',True)
    check(part['primary_lock_sha256']==risk['primary_lock_sha256']==hashes['locked_model_selection.json'],'Primary linkage mismatch')
    check(cal['risk_freeze_sha256']==hashes['risk_policy/risk_freeze.json'],'Calibration linkage mismatch')
    for obj,key in ((full,'source_sha256'),(part,'source_sha256'),(part,'selection_artifact_sha256')):
        for name,sha in obj[key].items():check(digest(root/name)==sha,'Locked artifact changed: '+name)
    for lock in (full,part):check(digest(root/lock['model_file'])==lock['model_sha256'],'Stored model changed')
    report=tracked('test_evaluation/evaluation_report.json')
    preport=tracked('partial_test_evaluation/evaluation_report.json',True)
    rreport=tracked('risk_policy/test_evaluation/policy_test_report.json',True)
    check(report['lock_sha256']==hashes['locked_model_selection.json'],'Full evaluation uses another lock')
    check(preport['partial_lock_sha256']==hashes['locked_partial_studies.json'],'Partial evaluation uses another lock')
    check(rreport['calibrated_policies_sha256']==hashes['risk_policy/calibration/calibrated_policies.json'],'Risk evaluation uses another policy')
    check(not rreport['test_selection_performed'] and not rreport['timings_used_for_decisions'],'Test selection/timing leakage declared')
    fullpath=root/'test_evaluation/predictions.npz';partialpath=root/'partial_test_evaluation/predictions.npz'
    hashes['test_evaluation/predictions.npz']=digest(fullpath);hashes['partial_test_evaluation/predictions.npz']=digest(partialpath)
    check(hashes['test_evaluation/predictions.npz']==rreport['predictions_sha256'],'Full predictions hash mismatch')
    check(hashes['partial_test_evaluation/predictions.npz']==preport['predictions_sha256'],'Partial predictions hash mismatch')
    selection=tracked('development_models/selection_summary.json')
    expected=set(selection['best_by_family'])|{x['name'] for x in selection['fixed']}
    saved={(r['model'],r['split']):r for r in rows(root/'test_evaluation/metrics.csv')}
    errors={};anchors={}
    with np.load(fullpath,allow_pickle=False) as ar:
        ids=ar['ids'].astype(str);sp=ar['splits'].astype(str);ref=ar['reference'];splits=sorted(set(sp))
        check(len(ids)==192 and len(set(ids))==192,'Unexpected or repeated confirmation identities')
        check(Counter(sp)=={'test_ID':128,'test_OOD':64},'Unexpected confirmation split counts')
        check(not set(ids)&(set(full['refit_ids'])|set(cal['calibration_ids'])),'Confirmation/development/calibration ID overlap')
        actual=set(ar.files)-{'ids','splits','geometry','reference'}
        check(actual==expected and len(actual)==54,'Full comparison membership changed')
        for name in sorted(actual):
            e,positive=energy(ar[name],ref);errors[name]=e
            if name.endswith('_FEM'):anchors[name[:-4]]=ar[name]
            for split in splits:
                keep=sp==split;s=stat(e[keep]);s['invalid']=int((~positive[keep]).sum());metrics[name+'|'+split]=s
                z=saved.get((name,split));check(z is not None,'Missing saved metric '+name+' '+split)
                if z:check(all(close(s[k],float(z[k])) for k in ('median','p90','maximum','score','n','invalid')),'Full metric mismatch '+name+' '+split)
            if not positive.all():warnings.append(name+': '+str(int((~positive).sum()))+' non-SPD/nonfinite confirmation predictions')
        check(len(saved)==len(actual)*len(splits),'Extra/missing full metric rows')
    psaved={(r['name'],r['split']):r for r in preport['results']}
    pair_anchor={'coarse_mid':'mid','mid_fine':'fine','quadratic_coarse_mid':'quadratic_mid','three_mesh':'fine'}
    with np.load(partialpath,allow_pickle=False) as ar:
        check(np.array_equal(ar['ids'].astype(str),ids) and np.array_equal(ar['splits'].astype(str),sp),'Partial identities/order differ')
        check(close(ar['reference'],ref),'Partial reference differs')
        actual=set(ar.files)-{'ids','splits','reference'};check(actual==set(part['routes']) and len(actual)==52,'Partial comparison membership changed')
        for name in sorted(actual):
            route=part['routes'][name];pred=ar[name];e,positive=energy(pred,ref)
            p=projection(ids,route['strategy'],route['study']=='response')
            if route['study']=='response':obs=observed_response(pred,ref,anchors[pair_anchor[route['pair']]],p)
            else:obs,_=energy(projected(pred,p),projected(ref,p))
            for split in splits:
                keep=sp==split;s=dict(energy=stat(e[keep]),observed=stat(obs[keep]),nonpositive_eigenvalues=int((~positive[keep]).sum()));partial_metrics[name+'|'+split]=s
                z=psaved.get((name,split));check(z is not None,'Missing partial metric '+name+' '+split)
                if z:check(all(close(s[group][k],z[group][k]) for group in ('energy','observed') for k in s[group]) and s['nonpositive_eigenvalues']==z['nonpositive_eigenvalues'],'Partial metric mismatch '+name+' '+split)
            if not positive.all():warnings.append(name+': non-SPD/nonfinite partial confirmation predictions')
        check(len(psaved)==len(actual)*len(splits),'Extra/missing partial metric rows')
    block_report=tracked('partial_complement_evaluation/report.json',True)
    blockpath=root/'partial_complement_evaluation/per_geometry_block_errors.csv'
    hashes['partial_complement_evaluation/per_geometry_block_errors.csv']=digest(blockpath)
    bsaved={(r['name'],r['id']):r for r in rows(blockpath)};block_rows=0
    with np.load(partialpath,allow_pickle=False) as ar:
        for name,route in part['routes'].items():
            pred=ar[name];p=projection(ids,route['strategy'],route['study']=='response')
            q=np.asarray([np.linalg.qr(pi,mode='complete')[0][:,3:] for pi in p]);a=projected(ref,p);b=projected(ref,q)
            finite=np.isfinite(pred).all(axis=(1,2));observed=np.full(len(ids),np.nan);hidden=observed.copy();cross_error=observed.copy()
            if finite.any():
                observed[finite],_=energy(projected(pred[finite],p[finite]),a[finite]);hidden[finite],_=energy(projected(pred[finite],q[finite]),b[finite])
                cross=p[finite].swapaxes(-1,-2)@(pred[finite]-ref[finite])@q[finite];left=np.linalg.solve(np.linalg.cholesky(a[finite]),cross)
                scaled=np.linalg.solve(np.linalg.cholesky(b[finite]),left.swapaxes(-1,-2)).swapaxes(-1,-2)
                cross_error[finite]=np.linalg.svd(scaled,compute_uv=False)[:,0]
            for j,gid in enumerate(ids):
                z=bsaved.get((name,gid));check(z is not None,'Missing block-error row');block_rows+=1
                if z:check(all(close(value,float(z[key])) for key,value in [('observed_block_energy_error',observed[j]),('complement_block_energy_error',hidden[j]),('cross_block_scaled_error',cross_error[j])]),'Block metric mismatch '+name+' '+gid)
    check(len(bsaved)==block_rows==52*192,'Unexpected block diagnostic membership')
    audit_report=tracked('q8_reference_audit_evaluation/report.json',True)
    auditpath=root/'q8_reference_audit_evaluation/direct_frozen_prediction_errors.csv'
    hashes['q8_reference_audit_evaluation/direct_frozen_prediction_errors.csv']=digest(auditpath)
    asaved={(r['study'],r['name'],r['id']):r for r in rows(auditpath)}
    apath=root.parent/'quadratic_baseline/q8_reference_audit/records.json'
    check(digest(apath)==audit_report['audit_records_sha256'],'Finer-reference audit records changed')
    aby={r['id']:np.asarray(r['C']) for r in read(apath)}
    selected=audit_report['selected_ids'];check(len(selected)==len(set(selected))==24,'Unexpected finer audit size')
    check(all(int(g.rsplit('_',1)[-1])%8==0 for g in selected),'Fixed audit selection rule differs')
    indices=[int(np.flatnonzero(ids==g)[0]) for g in selected];extra=np.asarray([aby[g] for g in selected]);target=ref[indices]
    eta,_=energy(target,extra);audit_rows=0;bound_violations=0
    for folder,path in [('test_evaluation',fullpath),('partial_test_evaluation',partialpath)]:
        with np.load(path,allow_pickle=False) as ar:
            for name in set(ar.files)-{'ids','splits','geometry','reference'}:
                pred=ar[name][indices];eps,_=energy(pred,target);actual,_=energy(pred,extra);bound=eps*(1+eta)+eta
                for j,gid in enumerate(selected):
                    z=asaved.get((folder,name,gid));check(z is not None,'Missing direct-audit row');audit_rows+=1
                    if z:
                        finite=np.isfinite(pred[j]).all();check((z['prediction_finite']=='True')==finite,'Audit finite flag mismatch')
                        if finite:
                            check(all(close(value,float(z[key])) for key,value in [('error_to_q8_fine',eps[j]),('q8_fine_to_extra',eta[j]),('error_to_q8_extra',actual[j]),('reference_change_bound',bound[j])]),'Direct reference-audit metric mismatch '+name+' '+gid)
                            bound_violations+=int(actual[j]>bound[j]+2e-9)
    check(len(asaved)==audit_rows==24*(54+52),'Unexpected direct reference-audit membership');check(bound_violations==0,'Numerical-reference change bound failed')
    decisionpath=root/'risk_policy/test_evaluation/decisions_before_labels_and_timings.npz'
    check(digest(decisionpath)==rreport['decisions_sha256'],'Risk decision archive changed')
    risk_summary=[]
    with np.load(decisionpath,allow_pickle=False) as ar:
        check(np.array_equal(ar['ids'].astype(str),ids) and np.array_equal(ar['splits'].astype(str),sp),'Risk identities/order differ')
        score=ar['scores'];primary_error=errors[full['primary_model']]
        for i,p in enumerate(cal['policies']):
            accepted=np.isfinite(score)&(score<=p['threshold']) if p['status']=='certified_selective' else np.zeros(len(ids),bool)
            check(np.array_equal(ar['accepted'][i],accepted),'Frozen policy decision mismatch')
            for split in splits:
                m=sp==split;z=[z for z in rreport['metrics'] if z['eps']==p['eps'] and z['split']==split]
                s=dict(eps=p['eps'],split=split,n=int(m.sum()),accepted=int((m&accepted).sum()),accepted_failures=int((m&accepted&(primary_error>p['eps'])).sum()))
                risk_summary.append(s);check(len(z)==1,'Risk summary missing/duplicated')
                if z:check(z[0]['test_size']==s['n'] and z[0]['accepted']==s['accepted'] and z[0]['accepted_failures']==s['accepted_failures'],'Risk summary mismatch')
    for name,sha in [('risk_policy/risk_freeze.json',rreport['risk_freeze_sha256']),('test/records.json',report['data_sha256'])]:check(digest(root/name)==sha,'Report source changed: '+name)
    return sanitize(dict(verified_utc=datetime.now(timezone.utc).isoformat(),complete_without_mismatch=not issues,issues=issues,scientific_warnings=warnings,confirmation_geometries=len(ids),split_counts=dict(Counter(sp)),full_model_count=len(expected),partial_model_count=len(part['routes']),full_metrics=metrics,partial_metrics=partial_metrics,risk_summary=risk_summary,block_diagnostic_rows_recomputed=block_rows,direct_reference_audit_rows_recomputed=audit_rows,reference_change_bound_violations=bound_violations,reference_fine_to_extra=stat(eta),actual_operator_basis_change=report['actual_operator_basis_change'],paired_primary_gain=report['paired_primary_gain'],evidence_sha256=hashes,scope='Saved confirmation evidence only; no model or threshold selection; all errors are fractions, not percentages. Scientific failures remain visible.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);p.add_argument('--output',type=Path);a=p.parse_args();result=inspect(a.root)
    if a.output:
        with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2,allow_nan=False))
    if not result['complete_without_mismatch']:raise SystemExit(2)
