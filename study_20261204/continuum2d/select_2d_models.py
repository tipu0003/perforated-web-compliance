"""Development-only model selection for the December 2026 FE extension.

Never reads calibration/test directories.  This script does not create the final
locked_model_selection.json: the coordinated scientific decision precedes it.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import argparse, json, hashlib, time, csv, traceback, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import joblib
from scipy.stats import bootstrap
from equivariant_models import (sym, spectral, log_spd, whiten, contexts,
    invariant_features, reconstruct, tensor_bases, two_discrepancy_context,
    two_discrepancy_bases, GlobalScalarCorrection, EquivariantCorrection,
    ThreeMeshEquivariantCorrection, PackedLogCorrection, KernelFeatures)
from graph_multifidelity import GraphMultifidelityCorrection
from gram_equivariant import GramEquivariantCorrection
from richardson_baselines import observed_log_richardson
if __name__=='__main__':
    sys.modules.setdefault('select_2d_models',sys.modules[__name__])

PAIRS={'coarse_mid':('coarse','mid',.22,.15),
       'mid_fine':('mid','fine',.15,.105)}
GEOMETRY_COLUMNS=['L','cx/L','ry','rx/ry','cy','log(top_ligament)',
    'log(bottom_ligament)','log1p(rx/top_ligament)','log1p(rx/bottom_ligament)',
    'abs(cx/L-.25)','abs(cx/L-.5)','abs(cx/L-.75)']
REFERENCE_LEVEL='refined_reference'
REFERENCE_H=.02625
CASE_FAMILY='continuum2d'

def configure_case(case):
    global CASE_FAMILY,REFERENCE_LEVEL,REFERENCE_H,PAIRS,GEOMETRY_COLUMNS
    CASE_FAMILY=case
    if case=='shell3d':
        REFERENCE_LEVEL='extra';REFERENCE_H=.02;PAIRS={'coarse_mid':('coarse','mid',.16,.08),'mid_fine':('mid','fine',.08,.04)}
        GEOMETRY_COLUMNS=['L','cx/L','ry','rx/ry','cy','B','tw','tf']
    elif case=='continuum2d':
        REFERENCE_LEVEL='refined_reference';REFERENCE_H=.02625;PAIRS={'coarse_mid':('coarse','mid',.22,.15),'mid_fine':('mid','fine',.15,.105)}
        GEOMETRY_COLUMNS=['L','cx/L','ry','rx/ry','cy','log(top_ligament)',
            'log(bottom_ligament)','log1p(rx/top_ligament)','log1p(rx/bottom_ligament)',
            'abs(cx/L-.25)','abs(cx/L-.5)','abs(cx/L-.75)']
    else:raise ValueError(case)

def load_records(path,allowed_splits=('fit','train','selection')):
    rows=json.loads(path.read_text())
    by={}
    for row in rows:
        if row['split'] not in allowed_splits:
            raise RuntimeError('Development script refuses any non-development record')
        if row['level'] in by.setdefault(row['id'],{}):
            raise RuntimeError('Duplicate geometry-level record')
        by[row['id']][row['level']]=row
    ids=sorted(by);required=list(dict.fromkeys(['coarse','mid','fine','extra',REFERENCE_LEVEL]))
    for i in ids:
        if not set(required)<=set(by[i]):raise RuntimeError(f'Incomplete geometry {i}')
    geoms=[by[i]['fine'] for i in ids]
    x0=np.array([[g['L'],g['cx']/g['L'],g['ry'],g['rx']/g['ry'],g['cy']] for g in geoms])
    if CASE_FAMILY=='shell3d':
        x=np.c_[x0,np.array([[g['B'],g['tw'],g['tf']] for g in geoms])]
    else:
        ry=x0[:,2];rx=ry*x0[:,3];cy=x0[:,4]
        top=.5-ry-cy;bottom=.5-ry+cy
        x=np.c_[x0,np.log(top),np.log(bottom),np.log1p(rx/top),np.log1p(rx/bottom),
                abs(x0[:,1]-.25),abs(x0[:,1]-.5),abs(x0[:,1]-.75)]
    matrices={lev:np.array([by[i][lev]['C'] for i in ids]) for lev in required}
    splits=np.array(['fit' if g['split']=='train' else g['split'] for g in geoms])
    return np.asarray(ids),splits,x,matrices

def errors(p,t):
    # Additive competitors may be indefinite: retain their finite errors and
    # explicitly record the non-SPD count instead of quietly repairing them.
    n=len(t);e=np.full(n,np.inf)
    finite=np.isfinite(p).all(axis=(1,2))
    if finite.any():
        w=whiten(np.linalg.cholesky(t[finite]),sym(p[finite]-t[finite]))
        e[finite]=np.max(abs(np.linalg.eigvalsh(w)),axis=1)
    mine=np.full(n,-np.inf)
    if finite.any():mine[finite]=np.linalg.eigvalsh(sym(p[finite]))[:,0]
    return e,int((mine<=0).sum())

def summary(e,invalid=0):
    return dict(median=float(np.median(e)),p90=float(np.quantile(e,.9)),
                maximum=float(np.max(e)),score=float(np.median(e)+.25*np.quantile(e,.9)),
                invalid=int(invalid),n=len(e))

class AdditiveCorrection(PackedLogCorrection):
    def fit(self,low,anchor,target,geometry=None):
        q=contexts(low,anchor)
        self.features.fit(self.feature_matrix(q,anchor,geometry))
        phi=self.features.transform(self.feature_matrix(q,anchor,geometry))
        self.m_=q['m'];self.ij_=np.triu_indices(self.m_)
        self.weights_=np.where(self.ij_[0]==self.ij_[1],1.,np.sqrt(2))
        yfull=whiten(q['R'],target-anchor)/q['d'][:,None,None]
        y=yfull[:,self.ij_[0],self.ij_[1]]*self.weights_
        reg=np.full(phi.shape[1],self.ridge);reg[0]=max(self.ridge*1e-5,1e-12)
        self.coef_=np.linalg.solve(phi.T@phi/len(phi)+np.diag(reg),phi.T@y/len(phi))
        return self

    def predict(self,low,anchor,geometry=None):
        q=contexts(low,anchor)
        phi=self.features.transform(self.feature_matrix(q,anchor,geometry))
        y=phi@self.coef_/self.weights_
        a=np.zeros_like(q['D']);a[:,self.ij_[0],self.ij_[1]]=y;a[:,self.ij_[1],self.ij_[0]]=y
        return sym(anchor+q['R']@(a*q['d'][:,None,None])@q['R'].swapaxes(-1,-2))

class FullPackedLogCorrection(PackedLogCorrection):
    """Strong coordinate-aware comparator following the original feature family."""
    def feature_matrix(self,q,anchor,geometry):
        if geometry is None:geometry=np.empty((len(anchor),0))
        ii,jj=np.triu_indices(q['m'])
        z=q['D']/q['d'][:,None,None]
        lh=log_spd(anchor)/(1+np.log1p(np.linalg.norm(anchor,axis=(-2,-1))))[:,None,None]
        return np.c_[geometry,np.log(q['d']),z[:,ii,jj],np.linalg.eigvalsh(z),lh[:,ii,jj]]

class FullAdditiveCorrection(AdditiveCorrection):
    feature_matrix=FullPackedLogCorrection.feature_matrix

class GeometryOnlySPD:
    def __init__(self,ridge=1e-4,gamma=None,max_centers=128):
        self.ridge=ridge;self.features=KernelFeatures('rbf',gamma,max_centers)
    def fit(self,low,anchor,target,geometry=None):
        self.features.fit(geometry);phi=self.features.transform(geometry)
        self.m_=target.shape[-1];self.ij_=np.triu_indices(self.m_)
        self.weights_=np.where(self.ij_[0]==self.ij_[1],1.,np.sqrt(2))
        z=log_spd(target);y=z[:,self.ij_[0],self.ij_[1]]*self.weights_
        reg=np.full(phi.shape[1],self.ridge);reg[0]=max(self.ridge*1e-5,1e-12)
        self.coef_=np.linalg.solve(phi.T@phi/len(phi)+np.diag(reg),phi.T@y/len(phi))
        return self
    def predict(self,low,anchor,geometry=None):
        phi=self.features.transform(geometry);y=phi@self.coef_/self.weights_
        z=np.zeros((len(geometry),self.m_,self.m_));z[:,self.ij_[0],self.ij_[1]]=y;z[:,self.ij_[1],self.ij_[0]]=y
        return spectral(z,np.exp)

AdditiveCorrection.__module__='select_2d_models'
GeometryOnlySPD.__module__='select_2d_models'
FullPackedLogCorrection.__module__='select_2d_models'
FullAdditiveCorrection.__module__='select_2d_models'

def make_model(family,ridge,gamma,centers):
    kw=dict(ridge=ridge,gamma=gamma,max_centers=centers)
    if family=='learned_scalar':return EquivariantCorrection(basis='scalar',**kw)
    if family=='equivariant_quadratic':return EquivariantCorrection(**kw)
    if family=='packed_log_krr':return PackedLogCorrection(**kw)
    if family=='additive_krr':return AdditiveCorrection(**kw)
    if family=='packed_full_log_krr':return FullPackedLogCorrection(**kw)
    if family=='additive_full_krr':return FullAdditiveCorrection(**kw)
    if family=='gram_equivariant':return GramEquivariantCorrection(**kw)
    if family=='geometry_only_spd':return GeometryOnlySPD(**kw)
    if family=='three_mesh_equivariant':return ThreeMeshEquivariantCorrection(**kw)
    raise ValueError(family)

def oracle_diagnostics(m,x,idx):
    records=[];target=m[REFERENCE_LEVEL][idx]
    for pair,(low,high,*_) in PAIRS.items():
        q=contexts(m[low][idx],m[high][idx],target)
        b=tensor_bases(q);pred=[]
        for i,(d,t) in enumerate(zip(q['D'],q['T'])):
            eig,v=np.linalg.eigh(d);tt=v.T@t@v
            same=abs(eig[:,None]-eig[None,:])<=1e-9*max(1.,abs(eig).max())
            projected=v@(tt*same)@v.T
            coeff=np.linalg.lstsq(b[i].reshape(3,-1).T,t.ravel(),rcond=1e-9)[0]
            poly=np.einsum('k,kij->ij',coeff,b[i])
            pred.append(poly)
            records.append(dict(pair=pair,index=int(idx[i]),
                relative_noncommuting_log_floor=float(np.linalg.norm(t-projected)/max(np.linalg.norm(t),1e-15)),
                absolute_noncommuting_log_floor=float(np.linalg.norm(t-projected)),
                relative_polynomial_log_floor=float(np.linalg.norm(t-poly)/max(np.linalg.norm(t),1e-15))))
        pp=reconstruct(q,np.asarray(pred));ee,_=errors(pp,target)
        for i in range(len(idx)):records[-len(idx)+i]['oracle_projection_energy_error']=float(ee[i])
    return records

def write_csv(path,rows):
    keys=sorted(set().union(*(r.keys() for r in rows)))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def paired_gain(a,b,seed=993,nboot=5000):
    # Positive values mean candidate b improves baseline a.
    d=a-b;rng=np.random.default_rng(seed)
    means=np.median(d[rng.integers(0,len(d),(nboot,len(d)))],axis=1)
    return dict(median_paired_improvement=float(np.median(d)),
                ci95_low=float(np.quantile(means,.025)),ci95_high=float(np.quantile(means,.975)),
                improved_fraction=float(np.mean(d>0)))

def main():
    global CASE_FAMILY,REFERENCE_LEVEL,PAIRS,GEOMETRY_COLUMNS
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--centers',type=int,default=128)
    p.add_argument('--out-name',default='development_models')
    p.add_argument('--case',choices=['continuum2d','shell3d'],default='continuum2d')
    p.add_argument('--diagnose-only',action='store_true');a=p.parse_args()
    configure_case(a.case)
    path=a.root/'development'/'records.json';out=a.root/a.out_name;out.mkdir(exist_ok=True)
    ids,sp,x,m=load_records(path)
    fit=np.flatnonzero(sp=='fit');valid=np.flatnonzero(sp=='selection')
    assert len(fit)==256 and len(valid)==64
    target=m[REFERENCE_LEVEL];start=time.perf_counter()
    diagnostics=oracle_diagnostics(m,x,valid);write_csv(out/'oracle_expressivity.csv',diagnostics)
    floor_summary={pair:{k:float(np.median([z[k] for z in diagnostics if z['pair']==pair])) for k in ['relative_noncommuting_log_floor','relative_polynomial_log_floor','oracle_projection_energy_error']} for pair in PAIRS}
    (out/'oracle_summary.json').write_text(json.dumps(floor_summary,indent=2))
    print('ORACLE_LOG_EXPRESSIVITY',json.dumps(floor_summary),flush=True)
    if a.diagnose_only:return
    allrows=[];fixed=[];models={};predictions={}
    def addfixed(name,pred,model=None,pair='none'):
        e,invalid=errors(pred,target[valid]);row=dict(name=name,pair=pair,**summary(e,invalid))
        fixed.append(row);predictions[name]=pred
        if model is not None:models[name]=model
        print('FIXED',json.dumps(row),flush=True)
    for lev in ['coarse','mid','fine','extra']:
        if lev!=REFERENCE_LEVEL:addfixed(lev+'_FEM',m[lev][valid])
    for pair,(lo,hi,hl,hh) in PAIRS.items():
        L,H=m[lo],m[hi];q=contexts(L[valid],H[valid])
        factor=hh**2/(hl**2-hh**2) # Continuum p=2 baseline, not fine-target extrapolation.
        addfixed(pair+'__Richardson_linear_p2',H[valid]+factor*(H[valid]-L[valid]),pair=pair)
        addfixed(pair+'__Richardson_log_p2',reconstruct(q,factor*q['D']),pair=pair)
        reference_factor=(hh**2-REFERENCE_H**2)/(hl**2-hh**2)
        addfixed(pair+'__Richardson_linear_ref_p2',H[valid]+reference_factor*(H[valid]-L[valid]),pair=pair)
        addfixed(pair+'__Richardson_log_ref_p2',reconstruct(q,reference_factor*q['D']),pair=pair)
        for fam,mdl in [('global_scalar',GlobalScalarCorrection()),('global_spectral',EquivariantCorrection(kernel='constant'))]:
            mdl.fit(L[fit],H[fit],target[fit],x[fit]);addfixed(pair+'__'+fam,mdl.predict(L[valid],H[valid],x[valid]),mdl,pair)
    mdl=ThreeMeshEquivariantCorrection(kernel='constant').fit(m['coarse'][fit],m['mid'][fit],m['fine'][fit],target[fit],x[fit])
    addfixed('three_mesh__global_tensor',mdl.predict(m['coarse'][valid],m['mid'][valid],m['fine'][valid],x[valid]),mdl,'three_mesh')
    hcoarse,hmid=PAIRS['coarse_mid'][2:];hfine=PAIRS['mid_fine'][3]
    observed_meta=None
    for label,htarget in [('continuum',0.),('ref',REFERENCE_H)]:
        observed,meta=observed_log_richardson(m['coarse'][valid],m['mid'][valid],m['fine'][valid],hcoarse,hmid,hfine,htarget)
        addfixed('three_mesh__Richardson_log_observed_'+label,observed,pair='three_mesh')
        observed_meta=dict(fallback_count=int(meta['fallback'].sum()),n=len(valid),order_min=float(meta['order'].min()),
            order_median=float(np.median(meta['order'])),order_max=float(meta['order'].max()),bracket=[.5,6.],fallback_order=2.)
    write_csv(out/'observed_order_Richardson.csv',[dict(id=str(ids[j]),order=float(p),fallback=bool(f),ratio=float(r)) for j,p,f,r in zip(valid,meta['order'],meta['fallback'],meta['ratio'])])
    jobs=[]
    # Equal 16-point grids in each learned family. Gamma is normalized by the
    # input feature count; matched competitors receive identical descriptors.
    for pair in PAIRS:
        for fam in ['learned_scalar','equivariant_quadratic','packed_log_krr','additive_krr',
                    'packed_full_log_krr','additive_full_krr','gram_equivariant']:
            for ridge in [1e-6,1e-4,1e-2,1.]:
                for gm in [.1,.4,1.6,6.4]:jobs.append((pair,fam,ridge,gm))
    for fam,pair in [('geometry_only_spd','geometry'),('three_mesh_equivariant','three_mesh')]:
        for ridge in [1e-6,1e-4,1e-2,1.]:
            for gm in [.1,.4,1.6,6.4]:jobs.append((pair,fam,ridge,gm))
    for pair in PAIRS:
        for modes in [32,64]:
            for beta in [1.,2.]:
                for bw in [.7,1.5]:
                    for ridge in [1e-4,1e-2]:
                        jobs.append((pair,'graph_mf',ridge,dict(modes=modes,beta=beta,bandwidth=bw)))
    best={}
    def task(config):
        pair,fam,ridge,gm=config;row=dict(pair=pair,family=fam,ridge=ridge,gamma_multiplier=gm if not isinstance(gm,dict) else None,centers=a.centers)
        t0=time.perf_counter()
        try:
            nfeatures=x.shape[1] if pair=='geometry' else (x.shape[1]+14 if pair=='three_mesh' else x.shape[1]+6)
            if fam=='gram_equivariant':nfeatures=x.shape[1]+14
            if fam in ['packed_full_log_krr','additive_full_krr']:
                ports=target.shape[-1];nfeatures=x.shape[1]+1+ports*(ports+1)+ports
            if fam=='graph_mf':
                row.update(gm)
                mdl=GraphMultifidelityCorrection(mode='inductive',graph_features='matched',ridge=ridge,
                    beta=gm['beta'],max_modes=gm['modes'],bandwidth_scale=gm['bandwidth'])
            else:mdl=make_model(fam,ridge,gm/nfeatures,a.centers)
            if pair=='three_mesh':
                mdl.fit(m['coarse'][fit],m['mid'][fit],m['fine'][fit],target[fit],x[fit])
                pp=mdl.predict(m['coarse'][valid],m['mid'][valid],m['fine'][valid],x[valid])
            else:
                lo,hi=PAIRS[pair][:2] if pair in PAIRS else ('coarse','mid')
                mdl.fit(m[lo][fit],m[hi][fit],target[fit],x[fit]);pp=mdl.predict(m[lo][valid],m[hi][valid],x[valid])
            if hasattr(mdl,'cap_') and mdl.cap_ is not None and hasattr(mdl,'predict_tangent'):
                if pair=='three_mesh':qq,tt=mdl.predict_tangent(m['coarse'][valid],m['mid'][valid],m['fine'][valid],x[valid])
                else:qq,tt=mdl.predict_tangent(m[lo][valid],m[hi][valid],x[valid])
                row['cap_activations']=int(np.sum(np.linalg.norm(tt,axis=(-2,-1))>mdl.cap_*qq['d']))
                row['cap_factor_learned']=float(mdl.cap_)
            ee,invalid=errors(pp,target[valid]);row.update(summary(ee,invalid));row['elapsed_s']=time.perf_counter()-t0
            return row,mdl,pp
        except Exception as ex:
            row.update(score=float('inf'),error=repr(ex),traceback=traceback.format_exc(),elapsed_s=time.perf_counter()-t0)
            return row,None,None
    with ThreadPoolExecutor(max_workers=min(4,a.workers)) as pool:
        pending=[pool.submit(task,c) for c in jobs]
        for done,future in enumerate(as_completed(pending),1):
            row,mdl,pp=future.result();allrows.append(row);key=row['pair']+'__'+row['family']
            if mdl is not None:
                row['eligible_primary']=(row['invalid']==0)
                rank=(row['invalid']>0,row['invalid'],row['score'])
                old=best.get(key)
                oldrank=(old[0]['invalid']>0,old[0]['invalid'],old[0]['score']) if old else (True,np.inf,np.inf)
                if rank<oldrank:best[key]=(row,mdl,pp)
            write_csv(out/'selection_search.csv',allrows)
            if done%8==0 or done==len(jobs):print('GRID_PROGRESS',done,len(jobs),flush=True)
    for key,(row,mdl,pp) in best.items():
        models[key]=mdl;predictions[key]=pp;print('BEST',key,json.dumps(row),flush=True)
    gains={}
    for pair in PAIRS:
        base=errors(predictions[pair+'__global_scalar'],target[valid])[0]
        for key,(_,mdl,pp) in best.items():
            if key.startswith(pair+'__'):gains[key]=paired_gain(base,errors(pp,target[valid])[0])
    # Matched fine-label ablation for all selected two-mesh learned families;
    # same selected hyperparameters, no extra search using this target.
    ablation=[]
    for key,(row,_,_) in best.items():
        if row['pair'] not in PAIRS or row['family']=='graph_mf':continue
        pair=row['pair'];lo,hi=PAIRS[pair][:2]
        nf=x.shape[1]+6
        if row['family']=='gram_equivariant':nf=x.shape[1]+14
        if row['family'] in ['packed_full_log_krr','additive_full_krr']:
            ports=target.shape[-1];nf=x.shape[1]+1+ports*(ports+1)+ports
        mdl=make_model(row['family'],row['ridge'],row['gamma_multiplier']/nf,a.centers)
        mdl.fit(m[lo][fit],m[hi][fit],m['fine'][fit],x[fit])
        pp=mdl.predict(m[lo][valid],m[hi][valid],x[valid]);ee,invalid=errors(pp,target[valid])
        ablation.append(dict(name=key,target='fine',evaluation_target=REFERENCE_LEVEL,**summary(ee,invalid)))
    write_csv(out/'fine_target_ablation.csv',ablation)
    # Save selected-by-family candidates without declaring a final scientific winner.
    joblib.dump(models,out/'development_best_models.joblib')
    np.savez_compressed(out/'development_selection_predictions.npz',ids=ids[valid],geometry=x[valid],reference=target[valid],**predictions)
    geometry_rows=[]
    for key,pp in predictions.items():
        ee,_=errors(pp,target[valid])
        geometry_rows.extend(dict(id=str(i),model=key,error=float(v)) for i,v in zip(ids[valid],ee))
    write_csv(out/'selection_geometry_errors.csv',geometry_rows)
    write_csv(out/'fixed_comparators.csv',fixed)
    summary_report=dict(status='development_complete_not_finally_locked',fit_n=len(fit),selection_n=len(valid),
        fit_ids=ids[fit].tolist(),selection_ids=ids[valid].tolist(),reference_level=REFERENCE_LEVEL,case_family=CASE_FAMILY,
        data_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),geometry_columns=GEOMETRY_COLUMNS,
        selection_metric='median(e_E)+0.25*P90(e_E), both fractions',grid_trials=len(jobs),
        max_workers=min(4,a.workers),blas_threads=1,centers=a.centers,
        best_by_family={k:v[0] for k,v in best.items()},fixed=fixed,paired_gains_over_global=gains,
        oracle_expressivity=floor_summary,elapsed_seconds=time.perf_counter()-start,
        observed_order_Richardson=observed_meta,
        caveat='Energy of the commuting projection is not a proven energy-error lower bound; log-Frobenius residual is an expressivity floor.')
    (out/'selection_summary.json').write_text(json.dumps(summary_report,indent=2))
    print('DEVELOPMENT_COMPLETE',json.dumps({k:v for k,v in summary_report.items() if k not in ['fit_ids','selection_ids']}),flush=True)

if __name__=='__main__':main()
