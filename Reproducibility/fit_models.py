import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import numpy as np,pandas as pd,json,time,joblib
from scipy.linalg import eigh
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor,RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score
from concurrent.futures import ThreadPoolExecutor
from generate_fem import baseline
root=Path(__file__).resolve().parent; out=root/'ML';out.mkdir(exist_ok=True)
a=json.loads((root/'full'/'records.json').read_text())
g={r['id']:r for r in a if r['level']=='fine'}; c={r['id']:r for r in a if r['level']=='coarse'}
ids=sorted(set(g)&set(c)); n=len(ids)
R=[g[i] for i in ids]; Y=np.array([g[i]['C'] for i in ids]); C=np.array([c[i]['C'] for i in ids]); B=np.array([baseline(g[i]) for i in ids])
L=np.array([r['L'] for r in R]); split=np.array([r['split'] for r in R]); radius=np.array([r['ry'] for r in R])
tr=np.where(split=='train')[0];va=np.where(split=='validation')[0];ti=np.where(split=='test_ID')[0];to=np.where((split=='test_OOD')&(np.array(ids)!='test_OOD_000'))[0]
ii,jj=np.triu_indices(3)
def pack(A):return A[...,ii,jj]
def unpack(v):
    A=np.zeros(v.shape[:-1]+(3,3));A[...,ii,jj]=v;A[...,jj,ii]=v;return A
def op(A,func):
    w,v=np.linalg.eigh(A);return (v*func(w)[...,None,:])@v.swapaxes(-1,-2)
def invsqrt(A):return op(A,lambda x:1/np.sqrt(np.maximum(x,1e-20)))
def sqrt(A):return op(A,lambda x:np.sqrt(np.maximum(x,1e-20)))
def log(A):return op(A,lambda x:np.log(np.maximum(x,1e-20)))
def exp(A):return op(A,np.exp)
def energy(P,T):
    inv=invsqrt(T);return np.max(np.abs(np.linalg.eigvalsh(inv@(P-T)@inv)),axis=-1)
def frob(P,T):return np.linalg.norm(P-T,axis=(1,2))/np.linalg.norm(T,axis=(1,2))
def metrics(P,T):
    e=energy(P,T);f=frob(P,T)
    return dict(median_energy=float(np.median(e)),p90_energy=float(np.quantile(e,.9)),max_energy=float(e.max()),median_frobenius=float(np.median(f)),p90_frobenius=float(np.quantile(f,.9)),negative=int(np.sum(np.linalg.eigvalsh(P)[:,0]<=0)))
# dimensionless geometry and features representing ligament flexibility and overlap with load ports
X0=np.array([[r['L'],r['cx']/r['L'],r['ry'],r['rx']/r['ry'],r['cy']] for r in R])
ry=radius;rx=np.array([r['rx'] for r in R]);cy=np.array([r['cy'] for r in R]); cx=X0[:,1]
gaps=np.c_[.5-ry-cy,.5-ry+cy]
X1=np.c_[X0,rx/L,1/gaps,rx**3*(gaps[:,0]**-3+gaps[:,1]**-3),rx*(gaps[:,0]**-1+gaps[:,1]**-1),np.abs(cx-.25),np.abs(cx-.5),np.abs(cx-.75),pack(B)/(L[:,None]**3)]
# Direct geometry-only baselines use geometry and physically derived geometry features too.
scale=L[:,None,None]**3
U=invsqrt(B);S=sqrt(B)
Ynorm=Y/scale
targets={
'direct_raw':pack(Ynorm),
'direct_SPD':pack(log(Ynorm)),
'additive_analytical':pack(U@(Y-B)@U),
'proposed_log_SPD':pack(log(U@Y@U)),
'coarse_log_SPD':pack(log(invsqrt(C)@Y@invsqrt(C)))}
def reconstruct(kind,p,idx):
    A=unpack(p)
    if kind=='direct_raw':return A*scale[idx]
    if kind=='direct_SPD':return exp(A)*scale[idx]
    if kind=='additive_analytical':return B[idx]+S[idx]@A@S[idx]
    if kind=='proposed_log_SPD':return S[idx]@exp(A)@S[idx]
    Q=sqrt(C[idx]);return Q@exp(A)@Q
models=[]
for f in ['basic','physics']:
    for alpha in [1e-7,1e-5,1e-3,.01,.1]:
        for gamma in [.01,.04,.15,.5]:
            models.append((f,'KRR',alpha,gamma))
    for degree in [1,2,3]:
        for alpha in [1e-6,.001,.1,1]:
            models.append((f,'PolyRidge',alpha,degree))
    for leaf in [1,3,6]:models.append((f,'ExtraTrees',leaf,0))
def fit_predict(kind,config,train,pred):
    feat,typ,a,b=config; x=X0 if feat=='basic' else X1
    if typ=='KRR':reg=make_pipeline(StandardScaler(),KernelRidge(alpha=a,gamma=b,kernel='rbf'))
    elif typ=='PolyRidge':reg=make_pipeline(StandardScaler(),PolynomialFeatures(degree=b,include_bias=False),StandardScaler(),Ridge(alpha=a))
    else:reg=ExtraTreesRegressor(n_estimators=160,min_samples_leaf=a,max_features=1.,random_state=73,n_jobs=1)
    reg.fit(x[train],targets[kind][train]); return reconstruct(kind,reg.predict(x[pred]),pred),reg
def task(t):
    kind,config=t
    try:
        p,_=fit_predict(kind,config,tr,va)
        if not np.all(np.isfinite(p)):raise ValueError('nonfinite')
        e=energy(p,Y[va]);score=float(np.median(e)+.25*np.quantile(e,.9))
        return [kind,*config,score,float(np.median(e)),float(np.quantile(e,.9))]
    except Exception as ex:return [kind,*config,1e99,1e99,1e99]
with ThreadPoolExecutor(max_workers=18) as pool:
    tune=list(pool.map(task,[(kind,m) for kind in targets for m in models]))
cols=['model','features','algorithm','alpha_or_leaf','gamma_or_degree','validation_score','validation_median_energy','validation_p90_energy']
pd.DataFrame(tune,columns=cols).to_csv(out/'validation_search.csv',index=False)
best={}
for kind in targets:
    row=min((r for r in tune if r[0]==kind),key=lambda r:r[5]);best[kind]=tuple(row[1:5])
    print('LOCK',kind,best[kind],row[5:],flush=True)
(out/'locked_config.json').write_text(json.dumps(best,indent=2))
preds={'analytical':B,'coarse_FEM':C}; fitted={}
train=np.r_[tr,va]
for kind,config in best.items():
    start=time.perf_counter();p,reg=fit_predict(kind,config,train,np.arange(n));preds[kind]=p;fitted[kind]=reg;print('FIT',kind,time.perf_counter()-start,flush=True)
joblib.dump(dict(configs=best,models=fitted,feature_names=['L','cx/L','ry','rx/ry','cy'],training_ids=[ids[i] for i in train]),out/'fitted_models.joblib')
np.savez_compressed(out/'predictions.npz',ids=ids,split=split,Y=Y,B=B,C=C,X0=X0,X1=X1,**preds)
# Test only after locking. Per-geometry error, bootstrap, load vector test.
rows=[]; detail=[]; bootstrap=[]; rng=np.random.default_rng(491); loadrows=[]
for name,P in preds.items():
    for ss,idx in [('test_ID',ti),('test_OOD',to)]:
        met=metrics(P[idx],Y[idx]);rows.append(dict(model=name,split=ss,n=len(idx),**met))
        e=energy(P[idx],Y[idx]);f=frob(P[idx],Y[idx])
        for a,b,i in zip(e,f,idx):detail.append(dict(id=ids[i],split=ss,model=name,energy_error=a,frobenius_error=b,min_eigen=np.linalg.eigvalsh(P[i])[0],ry=radius[i]))
        bs=np.median(e[rng.integers(0,len(e),(3000,len(e)))],axis=1)
        bootstrap.append(dict(model=name,split=ss,median=float(np.median(e)),CI_low=float(np.quantile(bs,.025)),CI_high=float(np.quantile(bs,.975))))
        rng2=np.random.default_rng(684)
        load=rng2.normal(size=(len(idx),128,3));load/=np.linalg.norm(load,axis=2,keepdims=True)
        uu=np.einsum('nij,nkj->nki',Y[idx],load);up=np.einsum('nij,nkj->nki',P[idx],load)
        rel=np.linalg.norm(up-uu,axis=2)/np.linalg.norm(uu,axis=2)
        ee=np.einsum('nki,nki->nk',load,uu);ep=np.einsum('nki,nki->nk',load,up)
        for k,i in enumerate(idx):
            loadrows.append(dict(id=ids[i],split=ss,model=name,median_displacement_error=np.median(rel[k]),p95_displacement_error=np.quantile(rel[k],.95),max_energy_error=np.max(abs(ep[k]-ee[k])/ee[k])))
pd.DataFrame(rows).to_csv(out/'model_performance.csv',index=False)
pd.DataFrame(detail).to_csv(out/'geometry_errors.csv',index=False)
pd.DataFrame(bootstrap).to_csv(out/'bootstrap_intervals.csv',index=False)
pd.DataFrame(loadrows).to_csv(out/'signed_load_errors.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False),flush=True)
# Data tables are geometry-grouped and include complete 3x3 fine/coarse/reference matrix.
data=[]
for i,r in enumerate(R):
    row={k:v for k,v in r.items() if k not in ('C','worker','tag','level')}
    for label,A in [('fine',Y),('coarse',C),('analytical',B)]:
        for j,k in zip(ii,jj):row[f'{label}_C{j+1}{k+1}_nm_N']=A[i,j,k]
    data.append(row)
pd.DataFrame(data).to_csv(root/'dataset.csv',index=False)
print('DATASET',n,flush=True)
