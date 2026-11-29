import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import numpy as np,pandas as pd,json,joblib,time,sys
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import make_pipeline
from concurrent.futures import ThreadPoolExecutor
from generate_fem import baseline
root=Path(__file__).resolve().parent;out=root/'MF_ML';out.mkdir(exist_ok=True)
ii,jj=np.triu_indices(3)
def sym(A):return (A+A.swapaxes(-1,-2))*.5
def pack(A):return A[...,ii,jj]
def unpack(v):
    A=np.zeros(v.shape[:-1]+(3,3));A[...,ii,jj]=v;A[...,jj,ii]=v;return A
def spectral(A,f):
    l,v=np.linalg.eigh(sym(A));return sym((v*f(l)[...,None,:])@v.swapaxes(-1,-2))
def invsqrt(A):return spectral(A,lambda x:1/np.sqrt(np.maximum(x,1e-20)))
def sqrt(A):return spectral(A,lambda x:np.sqrt(np.maximum(x,1e-20)))
def log(A):return spectral(A,lambda x:np.log(np.maximum(x,1e-20)))
def exp(A):return spectral(A,np.exp)
def norm(A):return np.linalg.norm(A,axis=(-2,-1))
def energy(P,T):
    v=invsqrt(T);return np.max(np.abs(np.linalg.eigvalsh(sym(v@(P-T)@v))),axis=-1)
def frob(P,T):return norm(P-T)/norm(T)
def records(files):
    r={}
    for fn in files:
        for x in json.loads((root/fn/'records.json').read_text()):r.setdefault(x['id'],{})[x['level']]=x
    return r
def arrays(r):
    ids=sorted(r);g=[r[i]['fine'] for i in ids]
    matrices={l:np.array([r[i][l]['C'] for i in ids]) for l in ['vcoarse','coarse','mid','fine']}
    X0=np.array([[z['L'],z['cx']/z['L'],z['ry'],z['rx']/z['ry'],z['cy']] for z in g])
    ry=X0[:,2];rx=ry*X0[:,3];cy=X0[:,4];gap1=.5-ry-cy;gap2=.5-ry+cy
    x=np.c_[X0,np.log(gap1),np.log(gap2),np.log1p(rx/gap1),np.log1p(rx/gap2),np.abs(X0[:,1]-.25),np.abs(X0[:,1]-.5),np.abs(X0[:,1]-.75)]
    return np.array(ids),np.array([z['split'] for z in g]),g,matrices,x
PAIRS={'VC_C':('vcoarse','coarse',.32,.22),'C_M':('coarse','mid',.22,.15)}
def make_context(m,x,pair):
    low,high,hl,hh=PAIRS[pair];L=m[low];H=m[high];F=m['fine'];W=invsqrt(H);S=sqrt(H)
    D=-log(W@L@W);T=log(W@F@W)
    d=np.maximum(norm(D),1e-10)
    Dn=D/d[:,None,None]
    # Inputs depend only on geometry and the two inexpensive meshes.
    dx=np.c_[x,np.log(d),pack(Dn),np.linalg.eigvalsh(Dn),pack(log(H)/(1+np.log1p(np.linalg.norm(H,axis=(1,2)))[:,None,None]))]
    return dict(L=L,H=H,F=F,D=D,T=T,S=S,d=d,x=x,dx=dx,p=(hh*hh-.105**2)/(hl*hl-hh*hh))
def reconstruct(q,T):
    return sym(q['S']@exp(sym(T))@q['S'])
def subset(q,idx):
    return {k:(v[idx] if isinstance(v,np.ndarray) else v) for k,v in q.items()}
def make_reg(cfg):
    alg,a,b=cfg
    if alg=='KRR':return make_pipeline(StandardScaler(),KernelRidge(alpha=a,gamma=b,kernel='rbf'))
    if alg=='Ridge':return make_pipeline(StandardScaler(),PolynomialFeatures(degree=int(b),include_bias=False),StandardScaler(),Ridge(alpha=a))
    return ExtraTreesRegressor(n_estimators=128,min_samples_leaf=int(a),max_features=1.,random_state=327,n_jobs=1)
configs=[]
for a in [1e-6,1e-4,.01,.1]:
    for b in [.01,.04,.15,.5]:configs.append(('KRR',a,b))
for a in [.001,.1,1,10]:
    for b in [1,2]:configs.append(('Ridge',a,b))
for a in [2,4,8]:configs.append(('Trees',a,0))
def alpha(q,idx):
    D=q['D'][idx];T=q['T'][idx]
    # Balance each geometry by its discrepancy magnitude.
    v=np.sum(D*T,axis=(1,2))/np.maximum(norm(D)**2,1e-20)
    return float(np.median(v)),v
def fitted_model(q,idx,method,cfg):
    a,rat=alpha(q,idx)
    T=q['T'][idx];D=q['D'][idx];d=q['d'][idx]
    r=make_reg(cfg)
    if method=='scalar':
        r.fit(q['dx'][idx],rat)
    elif method=='normalized_residual':
        r.fit(q['dx'][idx],pack(T-a*D)/d[:,None])
    elif method=='one_grid':
        r.fit(q['x'][idx],pack(T))
    elif method=='two_grid_raw':
        # Additive whitened correction, not log/exponential.
        W=invsqrt(q['H'][idx]);A=W@(q['F'][idx]-q['H'][idx])@W
        r.fit(q['dx'][idx],pack(A)/d[:,None])
    elif method=='two_grid_direct':
        r.fit(q['dx'][idx],pack(T))
    bound=max(1.,float(np.max(norm(T)/d))*2)
    limits=(float(min(-.5,np.min(rat)-.25)),float(max(.5,np.max(rat)+.25)))
    return dict(method=method,reg=r,a=a,bound=bound,limits=limits,cfg=cfg)
def predict(q,model):
    method=model['method'];r=model['reg'];D=q['D'];d=q['d']
    if method=='scalar':
        coeff=np.clip(r.predict(q['dx']),*model['limits']);T=coeff[:,None,None]*D
    elif method=='normalized_residual':
        T=model['a']*D+unpack(r.predict(q['dx']))*d[:,None,None]
    elif method=='one_grid':
        T=unpack(r.predict(q['x']))
    elif method=='two_grid_raw':
        A=unpack(r.predict(q['dx']))*d[:,None,None];return sym(q['H']+q['S']@A@q['S'])
    elif method=='two_grid_direct':
        T=unpack(r.predict(q['dx']))
    if method in ['scalar','normalized_residual','two_grid_direct']:
        # Prevent unsupported extrapolation of the tangent correction, using only fitting-set ratios.
        cap=np.minimum(model['bound']*d,np.log(4));factor=np.minimum(1,cap/np.maximum(norm(T),1e-20))
        T=T*factor[:,None,None]
    else:T=spectral(T,lambda x:np.clip(x,-np.log(4),np.log(4)))
    return reconstruct(q,T)
def val_score(P,F,sp):
    e=energy(P,F);vals=[]
    for s in ['test_ID','test_OOD']:
        a=e[sp==s];vals.append(float(np.median(a)+.25*np.quantile(a,.9)))
    return float(np.mean(vals)),vals
def eval_metrics(P,F):
    n=len(F);ok=np.isfinite(P).all(axis=(1,2));e=np.full(n,np.inf);f=np.full(n,np.inf);mine=np.full(n,np.nan)
    if np.any(ok):
        e[ok]=energy(P[ok],F[ok]);f[ok]=frob(P[ok],F[ok]);mine[ok]=np.linalg.eigvalsh(sym(P[ok]))[:,0]
    return e,f,mine
def fit():
    old=records(['full','mf_develop']);ids,sp,g,m,x=arrays(old)
    train=np.where(np.isin(sp,['train','validation']))[0]
    valid=np.where(np.isin(sp,['test_ID','test_OOD'])&(ids!='test_OOD_000'))[0]
    refit=np.where(np.isin(sp,['train','validation','test_ID']))[0]
    contexts={p:make_context(m,x,p) for p in PAIRS}
    methods=['scalar','normalized_residual','one_grid','two_grid_raw','two_grid_direct']
    def task(a):
        pair,method,cfg=a;q=contexts[pair]
        try:
            mdl=fitted_model(q,train,method,cfg);P=predict(subset(q,valid),mdl)
            score,vs=val_score(P,q['F'][valid],sp[valid])
            return [pair,method,*cfg,score,*vs]
        except Exception:return [pair,method,*cfg,1e10,1e10,1e10]
    tasks=[(p,k,c) for p in PAIRS for k in methods for c in configs]
    nw=int(os.getenv('MF_WORKERS','4'))
    with ThreadPoolExecutor(max_workers=nw) as pool:rows=list(pool.map(task,tasks))
    cols=['pair','method','algorithm','a','b','score','ID_score','OOD_score']
    df=pd.DataFrame(rows,columns=cols);df.to_csv(out/'validation_search.csv',index=False)
    fits={};valrows=[]
    for p,q in contexts.items():
        va=subset(q,valid)
        a,_=alpha(q,train)
        preds={'lower_FEM':va['L'],'anchor_FEM':va['H'],'Richardson_linear':va['H']+va['p']*(va['H']-va['L']),'Richardson_log':reconstruct(va,va['p']*va['D']),'global_log_scale':reconstruct(va,a*va['D'])}
        for k in methods:
            r=df[(df.pair==p)&(df.method==k)].sort_values('score').iloc[0]
            cfg=(r.algorithm,float(r.a),float(r.b));mdl=fitted_model(q,train,k,cfg)
            preds[k]=predict(va,mdl);fits[p,k]=dict(cfg=cfg,score=float(r.score))
        for k,P in preds.items():
            for ss in ['test_ID','test_OOD']:
                idx=sp[valid]==ss;e=energy(P[idx],va['F'][idx]);valrows.append(dict(pair=p,model=k,split=ss,median=float(np.median(e)),p90=float(np.quantile(e,.9))))
    pd.DataFrame(valrows).to_csv(out/'validation_performance.csv',index=False)
    # Proposed family is restricted to the two-grid, log-space normalized correction models.
    selected=min([(p,k,v) for (p,k),v in fits.items() if k in ['scalar','normalized_residual','two_grid_direct']],key=lambda a:a[2]['score'])
    pair,method,info=selected
    locked={'pair':pair,'method':method,'config':info['cfg'],'validation_score':info['score'],'fit_ids':ids[refit].tolist(),'selection_ids':ids[valid].tolist(),'all_selected':{p+'__'+k:v for (p,k),v in fits.items()}}
    (out/'locked_method.json').write_text(json.dumps(locked,indent=2))
    fitted={}
    for (p,k),v in fits.items():fitted[p+'__'+k]=fitted_model(contexts[p],refit,k,v['cfg'])
    fitted['global_alpha']={p:alpha(q,refit)[0] for p,q in contexts.items()}
    joblib.dump(fitted,out/'locked_models.joblib')
    print('LOCKED',pair,method,info,flush=True)
    print(pd.DataFrame(valrows).to_string(index=False),flush=True)
def confirm():
    locked=json.loads((out/'locked_method.json').read_text());fits=joblib.load(out/'locked_models.joblib')
    new=records(['mf_confirm']);ids,sp,g,m,x=arrays(new);assert len(ids)==128
    assert not set(ids)&set(locked['fit_ids']+locked['selection_ids'])
    pair=locked['pair'];method=locked['method']
    contexts={p:make_context(m,x,p) for p in PAIRS}
    q=contexts[pair]
    # Locked configurations from failed first candidate, evaluated on fresh designs using identical feature construction.
    # No comparator re-tuning on fresh labels.
    preds={'analytical':np.array([baseline(r) for r in g]),'vcoarse_FEM':m['vcoarse'],'coarse_FEM':m['coarse'],'mid_FEM':m['mid']}
    for p,ctx in contexts.items():
        preds[p+'__Richardson_linear']=ctx['H']+ctx['p']*(ctx['H']-ctx['L'])
        preds[p+'__Richardson_log']=reconstruct(ctx,ctx['p']*ctx['D'])
        preds[p+'__global_log_scale']=reconstruct(ctx,fits['global_alpha'][p]*ctx['D'])
        for k in ['scalar','normalized_residual','one_grid','two_grid_raw','two_grid_direct']:
            preds[p+'__'+k]=predict(ctx,fits[p+'__'+k])
    main=pair+'__'+method;preds['PROPOSED']=preds[main]
    rng=np.random.default_rng(5154);rows=[];detail=[];boot=[];loadrows=[]
    load=rng.normal(size=(len(ids),256,3));load/=np.linalg.norm(load,axis=2,keepdims=True)
    load[:,0,:]=[1,0,0];load[:,1,:]=[0,1,0];load[:,2,:]=[0,0,1]
    uu=np.einsum('nij,nkj->nki',m['fine'],load);ee=np.einsum('nki,nki->nk',load,uu)
    for name,P in preds.items():
        e,f,me=eval_metrics(P,m['fine']);rec=norm(P-P.swapaxes(-1,-2))/norm(P)
        up=np.einsum('nij,nkj->nki',P,load);ep=np.einsum('nki,nki->nk',load,up)
        err=np.linalg.norm(up-uu,axis=2)/np.linalg.norm(uu,axis=2)
        ene=abs(ep-ee)/ee
        for ss in ['confirm_ID','confirm_OOD']:
            idx=np.where(sp==ss)[0];a=e[idx];b=f[idx]
            rows.append(dict(model=name,split=ss,n=len(idx),median_energy=np.median(a),p90_energy=np.quantile(a,.9),max_energy=max(a),median_frobenius=np.median(b),p90_frobenius=np.quantile(b,.9),nonfinite=int(np.sum(~np.isfinite(a))),nonSPD=int(np.sum((me[idx]<=0)|~np.isfinite(me[idx]))),max_reciprocity=np.max(rec[idx]),median_load_displacement=np.median(np.median(err[idx],axis=1)),p90_load_displacement=np.quantile(np.median(err[idx],axis=1),.9),median_sample_energy=np.median(np.median(ene[idx],axis=1))))
            bs=np.median(a[rng.integers(0,len(a),(4000,len(a)))],axis=1)
            boot.append(dict(model=name,split=ss,median=np.median(a),CI_low=np.quantile(bs,.025),CI_high=np.quantile(bs,.975)))
            for i in idx:
                detail.append(dict(id=ids[i],split=sp[i],model=name,energy_error=e[i],frobenius_error=f[i],min_eigen=me[i],reciprocity=rec[i],ry=g[i]['ry']))
                loadrows.append(dict(id=ids[i],split=sp[i],model=name,median_displacement=np.median(err[i]),p95_displacement=np.quantile(err[i],.95),maximum_sample_energy=np.max(ene[i])))
    df=pd.DataFrame(rows);df.to_csv(out/'confirmation_performance.csv',index=False)
    pd.DataFrame(detail).to_csv(out/'confirmation_geometry_errors.csv',index=False)
    pd.DataFrame(boot).to_csv(out/'bootstrap_intervals.csv',index=False)
    pd.DataFrame(loadrows).to_csv(out/'signed_load_errors.csv',index=False)
    np.savez_compressed(out/'confirmation_predictions.npz',ids=ids,split=sp,Y=m['fine'],**{k:v for k,v in preds.items()})
    anchor=PAIRS[pair][1]+'_FEM';gates={}
    for ss,limit in [('confirm_ID',.03),('confirm_OOD',.06)]:
        a=df[(df.model=='PROPOSED')&(df.split==ss)].iloc[0]
        b=df[(df.model==anchor)&(df.split==ss)].iloc[0]
        gates[ss]={'median':float(a.median_energy),'p90':float(a.p90_energy),'anchor_median':float(b.median_energy),'anchor_p90':float(b.p90_energy),'relative_reduction':float(1-a.median_energy/b.median_energy),'passed':bool(a.median_energy<limit and a.median_energy<=.8*b.median_energy and a.p90_energy<b.p90_energy and a.nonSPD==0 and a.nonfinite==0)}
    (out/'gate_results.json').write_text(json.dumps(dict(pair=pair,method=method,anchor=anchor,gates=gates,passed=all(z['passed'] for z in gates.values())),indent=2))
    print('GATE',json.dumps(gates),flush=True)
    print(df[df.model.isin(['PROPOSED','analytical','coarse_FEM','mid_FEM',pair+'__Richardson_linear',pair+'__Richardson_log',pair+'__global_log_scale',pair+'__one_grid',pair+'__two_grid_raw'])].to_string(index=False),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='fit':fit()
    else:confirm()
