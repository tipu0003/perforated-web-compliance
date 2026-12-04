from pathlib import Path
import numpy as np, json, csv, subprocess, sys, re, shutil, time, argparse
from scipy.stats import qmc
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parent
exe=r'C:\Program Files\ANSYS Inc\v241\ansys\bin\winx64\ANSYS241.exe'
E=200e9; nu=.3; thickness=.012; H=1.; F=1e4
PCTS=np.array([.25,.5,.75]); WIDTH=.06
# Distinct geometry groups; all split assignments fixed before learning.
def designs():
    r=[]
    for split,n,seed,lo,hi in [('train',160,291,.12,.31),('validation',40,292,.12,.31),('test_ID',48,293,.12,.31),('test_OOD',48,294,.32,.39)]:
        x=qmc.LatinHypercube(5,seed=seed).random(n)
        for j,v in enumerate(x):
            L=5+5*v[0];cx=(.24+.52*v[1])*L;ry=lo+(hi-lo)*v[2];aspect=.75+.65*v[3];cy=(2*v[4]-1)*min(.09,.475-ry)
            r.append(dict(id=f'{split}_{j:03d}',split=split,L=float(L),cx=float(cx),ry=float(ry),rx=float(ry*aspect),cy=float(cy)))
    return r
def seg(a,b,h):
    return np.linspace(a,b,max(1,int(np.ceil((b-a)/h)))+1)
def mesh(g,level):
    # A four-sided conforming annular O-grid and two rectangular extensions.
    h,nr={'vcoarse':(.32,3),'coarse':(.22,4),'mid':(.15,6),'fine':(.105,9),'extra':(.0525,18),'reference':(.0375,25),'refined_reference':(.02625,36),'ultra_reference':(.01875,50)}[level]
    L,cx,ry,rx,cy=[g[k] for k in ['L','cx','ry','rx','cy']]
    xl=cx-.82;xr=cx+.82
    xx=seg(xl,xr,h);yy=seg(-.5,.5,h)
    bottom=np.c_[xx,np.full(len(xx),-.5)]
    right=np.c_[np.full(len(yy)-1,xr),yy[1:]]
    top=np.c_[xx[-2::-1],np.full(len(xx)-1,.5)]
    left=np.c_[np.full(len(yy)-2,xl),yy[-2:0:-1]]
    outer=np.vstack([bottom,right,top,left]); n=len(outer)
    v=outer-[cx,cy]
    inner=np.array([cx,cy])+v/np.sqrt((v[:,0]/rx)**2+(v[:,1]/ry)**2)[:,None]
    pts=[];ids={};elem=[]
    def node(x,y):
        key=(round(float(x),11),round(float(y),11))
        if key not in ids: ids[key]=len(pts)+1;pts.append(key)
        return ids[key]
    rings=[]
    for i in range(nr+1):
        t=i/nr
        rings.append([node(*p) for p in (1-t)*inner+t*outer])
    for i in range(nr):
        for j in range(n):
            k=(j+1)%n
            elem.append([rings[i][j],rings[i+1][j],rings[i+1][k],rings[i][k]])
    for arr in [seg(0,xl,h),seg(xr,L,h)]:
        grid=[[node(x,y) for y in yy] for x in arr]
        for i in range(len(arr)-1):
            for j in range(len(yy)-1):
                elem.append([grid[i][j],grid[i+1][j],grid[i+1][j+1],grid[i][j+1]])
    p=np.array(pts);el=np.array(elem)
    # Determinant at four Gauss points (not merely signed area).
    minjac=1e9
    for xi in [-1/np.sqrt(3),1/np.sqrt(3)]:
        for eta in [-1/np.sqrt(3),1/np.sqrt(3)]:
            d=np.array([[-(1-eta),-(1-xi)],[(1-eta),-(1+xi)],[(1+eta),(1+xi)],[-(1+eta),(1-xi)]])/4
            jac=np.linalg.det(np.einsum('eni,nj->eij',p[el-1],d))
            minjac=min(minjac,jac.min())
    if minjac<=0:raise ValueError((g,level,minjac))
    # Work-conjugate distributed loads and observations: exact integration of
    # piecewise-linear edge shape functions over physical top-surface patches.
    i=np.flatnonzero(abs(p[:,1]-.5)<1e-8);i=i[np.argsort(p[i,0])]
    w=np.zeros((3,len(p)))
    for j,c in enumerate(PCTS*L):
        a,b=c-WIDTH*L/2,c+WIDTH*L/2
        for v,z in zip(i[:-1],i[1:]):
            x0,x1=p[v,0],p[z,0];s0,s1=max(a,x0),min(b,x1)
            if s1<=s0:continue
            ii=((s1-x0)**2-(s0-x0)**2)/(2*(x1-x0))
            w[j,z]+=ii/(b-a);w[j,v]+=(s1-s0-ii)/(b-a)
    assert np.allclose(w.sum(1),1,atol=1e-10)
    return p,el,w,minjac
def baseline(g):
    L,cx,ry,rx,cy=[g[k] for k in ['L','cx','ry','rx','cy']]
    x=np.linspace(0,L,2401);c=PCTS*L;a=c-WIDTH*L/2;b=c+WIDTH*L/2
    R=1-c/L
    M=x[:,None]*R-((np.maximum(x[:,None]-a,0)**2-np.maximum(x[:,None]-b,0)**2)/(2*(b-a)))
    V=R-(np.maximum(x[:,None]-a,0)-np.maximum(x[:,None]-b,0))/(b-a)
    yhalf=ry*np.sqrt(np.maximum(0,1-((x-cx)/rx)**2))
    A=thickness*(1-2*yhalf);yb=-thickness*2*yhalf*cy/A
    I=thickness*(1/12-2*yhalf**3/3-2*yhalf*cy*cy)-A*yb**2
    integr=M[:,:,None]*M[:,None,:]/(E*I[:,None,None])+V[:,:,None]*V[:,None,:]/((5/6)*E/(2*(1+nu))*A[:,None,None])
    return np.trapezoid(integr,x,axis=0)*1e9
def inp(g,level,folder,tag,comb=None,keep=False):
    p,el,w,jac=mesh(g,level)
    folder.mkdir(parents=True,exist_ok=True)
    q=['/CLEAR,NOSTART','/PREP7','ET,1,PLANE182','KEYOPT,1,3,3','KEYOPT,1,1,2',f'R,1,{thickness}','MP,EX,1,2e11','MP,PRXY,1,.3','TYPE,1','MAT,1','REAL,1']
    q+= [f'N,{i},{x:.11g},{y:.11g},0' for i,(x,y) in enumerate(p,1)]
    q+=['E,'+','.join(map(str,e)) for e in el]
    left=np.flatnonzero(abs(p[:,0])<1e-8)+1; right=np.flatnonzero(abs(p[:,0]-g['L'])<1e-8)+1
    q += [f'D,{i},UY,0' for i in np.r_[left,right]]
    pin=left[np.argmin(abs(p[left-1,1]))]
    q += [f'D,{pin},UX,0','ALLSEL,ALL','FINISH']
    if keep:q+=['SAVE,model,db']
    q+=['/SOLU','ANTYPE,STATIC','NLGEOM,OFF','EQSLV,SPARSE','OUTRES,ALL,NONE','OUTRES,NSOL,ALL','OUTRES,RSOL,ALL']
    if keep:q+=['OUTRES,ALL,ALL']
    loads=np.eye(3) if comb is None else np.asarray(comb).reshape(-1,3)
    for j,vec in enumerate(loads,1):
        q+=['FDELE,ALL,ALL','KBC,1',f'TIME,{j}']
        load=vec@w
        q += [f'F,{i+1},FY,{-F*v:.12g}' for i,v in enumerate(load) if abs(v)>1e-12]
        q+=['SOLVE']
    q+=['FINISH','/POST1',f'*CFOPEN,{tag},txt','*DIM,dy,ARRAY,'+str(len(p))]
    for j in range(1,len(loads)+1):
        q += [f'SET,{j},1','*VGET,dy(1),NODE,1,U,Y']
        for k in range(3):
            q += [f'v{k+1}=0']
            q += [f'v{k+1}=v{k+1}+dy({i+1})*({-v*1e9/F:.12g})' for i,v in enumerate(w[k]) if v>1e-12]
        q+=['*VWRITE,v1,v2,v3','(3(1X,E24.15))']
    q+=['*CFCLOS','FINISH']
    if keep:
        np.savetxt(folder/'nodes.csv',np.c_[np.arange(1,len(p)+1),p],delimiter=',',header='id,x,y',comments='')
        np.savetxt(folder/'elements.csv',np.c_[np.arange(1,len(el)+1),el],delimiter=',',header='id,n1,n2,n3,n4',comments='',fmt='%d')
        np.savetxt(folder/'port_weights.csv',w.T,delimiter=',',header='w1,w2,w3',comments='')
    return q,dict(nnodes=len(p),nelems=len(el),minjac=float(jac))
def batch(args):
    worker,tasks,folder=args
    job=folder/f'worker_{worker:02d}';job.mkdir(exist_ok=True)
    q=['/BATCH','/NOPR']
    records=[]
    for g,level in tasks:
        tag=g['id']+'_'+level
        commands,md=inp(g,level,job,tag)
        # Separate input file preserves an exact traceable mesh and loading definition.
        (job/(tag+'.inc')).write_text('\n'.join(commands)+'\n')
        q += [f'/COM,CASE_START_{tag}',f'/INPUT,{tag},inc',f'/COM,CASE_END_{tag}']
        records.append(dict(**g,level=level,tag=tag,**md,worker=worker))
    q+=['/EXIT,NOSAVE'];(job/'batch.inp').write_text('\n'.join(q)+'\n')
    start=time.perf_counter()
    proc=subprocess.run([exe,'-b','-smp','-np','2','-j','batch','-i','batch.inp','-o','batch.out'],cwd=job)
    log=(job/'batch.out').read_text(errors='replace')
    errors=re.findall(r'NUMBER OF ERROR\s+MESSAGES ENCOUNTERED=\s*(\d+)',log)
    warnings=re.findall(r'NUMBER OF WARNING MESSAGES ENCOUNTERED=\s*(\d+)',log)
    results=[]
    for r in records:
        path=job/(r['tag']+'.txt')
        try:
            a=np.loadtxt(path).T
            if a.shape!=(3,3) or not np.isfinite(a).all():raise ValueError(a.shape)
            sym=(a+a.T)/2;rec=np.linalg.norm(a-a.T)/np.linalg.norm(a)
            eig=np.linalg.eigvalsh(sym)
            if rec>1e-6 or eig[0]<=0:raise ValueError((rec,eig))
            results.append(dict(**r,C=sym.tolist(),reciprocity=float(rec),min_eigen=float(eig[0])))
        except Exception as ex: print('FAILED',r['tag'],repr(ex),flush=True)
    literal_error='*** ERROR ***' in log
    report=dict(worker=worker,requested=len(records),successful=len(results),exit=proc.returncode,errors=errors,warnings=warnings,literal_error=literal_error,complete='RUN COMPLETED' in log,elapsed=time.perf_counter()-start)
    (job/'worker_status.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
    if proc.returncode != 0 or not errors or any(int(e) for e in errors) or literal_error or 'RUN COMPLETED' not in log or len(results) != len(records):
        raise RuntimeError(('Invalid ANSYS batch; inspect preserved logs',report))
    return results
def execute(tasks,name,workers=4):
    dest=root/name
    if dest.exists() and any(dest.iterdir()):raise FileExistsError('Use a new stage name to preserve prior evidence: '+str(dest))
    dest.mkdir(exist_ok=True)
    chunks=[tasks[i::workers] for i in range(workers)]
    with ThreadPoolExecutor(max_workers=workers) as pool:rows=sum(list(pool.map(batch,[(i,t,dest) for i,t in enumerate(chunks) if t])),[])
    (dest/'records.json').write_text(json.dumps(rows,indent=2))
    print('DATA',name,len(rows),'of',len(tasks),flush=True)
    return rows
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['pilot','full','mesh']);a.add_argument('--workers',type=int,default=4);args=a.parse_args()
    gs=designs();(root/'designs.json').write_text(json.dumps(gs,indent=2))
    if args.stage=='pilot': tasks=[(g,l) for g in [gs[0],gs[1],gs[2],gs[248]] for l in ['coarse','fine','extra']]
    elif args.stage=='full':tasks=[(g,l) for g in gs for l in ['coarse','fine']]
    else:tasks=[(g,'extra') for g in [*gs[0:8],*gs[160:164],*gs[200:206],*gs[248:254]]]
    execute(tasks,args.stage,args.workers)
