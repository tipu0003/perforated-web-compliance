"""Six-port perforated I-beam shell benchmark; original files are never modified."""
import os
for _k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[_k]='1'
from pathlib import Path
import numpy as np
import json, subprocess, time, re, argparse, sys
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
EXE=r'C:\Program Files\ANSYS Inc\v241\ansys\bin\winx64\ANSYS241.exe'
F=1e4
LEVELS={'coarse':(.16,6,2),'mid':(.08,12,4),'fine':(.04,24,8),'extra':(.02,48,16),'ultra':(.01,96,32)}
CENTRES=np.array([.25,.5,.75]); WIDTH=.06

def seg(a,b,h):
    return np.linspace(a,b,max(1,int(np.ceil((b-a)/h)))+1)

def pilot_designs():
    raw=[(6.,.5,.24,1.,.0,.30,.012,.016),
         (8.,.35,.30,1.25,.06,.40,.010,.018),
         (5.,.65,.15,.8,-.07,.24,.014,.020),
         (9.,.45,.36,1.15,.04,.32,.008,.014),
         (7.,.6,.33,.9,-.06,.45,.010,.022),
         (6.5,.3,.20,1.35,.08,.28,.016,.024)]
    return [dict(id=f'pilot_{i:03d}',L=L,cx=loc*L,ry=ry,rx=ry*asp,cy=cy,B=B,tw=tw,tf=tf,hole=True,eccentric=True)
            for i,(L,loc,ry,asp,cy,B,tw,tf) in enumerate(raw)]

def mesh(g,level):
    h,nr,nz=LEVELS[level]
    L,cx,ry,rx,cy,B=[g[k] for k in ['L','cx','ry','rx','cy','B']]
    xl=cx-.82; xr=cx+.82
    pts=[]; lookup={}; elems=[]; secs=[]
    def node(x,y,z):
        key=tuple(round(float(v),12) for v in (x,y,z))
        if key not in lookup:lookup[key]=len(pts)+1;pts.append(key)
        return lookup[key]
    yy=seg(-.5,.5,h)
    # Odd number of subdivisions would omit y=0; pin location is independent of it.
    xx=seg(xl,xr,h)
    if g.get('hole',True):
        outer=np.vstack([np.c_[xx,np.full(len(xx),-.5)],
                         np.c_[np.full(len(yy)-1,xr),yy[1:]],
                         np.c_[xx[-2::-1],np.full(len(xx)-1,.5)],
                         np.c_[np.full(len(yy)-2,xl),yy[-2:0:-1]]])
        v=outer-[cx,cy]
        inner=np.array([cx,cy])+v/np.sqrt((v[:,0]/rx)**2+(v[:,1]/ry)**2)[:,None]
        rings=[[node(p[0],p[1],0) for p in (1-i/nr)*inner+(i/nr)*outer] for i in range(nr+1)]
        for i in range(nr):
            for j in range(len(outer)):
                k=(j+1)%len(outer)
                elems.append([rings[i][j],rings[i+1][j],rings[i+1][k],rings[i][k]]);secs.append(1)
        panels=[seg(0,xl,h),seg(xr,L,h)]
    else: panels=[np.unique(np.r_[seg(0,xl,h),xx,seg(xr,L,h)])]
    for arr in panels:
        grid=[[node(x,y,0) for y in yy] for x in arr]
        for i in range(len(arr)-1):
            for j in range(len(yy)-1):
                elems.append([grid[i][j],grid[i+1][j],grid[i+1][j+1],grid[i][j+1]]);secs.append(1)
    xall=np.unique(np.r_[seg(0,xl,h),xx,seg(xr,L,h)])
    zz=np.linspace(-B/2,B/2,2*nz+1)
    topgrid=None
    for y in [-.5,.5]:
        grid=np.array([[node(x,y,z) for z in zz] for x in xall])
        if y>.0:topgrid=grid
        for i in range(len(xall)-1):
            for j in range(len(zz)-1):
                elems.append([grid[i,j],grid[i+1,j],grid[i+1,j+1],grid[i,j+1]]);secs.append(2)
    p=np.array(pts);el=np.array(elems);secs=np.array(secs)
    # Positive mapped surface area at all 2x2 Gauss points, plus orientation check.
    minjac=np.inf;maxaspect=0.
    normals=[]
    for xi in [-1/np.sqrt(3),1/np.sqrt(3)]:
        for eta in [-1/np.sqrt(3),1/np.sqrt(3)]:
            d=np.array([[-(1-eta),-(1-xi)],[(1-eta),-(1+xi)],[(1+eta),(1+xi)],[-(1+eta),(1-xi)]])/4
            J=np.einsum('eni,nj->eij',p[el-1],d)
            cross=np.cross(J[:,:,0],J[:,:,1]);jac=np.linalg.norm(cross,axis=1)
            minjac=min(minjac,float(jac.min()))
            if np.any(cross[secs==1,2]<=0):raise ValueError('Inverted web element')
            normals.append(cross/np.maximum(jac,1e-99)[:,None])
    if minjac<=1e-14:raise ValueError('Zero surface Jacobian')
    edge=np.linalg.norm(p[el-1]-np.roll(p[el-1],-1,axis=1),axis=2)
    maxaspect=float(np.max(edge.max(1)/edge.min(1)))
    # Work-conjugate weights: exact tensor-product integration of bilinear top-flange shapes.
    w=np.zeros((3,len(p)))
    za,zb=(.05*B,.45*B) if g.get('eccentric',True) else (-.5*B,.5*B)
    def linear_integrals(a,b,u,v):
        lo=max(a,u);hi=min(b,v)
        if hi<=lo:return None
        bpart=((hi-u)**2-(lo-u)**2)/(2*(v-u))
        return np.array([hi-lo-bpart,bpart])
    for k,c in enumerate(CENTRES*L):
        xa,xb=c-WIDTH*L/2,c+WIDTH*L/2
        for i in range(len(xall)-1):
            wx=linear_integrals(xa,xb,xall[i],xall[i+1])
            if wx is None:continue
            for j in range(len(zz)-1):
                wz=linear_integrals(za,zb,zz[j],zz[j+1])
                if wz is None:continue
                for di in range(2):
                    for dj in range(2):w[k,topgrid[i+di,j+dj]-1]+=wx[di]*wz[dj]/((xb-xa)*(zb-za))
    if g.get('junction_load',False):
        w[:]=0
        for k,c in enumerate(CENTRES*L):
            xa,xb=c-WIDTH*L/2,c+WIDTH*L/2
            for i in range(len(xall)-1):
                wx=linear_integrals(xa,xb,xall[i],xall[i+1])
                if wx is not None:
                    for di in range(2):w[k,topgrid[i+di,nz]-1]+=wx[di]/(xb-xa)
        za=zb=0.
    assert np.max(abs(w.sum(1)-1))<1e-10
    assert np.max(abs(w@p[:,0]-CENTRES*L))<1e-10
    assert np.max(abs(w@p[:,2]-(za+zb)/2))<1e-10
    ends=np.where((abs(p[:,0])<1e-9)|(abs(p[:,0]-L)<1e-9))[0]+1
    left=np.where(abs(p[:,0])<1e-9)[0]
    pin=int(left[np.argmin(p[left,1]**2+p[left,2]**2)]+1)
    md=dict(nnodes=len(p),nelems=len(el),ndof_total=6*len(p),minjac=minjac,max_edge_aspect=maxaspect,tw=g['tw'],tf=g['tf'],h=h,nradial=nr,nflange_half=nz,pin=pin)
    return p,el,secs,w,ends,pin,md

def input_text(g,level,folder,tag,keep=False,directions=('Y','Z'),combinations=None):
    p,el,secs,w,ends,pin,md=mesh(g,level)
    nports=3*len(directions);md['nports']=nports
    q=['/CLEAR,NOSTART','*GET,tstart,ACTIVE,0,TIME,WALL','/PREP7','ET,1,SHELL181','KEYOPT,1,1,0','KEYOPT,1,3,2','KEYOPT,1,8,2',
       'MP,EX,1,2e11','MP,PRXY,1,.3','SECTYPE,1,SHELL',f'SECDATA,{g["tw"]:.12g},1,0,5','SECOFFSET,MID',
       'SECTYPE,2,SHELL',f'SECDATA,{g["tf"]:.12g},1,0,5','SECOFFSET,MID','TYPE,1','MAT,1']
    q += [f'N,{i},{x:.12g},{y:.12g},{z:.12g}' for i,(x,y,z) in enumerate(p,1)]
    for sec in [1,2]:
        q += [f'SECNUM,{sec}']
        q += ['E,'+','.join(map(str,e)) for e in el[secs==sec]]
    for i in ends:q += [f'D,{i},UY,0',f'D,{i},UZ,0']
    q += [f'D,{pin},UX,0','ALLSEL,ALL','FINISH']
    if keep:q += [f'SAVE,{tag},db']
    q += ['/SOLU','ANTYPE,STATIC','NLGEOM,OFF','EQSLV,SPARSE','OUTRES,ALL,NONE','OUTRES,NSOL,ALL','OUTRES,RSOL,ALL']
    if keep:q += ['OUTRES,ALL,ALL']
    loads=np.eye(nports) if combinations is None else np.array(combinations).reshape(-1,nports)
    for j,vec in enumerate(loads,1):
        q += ['FDELE,ALL,ALL','KBC,1',f'TIME,{j}']
        for axis,direction in enumerate(directions):
            force=vec[axis*3:axis*3+3]@w
            q += [f'F,{i+1},F{direction},{F*v:.12g}' for i,v in enumerate(force) if abs(v)>1e-14]
        q += ['SOLVE']
    q += ['FINISH','/POST1',f'*CFOPEN,{tag},txt',f'*DIM,uv,ARRAY,{len(p)}']
    for j in range(1,len(loads)+1):
        q += [f'SET,{j},1']
        for axis,direction in enumerate(directions):
            q += [f'*VGET,uv(1),NODE,1,U,{direction}']
            for k in range(3):
                idx=axis*3+k+1
                q += [f'q{idx}=0']
                q += [f'q{idx}=q{idx}+uv({i+1})*({v*1e9/F:.12g})' for i,v in enumerate(w[k]) if v>1e-14]
        # APDL limits output records to 128 characters, so write three values per record.
        for offset in range(0,nports,3):
            q += ['*VWRITE,'+','.join('q'+str(i+1) for i in range(offset,offset+3)),'(3(1X,E24.15))']
    q += ['*CFCLOS','FINISH']
    q += ['*GET,tend,ACTIVE,0,TIME,WALL','duration=(tend-tstart)*3600',f'*CFOPEN,{tag}_timing,txt','*VWRITE,duration','(E24.15)','*CFCLOS']
    if keep:
        q += [f'/COPY,batch,rst,,{tag},rst']
        np.savez_compressed(folder/(tag+'_mesh.npz'),nodes=p,elements=el,sections=secs,weights=w,ends=ends,pin=pin)
    return q,md

def batch(arg):
    wi,tasks,dest,keep=arg
    job=dest/f'worker_{wi:02d}';job.mkdir(parents=True,exist_ok=True)
    q=['/BATCH','/NOPR'];rows=[]
    for g,level in tasks:
        tag=g['id']+'_'+level
        commands,md=input_text(g,level,job,tag,keep=keep)
        (job/(tag+'.inp')).write_text('\n'.join(commands)+'\n')
        q += [f'/COM,CASE_START_{tag}',f'/INPUT,{tag},inp',f'/COM,CASE_END_{tag}']
        rows.append({**g,'level':level,'tag':tag,'worker':wi,**md})
    q += ['/EXIT,NOSAVE'];(job/'batch.inp').write_text('\n'.join(q)+'\n')
    (job/'manifest.json').write_text(json.dumps(rows,indent=2))
    start=time.perf_counter()
    with (job/'launch.log').open('w') as stream:
        proc=subprocess.run([EXE,'-b','-smp','-np','2','-j','batch','-i','batch.inp','-o','batch.out'],cwd=job,stdout=stream,stderr=subprocess.STDOUT)
    elapsed=time.perf_counter()-start
    log=(job/'batch.out').read_text(errors='replace') if (job/'batch.out').exists() else ''
    errors=re.findall(r'NUMBER OF ERROR\s+MESSAGES ENCOUNTERED=\s*(\d+)',log)
    warnings=re.findall(r'NUMBER OF WARNING MESSAGES ENCOUNTERED=\s*(\d+)',log)
    good=[];bad=[]
    for r in rows:
        try:
            A=np.loadtxt(job/(r['tag']+'.txt')).reshape(r['nports'],r['nports']).T
            assert A.shape==(r['nports'],r['nports']) and np.isfinite(A).all()
            C=(A+A.T)/2;rec=np.linalg.norm(A-A.T)/np.linalg.norm(A);ev=np.linalg.eigvalsh(C)
            assert rec<1e-7 and ev[0]>0,(rec,ev)
            case_wall=float(np.loadtxt(job/(r['tag']+'_timing.txt')))
            good.append(dict(**r,C=C.tolist(),reciprocity=float(rec),min_eigen=float(ev[0]),condition=float(ev[-1]/ev[0]),case_wall_seconds=case_wall))
        except Exception as ex:bad.append(dict(tag=r['tag'],reason=repr(ex)))
    completed='RUN COMPLETED' in log
    literal_error_marker='*** ERROR ***' in log
    solver_ok=(proc.returncode==0 and bool(errors) and all(int(e)==0 for e in errors) and completed and not literal_error_marker)
    status=dict(worker=wi,requested=len(rows),successful=len(good),returncode=proc.returncode,errors=errors,warnings=warnings,completion_marker=completed,literal_error_marker=literal_error_marker,solver_ok=solver_ok,elapsed=elapsed,failed=bad)
    (job/'status.json').write_text(json.dumps(status,indent=2));(job/'records.json').write_text(json.dumps(good,indent=2))
    print(json.dumps(status),flush=True)
    if not solver_ok or len(good)!=len(rows):
        raise RuntimeError('Worker solver/data validation failed: '+str(job))
    return good,status

def execute(tasks,name,workers=4,keep=False):
    assert 1<=workers<=4
    dest=ROOT/name;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'records.json').exists():raise RuntimeError('Destination already has completed records: '+str(dest))
    start=time.perf_counter()
    # Keep each geometry's hierarchy together, avoiding one worker receiving only
    # expensive reference meshes when the number of levels equals worker count.
    groups={}
    for task in tasks:groups.setdefault(task[0]['id'],[]).append(task)
    if len(groups)>=workers:
        chunks=[[] for _ in range(workers)]
        for i,group in enumerate(groups.values()):chunks[i%workers].extend(group)
    else:chunks=[tasks[i::workers] for i in range(workers)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result=list(pool.map(batch,[(i,t,dest,keep) for i,t in enumerate(chunks) if t]))
    rows=sum([r[0] for r in result],[]);status=[r[1] for r in result]
    (dest/'records.json').write_text(json.dumps(rows,indent=2))
    summary=dict(requested=len(tasks),successful=len(rows),wall_seconds=time.perf_counter()-start,workers=workers,cores_per_worker=2,worker_status=status)
    (dest/'summary.json').write_text(json.dumps(summary,indent=2));print('FINAL '+json.dumps(summary),flush=True)
    return rows

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['meshcheck','smoke','pilot','sanity','extra','sanity_junction','ultra','reference_more']);parser.add_argument('--workers',type=int,default=4);a=parser.parse_args()
    gs=pilot_designs();(ROOT/'pilot_designs.json').write_text(json.dumps(gs,indent=2))
    if a.stage=='meshcheck':
        for g in gs:
            for level in LEVELS:
                *_,md=mesh(g,level);print(g['id'],level,json.dumps(md))
    elif a.stage=='smoke':execute([(gs[0],'coarse')],'smoke',1,True)
    elif a.stage=='pilot':execute([(g,l) for g in gs for l in ['coarse','mid','fine']],'pilot',a.workers,False)
    elif a.stage=='sanity':
        g={**gs[0], 'id':'nohole', 'hole':False,'eccentric':False}
        execute([(g,l) for l in ['coarse','mid','fine']],'sanity',min(a.workers,3),False)
    elif a.stage=='extra':execute([(gs[i],'extra') for i in [0,3]],'extra',min(a.workers,2),False)
    elif a.stage=='sanity_junction':
        g={**gs[0], 'id':'nohole_junction', 'hole':False,'eccentric':False,'junction_load':True,'L':12.,'cx':6.}
        execute([(g,l) for l in ['coarse','mid','fine']],'sanity_junction',min(a.workers,2),False)
    elif a.stage=='ultra':execute([(gs[i],'ultra') for i in [0,3]],'ultra',min(a.workers,2),False)
    elif a.stage=='reference_more':execute([(gs[i],lev) for i in [1,5] for lev in ['extra','ultra']],'reference_more',min(a.workers,2),False)
