"""Honest p-refinement comparator: PLANE183 and SHELL281, existing pilot cases.

Runs one ANSYS process with two cores. No original source or labels are changed.
Patch forces and observations use identical signed quadratic shape weights.
"""
import os
for _key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_key] = '1'
from pathlib import Path
import argparse, hashlib, importlib.util, json, re, subprocess, time
import numpy as np

ROOT = Path(__file__).resolve().parent
EXE = r'C:\Program Files\ANSYS Inc\v241\ansys\bin\winx64\ANSYS241.exe'
FORCE = 1e4
CENTRES = np.array([.25, .5, .75])
WIDTH = .06
PILOT2D = [
    dict(id='dec04_selection_000',split='selection',L=6.105037013727062,cx=1.824079227420382,ry=.16447261530621282,rx=.15644690716740597,cy=-.0017605281374578163),
    dict(id='dec04_selection_016',split='selection',L=8.495316822153853,cx=3.368831994469269,ry=.2947870531306639,rx=.26931946199962764,cy=-.03500899862767778),
    dict(id='dec04_selection_032',split='selection',L=8.645845887936334,cx=4.068113525465056,ry=.2435383717182943,rx=.19432815348666282,cy=.06172996488262136),
    dict(id='dec04_selection_048',split='selection',L=5.660225297306763,cx=3.970120998509332,ry=.1816455288549876,rx=.145524802935758,cy=-.031583467368224184)]

def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj

def sources():
    base = ROOT.parent if ROOT.name == 'quadratic_baseline' else ROOT
    p2 = base/'continuum2d'/'continuum_fem.py'
    if not p2.exists(): p2 = base/'continuum_fem.py'
    return module(p2, 'p2_source'), module(base/'shell3d'/'run_shell.py', 'shell_source')

def q8shape(x, y):
    return np.array([-(1-x)*(1-y)*(1+x+y)/4,
        -(1+x)*(1-y)*(1-x+y)/4,
        -(1+x)*(1+y)*(1-x-y)/4,
        -(1-x)*(1+y)*(1+x-y)/4,
        (1-x*x)*(1-y)/2, (1+x)*(1-y*y)/2,
        (1-x*x)*(1+y)/2, (1-x)*(1-y*y)/2])

def elevate(p, el, g, project=True):
    """Preserve all corner nodes; share each new midside node globally."""
    pts = list(np.asarray(p).copy()); edges = {}; out = []
    boundary_mids = 0
    radius = ((p[:,0]-g['cx'])/g['rx'])**2 + ((p[:,1]-g['cy'])/g['ry'])**2
    onhole = abs(radius-1) < 1e-8
    if p.shape[1] == 3: onhole &= abs(p[:,2]) < 1e-10
    for corners in el:
        mids = []
        for a,b in zip(corners, np.roll(corners,-1)):
            key = tuple(sorted((int(a),int(b))))
            if key not in edges:
                v = (p[a-1]+p[b-1])/2
                if project and onhole[a-1] and onhole[b-1]:
                    d = v[:2]-[g['cx'],g['cy']]
                    v[:2] = [g['cx'],g['cy']] + d/np.sqrt((d[0]/g['rx'])**2+(d[1]/g['ry'])**2)
                    boundary_mids += 1
                pts.append(v); edges[key] = len(pts)
            mids.append(edges[key])
        out.append([*corners,*mids])
    return np.array(pts), np.array(out), edges, boundary_mids

def jacobian_check(p, el, secs=None):
    """3x3 Gauss plus nodal/corner samples; complex-step exact polynomial derivatives."""
    samples = np.unique(np.r_[-1.,np.polynomial.legendre.leggauss(3)[0],1.])
    minimum = np.inf
    for x in samples:
        for y in samples:
            d = np.c_[q8shape(x+1e-30j,y).imag/1e-30,q8shape(x,y+1e-30j).imag/1e-30]
            J = np.einsum('eni,nj->eij',p[el-1],d)
            if p.shape[1] == 2:
                jac = np.linalg.det(J)
            else:
                cross = np.cross(J[:,:,0],J[:,:,1]);jac = np.linalg.norm(cross,axis=1)
                assert np.all(cross[secs==1,2]>0), 'Inverted web'
                assert np.all(cross[secs==2,1]<0), 'Inverted flange'
            minimum = min(minimum,float(jac.min()))
    assert minimum > 1e-14, minimum
    return minimum

def line_weights(p, el, L):
    weights = np.zeros((3,len(p))); seen = set()
    def primitive(s):
        return np.array([(2/3)*s**3-1.5*s**2+s,(2/3)*s**3-.5*s**2,2*s**2-(4/3)*s**3])
    for e in el:
        for i in range(4):
            a,b,m = int(e[i]),int(e[(i+1)%4]),int(e[4+i])
            key=tuple(sorted((a,b)))
            if key in seen or not np.all(abs(p[[a-1,b-1,m-1],1]-.5)<1e-9): continue
            seen.add(key)
            if p[a-1,0]>p[b-1,0]:a,b=b,a
            x0,x1=p[a-1,0],p[b-1,0]
            for k,c in enumerate(CENTRES*L):
                lo=max(x0,c-WIDTH*L/2);hi=min(x1,c+WIDTH*L/2)
                if hi<=lo: continue
                vals=(primitive((hi-x0)/(x1-x0))-primitive((lo-x0)/(x1-x0)))*(x1-x0)/(WIDTH*L)
                weights[k,np.array([a,b,m])-1]+=vals
    return weights

def area_weights(p, el, secs, g):
    """Exact Q8 uniform top-flange patch integrals, including negative corners."""
    weights=np.zeros((3,len(p)))
    L,B=g['L'],g['B'];za,zb=.05*B,.45*B
    gauss=np.array([-1,1])/np.sqrt(3)
    for e in el[secs==2]:
        if not np.all(abs(p[e-1,1]-.5)<1e-9): continue
        x0,x1=p[e[0]-1,0],p[e[1]-1,0]
        z0,z1=p[e[0]-1,2],p[e[3]-1,2]
        assert x1>x0 and z1>z0
        zl,zh=max(z0,za),min(z1,zb)
        if zh<=zl: continue
        for k,c in enumerate(CENTRES*L):
            xl,xh=max(x0,c-WIDTH*L/2),min(x1,c+WIDTH*L/2)
            if xh<=xl:continue
            integral=np.zeros(8)
            for a in gauss:
                x=(xl+xh)/2+a*(xh-xl)/2;xi=2*(x-x0)/(x1-x0)-1
                for b in gauss:
                    z=(zl+zh)/2+b*(zh-zl)/2;eta=2*(z-z0)/(z1-z0)-1
                    integral+=q8shape(xi,eta)*(xh-xl)*(zh-zl)/4
            weights[k,e-1]+=integral/(WIDTH*L*(zb-za))
    return weights

def mesh(g, level, kind, src, project=True):
    if kind=='2d':
        p4,el4,*_=src.mesh(g,level);secs=np.ones(len(el4),dtype=int)
    else:p4,el4,secs,*_=src.mesh(g,level)
    p,el,edges,curved=elevate(p4,el4,g,project=project)
    w=line_weights(p,el,g['L']) if kind=='2d' else area_weights(p,el,secs,g)
    assert np.max(abs(w.sum(1)-1))<1e-10
    assert np.max(abs(w@p[:,0]-CENTRES*g['L']))<1e-9
    ex=CENTRES*g['L'];ex2=ex**2+(WIDTH*g['L'])**2/12
    assert np.max(abs(w@(p[:,0]**2)-ex2))<1e-8
    if kind=='3d':
        ez=.25*g['B'];ez2=ez**2+(.4*g['B'])**2/12
        assert np.max(abs(w@p[:,2]-ez))<1e-10
        assert np.max(abs(w@(p[:,2]**2)-ez2))<1e-10
        assert np.max(abs(w@(p[:,0]*p[:,2])-ex*ez))<1e-9
        assert np.max(abs(w@(p[:,0]**2*p[:,2])-ex2*ez))<1e-8
        assert np.max(abs(w@(p[:,0]*p[:,2]**2)-ex*ez2))<1e-9
    ends=np.where((abs(p[:,0])<1e-9)|(abs(p[:,0]-g['L'])<1e-9))[0]+1
    # Preserve the original corner pin exactly; adding boundary mids does not shift it.
    left4=np.where(abs(p4[:,0])<1e-9)[0]
    pin=int(left4[np.argmin(np.sum(p4[left4,1:]**2,axis=1))]+1)
    jac=jacobian_check(p,el,secs if kind=='3d' else None)
    md=dict(nnodes=len(p),nelems=len(el),ndof_total=(2 if kind=='2d' else 6)*len(p),
        nports=3 if kind=='2d' else 6,minjac=jac,negative_weights=int((w < -1e-14).sum()),
        minimum_weight=float(w.min()),weight_resultant_error=float(abs(w.sum(1)-1).max()),
        weight_xcentroid_error=float(abs(w@p[:,0]-CENTRES*g['L']).max()),
        curved_boundary_mids=curved,support_nodes=len(ends),pin=pin,project_ellipse=project)
    return p,el,secs,w,ends,pin,md

def input_text(g, level, kind, src, tag, folder, project=True, keep_mesh=True):
    p,el,secs,w,ends,pin,md=mesh(g,level,kind,src,project)
    q=['/CLEAR,NOSTART','*GET,tstart,ACTIVE,0,TIME,WALL','/PREP7']
    if kind=='2d':
        q+=['ET,1,PLANE183','KEYOPT,1,1,0','KEYOPT,1,3,3','KEYOPT,1,6,0','R,1,.012','REAL,1']
    else:
        q+=['ET,1,SHELL281','KEYOPT,1,1,0','KEYOPT,1,4,0','KEYOPT,1,5,0','KEYOPT,1,8,2',
            'SECTYPE,1,SHELL',f'SECDATA,{g["tw"]:.12g},1,0,5','SECOFFSET,MID',
            'SECTYPE,2,SHELL',f'SECDATA,{g["tf"]:.12g},1,0,5','SECOFFSET,MID']
    q+=['MP,EX,1,2e11','MP,PRXY,1,.3','TYPE,1','MAT,1']
    p3=np.c_[p,np.zeros(len(p))] if kind=='2d' else p
    q += [f'N,{i},{x:.14g},{y:.14g},{z:.14g}' for i,(x,y,z) in enumerate(p3,1)]
    for sec in np.unique(secs):
        if kind=='3d':q += [f'SECNUM,{sec}']
        q += ['E,'+','.join(map(str,e)) for e in el[secs==sec]]
    for i in ends:
        q += [f'D,{i},UY,0']
        if kind=='3d':q += [f'D,{i},UZ,0']
    q += [f'D,{pin},UX,0','ALLSEL,ALL','FINISH','/SOLU','ANTYPE,STATIC',
        'NLGEOM,OFF','EQSLV,SPARSE','OUTRES,ALL,NONE','OUTRES,NSOL,ALL','OUTRES,RSOL,ALL']
    directions=['Y'] if kind=='2d' else ['Y','Z']
    nports=3*len(directions)
    for j in range(nports):
        q+=['FDELE,ALL,ALL','KBC,1',f'TIME,{j+1}']
        q += [f'F,{i+1},F{directions[j//3]},{FORCE*v:.14g}' for i,v in enumerate(w[j%3]) if abs(v)>1e-14]
        q += ['SOLVE']
    q += ['FINISH','/POST1',f'*CFOPEN,{tag},txt',f'*DIM,uv,ARRAY,{len(p)}']
    for j in range(nports):
        q += [f'SET,{j+1},1']
        for axis,direction in enumerate(directions):
            q += [f'*VGET,uv(1),NODE,1,U,{direction}']
            for k in range(3):
                key=f'q{3*axis+k+1}';q += [key+'=0']
                q += [f'{key}={key}+uv({i+1})*({v*1e9/FORCE:.14g})' for i,v in enumerate(w[k]) if abs(v)>1e-14]
        for off in range(0,nports,3):
            q += ['*VWRITE,'+','.join(f'q{i+1}' for i in range(off,off+3)),'(3(1X,E24.15))']
    q += ['*CFCLOS','FINISH','*GET,tend,ACTIVE,0,TIME,WALL','duration=(tend-tstart)*3600',
        f'*CFOPEN,{tag}_timing,txt','*VWRITE,duration','(E24.15)','*CFCLOS']
    if keep_mesh:
        np.savez_compressed(folder/(tag+'_mesh.npz'),nodes=p,elements=el,sections=secs,weights=w,ends=ends,pin=pin)
    return q,md

def run(tasks, dest, src2,src3,project=True, cores_per_worker=2, keep_mesh=True, expected_hashes=None, before_solver=None):
    assert cores_per_worker in [1,2]
    if dest.exists() and any(dest.iterdir()):raise FileExistsError(dest)
    dest.mkdir(parents=True)
    master=['/BATCH','/NOPR']; manifest=[]
    for kind,g,level in tasks:
        tag=kind+'_'+g['id']+'_'+level
        q,md=input_text(g,level,kind,src2 if kind=='2d' else src3,tag,dest,project,keep_mesh=keep_mesh)
        input_string='\n'.join(q)+'\n'
        digest=hashlib.sha256(input_string.encode()).hexdigest()
        if expected_hashes is not None:assert digest==expected_hashes[tag],('Frozen input differs',tag)
        (dest/(tag+'.inp')).write_text(input_string)
        manifest.append(dict(**g,kind=kind,level=level,tag=tag,input_sha256=digest,**md))
        master += [f'/COM,CASE_START_{tag}',f'/INPUT,{tag},inp',f'/COM,CASE_END_{tag}']
    master+=['/EXIT,NOSAVE'];(dest/'batch.inp').write_text('\n'.join(master)+'\n')
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2))
    if before_solver is not None:before_solver()
    start=time.perf_counter()
    with (dest/'launch.log').open('w') as stream:
        proc=subprocess.run([EXE,'-b','-smp','-np',str(cores_per_worker),'-j','batch','-i','batch.inp','-o','batch.out'],cwd=dest,stdout=stream,stderr=subprocess.STDOUT)
    wall=time.perf_counter()-start
    log=(dest/'batch.out').read_text(errors='replace')
    errors=re.findall(r'NUMBER OF ERROR\s+MESSAGES ENCOUNTERED=\s*(\d+)',log)
    warnings=re.findall(r'NUMBER OF WARNING MESSAGES ENCOUNTERED=\s*(\d+)',log)
    literal_errors=len(re.findall(r'\*\*\*\s+ERROR\s+\*\*\*',log))
    good=[];bad=[]
    for r in manifest:
        try:
            A=np.loadtxt(dest/(r['tag']+'.txt')).reshape(r['nports'],r['nports']).T
            assert np.isfinite(A).all()
            C=(A+A.T)/2;rec=float(np.linalg.norm(A-A.T)/np.linalg.norm(A));eig=np.linalg.eigvalsh(C)
            assert rec<1e-7 and eig[0]>0,(rec,eig)
            good.append(dict(**r,C=C.tolist(),reciprocity=rec,min_eigen=float(eig[0]),condition=float(eig[-1]/eig[0]),
                case_wall_seconds=float(np.loadtxt(dest/(r['tag']+'_timing.txt')))))
        except Exception as ex:bad.append(dict(tag=r['tag'],reason=repr(ex)))
    ok=proc.returncode==0 and bool(errors) and not any(int(e) for e in errors) and literal_errors==0 and 'RUN COMPLETED' in log and not bad
    status=dict(requested=len(manifest),successful=len(good),returncode=proc.returncode,errors=errors,warnings=warnings,
        run_completed='RUN COMPLETED' in log,literal_error_markers=literal_errors,solver_ok=ok,failed=bad,wall_seconds=wall,cores=cores_per_worker,processes=1,
        timing_caveat='Pilot wall times measured with other jobs active, not a speedup benchmark.')
    (dest/'records.json').write_text(json.dumps(good,indent=2));(dest/'status.json').write_text(json.dumps(status,indent=2))
    print(json.dumps(status),flush=True)
    if not ok:raise RuntimeError('ANSYS/data validation failed; preserved all evidence.')

def selfcheck(src2,src3):
    nodes=np.array([[-1,-1],[1,-1],[1,1],[-1,1],[0,-1],[1,0],[0,1],[-1,0]])
    assert np.max(abs(np.array([q8shape(*n) for n in nodes])-np.eye(8)))<1e-14
    gp,gw=np.polynomial.legendre.leggauss(2)
    full=sum(q8shape(x,y)*a*b for x,a in zip(gp,gw) for y,b in zip(gp,gw))/4
    assert np.allclose(full,np.r_[np.full(4,-1/12),np.full(4,1/3)])
    rows=[]
    for kind,gs,src in [('2d',PILOT2D,src2),('3d',[src3.pilot_designs()[i] for i in [0,3]],src3)]:
        for g in gs:
            for level in ['coarse','mid','fine']:
                *_,md=mesh(g,level,kind,src);rows.append(dict(id=g['id'],kind=kind,level=level,**md))
    return dict(q8_full_cell_normalized_weights=full.tolist(),meshes=rows,checks='Kronecker, exact patch moments 1,x,x^2,z,z^2,xz,x^2z,xz^2, signed weights, positive Jacobians, shared mids, unchanged pin')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['check','pilot','smoke'])
    parser.add_argument('--dest',type=Path);parser.add_argument('--straight-ellipse',action='store_true');a=parser.parse_args()
    src2,src3=sources()
    if a.stage=='check':
        result=selfcheck(src2,src3);(ROOT/'quadratic_mesh_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
    else:
        tasks=[('2d',g,l) for g in PILOT2D for l in ['coarse','mid','fine']]
        tasks += [('3d',src3.pilot_designs()[i],l) for i in [0,3] for l in ['coarse','mid','fine']]
        if a.stage=='smoke':tasks=[tasks[0],tasks[12]]
        run(tasks,a.dest or ROOT/a.stage,src2,src3,project=not a.straight_ellipse)
