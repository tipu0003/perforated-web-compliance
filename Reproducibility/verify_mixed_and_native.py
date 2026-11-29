import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import numpy as np,pandas as pd,json,subprocess,re,shutil,time
from concurrent.futures import ThreadPoolExecutor
from PIL import Image,ImageStat
from fem_multilevel import inp,mesh,exe
root=Path(__file__).resolve().parent;dest=root/'Verification';dest.mkdir(exist_ok=True)
native=root/'ANSYS_Native_Figures';native.mkdir(exist_ok=True)
data=json.loads((root/'mf_confirm'/'records.json').read_text())
by={r['id']:r for r in data if r['level']=='fine'}
pred=np.load(root/'MF_ML'/'confirmation_predictions.npz')
pi={i:k for k,i in enumerate(pred['ids'])}
loads=np.array([[.70,-.35,1.10],[-.80,.50,.20],[.35,.90,-.60]])
gs=[g for g in by.values() if int(g['id'][-3:]) in [0,16,32,48]]
def make(g):
    name=g['id'];job=dest/name;job.mkdir(exist_ok=True)
    q,md=inp(g,'fine',job,'mixed',comb=loads,keep=True)
    p,el,w,jac=mesh(g,'fine');n=len(p)
    left=np.flatnonzero(abs(p[:,0])<1e-8)+1;right=np.flatnonzero(abs(p[:,0]-g['L'])<1e-8)+1
    q+=['/POST1','ALLSEL,ALL',f'*DIM,sigv,ARRAY,{n}',f'*DIM,uyv,ARRAY,{n}','*CFOPEN,quality,txt']
    for k in range(1,4):
        q+=[f'SET,{k},1','*VGET,sigv(1),NODE,1,S,EQV','*VGET,uyv(1),NODE,1,U,Y','*VSCFUN,vmmax,MAX,sigv(1)','*VSCFUN,uymin,MIN,uyv(1)','*VSCFUN,uymax,MAX,uyv(1)','rfy=0']
        for nd in np.r_[left,right]:q += [f'*GET,rr,NODE,{nd},RF,FY','rfy=rfy+rr']
        q += ['*VWRITE,vmmax,uymin,uymax,rfy','(4(1X,E24.15))']
    q+=['*CFCLOS','FINISH']
    requested=[]
    def plot(slug,title,cmd,setup=()):
        requested.append(slug);q.extend(setup);q.extend(['/TITLE,'+title,'/COM,NATIVE_PLOT|'+slug,cmd])
    if int(name[-3:]) in [0,32]:
        q+=['/SHOW,PNG','/GFILE,1800','PNGR,COLOR,2','PNGR,ORIENT,HORIZ','/RGB,INDEX,100,100,100,0','/RGB,INDEX,0,0,0,15','/VIEW,1,0,0,1','/VUP,1,Y','/AUTO,1','/GRAPHICS,FULL','/ESHAPE,1','/PREP7','ALLSEL,ALL']
        plot('01_geometry_boundary','Perforated steel web - finite element geometry boundary','EPLOT',['/EDGE,1,1','/PNUM,MAT,1','/NUMBER,1'])
        plot('02_fine_mesh','Fine PLANE182 mesh - conforming annular grid','EPLOT',['/EDGE,1,0','/PNUM,DEFA'])
        plot('03_supports_loads','Mixed load case 3 - FE load and support locations','EPLOT',['/PBC,U,,1','/PBC,F,,1'])
        plot('04_opening_mesh_detail','Mesh detail around the elliptical opening','EPLOT',[f'ESEL,S,CENT,X,{g["cx"]-g["rx"]-.25:.9g},{g["cx"]+g["rx"]+.25:.9g}','NSLE,S','/AUTO,1','/PBC,DEFA'])
        q+=['ALLSEL,ALL','FINISH','/POST1','/AUTO,1','/PBC,DEFA','/DSCALE,1,AUTO']
        for k in range(1,4):
            q += [f'SET,{k},1','ALLSEL,ALL','/AUTO,1','/EDGE,1,1']
            for lab,title,cmd in [('vertical_displacement','Vertical displacement (m)','PLNSOL,U,Y'),('von_mises_stress','von Mises stress (Pa)','PLNSOL,S,EQV'),('max_principal_stress','Maximum principal stress (Pa)','PLNSOL,S,1')]:
                plot(f'{k+4:02d}_{k}_{lab}',f'Mixed load {k} - {title}',cmd)
            if k==1:
                plot('08_deformed_overlay','Mixed load 1 - deformed / undeformed overlay','PLDISP,2')
                plot('09_total_displacement','Mixed load 1 - total displacement (m)','PLNSOL,U,SUM')
                plot('10_shear_stress','Mixed load 1 - shear stress XY (Pa)','PLNSOL,S,XY')
                plot('11_elastic_axial_strain','Mixed load 1 - longitudinal elastic strain','PLNSOL,EPEL,X')
                plot('12_opening_stress_detail','Mixed load 1 - opening von Mises stress detail (Pa)','PLNSOL,S,EQV',[f'ESEL,S,CENT,X,{g["cx"]-g["rx"]-.3:.9g},{g["cx"]+g["rx"]+.3:.9g}','NSLE,S','/AUTO,1'])
                q+=['ALLSEL,ALL','/AUTO,1']
        q+=['/SHOW,CLOSE','FINISH']
    q+=['/EXIT,NOSAVE'];(job/'verify.inp').write_text('\n'.join(q)+'\n')
    r=subprocess.run([str(exe),'-b','-smp','-np','2','-j','verify','-i','verify.inp','-o','verify.out'],cwd=job)
    log=(job/'verify.out').read_text(errors='replace');errs=re.findall(r'NUMBER OF ERROR\s+MESSAGES ENCOUNTERED=\s*(\d+)',log);warn=re.findall(r'NUMBER OF WARNING MESSAGES ENCOUNTERED=\s*(\d+)',log)
    actual=np.loadtxt(job/'mixed.txt');quality=np.loadtxt(job/'quality.txt');F=np.array(g['C'])
    calc=loads@F.T;proposal=loads@pred['PROPOSED'][pi[name]].T
    rows=[]
    for k in range(3):
        rel=float(np.linalg.norm(actual[k]-calc[k])/np.linalg.norm(actual[k]))
        mlerr=float(np.linalg.norm(actual[k]-proposal[k])/np.linalg.norm(actual[k]))
        target_force=1e4*np.sum(loads[k]);equil=abs(quality[k,3]-target_force)/max(1e4,abs(target_force))
        rows.append(dict(id=name,split=g['split'],load_case=k+1,f1=loads[k,0],f2=loads[k,1],f3=loads[k,2],ansys_u1_mm=actual[k,0]*.01,ansys_u2_mm=actual[k,1]*.01,ansys_u3_mm=actual[k,2]*.01,ml_u1_mm=proposal[k,0]*.01,ml_u2_mm=proposal[k,1]*.01,ml_u3_mm=proposal[k,2]*.01,superposition_error=rel,ml_displacement_error=mlerr,equilibrium_error=equil,max_von_mises_MPa=quality[k,0]/1e6,min_UY_mm=quality[k,1]*1000,max_UY_mm=quality[k,2]*1000,solver_errors=int(errs[-1]) if errs else -1,solver_warnings=int(warn[-1]) if warn else -1))
    images=[];active=None
    for line in log.splitlines():
        m=re.match(r'\s*NATIVE_PLOT\|([\w]+)',line)
        if m:active=m.group(1)
        m=re.search(r'WRITTEN TO FILE\s+(verify\d+\.png)',line,re.I)
        if m and active:
            f=job/m.group(1)
            if f.exists():
                im=Image.open(f);im.load()
                if max(ImageStat.Stat(im.convert('RGB')).stddev)>4 and im.width>=1000:
                    target=native/name;target.mkdir(exist_ok=True)
                    dst=target/(active+'.png');shutil.copy2(f,dst)
                    images.append(dict(design=name,plot=active,file=dst.relative_to(native).as_posix(),width=im.width,height=im.height))
            active=None
    print(name,'solver errors',errs,'warnings',warn,'native',len(images),'of',len(requested),'superposition',max(x['superposition_error'] for x in rows),flush=True)
    return rows,images
with ThreadPoolExecutor(max_workers=8) as pool:res=list(pool.map(make,gs))
rows=[r for a,b in res for r in a];imgs=[r for a,b in res for r in b]
pd.DataFrame(rows).to_csv(dest/'independent_mixed_load_verification.csv',index=False)
pd.DataFrame(imgs).to_csv(native/'native_plot_index.csv',index=False)
print('verification',len(rows),'maximum superposition error',max(x['superposition_error'] for x in rows),'maximum equilibrium error',max(x['equilibrium_error'] for x in rows),'native plots',len(imgs),flush=True)
