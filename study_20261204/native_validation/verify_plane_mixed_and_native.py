"""Independent PLANE182 mixed-load verification and native ANSYS exports.

Preparation is the default and never starts a solver. Each displayed field is
an independently solved finite-element field; the learned operator predicts
only the three work-conjugate port responses.
"""
import os
for _key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[_key]='1'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse, csv, hashlib, importlib.util, json, math, re, shutil, subprocess, time
import numpy as np
from PIL import Image

DEFAULT_EXE=r'C:\Program Files\ANSYS Inc\v241\ansys\bin\winx64\ANSYS241.exe'
RAW_LOADS=np.array([[1.,-.6,.8],[-.7,.9,-.4],[.4,.3,-.8]])
LOADS=RAW_LOADS/np.linalg.norm(RAW_LOADS,axis=1,keepdims=True)
DEFAULT_IDS=['dec04_test_ID_000','dec04_test_ID_064','dec04_test_shift_000','dec04_test_shift_032']

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')

def import_generator(path):
    path=Path(path)
    if path.is_dir():path=path/'continuum_fem.py'
    spec=importlib.util.spec_from_file_location('plane_native_source',path)
    fem=importlib.util.module_from_spec(spec);spec.loader.exec_module(fem)
    return fem,path

def mesh_support(g,level,fem):
    p,el,w,jac=fem.mesh(g,level)
    left=np.flatnonzero(abs(p[:,0])<1e-8)+1
    right=np.flatnonzero(abs(p[:,0]-g['L'])<1e-8)+1
    pin=int(left[np.argmin(abs(p[left-1,1]))])
    return p,el,w,np.r_[left,right],pin

def diagnostics_commands(g,level,fem):
    p,el,w,ends,pin=mesh_support(g,level,fem)
    q=['/POST1','ALLSEL,ALL','RSYS,0','CSYS,0','/GRAPHICS,FULL',
       f'*DIM,arydisp,ARRAY,{len(p)}',f'*DIM,svm,ARRAY,{len(p)}']
    for j in range(1,len(LOADS)+1):
        q += [f'SET,{j},1','ALLSEL,ALL','sfx=0','sfy=0','smz=0',f'*CFOPEN,reactions_{j},txt']
        for node in ends:
            # Match the exact coordinate precision emitted by continuum_fem.inp.
            x,y=[float(f'{v:.11g}') for v in p[node-1]]
            q += [f'nodeid={int(node)}','rfx=0',f'*GET,rfy,NODE,{int(node)},RF,FY']
            if node==pin:q += [f'*GET,rfx,NODE,{int(node)},RF,FX']
            q += ['sfx=sfx+rfx','sfy=sfy+rfy',f'smz=smz+({x:.11g})*rfy-({y:.11g})*rfx',
                  '*VWRITE,nodeid,rfx,rfy','(3(1X,E24.15))']
        q += ['*CFCLOS',f'*CFOPEN,reaction_total_{j},txt','*VWRITE,sfx,sfy,smz','(3(1X,E24.15))','*CFCLOS',
              '*VGET,arydisp(1),NODE,1,U,Y','*VSCFUN,ymin,MIN,arydisp(1)','*VSCFUN,ymax,MAX,arydisp(1)',
              '*VGET,svm(1),NODE,1,S,EQV','*VSCFUN,smax,MAX,svm(1)',
              'ETABLE,ERAS','ETABLE,ese,SENE','SSUM','*GET,energy,SSUM,0,ITEM,ese',
              f'loadid={j}',f'fscale={fem.F:.12g}',f'*CFOPEN,extrema_{j},txt',
              '*VWRITE,ymin,ymax,smax','(3(1X,E24.15))','*VWRITE,energy,loadid,fscale',
              '(3(1X,E24.15))','*CFCLOS']
    return q+['FINISH']

def prepare_case(record,fem,dest):
    g=record;level=record['level'];case=dest/'cases'/f'{g["id"]}_{level}'
    if case.exists() and any(case.iterdir()):raise FileExistsError('Preserve existing case: '+str(case))
    case.mkdir(parents=True)
    commands,md=fem.inp(g,level,case,'mixed',comb=LOADS,keep=True)
    for key in ['nnodes','nelems']:
        if key in record and int(record[key])!=int(md[key]):
            raise RuntimeError('Generated mesh disagrees with basis-operator metadata: '+key)
    # The original generator retains model.db and emits batch.rst under job batch.
    commands=['/BATCH','/NOPR']+commands+diagnostics_commands(g,level,fem)+['/EXIT,NOSAVE']
    (case/'mixed.inp').write_text('\n'.join(commands)+'\n',encoding='ascii')
    write_json(case/'case_manifest.json',dict(id=g['id'],level=level,geometry=g,mesh=md,
        loads=LOADS.tolist(),force_scale_N=fem.F,port_order=['downward1','downward2','downward3'],
        reference_operator_nm_per_N=record['C'],input_sha256=sha(case/'mixed.inp'),
        field_origin='independently solved ANSYS PLANE182 finite-element field'))
    return case

def solver_log_status(log,returncode):
    errors=[int(v) for v in re.findall(r'NUMBER OF ERROR\s+MESSAGES ENCOUNTERED=\s*(\d+)',log)]
    warnings=[int(v) for v in re.findall(r'NUMBER OF WARNING MESSAGES ENCOUNTERED=\s*(\d+)',log)]
    literal_errors=len(re.findall(r'\*\*\*\s+ERROR\s+\*\*\*',log,re.I))
    fatal_markers=re.findall(r'SIG\$SEGV|segmentation\s+(?:violation|fault)|\bfatal\b',log,re.I)
    row=dict(returncode=returncode,errors=errors,warnings=warnings,literal_error_markers=literal_errors,
             fatal_markers=fatal_markers,complete='RUN COMPLETED' in log)
    row['passed']=(returncode==0 and bool(errors) and max(errors)==0 and bool(warnings)
                   and max(warnings)==0 and literal_errors==0 and not fatal_markers and row['complete'])
    return row

def run_ansys(case,input_name,job,exe,processors):
    start=time.perf_counter();output=case/(job+'.out')
    with (case/(job+'_launch.log')).open('w',encoding='utf-8') as stream:
        proc=subprocess.run([str(exe),'-b','-smp','-np',str(processors),'-j',job,'-i',input_name,'-o',output.name],
                            cwd=case,stdout=stream,stderr=subprocess.STDOUT)
    log=output.read_text(errors='replace') if output.exists() else ''
    status=dict(**solver_log_status(log,proc.returncode),wall_seconds=time.perf_counter()-start,
                processors=processors,input_sha256=sha(case/input_name))
    write_json(case/('solve_status.json' if job=='batch' else job+'_status.json'),status)
    if not status['passed']:raise RuntimeError('ANSYS did not pass strict verification: '+str(case))
    return status,log

def applied_resultants(g,level,fem,vec):
    p,el,w,ends,pin=mesh_support(g,level,fem)
    p=np.array([[float(f'{v:.11g}') for v in row] for row in p])
    load=vec@w
    fy=np.array([float(f'{-fem.F*v:.12g}') if abs(v)>1e-12 else 0. for v in load])
    return np.array([0.,fy.sum(),np.dot(p[:,0],fy)]),float(abs(fy).sum()),float(abs(p[:,0]*fy).sum()),p

def assess_case(case,fem,predictions=None):
    manifest=json.loads((case/'case_manifest.json').read_text());g=manifest['geometry'];level=manifest['level']
    status=json.loads((case/'solve_status.json').read_text())
    if not status.get('passed') or status.get('input_sha256')!=manifest['input_sha256']:
        raise RuntimeError('Missing accepted solve for the prepared case')
    if (case/'batch.out').exists():
        actual=solver_log_status((case/'batch.out').read_text(errors='replace'),status.get('returncode',-1))
        if not actual['passed']:raise RuntimeError('Retained solver log fails strict verification')
    if sha(case/'mixed.inp')!=manifest['input_sha256']:raise RuntimeError('Solver input changed after preparation')
    C=np.asarray(manifest['reference_operator_nm_per_N']);measured=np.loadtxt(case/'mixed.txt').reshape(3,3)
    if C.shape!=(3,3) or not np.isfinite(C).all() or not np.isfinite(measured).all():
        raise RuntimeError('Invalid port operator or measured response')
    if not np.allclose(C,C.T,rtol=1e-10,atol=1e-12) or np.linalg.eigvalsh(C)[0]<=0:
        raise RuntimeError('Reference port operator must be symmetric positive definite')
    rows=[]
    for j,vec in enumerate(LOADS,1):
        q=measured[j-1];basis=C@vec;rt=np.loadtxt(case/f'reaction_total_{j}.txt').ravel()
        ext=np.loadtxt(case/f'extrema_{j}.txt').ravel();raw=np.loadtxt(case/f'reactions_{j}.txt').reshape(-1,3)
        if len(rt)!=3 or len(ext)!=6 or not np.isfinite(np.r_[rt,ext,raw.ravel()]).all():
            raise RuntimeError('Incomplete or non-finite diagnostics')
        if ext[4]!=j or not np.isclose(ext[5],fem.F,rtol=1e-12,atol=0):
            raise RuntimeError('Diagnostic load ID or force scale disagrees with the case')
        applied,fnorm,mnorm,p=applied_resultants(g,level,fem,vec)
        at=p[raw[:,0].astype(int)-1]
        independent=np.r_[raw[:,1:].sum(0),np.sum(at[:,0]*raw[:,2]-at[:,1]*raw[:,1])]
        if not np.allclose(independent,rt,rtol=1e-9,atol=1e-7):raise RuntimeError('Reaction totals disagree')
        ferr=float(np.linalg.norm(applied[:2]+rt[:2])/max(fnorm,1e-30))
        merr=float(abs(applied[2]+rt[2])/max(mnorm,1e-30))
        serr=float(np.linalg.norm(q-basis)/max(np.linalg.norm(basis),1e-30))
        work=float(.5*fem.F**2*1e-9*np.dot(vec,q));eerr=float(abs(ext[3]-work)/max(abs(work),1e-30))
        row=dict(id=g['id'],level=level,load=j,coefficients=vec.tolist(),
            downward_port_displacement_m=(q*fem.F*1e-9).tolist(),
            basis_downward_port_displacement_m=(basis*fem.F*1e-9).tolist(),
            superposition_relative_error=serr,applied_resultants_N_N_Nm=applied.tolist(),
            reaction_resultants_N_N_Nm=rt.tolist(),force_equilibrium_relative_error=ferr,
            moment_equilibrium_relative_error=merr,strain_energy_J=float(ext[3]),half_external_work_J=work,
            energy_work_relative_error=eerr,UY_min_m=float(ext[0]),UY_max_m=float(ext[1]),VM_max_Pa=float(ext[2]))
        if predictions is not None and g['id'] in predictions:
            pq=np.asarray(predictions[g['id']])@vec
            row.update(predicted_downward_port_displacement_m=(pq*fem.F*1e-9).tolist(),
                prediction_port_displacement_relative_error=float(np.linalg.norm(pq-q)/np.linalg.norm(q)),
                prediction_energy_relative_error=float(abs(np.dot(vec,pq-q))/np.dot(vec,q)))
        row['numerical_checks_passed']=serr<1e-6 and ferr<1e-6 and merr<1e-6 and eerr<1e-5 and work>0
        rows.append(row)
    write_json(case/'mixed_validation.json',rows)
    if not all(r['numerical_checks_passed'] for r in rows):raise RuntimeError('Mixed-load numerical verification failed')
    return rows

def native_commands(manifest,limits,plot_loads,gfile,deformation_scale):
    if not 1000<=gfile<=2400:raise ValueError('Publication exports require 1000 to 2400 pixels')
    g=manifest['geometry'];q=['/BATCH','/CLEAR,START','RESUME,model,db','/SHOW,PNG',f'/GFILE,{gfile}',
        'PNGR,COLOR,2','PNGR,ORIENT,HORIZ','PNGR,TMOD,1','/TYPE,1,6',
        '/RGB,INDEX,100,100,100,0','/RGB,INDEX,0,0,0,15','/GRAPHICS,FULL','/VUP,1,Y',
        '/PLOPTS,INFO,3','/PLOPTS,DATE,0','/PLOPTS,FILE,0','/PLOPTS,FRAME,0','/PLOPTS,TITLE,1',
        '/PLOPTS,MINM,0','/PLOPTS,LEG1,0','/PLOPTS,WINS,0','/UDOC,1,CNTR,BOTTOM',
        '/UDOC,1,DATE,OFF','/UDOC,1,TYPE,OFF','/UDOC,1,TYP2,OFF',
        '/TRIAD,LBOT','/DEVICE,TEXT,1,180','/GFORMAT,E,12,3','/DSCALE,1,OFF','/COLOR,OUTL,BLAC']
    full=['ALLSEL,ALL','/PBC,DEFA','/VIEW,1,0,0,1','/WINDOW,1,-1,1.4,-.65,.65','/AUTO,1']
    zoom=[f'ESEL,S,CENT,X,{g["cx"]-g["rx"]-.25:.12g},{g["cx"]+g["rx"]+.25:.12g}',
          'NSLE,S','/VIEW,1,0,0,1','/WINDOW,1,-.9,1.3,-.8,.8','/AUTO,1']
    requested=[]
    def plot(slug,title,command,setup=(),**metadata):
        q.extend(setup);q.extend(['/TITLE,'+title,'/COM,NATIVE_PLOT|'+slug,command])
        requested.append(dict(slug=slug,title=title,native_command=command,
            field_origin='ANSYS PLANE182 finite-element result',**metadata))
    q+=['/PREP7','/PLOPTS,INFO,0','/PNUM,DEFA','/COLOR,ELEM,LGRA']
    plot('mesh','Perforated plate mesh','EPLOT',full+['/EDGE,1,0'],deformation_scale=0)
    plot('opening_mesh','Mesh near the opening','EPLOT',zoom+['/EDGE,1,0'],deformation_scale=0)
    q+=['ALLSEL,ALL','FINISH','/POST1','FILE,batch,rst','RSYS,0','/PLOPTS,INFO,3']
    for j in plot_loads:
        q += [f'SET,{j},1']+full+['/DSCALE,1,OFF','/EDGE,1,0']
        plot(f'load{j}_UY',f'Vertical displacement (m): load {j}','PLNSOL,U,Y',
            [f'/CONTOUR,1,9,{-limits["UY"]:.12g},,{limits["UY"]:.12g}'],
            load=j,units='m',contour_limits=[-limits['UY'],limits['UY']],deformation_scale=0)
        plot(f'load{j}_VM',f'von Mises stress (Pa): load {j}','PLNSOL,S,EQV',
            [f'/CONTOUR,1,9,0,,{limits["VM"]:.12g}'],load=j,units='Pa',
            stress_definition='native nodal-averaged equivalent stress',contour_limits=[0,limits['VM']],deformation_scale=0)
        if j==plot_loads[0]:
            plot(f'load{j}_opening_VM',f'Opening stress (Pa): load {j}','PLNSOL,S,EQV',
                zoom+[f'/CONTOUR,1,9,0,,{limits["VM"]:.12g}'],load=j,units='Pa',
                contour_limits=[0,limits['VM']],deformation_scale=0)
            plot(f'load{j}_deformation',f'Deformed shape, {deformation_scale:g}x magnification','PLDISP,2',
                full+[f'/DSCALE,1,{deformation_scale:.12g}','/EDGE,1,1'],load=j,
                deformation_scale=deformation_scale,includes_undeformed_outline=True)
    return q+['/SHOW,CLOSE','FINISH','/EXIT,NOSAVE'],requested

def parse_native_exports(log):
    """Map explicit plot markers to PNG basenames across ANSYS log formats."""
    found={};active=None;used_names=set()
    for line in log.splitlines():
        marker=re.match(r'\s*NATIVE_PLOT\|([\w]+)\s*$',line)
        if marker:
            slug=marker.group(1)
            if active is not None or slug in found:raise RuntimeError('Duplicate or unresolved native plot marker')
            active=slug
        announcement=re.search(r'WRITTEN TO FILE\s*:?\s*(.*)',line,re.I)
        if announcement:
            names=re.findall(r'(?:^|[\\/\s\"\'])((?:native)\d+\.png)(?=[\s\"\'.,;:]|$)',announcement.group(1),re.I)
            if not names:continue
            if len(names)!=1 or active is None:raise RuntimeError('Ambiguous or unlabelled native export')
            name=names[0]
            if name.lower() in used_names:raise RuntimeError('Duplicate native output filename')
            found[active]=name;used_names.add(name.lower());active=None
    if active is not None:raise RuntimeError('Native plot marker has no exported image')
    return found

def render_case(case,limits,args):
    manifest=json.loads((case/'case_manifest.json').read_text())
    if not (case/'model.db').exists() or not (case/'batch.rst').exists():raise RuntimeError('Missing retained model/results')
    commands,requested=native_commands(manifest,limits,args.plot_loads,args.gfile,args.deformation_scale)
    if list(case.glob('native[0-9]*.png')):raise FileExistsError('Preserve prior native exports')
    (case/'native.inp').write_text('\n'.join(commands)+'\n',encoding='ascii')
    status,log=run_ansys(case,'native.inp','native',args.exe,args.np)
    found={slug:case/name for slug,name in parse_native_exports(log).items()}
    if set(found)!={r['slug'] for r in requested}:raise RuntimeError('Native image/plot marker mismatch')
    dest=case.parents[1]/'native_figures';dest.mkdir(exist_ok=True);rows=[]
    for row in requested:
        src=found[row['slug']];target=dest/f'{manifest["id"]}_{manifest["level"]}_{row["slug"]}.png'
        shutil.copy2(src,target)
        with Image.open(target) as im:im.verify()
        with Image.open(target) as im:
            if im.width<1000 or im.height<500:raise RuntimeError('Unexpectedly small native image')
            width,height=im.size
        rows.append(dict(**row,id=manifest['id'],level=manifest['level'],file=target.name,
            width=width,height=height,sha256=sha(target),graphics_resolution=args.gfile,
            solver_errors=0,solver_warnings=0,source_database_sha256=sha(case/'model.db'),
            source_results_sha256=sha(case/'batch.rst')))
    write_json(case/'native_manifest.json',rows)
    return rows

def nice_limit(value):
    if not np.isfinite(value) or value<=0:raise ValueError('Invalid contour limit')
    scale=10**(math.floor(math.log10(value))-1)
    return float(math.ceil(1.02*value/scale)*scale)

def choose_contour_limits(rows,path=None):
    automatic=dict(UY=nice_limit(max(max(abs(r['UY_min_m']),abs(r['UY_max_m'])) for r in rows)),
                   VM=nice_limit(max(r['VM_max_Pa'] for r in rows)))
    if path is None:
        return automatic,dict(mode='automatic',automatic_limits=automatic)
    path=Path(path);supplied=json.loads(path.read_text())
    if not isinstance(supplied,dict):raise ValueError('Contour limits must be a JSON object')
    limits={}
    for key in ['UY','VM']:
        value=supplied.get(key)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value) or value<=0:
            raise ValueError('Contour limit must be positive and finite: '+key)
        if value<automatic[key]:
            raise ValueError('Supplied contour limit would clip the automatic global extent: '+key)
        limits[key]=float(value)
    return limits,dict(mode='supplied',source_path=str(path.resolve()),source_sha256=sha(path),automatic_limits=automatic)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',nargs='?',choices=['prepare','solve','render','all'],default='prepare')
    p.add_argument('--generator',type=Path,required=True);p.add_argument('--records',type=Path,required=True)
    p.add_argument('--ids',default=','.join(DEFAULT_IDS));p.add_argument('--levels',default='fine,refined_reference')
    p.add_argument('--plot-levels',default='fine,refined_reference');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,choices=[1,2],default=1);p.add_argument('--np',type=int,choices=[1,2],default=2)
    p.add_argument('--exe',default=DEFAULT_EXE);p.add_argument('--plot-loads',default='1');p.add_argument('--gfile',type=int,default=2400)
    p.add_argument('--deformation-scale',type=float,default=30.);p.add_argument('--prediction-npz',type=Path)
    p.add_argument('--contour-limits',type=Path,help='Optional shared positive UY/VM limits JSON; must contain all automatic extents')
    args=p.parse_args();fem,source=import_generator(args.generator);args.plot_loads=[int(x) for x in args.plot_loads.split(',')]
    if not 1000<=args.gfile<=2400:raise ValueError('Publication exports require 1000 to 2400 pixels')
    if not args.plot_loads or not set(args.plot_loads)<={1,2,3}:raise ValueError('Choose plot loads 1,2,3')
    ids=args.ids.split(',');levels=args.levels.split(',')
    if len(set(ids))!=len(ids) or len(set(levels))!=len(levels):raise ValueError('Duplicate IDs or levels')
    if not set(args.plot_levels.split(','))<=set(levels):raise ValueError('Plot level absent from solved levels')
    records=json.loads(args.records.read_text());lookup={(r['id'],r['level']):r for r in records}
    if len(lookup)!=len(records):raise ValueError('Duplicate record keys')
    tasks=[lookup[(gid,level)] for gid in ids for level in levels]
    if any(np.asarray(r['C']).shape!=(3,3) for r in tasks):raise ValueError('Three-port records required')
    dest=args.output;dest.mkdir(parents=True,exist_ok=True)
    selection=dict(ids=ids,levels=levels,loads=LOADS.tolist(),records_sha256=sha(args.records),
        generator_sha256=sha(source),script_sha256=sha(Path(__file__)),workers=args.workers,processors_per_worker=args.np,
        selection_rule='Prespecified exact test indices; no response- or error-based selection')
    path=dest/'selection_manifest.json'
    if path.exists():
        previous=json.loads(path.read_text())
        for key in ['ids','levels','loads','records_sha256','generator_sha256','script_sha256']:
            if previous[key]!=selection[key]:raise RuntimeError('Frozen verification selection or code changed')
    else:write_json(path,selection)
    cases=([prepare_case(r,fem,dest) for r in tasks] if args.stage in ['prepare','all'] else
           [dest/'cases'/f'{r["id"]}_{r["level"]}' for r in tasks])
    if args.stage=='prepare':
        print(json.dumps(dict(status='prepared_only',cases=len(cases),new_mixed_solves=3*len(cases),solver_started=False)));return
    if args.stage in ['solve','all']:
        def solve(case):
            if (case/'solve_status.json').exists():raise FileExistsError('Existing solver result must be preserved')
            return run_ansys(case,'mixed.inp','batch',args.exe,args.np)[0]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:list(pool.map(solve,cases))
    predictions=None
    if args.prediction_npz:
        a=np.load(args.prediction_npz,allow_pickle=False);predictions={str(i):v for i,v in zip(a['ids'],a['prediction'])}
    rows=[row for case in cases for row in assess_case(case,fem,predictions)]
    write_json(dest/'mixed_load_verification.json',rows)
    with (dest/'mixed_load_verification.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));writer.writeheader()
        writer.writerows({k:json.dumps(v) if isinstance(v,list) else v for k,v in row.items()} for row in rows)
    summary=dict(status='PASS',geometry_count=len(ids),independent_mixed_solves=len(rows),
        max_superposition_relative_error=max(r['superposition_relative_error'] for r in rows),
        max_force_equilibrium_relative_error=max(r['force_equilibrium_relative_error'] for r in rows),
        max_moment_equilibrium_relative_error=max(r['moment_equilibrium_relative_error'] for r in rows),
        max_energy_work_relative_error=max(r['energy_work_relative_error'] for r in rows),
        field_origin='independently solved PLANE182 fields; learned predictions concern port quantities only')
    write_json(dest/'verification_summary.json',summary)
    if args.stage in ['render','all']:
        limits,contour_provenance=choose_contour_limits(rows,args.contour_limits)
        write_json(dest/'shared_contour_limits.json',limits)
        write_json(dest/'contour_limits_provenance.json',contour_provenance)
        selected=[case for case in cases if json.loads((case/'case_manifest.json').read_text())['level'] in args.plot_levels.split(',')]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:exports=list(pool.map(lambda case:render_case(case,limits,args),selected))
        write_json(dest/'native_figures'/'native_manifest.json',[r for group in exports for r in group])
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
