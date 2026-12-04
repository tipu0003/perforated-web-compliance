"""Independent mixed-load checks and native ANSYS shell plots (reviewed v3).

Default stage 'prepare' writes inputs only. No solver starts until the caller
chooses solve/render/all. Requires a frozen case-ID list chosen independently
of the results displayed. Figures are original FE fields, not ML fields. Stress extrema use corner nodes;
energy balance reports SENE and AENE separately and tests their sum.
"""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import argparse, csv, hashlib, importlib.util, json, math, re, shutil, subprocess, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image

DEFAULT_EXE=r'C:\Program Files\ANSYS Inc\v241\ansys\bin\winx64\ANSYS241.exe'
RAW_LOADS=np.array([[1.,-.6,.8,.4,-.7,.3],[-.7,.9,-.4,.8,.2,-.6],[.4,.3,-.8,-.5,1.,.7]])
LOADS=RAW_LOADS/np.linalg.norm(RAW_LOADS,axis=1,keepdims=True)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path,value):Path(path).write_text(json.dumps(value,indent=2),encoding='utf-8')

def import_generator(root,formulation='shell181',quadratic_path=None,level_map=None):
    p=Path(root)/'run_shell.py'
    spec=importlib.util.spec_from_file_location('mixed_shell_generator',p)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.APDL_DIGITS=12
    module.ELEMENT_TYPE='SHELL181'
    module.source_paths=[p]
    if formulation=='shell281':
        from quadratic_shell_native_adapter import QuadraticShellAdapter
        if quadratic_path is None:raise ValueError('SHELL281 requires --quadratic-module')
        return QuadraticShellAdapter(module,quadratic_path,level_map)
    return module

def stress_corner_nodes(points,elements):
    elements=np.asarray(elements)
    if elements.ndim!=2 or elements.shape[1] not in (4,8):
        raise ValueError('Expected four- or eight-node shell connectivity')
    if not np.isfinite(elements).all() or not np.array_equal(elements,elements.astype(int)) or elements.min()<1 or elements.max()>len(points):
        raise ValueError('Invalid shell node identifiers')
    corners=np.unique(elements[:,:4].astype(int))
    if not np.array_equal(corners,np.arange(1,len(corners)+1)):
        raise ValueError('Corner-node VGET requires contiguous corner IDs starting at one')
    return corners

def extrema_energy_check(ext,load,force_scale,corner_count,half_work):
    ext=np.asarray(ext).ravel()
    if ext.shape!=(12,) or not np.isfinite(ext).all():
        raise RuntimeError('Expected twelve finite extrema/energy values')
    if ext[7]!=load or ext[8]!=force_scale or ext[11]!=corner_count:
        raise RuntimeError('Load-step, force-scale or corner-count metadata mismatch')
    sene,aene,total=map(float,ext[[6,9,10]])
    if not np.isclose(total,sene+aene,rtol=1e-12,atol=1e-12):
        raise RuntimeError('Recorded total stiffness energy differs from SENE+AENE')
    if half_work<=0 or sene<=0 or total<=0 or aene < -1e-12:
        raise RuntimeError('Invalid strain/artificial/total energy or work')
    return dict(strain_energy_J=sene,artificial_energy_J=aene,total_stiffness_energy_J=total,
                half_external_work_J=float(half_work),energy_work_relative_error=abs(total-half_work)/abs(half_work),
                strain_only_work_relative_difference=abs(sene-half_work)/abs(half_work),
                artificial_energy_fraction_of_total=aene/total)

def reaction_and_extrema_commands(g,level,fem):
    p,el,secs,w,ends,pin,md=fem.mesh(g,level)
    nc=len(stress_corner_nodes(p,el))
    q=['/POST1','ALLSEL,ALL','RSYS,0','CSYS,0','/GRAPHICS,FULL',
       f'*DIM,arydisp,ARRAY,{len(p)}',f'*DIM,arzdisp,ARRAY,{len(p)}',f'*DIM,svm,ARRAY,{nc}']
    for j in range(1,4):
        q += [f'SET,{j},1','ALLSEL,ALL',f'*CFOPEN,reactions_{j},txt',
              'sfx=0','sfy=0','sfz=0','smx=0','smy=0','smz=0']
        for node in ends:
            precision=getattr(fem,'APDL_DIGITS',12)
            x,y,z=[float(f'{v:.{precision}g}') for v in p[node-1]]
            q += [f'nodeid={int(node)}','rfx=0',
                  f'*GET,rfy,NODE,{int(node)},RF,FY',f'*GET,rfz,NODE,{int(node)},RF,FZ']
            if node==pin:q += [f'*GET,rfx,NODE,{int(node)},RF,FX']
            q += ['sfx=sfx+rfx','sfy=sfy+rfy','sfz=sfz+rfz',
                  f'smx=smx+({y:.{precision}g})*rfz-({z:.{precision}g})*rfy',
                  f'smy=smy+({z:.{precision}g})*rfx-({x:.{precision}g})*rfz',
                  f'smz=smz+({x:.{precision}g})*rfy-({y:.{precision}g})*rfx',
                  '*VWRITE,nodeid,rfx,rfy,rfz','(4(1X,E24.15))']
        q += ['*CFCLOS',f'*CFOPEN,reaction_total_{j},txt','*VWRITE,sfx,sfy,sfz',
              '(3(1X,E24.15))','*VWRITE,smx,smy,smz','(3(1X,E24.15))','*CFCLOS',
              f'*VLEN,{len(p)}','*VGET,arydisp(1),NODE,1,U,Y',f'*VLEN,{len(p)}','*VGET,arzdisp(1),NODE,1,U,Z',
              '*VSCFUN,ymin,MIN,arydisp(1)','*VSCFUN,ymax,MAX,arydisp(1)',
              '*VSCFUN,zmin,MIN,arzdisp(1)','*VSCFUN,zmax,MAX,arzdisp(1)',
              'SHELL,TOP',f'*VLEN,{nc}','*VGET,svm(1),NODE,1,S,EQV','*VSCFUN,stop,MAX,svm(1)',
              'SHELL,BOT',f'*VLEN,{nc}','*VGET,svm(1),NODE,1,S,EQV','*VSCFUN,sbot,MAX,svm(1)',
              'ETABLE,ERAS','ETABLE,ese,SENE','ETABLE,eae,AENE','SSUM','*GET,energy,SSUM,0,ITEM,ese',
              '*GET,aenergy,SSUM,0,ITEM,eae','tenergy=energy+aenergy',f'ncorners={nc}',
              f'loadid={j}',f'fscale={fem.F:.12g}',f'*CFOPEN,extrema_{j},txt','*VLEN,1',
              '*VWRITE,ymin,ymax,zmin','(3(1X,E24.15))',
              '*VWRITE,zmax,stop,sbot','(3(1X,E24.15))',
              '*VWRITE,energy,loadid,fscale','(3(1X,E24.15))',
              '*VWRITE,aenergy,tenergy,ncorners','(3(1X,E24.15))','*CFCLOS']
    q+=['FINISH']
    return q

def prepare_case(task,fem,dest):
    g,level,record=task
    case=dest/'cases'/f'{g["id"]}_{level}'
    if case.exists() and any(case.iterdir()):
        raise RuntimeError(f'Existing solver result or prepared input must be preserved: {case}')
    case.mkdir(parents=True,exist_ok=True)
    commands,md=fem.input_text(g,level,case,'mixed',keep=True,directions=('Y','Z'),combinations=LOADS)
    # A P1 operator and a Q8 operator cannot be interchanged merely because
    # both use a level named 'fine'. Compare the full same-mesh identity.
    for key in ['nnodes','nelems']:
        if key in record and int(record[key])!=int(md[key]):
            raise ValueError(f'Basis record / verification mesh mismatch: {key}')
    if 'element_type' in record and record['element_type']!=fem.ELEMENT_TYPE:
        raise ValueError('Basis record uses a different element formulation')
    # Native generator assumes batch.rst. Keep that job name and preserve the
    # pre-solve model database separately from its postprocessed results.
    commands=['/BATCH','/NOPR']+commands+reaction_and_extrema_commands(g,level,fem)+['/EXIT,NOSAVE']
    (case/'mixed.inp').write_text('\n'.join(commands)+'\n',encoding='ascii')
    write_json(case/'case_manifest.json',dict(id=g['id'],level=level,geometry=g,mesh=md,
               loads=LOADS.tolist(),force_scale_N=fem.F,port_order=['Y1','Y2','Y3','Z1','Z2','Z3'],
               reference_operator_nm_per_N=record['C'],input_sha256=sha(case/'mixed.inp'),
               element_type=fem.ELEMENT_TYPE,apdl_digits=getattr(fem,'APDL_DIGITS',12),
               extrema_schema=['UY_min','UY_max','UZ_min','UZ_max','TOP_VM_corner_max','BOT_VM_corner_max','SENE','load_id','force_scale','AENE','SENE_plus_AENE','corner_count'],
               stress_scope='Native nodal-averaged equivalent stress extrema over corner nodes only',
               energy_balance='SENE+AENE equals half external work; artificial energy reported separately',
               field_origin=f'independently solved ANSYS {fem.ELEMENT_TYPE} mixed-load response'))
    return case

def inspect_solver_log(log,returncode):
    errors=[int(v) for v in re.findall(r'NUMBER OF ERROR\s+MESSAGES ENCOUNTERED=\s*(\d+)',log)]
    warnings=[int(v) for v in re.findall(r'NUMBER OF WARNING MESSAGES ENCOUNTERED=\s*(\d+)',log)]
    literal_errors=len(re.findall(r'\*\*\*\s+ERROR\s+\*\*\*',log,re.I))
    literal_warnings=len(re.findall(r'\*\*\*\s+WARNING\s+\*\*\*',log,re.I))
    fatal=bool(re.search(r'SIG\$SEGV|segmentation (?:fault|violation)|access violation|fatal error',log,re.I))
    complete='RUN COMPLETED' in log
    passed=(returncode==0 and bool(errors) and max(errors)==0 and
            bool(warnings) and max(warnings)==0 and literal_errors==0 and literal_warnings==0 and not fatal and complete)
    return dict(returncode=returncode,errors=errors,warnings=warnings,
        literal_error_markers=literal_errors,literal_warning_markers=literal_warnings,fatal_marker=fatal,complete=complete,passed=passed)

def run_ansys(case,input_name,job,exe,np_):
    output=case/(job+'.out');launch=case/(job+'_launch.log')
    if output.exists() or launch.exists() or (case/('solve_status.json' if job=='batch' else job+'_status.json')).exists():
        raise RuntimeError('Existing solver output must be preserved')
    start=time.perf_counter()
    with launch.open('w',encoding='utf-8') as stream:
        proc=subprocess.run([str(exe),'-b','-smp','-np',str(np_),'-j',job,'-i',input_name,'-o',output.name],
                            cwd=case,stdout=stream,stderr=subprocess.STDOUT)
    log=output.read_text(errors='replace') if output.exists() else ''
    status=dict(**inspect_solver_log(log,proc.returncode),wall_seconds=time.perf_counter()-start,
                processors=np_,input_sha256=sha(case/input_name))
    write_json(case/('solve_status.json' if job=='batch' else job+'_status.json'),status)
    if not status['passed']:raise RuntimeError(f'ANSYS errors/warnings or incomplete run: {case}; {status}')
    return status,log

def applied_resultants(g,level,fem,vec):
    p,el,secs,w,ends,pin,md=fem.mesh(g,level)
    # These are the actual rounded nodal values written to APDL, not idealized
    # centroid forces. Retain the work-conjugate patch discretization exactly.
    precision=getattr(fem,'APDL_DIGITS',12)
    p=np.array([[float(f'{v:.{precision}g}') for v in row] for row in p])
    forces=np.zeros_like(p)
    for axis,coord in [(0,1),(1,2)]:
        v=vec[3*axis:3*axis+3]@w
        forces[:,coord]=[float(f'{fem.F*x:.{precision}g}') if abs(x)>1e-14 else 0. for x in v]
    moment=np.cross(p,forces)
    return (forces.sum(0),moment.sum(0),np.linalg.norm(forces,axis=1).sum(),
            np.linalg.norm(moment,axis=1).sum(),p)

def assess_case(case,fem,predictions=None):
    manifest=json.loads((case/'case_manifest.json').read_text());g=manifest['geometry'];level=manifest['level']
    status=json.loads((case/'solve_status.json').read_text())
    if not status.get('passed') or status.get('input_sha256')!=manifest['input_sha256']:
        raise RuntimeError('No accepted zero-error solver run for the prepared input')
    if sha(case/'mixed.inp')!=manifest['input_sha256']:
        raise RuntimeError('The prepared solver input changed after the verification selection')
    if not (case/'batch.out').exists():raise RuntimeError('Accepted solver log is missing')
    if (case/'batch.out').exists():
        audited=inspect_solver_log((case/'batch.out').read_text(errors='replace'),status['returncode'])
        if not audited['passed']:raise RuntimeError('The solver log fails the independent acceptance audit')
    C=np.asarray(manifest['reference_operator_nm_per_N'])
    if C.shape!=(6,6) or not np.isfinite(C).all() or not np.allclose(C,C.T,rtol=1e-10,atol=1e-10):
        raise ValueError('The reference must be a finite symmetric six-port operator')
    if np.linalg.eigvalsh(C)[0]<=0:raise ValueError('The basis operator is not positive definite')
    measured=np.loadtxt(case/'mixed.txt').reshape(3,6)
    if not np.isfinite(measured).all():raise RuntimeError('Non-finite mixed-load response')
    points,elements,sections,weights,expected_ends,pin,mesh_info=fem.mesh(g,level);nc=len(stress_corner_nodes(points,elements))
    results=[]
    for j,vec in enumerate(LOADS,1):
        q=measured[j-1];basis=C@vec
        rt=np.loadtxt(case/f'reaction_total_{j}.txt').ravel()
        ext=np.loadtxt(case/f'extrema_{j}.txt').ravel()
        raw=np.loadtxt(case/f'reactions_{j}.txt').reshape(-1,4)
        if len(rt)!=6 or len(ext)!=12 or not np.isfinite(np.r_[rt,ext,raw.ravel()]).all():
            raise RuntimeError('Missing or non-finite reaction/field output')
        if ext[7]!=j or ext[8]!=fem.F or ext[11]!=nc:raise RuntimeError('Load-step / force-scale / corner-count metadata mismatch')
        node_ids=raw[:,0].astype(int)
        if not np.array_equal(raw[:,0],node_ids) or len(np.unique(node_ids))!=len(node_ids) or node_ids.min()<1 or node_ids.max()>len(points):
            raise RuntimeError('Invalid reaction node identifiers')
        if set(node_ids)!=set(map(int,expected_ends)):
            raise RuntimeError('Reaction output does not cover every constrained support node')
        af,am,fnorm,mnorm,p=applied_resultants(g,level,fem,vec)
        independent_force=raw[:,1:].sum(0)
        independent_moment=np.cross(p[raw[:,0].astype(int)-1],raw[:,1:]).sum(0)
        if not np.allclose(np.r_[independent_force,independent_moment],rt,rtol=1e-9,atol=1e-7):
            raise RuntimeError('Reaction summation disagrees between Python and APDL')
        ferr=float(np.linalg.norm(af+rt[:3])/max(fnorm,1e-30))
        merr=float(np.linalg.norm(am+rt[3:])/max(mnorm,1e-30))
        supererr=float(np.linalg.norm(q-basis)/max(np.linalg.norm(basis),1e-30))
        work=float(.5*fem.F**2*1e-9*np.dot(vec,q))
        energies=extrema_energy_check(ext,j,fem.F,nc,work);energyerr=energies['energy_work_relative_error']
        row=dict(id=g['id'],level=level,load=j,coefficients=vec.tolist(),
                 element_type=manifest.get('element_type','SHELL181'),
                 port_displacement_m=(q*fem.F*1e-9).tolist(),basis_displacement_m=(basis*fem.F*1e-9).tolist(),
                 superposition_relative_error=supererr,applied_force_N=af.tolist(),reaction_force_N=rt[:3].tolist(),
                 applied_moment_Nm=am.tolist(),reaction_moment_Nm=rt[3:].tolist(),
                 force_equilibrium_relative_error=ferr,moment_equilibrium_relative_error=merr,
                 **energies,stress_nodes=nc,
                 stress_scope='Corner-node extrema; native displayed stress can include other display interpolation',
                 energy_definition='ANSYS SENE and AENE reported separately; total stiffness energy=SENE+AENE',
                 UY_min_m=float(ext[0]),UY_max_m=float(ext[1]),UZ_min_m=float(ext[2]),UZ_max_m=float(ext[3]),
                 shell_top_VM_corner_max_Pa=float(ext[4]),shell_bottom_VM_corner_max_Pa=float(ext[5]))
        if predictions is not None and g['id'] in predictions:
            pq=np.asarray(predictions[g['id']])@vec
            row['predicted_displacement_m']=(pq*fem.F*1e-9).tolist()
            row['prediction_displacement_relative_error']=float(np.linalg.norm(pq-q)/np.linalg.norm(q))
            row['prediction_energy_relative_error']=float(abs(np.dot(vec,pq-q))/np.dot(vec,q))
        row['numerical_checks_passed']=(supererr<1e-6 and ferr<1e-6 and merr<1e-6 and energyerr<1e-5 and work>0)
        results.append(row)
    write_json(case/'mixed_validation.json',results)
    if not all(r['numerical_checks_passed'] for r in results):raise RuntimeError(f'Numerical verification failed: {case}')
    return results

def native_commands(manifest,limits,plot_loads,gfile,deformation_scale):
    if not 1000<=gfile<=2400 or not np.isfinite(deformation_scale) or deformation_scale<=0:
        raise ValueError('Invalid native graphics resolution or deformation scale')
    if not plot_loads or len(set(plot_loads))!=len(plot_loads) or not set(plot_loads)<={1,2,3}:
        raise ValueError('Invalid or duplicate native plot load list')
    g=manifest['geometry'];q=['/BATCH','/CLEAR,START','RESUME,mixed,db','/SHOW,PNG',f'/GFILE,{gfile}',
       'PNGR,COLOR,2','PNGR,ORIENT,HORIZ','PNGR,TMOD,1','/TYPE,1,6',
       '/RGB,INDEX,100,100,100,0','/RGB,INDEX,0,0,0,15','/GRAPHICS,FULL',
       '/VUP,1,Y','/PLOPTS,INFO,3','/PLOPTS,DATE,0','/PLOPTS,FILE,0','/PLOPTS,FRAME,0',
       '/PLOPTS,TITLE,0','/PLOPTS,MINM,0','/PLOPTS,LEG1,0','/PLOPTS,WINS,0',
       '/UDOC,1,CNTR,BOTTOM','/UDOC,1,DATE,OFF','/UDOC,1,TYPE,OFF','/UDOC,1,TYP2,OFF',
       '/TRIAD,LBOT','/DEVICE,TEXT,1,120','/GFORMAT,E,9,2','/DSCALE,1,OFF','/COLOR,OUTL,BLAC']
    requested=[]
    iso=['ALLSEL,ALL','/PBC,DEFA','/VIEW,1,1.2,.8,1.7','/WINDOW,1,-.85,1.35,-.55,.55','/AUTO,1']
    front=['/VIEW,1,0,0,1','/WINDOW,1,-.9,1.3,-.8,.8','/AUTO,1']
    zoom=[f'ESEL,S,CENT,X,{g["cx"]-g["rx"]-.25:.12g},{g["cx"]+g["rx"]+.25:.12g}',
          'ESEL,R,SEC,,1','NSLE,S']+front
    def plot(slug,title,command,setup=(),**metadata):
        q.extend(setup);q.extend(['/TITLE,'+title,'/COM,NATIVE_PLOT|'+slug,command])
        requested.append(dict(slug=slug,title=title,native_command=command,
            field_origin=f'ANSYS {manifest.get("element_type","SHELL181")} finite-element result',**metadata))
    q+=['/PREP7','/PLOPTS,INFO,0','/PLOPTS,TITLE,0','/PNUM,DEFA','/COLOR,ELEM,LGRA']
    plot('mesh','Perforated I-beam mesh','EPLOT',iso+['/EDGE,1,0'],deformation_scale=0)
    plot('opening_mesh','Web mesh near the opening','EPLOT',zoom+['/EDGE,1,0'],deformation_scale=0)
    q+=['ALLSEL,ALL','FINISH','/POST1','FILE,mixed,rst','RSYS,0','/PLOPTS,INFO,3']
    for j in plot_loads:
        q += [f'SET,{j},1']+iso+['/DSCALE,1,OFF','/EDGE,1,0','SHELL,TOP']
        plot(f'load{j}_UY',f'Vertical displacement (m): load {j}','PLNSOL,U,Y',
             ['/CONTOUR,1,9,AUTO'],
             load=j,units='m',contour_limits='native automatic scale',deformation_scale=0)
        plot(f'load{j}_UZ',f'Lateral displacement (m): load {j}','PLNSOL,U,Z',
             ['/CONTOUR,1,9,AUTO'],
             load=j,units='m',contour_limits='native automatic scale',deformation_scale=0)
        for loc,name in [('TOP','top'),('BOT','bottom')]:
            plot(f'load{j}_VM_{name}',f'von Mises stress (Pa), shell {name}: load {j}','PLNSOL,S,EQV',
                 [f'SHELL,{loc}','/CONTOUR,1,9,AUTO'],
                 load=j,units='Pa',shell_surface=loc,contour_limits='native automatic scale',
                 stress_definition='Native nodal-averaged shell-surface equivalent stress display; tabulated extrema use corner nodes only',deformation_scale=0)
        if j==plot_loads[0]:
            plot(f'load{j}_element_energy',f'Element strain energy (J): load {j}','PLETAB,ese,NOAV',
                 iso+['ETABLE,ERAS','ETABLE,ese,SENE','/CONTOUR,1,9,AUTO'],
                 load=j,units='J',contour_limits='native automatic scale',
                 field_definition='element-integrated elastic strain energy; no nodal averaging',
                 comparison_limit='Element energy depends on cell size; not a mesh-independent energy density')
            plot(f'load{j}_opening_VM_top',f'Opening stress (Pa), shell top: load {j}','PLNSOL,S,EQV',
                 zoom+['SHELL,TOP','/CONTOUR,1,9,AUTO'],load=j,units='Pa',shell_surface='TOP',
                 contour_limits='native automatic scale',
                 stress_definition='Native nodal-averaged shell-surface stress display; tabulated extrema use corner nodes only',deformation_scale=0)
            plot(f'load{j}_deformation',f'Deformed shape, {deformation_scale:g}x magnification','PLDISP,2',
                 iso+[f'/DSCALE,1,{deformation_scale:.12g}','/EDGE,1,1'],load=j,
                 deformation_scale=deformation_scale,includes_undeformed_outline=True)
    q+=['/SHOW,CLOSE','FINISH','/EXIT,NOSAVE']
    return q,requested

def native_export_files(log,case,requested):
    found={};active=None
    for line in log.splitlines():
        match=re.match(r'\s*NATIVE_PLOT\|([\w]+)',line)
        if match:
            if active is not None:raise RuntimeError('A native plot produced no export before the next plot marker')
            active=match.group(1)
        match=re.search(r'WRITTEN TO FILE[^\r\n]*?\b(native\d+\.png)\b',line,re.I)
        if match:
            if active is None:raise RuntimeError('Native output has no preceding plot marker')
            if active in found or match.group(1).lower() in {p.name.lower() for p in found.values()}:
                raise RuntimeError('Duplicate native plot or output filename')
            found[active]=case/match.group(1);active=None
    if active is not None or set(found)!={r['slug'] for r in requested}:
        raise RuntimeError('Native image/plot marker mismatch')
    return found

def render_case(case,limits,args):
    manifest=json.loads((case/'case_manifest.json').read_text())
    if not (case/'mixed.db').exists() or not (case/'mixed.rst').exists():
        raise RuntimeError('Missing retained ANSYS model/results')
    source_hashes={name:sha(case/name) for name in ['mixed.db','mixed.rst','mixed.inp','case_manifest.json','solve_status.json','batch.out']}
    if any((case/name).exists() for name in ['native.inp','native.out','native_status.json','native_launch.log']) or list(case.glob('native[0-9]*.png')):
        raise RuntimeError('Preserve existing native inputs/outputs; use a new reviewed render stage')
    plot_loads=[int(x) for x in args.plot_loads.split(',')]
    commands,requested=native_commands(manifest,limits,plot_loads,args.gfile,args.deformation_scale)
    if any(re.match(r'^\s*/?(?:SOLVE|SOLU|SAVE|COPY|DELETE|RENAME)\b',command,re.I) for command in commands):
        raise RuntimeError('Native rendering must not solve or modify source files')
    (case/'native.inp').write_text('\n'.join(commands)+'\n',encoding='ascii')
    if list(case.glob('native[0-9]*.png')):raise RuntimeError('Preserve existing native exports; use a fresh verification directory')
    status,log=run_ansys(case,'native.inp','native',args.exe,args.np)
    found=native_export_files(log,case,requested)
    dest=case.parents[1]/'native_figures';dest.mkdir(exist_ok=True)
    records=[]
    for r in requested:
        src=found[r['slug']];name=f'{manifest["id"]}_{manifest["level"]}_{r["slug"]}.png';target=dest/name
        if target.exists():raise RuntimeError('Preserve existing native export copy: '+str(target))
        shutil.copy2(src,target)
        with Image.open(target) as im:
            im.verify()
        with Image.open(target) as im:
            if im.width<1000 or im.height<500:raise RuntimeError('Unexpectedly small native export')
            width,height=im.size
        records.append(dict(**r,id=manifest['id'],level=manifest['level'],file=name,width=width,height=height,
                            sha256=sha(target),graphics_resolution=args.gfile,solver_errors=0,solver_warnings=0,
                            source_database_sha256=sha(case/'mixed.db'),source_results_sha256=sha(case/'mixed.rst')))
    for name,expected in source_hashes.items():
        if sha(case/name)!=expected:raise RuntimeError('Native rendering changed source evidence: '+name)
    write_json(case/'native_manifest.json',records)
    return records

def nice_limit(v):
    if not np.isfinite(v) or v<=0:raise ValueError('Invalid contour extent')
    scale=10**(math.floor(math.log10(v))-1)
    return float(math.ceil(1.02*v/scale)*scale)

def execute_cases(operation,cases,workers):
    """One-worker control admits a new case only after the previous returns.

    Optional multiworker execution retains ThreadPoolExecutor semantics: already
    queued/in-flight cases may finish after a failure. The native controller
    uses workers=1 and np=2 and therefore never submits a queued second case.
    """
    if workers==1:
        results=[]
        for case in cases:results.append(operation(case))
        return results
    with ThreadPoolExecutor(max_workers=workers) as pool:return list(pool.map(operation,cases))

def solve_cases(cases,fem,args):
    def solve_and_assess(case):
        if (case/'solve_status.json').exists():raise RuntimeError('Existing solve must not be overwritten')
        status=run_ansys(case,'mixed.inp','batch',args.exe,args.np)[0]
        # Numerical/log validation is part of this case, before admitting another.
        assess_case(case,fem,None)
        return status
    return execute_cases(solve_and_assess,cases,args.workers)

def render_cases(cases,limits,args):
    return execute_cases(lambda case:render_case(case,limits,args),cases,args.workers)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','solve','render','all'],nargs='?',default='prepare')
    p.add_argument('--root',type=Path,required=True,help='Directory containing the unchanged run_shell.py generator')
    p.add_argument('--formulation',choices=['shell181','shell281'],default='shell181')
    p.add_argument('--quadratic-module',type=Path,help='Read-only quadratic_baseline.py used for SHELL281')
    p.add_argument('--mesh-level-map',default='',help='Optional label:mesh-level pairs, e.g. quadratic_reference:fine')
    p.add_argument('--records',type=Path,required=True,help='Basis-operator records JSON for the chosen test geometries')
    p.add_argument('--ids',required=True,help='Comma-separated exact frozen geometry IDs')
    p.add_argument('--levels',default='fine,extra');p.add_argument('--plot-levels',default='extra')
    p.add_argument('--output',type=Path);p.add_argument('--workers',type=int,default=1,choices=range(1,5))
    p.add_argument('--np',type=int,default=2,choices=[1,2]);p.add_argument('--exe',default=DEFAULT_EXE)
    p.add_argument('--plot-loads',default='1');p.add_argument('--gfile',type=int,default=2400)
    p.add_argument('--deformation-scale',type=float,default=300.)
    p.add_argument('--contour-limits',type=Path,help='Disabled in v3: native automatic scales prevent clipping based on corner-only stress extrema')
    p.add_argument('--prediction-npz',type=Path,help='Optional NPZ with ids and prediction (nm/N); affects numerical table only')
    args=p.parse_args()
    level_map=dict(x.split(':',1) for x in args.mesh_level_map.split(',') if x)
    fem=import_generator(args.root,args.formulation,args.quadratic_module,level_map)
    if not 1000<=args.gfile<=2400:raise ValueError('Publication exports require 1000--2400 pixels; ANSYS maximum is 2400')
    if args.workers*args.np>8:raise ValueError('At most eight solver cores in this stage')
    plot_load_ids=[int(x) for x in args.plot_loads.split(',')]
    if not plot_load_ids or len(set(plot_load_ids))!=len(plot_load_ids) or not set(plot_load_ids)<={1,2,3}:raise ValueError('Plot loads must be unique values from 1, 2, 3')
    if not np.isfinite(args.deformation_scale) or args.deformation_scale<=0:raise ValueError('Deformation scale must be positive and finite')
    if args.contour_limits:raise ValueError('V3 uses native automatic contours; explicit limits are disabled')
    ids=args.ids.split(',');levels=args.levels.split(',')
    if len(set(ids))!=len(ids):raise ValueError('Duplicate selected IDs')
    if len(set(levels))!=len(levels):raise ValueError('Duplicate selected levels')
    if not set(args.plot_levels.split(','))<=set(levels):raise ValueError('Plot levels must be among prepared levels')
    dest=args.output or args.root/('mixed_native_'+args.formulation);dest.mkdir(parents=True,exist_ok=True)
    records=json.loads(args.records.read_text());lookup={(r['id'],r['level']):r for r in records}
    if len(lookup)!=len(records):raise ValueError('Duplicate operator keys in records file')
    tasks=[]
    for gid in ids:
        for level in levels:
            r=lookup[(gid,level)]
            if np.asarray(r['C']).shape!=(6,6):raise ValueError('This verifier expects six physical ports')
            tasks.append((r,level,r))
    manifest_path=dest/'selection_manifest.json'
    selection=dict(ids=ids,levels=levels,loads=LOADS.tolist(),records_sha256=sha(args.records),
                   generator_sha256=sha(args.root/'run_shell.py'),script_sha256=sha(Path(__file__)),
                   formulation=fem.ELEMENT_TYPE,mesh_level_map=level_map,
                   sources_sha256={str(p):sha(p) for p in fem.source_paths},
                   workers=args.workers,processors_per_worker=args.np,
                   selection_rule='Exact IDs supplied by caller; the script does not rank response results')
    if manifest_path.exists():
        previous=json.loads(manifest_path.read_text())
        for key in ['ids','levels','loads','records_sha256','generator_sha256','formulation','mesh_level_map','sources_sha256','script_sha256']:
            if previous[key]!=selection[key]:raise RuntimeError('Existing frozen verification selection differs')
    else:write_json(manifest_path,selection)
    if args.stage in ['prepare','all']:
        cases=[prepare_case(task,fem,dest) for task in tasks]
    else:cases=[dest/'cases'/f'{g["id"]}_{level}' for g,level,_ in tasks]
    if args.stage=='prepare':
        print(json.dumps(dict(status='prepared_only',cases=len(cases),new_mixed_solves=3*len(cases),solver_started=False)))
        return
    if args.stage in ['solve','all']:
        solve_cases(cases,fem,args)
    predictions=None
    if args.prediction_npz:
        a=np.load(args.prediction_npz,allow_pickle=False)
        predictions={str(i):v for i,v in zip(a['ids'],a['prediction'])}
    rows=[]
    for case in cases:rows.extend(assess_case(case,fem,predictions))
    write_json(dest/'mixed_load_verification.json',rows)
    with (dest/'mixed_load_verification.csv').open('w',newline='') as stream:
        columns=list(dict.fromkeys(k for row in rows for k in row));writer=csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader();writer.writerows({k:json.dumps(v) if isinstance(v,list) else v for k,v in row.items()} for row in rows)
    summary=dict(status='PASS',geometry_count=len(ids),independent_mixed_solves=len(rows),
        max_superposition_relative_error=max(r['superposition_relative_error'] for r in rows),
        max_force_equilibrium_relative_error=max(r['force_equilibrium_relative_error'] for r in rows),
        max_moment_equilibrium_relative_error=max(r['moment_equilibrium_relative_error'] for r in rows),
        max_energy_work_relative_error=max(r['energy_work_relative_error'] for r in rows),
        max_artificial_energy_fraction=max(r['artificial_energy_fraction_of_total'] for r in rows),
        energy_balance='SENE+AENE against half external work; unchanged 1e-5 relative gate',
        stress_scope='Reported maxima use corner nodes; plot colors use native automatic displayed-field scales',
        field_origin='independently solved finite-element fields; no ML full-field predictions')
    write_json(dest/'verification_summary.json',summary)
    if args.stage in ['render','all']:
        limits=dict(UY=nice_limit(max(max(abs(r['UY_min_m']),abs(r['UY_max_m'])) for r in rows)),
                    UZ=nice_limit(max(max(abs(r['UZ_min_m']),abs(r['UZ_max_m'])) for r in rows)),
                    VM=nice_limit(max(max(r['shell_top_VM_corner_max_Pa'],r['shell_bottom_VM_corner_max_Pa']) for r in rows)))
        if args.contour_limits:
            raise ValueError('Manual contours are disabled: corner extrema cannot bound all native displayed values')
        write_json(dest/'contour_limits_provenance.json',dict(mode='native automatic per displayed field',
            common_scale_across_cases=False,diagnostic_extents=limits,diagnostic_stress_scope='corner nodes only',
            field_values_modified=False))
        selected=[case for case in cases if json.loads((case/'case_manifest.json').read_text())['level'] in args.plot_levels.split(',')]
        exports=render_cases(selected,limits,args)
        write_json(dest/'native_figures'/'native_manifest.json',[r for group in exports for r in group])
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
