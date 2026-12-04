"""Prepare/run a new native render using accepted FE databases, without SOLVE.

The accepted case, original figures and all field values remain unchanged.
This helper writes only a new rendering directory. Root controls CPU admission.
"""
from pathlib import Path
import argparse,hashlib,importlib.util,json,math,re

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def write(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')
def require(ok,message):
    if not ok:raise RuntimeError(message)
def module(path):
    spec=importlib.util.spec_from_file_location('accepted_native_verifier',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def apdl_path(path):
    value=str(Path(path).resolve()).replace('\\','/')
    require("'" not in value and ',' not in value,'APDL path cannot contain quote/comma')
    require(value.isascii() and '\n' not in value and '\r' not in value,'APDL path must be single-line ASCII')
    require(len(value)<=248,'APDL file-name/path field exceeds 248 characters')
    return "'"+value+"'"

def checked_limits(m,kind,rows,supplied):
    require(len(rows)==3 and {r['load'] for r in rows}=={1,2,3} and
            all(r.get('numerical_checks_passed') for r in rows),'Missing accepted mixed-load checks')
    automatic=dict(UY=m.nice_limit(max(max(abs(r['UY_min_m']),abs(r['UY_max_m'])) for r in rows)))
    if kind=='plane':automatic['VM']=m.nice_limit(max(r['VM_max_Pa'] for r in rows))
    else:
        automatic['UZ']=m.nice_limit(max(max(abs(r['UZ_min_m']),abs(r['UZ_max_m'])) for r in rows))
        automatic['VM']=m.nice_limit(max(max(r['shell_top_VM_max_Pa'],r['shell_bottom_VM_max_Pa']) for r in rows))
    require(isinstance(supplied,dict),'Contour limits must be an object')
    for key,minimum in automatic.items():
        value=supplied.get(key)
        require(not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value)
                and value>=minimum,'Contour limit is invalid or clips an accepted field: '+key)
    return {key:float(supplied[key]) for key in automatic},automatic

def prepare(case,verifier,kind,limits_path,dest,loads,gfile,scale):
    require(not dest.exists(),'Use a new rendering directory to preserve prior exports')
    require(loads and len(set(loads))==len(loads) and set(loads)<={1,2,3},'Invalid/duplicate plot load selection')
    require(math.isfinite(scale) and scale>0,'Deformation scale must be positive and finite')
    m=module(verifier);manifest=read(case/'case_manifest.json');status=read(case/'solve_status.json')
    require(status['passed'] and status['input_sha256']==sha(case/'mixed.inp')==manifest['input_sha256'],
            'Case has no accepted unchanged solver input')
    log=(case/'batch.out').read_text(errors='replace')
    checker=m.solver_log_status if kind=='plane' else m.inspect_solver_log
    require(checker(log,status['returncode'])['passed'],'The full accepted solve log fails the strict check')
    require(not re.search(r'\*\*\*\s+WARNING\s+\*\*\*',log,re.I),'Accepted source contains a literal warning')
    db=case/('model.db' if kind=='plane' else 'mixed.db')
    rst=case/('batch.rst' if kind=='plane' else 'mixed.rst')
    require(db.exists() and rst.exists(),'Retained source database/results missing')
    rows=read(case/'mixed_validation.json')
    require(all(r['id']==manifest['id'] and r['level']==manifest['level'] for r in rows),
            'Accepted mixed diagnostics belong to another case')
    limits,automatic=checked_limits(m,kind,rows,read(limits_path))
    commands,plots=m.native_commands(manifest,limits,loads,gfile,scale)
    updated=[]
    for command in commands:
        if command.startswith('RESUME,'):
            command='RESUME,'+apdl_path(db.with_suffix(''))+',db'
        elif command.startswith('FILE,'):
            command='FILE,'+apdl_path(rst.with_suffix(''))+',rst'
        elif command=='/GFORMAT,E,12,3':command='/GFORMAT,E,9,2'
        elif command=='/DEVICE,TEXT,1,180':command='/DEVICE,TEXT,1,120'
        elif command.startswith('/PLOPTS,TITLE,'):command='/PLOPTS,TITLE,0'
        elif command.startswith('/TRIAD,') and kind=='plane':command='/TRIAD,OFF'
        elif command.startswith('/WINDOW,1,'):
            fields=command.split(',')
            # Preserve the geometry aspect ratio: only the screen viewport
            # changes; /AUTO remains responsible for isotropic model scaling.
            if fields[2:]==['-1','1.4','-.65','.65']:
                command='/WINDOW,1,-.85,1.35,-.32,.32' if kind=='plane' else '/WINDOW,1,-.85,1.35,-.55,.55'
        updated.append(command)
    require(not any(re.match(r'^\s*/?(?:SOLVE|SOLU)\b',q,re.I) for q in updated),'Render-only script contains solution commands')
    require(not any(re.match(r'^\s*/?(?:SAVE|COPY|DELETE|RENAME)\b',q,re.I) for q in updated),
            'Render-only script modifies source files')
    dest.mkdir(parents=True)
    (dest/'native_layout.inp').write_text('\n'.join(updated)+'\n',encoding='ascii')
    plan=dict(kind=kind,case=str(case.resolve()),verifier=str(verifier.resolve()),verifier_sha256=sha(verifier),
        renderer_sha256=sha(Path(__file__)),
        source_db=str(db.resolve()),source_rst=str(rst.resolve()),source_db_sha256=sha(db),source_rst_sha256=sha(rst),
        source_input_sha256=sha(case/'mixed.inp'),source_log_sha256=sha(case/'batch.out'),
        source_case_manifest_sha256=sha(case/'case_manifest.json'),
        source_solve_status_sha256=sha(case/'solve_status.json'),
        source_validation_sha256=sha(case/'mixed_validation.json'),
        limits=limits,limits_sha256=sha(limits_path),minimum_case_limits=automatic,plots=plots,
        plot_loads=loads,gfile=gfile,deformation_scale=scale,
        native_layout_input_sha256=sha(dest/'native_layout.inp'),
        layout_changes=['E9.2 number format','120 percent native text','native title hidden; caption carries field/units',
                        'compact isotropic viewport']+
                       (['2D triad hidden; x/y orientation in geometry figure/caption'] if kind=='plane' else []),
        field_values_modified=False,solver_load_steps=0)
    write(dest/'native_render_plan.json',plan)
    (dest/'native_render_plan.sha256').write_text(sha(dest/'native_render_plan.json')+'\n')
    return plan

def run(dest,exe,cores):
    require(sha(dest/'native_render_plan.json')==(dest/'native_render_plan.sha256').read_text().strip(),
            'Native render plan changed after preparation')
    plan=read(dest/'native_render_plan.json');verifier=Path(plan['verifier']);m=module(verifier)
    require(sha(Path(__file__))==plan['renderer_sha256'],'Renderer changed after preparation')
    require(sha(verifier)==plan['verifier_sha256'],'Rendering verifier changed after preparation')
    require(sha(dest/'native_layout.inp')==plan['native_layout_input_sha256'],'Prepared native render input changed')
    for key in ['db','rst']:
        require(sha(plan['source_'+key])==plan['source_'+key+'_sha256'],'Accepted source '+key+' changed')
    for name,key in [('mixed.inp','input'),('batch.out','log'),('case_manifest.json','case_manifest'),
                     ('solve_status.json','solve_status'),('mixed_validation.json','validation')]:
        require(sha(Path(plan['case'])/name)==plan['source_'+key+'_sha256'],'Accepted source '+name+' changed')
    require(not any((dest/name).exists() for name in ['native_status.json','native.out','native_launch.log',
                                                   'native_layout_status.json']) and not list(dest.glob('native[0-9]*.png')),
            'Preserve existing native rendering outputs')
    status,log=m.run_ansys(dest,'native_layout.inp','native',exe,cores)
    require(not re.search(r'\*\*\*\s+WARNING\s+\*\*\*',log,re.I),'Native rendering contains a literal warning')
    if plan['kind']=='plane':
        found={k:dest/v for k,v in m.parse_native_exports(log).items()}
        require(set(found)=={p['slug'] for p in plan['plots']},'Native plot inventory mismatch')
    else:found=m.native_export_files(log,dest,plan['plots'])
    from PIL import Image,ImageChops
    outputs=[]
    for plot in plan['plots']:
        path=found[plot['slug']]
        with Image.open(path) as im:
            im.load();width,height=im.size
            require(width>=1000 and height>=500,'Native resolution unexpectedly small')
            # This computes a layout hint only. It neither crops nor changes
            # the native PNG; all field pixels and legends remain in source.
            rgb=im.convert('RGB');difference=ImageChops.difference(rgb,Image.new('RGB',rgb.size,'white'))
            bbox=difference.getbbox()
            require(bbox is not None,'Blank native figure')
            pad=24;x0,y0,x1,y1=bbox
            bbox=[max(0,x0-pad),max(0,y0-pad),min(width,x1+pad),min(height,y1+pad)]
            outputs.append(dict(**plot,file=path.name,sha256=sha(path),width=width,height=height,
                content_bounds_with_padding_pixels=bbox,
                suggested_trim_fraction=dict(left=bbox[0]/width,bottom=(height-bbox[3])/height,
                    right=(width-bbox[2])/width,top=bbox[1]/height),native_png_unchanged=True))
    for key in ['db','rst']:
        require(sha(plan['source_'+key])==plan['source_'+key+'_sha256'],'Rendering modified accepted source '+key)
    write(dest/'native_layout_exports.json',outputs)
    write(dest/'native_layout_status.json',dict(status='PASS',plots=len(outputs),source_files_unchanged=True,
        solver_load_steps=0,field_values_modified=False,requires_visual_review=True))
    return len(outputs)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','run'])
    p.add_argument('--case',type=Path);p.add_argument('--verifier',type=Path);p.add_argument('--kind',choices=['plane','shell'])
    p.add_argument('--limits',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--plot-loads',default='1');p.add_argument('--gfile',type=int,default=2400)
    p.add_argument('--deformation-scale',type=float,default=30.)
    p.add_argument('--exe',default=r'C:\Program Files\ANSYS Inc\v241\ansys\bin\winx64\ANSYS241.exe')
    p.add_argument('--np',type=int,choices=[1,2],default=2);a=p.parse_args()
    if a.action=='prepare':
        require(all(x is not None for x in [a.case,a.verifier,a.kind,a.limits]),'Preparation requires case, verifier, kind and limits')
        loads=[int(v) for v in a.plot_loads.split(',')]
        require(loads and set(loads)<={1,2,3},'Invalid plot loads')
        plan=prepare(a.case,a.verifier,a.kind,a.limits,a.output,loads,a.gfile,a.deformation_scale)
        print(json.dumps(dict(status='PREPARED_RENDER_ONLY',plots=len(plan['plots']),solver_started=False)))
    else:print(json.dumps(dict(status='RENDERED',plots=run(a.output,a.exe,a.np),new_FE_solves=0)))

if __name__=='__main__':main()
