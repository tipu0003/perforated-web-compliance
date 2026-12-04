"""Render one accepted SHELL281 case into a new directory, without FE solves.

The default prepares inputs only. All eight frozen cases remain in the source
selection; this publication renderer targets one accepted case at a time.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import math
import re
import shutil
import sys
import tempfile

EXPECTED={
    'verifier':'f45321e91b3ec5a2b08c34ca494f45e4bb9bdd3da6fa5713303f817cf8943cdc',
    'generator':'efdd84d941975a75de6fc46e9b97f68eeb488d0ee2602f7a2d4dc8018a97cfba',
    'quadratic_module':'3697b6dfa03e5ff29c01e00487caa50c8f3e2d7addd9d6bff3cfb5ddde05df17',
    'adapter':'ad3140ce1ec6f41a219839cdf2567d48d88c1bab337c6021fd4c24c43e997adc',
    'fixed_selection':'590dfc67a2513426e1bf645fbf9dd431247d87e8ac697245b0988d1398ce0f08',
}
FIXED_IDS=['shell_test_ID_0000','shell_test_ID_0064','shell_test_OOD_0000','shell_test_OOD_0032']
LEVEL_MAP={'quadratic_reference':'fine','quadratic_audit_reference':'extra'}
SNAPSHOT_NAMES=['mixed.inp','case_manifest.json','solve_status.json','batch.out','mixed.txt']+[
    f'{prefix}_{load}.txt' for load in (1,2,3) for prefix in ('reactions','reaction_total','extrema')]
REQUIRED_CASE_NAMES=set(SNAPSHOT_NAMES)|{'mixed.db','mixed.rst','mixed_mesh.npz','mixed_validation.json'}
HIGH_RESOLUTION={'mesh','opening_mesh','load1_deformation'}
PLOT_SLUGS=['mesh','opening_mesh','load1_UY','load1_UZ','load1_VM_top','load1_VM_bottom',
           'load1_element_energy','load1_opening_VM_top','load1_deformation']
FORBIDDEN=re.compile(r'^\s*/?\*?(?:SOLVE|SOLU|SAVE|COPY|DELETE|RENAME|INPUT|USE|CFOPEN|CFWRITE|SYS|SYP|LSWRITE|CDWRITE|NWRITE|EWRITE)\b',re.I)


def require(ok,message):
    if not ok:raise RuntimeError(message)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    loaded=importlib.util.module_from_spec(spec);spec.loader.exec_module(loaded);return loaded


def resolved_config(a):
    return {name:str(Path(getattr(a,name)).resolve()) for name in
            ['case','verifier','fe_root','quadratic_module','adapter','records','selection','fixed_selection']}|{
                'mesh_level_map':dict(a.mesh_level_map)}


def binding_paths(config):
    paths={key:Path(config[key]) for key in EXPECTED if key!='generator'}
    paths['generator']=Path(config['fe_root'])/'run_shell.py'
    paths.update(records=Path(config['records']),selection=Path(config['selection']))
    return paths


def dependency_hashes(config):
    paths=binding_paths(config)
    for name,expected in EXPECTED.items():require(sha(paths[name])==expected,'Unexpected frozen source: '+name)
    return {str(path.resolve()):sha(path) for path in paths.values()}


def inventory(case):
    require(case.is_dir(),'Accepted case directory missing')
    files={p.name:p for p in case.iterdir() if p.is_file()}
    require(REQUIRED_CASE_NAMES<=set(files),'Incomplete accepted case evidence')
    require(not any(p.is_symlink() for p in files.values()),'Source evidence must not use symlinks')
    return {name:sha(path) for name,path in sorted(files.items())}


def verify_bindings(config,case_hashes,external_hashes):
    case=Path(config['case'])
    require(inventory(case)==case_hashes,'Accepted case files changed')
    require(dependency_hashes(config)==external_hashes,'External frozen source bindings changed')


def load_stack(config):
    verifier=module(config['verifier'],'protected_shell_v3_verifier')
    adapter=module(config['adapter'],'protected_shell_q8_adapter')
    previous=sys.modules.get('quadratic_shell_native_adapter')
    sys.modules['quadratic_shell_native_adapter']=adapter
    try:
        fem=verifier.import_generator(Path(config['fe_root']),'shell281',Path(config['quadratic_module']),config['mesh_level_map'])
    finally:
        if previous is None:sys.modules.pop('quadratic_shell_native_adapter',None)
        else:sys.modules['quadratic_shell_native_adapter']=previous
    require({str(Path(p).resolve()) for p in fem.source_paths}=={
        str((Path(config['fe_root'])/'run_shell.py').resolve()),str(Path(config['quadratic_module']).resolve()),
        str(Path(config['adapter']).resolve())},'FE stack loaded a different source path')
    return verifier,fem


def readonly_reassessment(case,verifier,fem):
    # Unchanged v3 assess_case writes mixed_validation.json. Redirect that write
    # by giving it exact copies of the small raw inputs, never the source case.
    with tempfile.TemporaryDirectory(prefix='shell_native_readonly_check_') as temp:
        snapshot=Path(temp)
        for name in SNAPSHOT_NAMES:
            shutil.copyfile(case/name,snapshot/name)
            require(sha(case/name)==sha(snapshot/name),'Snapshot copy differs: '+name)
        rows=verifier.assess_case(snapshot,fem,None)
    require(len(rows)==3 and {r['load'] for r in rows}=={1,2,3} and
            all(r.get('numerical_checks_passed') for r in rows),'Three actual mixed-load checks did not pass')
    return rows


def validate_case(config):
    case=Path(config['case']);external=dependency_hashes(config);before=inventory(case)
    require(Path(config['selection']).resolve()==(case.parents[1]/'selection_manifest.json').resolve(),
            'Selection manifest does not belong to this case tree')
    selection=read(config['selection']);fixed=read(config['fixed_selection']);manifest=read(case/'case_manifest.json')
    require(fixed['shell']['ids']==FIXED_IDS and selection['ids']==FIXED_IDS,'Full four-ID selection changed')
    require(set(selection['levels'])==set(LEVEL_MAP) and len(selection['levels'])==2 and
            selection['mesh_level_map']==LEVEL_MAP==config['mesh_level_map'],'Both fixed Q8 levels and level map are required')
    require(selection['script_sha256']==EXPECTED['verifier'] and selection['formulation']=='SHELL281',
            'Selection used a different verifier or formulation')
    require(selection['generator_sha256']==EXPECTED['generator'] and selection['records_sha256']==sha(config['records']),
            'Generator or records differ from original selection')
    required_sources={str((Path(config['fe_root'])/'run_shell.py').resolve()):EXPECTED['generator'],
        str(Path(config['quadratic_module']).resolve()):EXPECTED['quadratic_module'],
        str(Path(config['adapter']).resolve()):EXPECTED['adapter']}
    require({str(Path(p).resolve()):h for p,h in selection['sources_sha256'].items()}==required_sources,
            'Selection did not bind the exact FE/adapter source paths')
    require(manifest['id'] in FIXED_IDS and manifest['level'] in LEVEL_MAP and
            case.name==f"{manifest['id']}_{manifest['level']}",'Case ID/mesh label is not in the full frozen selection')
    require(manifest['element_type']=='SHELL281' and manifest['mesh']['mesh_level']==LEVEL_MAP[manifest['level']],
            'Wrong accepted shell element or mapped mesh level')
    records=read(config['records']);lookup={(r['id'],r['level']):r for r in records}
    require(len(lookup)==len(records),'Duplicate record keys')
    require({(gid,level) for gid in FIXED_IDS for level in LEVEL_MAP}<=set(lookup),'Records omit a frozen case/level')
    record=lookup[(manifest['id'],manifest['level'])]
    require(manifest['geometry']==record and manifest['reference_operator_nm_per_N']==record['C'],
            'Case geometry or same-mesh reference operator differs from sealed records')
    verifier,fem=load_stack(config)
    require(manifest['loads']==selection['loads']==verifier.LOADS.tolist()==fixed['shell']['normalized_mixed_loads'],
            'Fixed mixed-load vectors differ')
    require(manifest['force_scale_N']==fem.F==1e4 and manifest['port_order']==['Y1','Y2','Y3','Z1','Z2','Z3'],
            'Force scale or physical port order differs')
    require(len(manifest['extrema_schema'])==12,'Legacy extrema schema is not accepted')
    for key in ('nnodes','nelems'):
        if key in record:require(record[key]==manifest['mesh'][key],'Record/mesh metadata mismatch: '+key)
    status=read(case/'solve_status.json')
    require(status.get('passed') and status['input_sha256']==manifest['input_sha256']==sha(case/'mixed.inp'),
            'Source solve is not accepted for its unchanged input')
    require(verifier.inspect_solver_log((case/'batch.out').read_text(errors='replace'),status['returncode'])['passed'],
            'Original solve log contains an error/warning or is incomplete')
    prior=read(case/'mixed_validation.json')
    require(len(prior)==3 and {r['load'] for r in prior}=={1,2,3} and all(r['numerical_checks_passed'] for r in prior),
            'Original three-load numerical acceptance missing')
    try:
        rows=readonly_reassessment(case,verifier,fem)
        require(all(r['id']==manifest['id'] and r['level']==manifest['level'] for r in rows),'Recomputed diagnostics refer to another case')
    finally:verify_bindings(config,before,external)
    return verifier,manifest,rows,before,external


def apdl_path(path):
    value=str(Path(path).resolve()).replace('\\','/')
    require(value.isascii() and len(value)<=248 and not any(c in value for c in "',\r\n"),'Unsafe APDL path')
    return "'"+value+"'"


def build_commands(verifier,manifest,case):
    commands,plots=verifier.native_commands(manifest,{},[1],2400,300.)
    require([p['slug'] for p in plots]==PLOT_SLUGS,'Unexpected nine-panel inventory')
    updated=[];markers=[]
    for command in commands:
        if command.startswith('RESUME,'):command='RESUME,'+apdl_path(case/'mixed')+',db'
        elif command.startswith('FILE,'):command='FILE,'+apdl_path(case/'mixed')+',rst'
        elif command.startswith('/COM,NATIVE_PLOT|'):
            slug=command.split('|',1)[1];markers.append(slug)
            updated.append('/GFILE,'+str(2400 if slug in HIGH_RESOLUTION else 1000))
        updated.append(command)
    require(markers==PLOT_SLUGS,'Native markers differ from requested plots')
    require(not any(FORBIDDEN.match(q) for q in updated),'Render input contains solution/source-changing command')
    require(all(q=='/CONTOUR,1,9,AUTO' for q in updated if q.startswith('/CONTOUR,')),'Nonautomatic contour limits')
    for row in plots:
        row.update(gfile=2400 if row['slug'] in HIGH_RESOLUTION else 1000,
                   native_bitmap_text_mode=1,native_text_percent=120,native_number_format='E9.2',
                   caption_scale_rule='Native automatic limits per displayed field; no common scale across cases',
                   load_coefficients=manifest['loads'][0],force_scale_N=manifest['force_scale_N'],
                   port_order=manifest['port_order'])
    return updated,plots


def prepare(a):
    output=a.output.resolve();require(not output.exists(),'Use a new rendering directory; preserve previous outputs')
    config=resolved_config(a);case=Path(config['case'])
    require(not output.is_relative_to(case) and output!=case,'Render destination must be outside the accepted case')
    verifier,manifest,rows,sources,external=validate_case(config)
    commands,plots=build_commands(verifier,manifest,case)
    output.mkdir(parents=True)
    (output/'native_hybrid.inp').write_text('\n'.join(commands)+'\n',encoding='ascii')
    write(output/'recomputed_mixed_validation.json',rows)
    plan=dict(version=1,config=config,renderer_sha256=sha(__file__),source_case_sha256=sources,
              external_source_sha256=external,input_sha256=sha(output/'native_hybrid.inp'),
              recomputed_validation_sha256=sha(output/'recomputed_mixed_validation.json'),
              plots=plots,plot_loads=[1],deformation_scale=300,solver_load_steps=0,
              full_frozen_ids=FIXED_IDS,full_frozen_levels=LEVEL_MAP,
              source_files_readonly=True,field_values_modified=False,
              requires_first_actual_case_visual_review_before_batch=True,
              concurrency='One explicit case, one process, at most two cores; no job queue')
    write(output/'native_hybrid_plan.json',plan)
    (output/'native_hybrid_plan.sha256').write_text(sha(output/'native_hybrid_plan.json')+'\n')
    verify_bindings(config,sources,external)
    return dict(status='PREPARED_ONLY',plots=9,solver_started=False,new_FE_solves=0,
                plan_sha256=sha(output/'native_hybrid_plan.json'))


def checked_plan(output):
    plan=read(output/'native_hybrid_plan.json')
    require(sha(output/'native_hybrid_plan.json')==(output/'native_hybrid_plan.sha256').read_text().strip(),'Prepared plan changed')
    require(sha(__file__)==plan['renderer_sha256'],'Protected renderer changed after preparation')
    require(sha(output/'native_hybrid.inp')==plan['input_sha256'],'Native APDL changed after preparation')
    require(sha(output/'recomputed_mixed_validation.json')==plan['recomputed_validation_sha256'],'Snapshot diagnostics changed')
    require(not any(FORBIDDEN.match(line) for line in (output/'native_hybrid.inp').read_text().splitlines()),
            'Forbidden native command')
    verify_bindings(plan['config'],plan['source_case_sha256'],plan['external_source_sha256'])
    return plan


def run(output,exe,cores):
    require(cores in (1,2),'One native process may use at most two cores')
    output=output.resolve();plan=checked_plan(output)
    blocked=['native.out','native_status.json','native_launch.log','native_hybrid_status.json','native_hybrid_failure.json','native_hybrid_started.json']
    require(not any((output/name).exists() for name in blocked) and not list(output.glob('native[0-9]*.png')),
            'Preserve existing native execution/output files')
    verifier,manifest,rows,sources,external=validate_case(plan['config'])
    require(sources==plan['source_case_sha256'] and external==plan['external_source_sha256'],'Preparation source bindings differ')
    # Exclusive start receipt prevents another run process admitting this case.
    write(output/'native_hybrid_started.json',dict(processors=cores,new_FE_solves=0,plan_sha256=sha(output/'native_hybrid_plan.json')))
    try:
        status,log=verifier.run_ansys(output,'native_hybrid.inp','native',exe,cores)
        require(status.get('passed') and verifier.inspect_solver_log(log,status['returncode'])['passed'],'Native render log not strictly clean')
        found=verifier.native_export_files(log,output,plan['plots'])
        from PIL import Image,ImageChops
        exports=[]
        for plot in plan['plots']:
            path=found[plot['slug']]
            with Image.open(path) as im:
                im.load();w,h=im.size;require(w>=1000 and h>=500,'Unexpectedly small native PNG')
                rgb=im.convert('RGB');bounds=ImageChops.difference(rgb,Image.new('RGB',rgb.size,'white')).getbbox()
                require(bounds is not None,'Blank native PNG');x0,y0,x1,y1=bounds
                padded=[max(0,x0-24),max(0,y0-24),min(w,x1+24),min(h,y1+24)]
            exports.append(dict(plot,file=path.name,sha256=sha(path),width=w,height=h,
                exact_nonwhite_bounds_pixels=list(bounds),content_bounds_with_padding_pixels=padded,
                native_png_unchanged=True,source_database_sha256=sources['mixed.db'],
                source_results_sha256=sources['mixed.rst']))
        verify_bindings(plan['config'],sources,external)
        write(output/'native_layout_exports.json',exports)
        write(output/'native_hybrid_status.json',dict(status='PASS',plots=9,new_FE_solves=0,
              source_files_unchanged=True,field_values_modified=False,requires_visual_review=True,
              native_scales_not_common_across_cases=True,processors=cores,
              plan_sha256=sha(output/'native_hybrid_plan.json')))
        return dict(status='RENDERED_REQUIRES_VISUAL_REVIEW',plots=9,new_FE_solves=0)
    except Exception as error:
        unchanged=True;binding_error=None
        try:verify_bindings(plan['config'],sources,external)
        except Exception as check_error:unchanged=False;binding_error=str(check_error)
        write(output/'native_hybrid_failure.json',dict(status='FAILED',error=str(error),source_files_unchanged=unchanged,
              source_binding_error=binding_error,queued_jobs=0,new_FE_solves=0))
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','run'],nargs='?',default='prepare')
    for name in ['case','verifier','fe-root','quadratic-module','adapter','records','selection','fixed-selection']:
        p.add_argument('--'+name,type=Path)
    p.add_argument('--mesh-level-map',default='quadratic_reference:fine,quadratic_audit_reference:extra')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--exe',default=r'C:\Program Files\ANSYS Inc\v241\ansys\bin\winx64\ANSYS241.exe')
    p.add_argument('--np',type=int,choices=[1,2],default=2);a=p.parse_args()
    if a.action=='prepare':
        require(all(getattr(a,name) is not None for name in ['case','verifier','fe_root','quadratic_module','adapter','records','selection','fixed_selection']),
                'Preparation requires all explicit accepted-case, source, record and selection paths')
        a.mesh_level_map=dict(item.split(':',1) for item in a.mesh_level_map.split(','))
        result=prepare(a)
    else:result=run(a.output,a.exe,a.np)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
