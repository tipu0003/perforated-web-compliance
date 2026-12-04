#!/usr/bin/env python3
"""Regenerate named archived APDL decks, without invoking ANSYS or fitting a model.

Use only a trusted release whose checksums and index have been independently
verified. This executes reviewed generator Python; the subprocess guard is not
a sandbox for arbitrary source code. Loads source bytes bound by that index. The output directory
must be new and outside the release. A mismatch is reported, never repaired or
accepted using an unstated tolerance. Source and published artifacts are unchanged.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse, json, re, subprocess, sys, types
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
from compact_research_evidence import require, read, within, digest, normalized, file_info, read_file, unique_new, SCHEMA

sys.dont_write_bytecode=True

def reject_process(*args,**kwargs):raise RuntimeError('Solver or external process execution is disabled in APDL regeneration')

def load_bound(root,index,name,cache):
    if name in cache:return cache[name]
    wanted=[x for x in index['generator_sources'] if x['path']==name]
    require(len(wanted)==1,'Source is not uniquely bound in evidence index')
    info,data=read_file(root,name);require(info==wanted[0],'Immutable generator source bytes changed')
    path=within(root,name)
    obj=types.ModuleType('release_generator_'+str(len(cache)));obj.__file__=str(path)
    exec(compile(data,str(path),'exec'),obj.__dict__);cache[name]=obj
    return obj

def regenerate(root,index,dataset_id,ids,output):
    require(index['schema']==SCHEMA,'Wrong compact index schema')
    matches=[d for d in index['datasets'] if d['dataset_id']==dataset_id]
    require(len(matches)==1,'Unknown or repeated dataset')
    ds=matches[0];info,record_bytes=read_file(root,ds['records']['path']);require(info==ds['records'],'Aggregate bytes changed')
    rows=json.loads(record_bytes.decode('utf-8-sig'))
    available={r['id'] for r in rows};require(ids and set(ids)<=available,'Unknown or empty geometry selection')
    require(not output.exists(),'Refuse existing output')
    require(not output.resolve().is_relative_to(root.resolve()) and not root.resolve().is_relative_to(output.resolve()),'Output overlaps release')
    require(len(ds['operators'])==len(rows)==ds['expected_operators'],'Operator index coverage differs from aggregate')
    seen_rows=set();seen_tags=set()
    for item in ds['operators']:
        rowidx=item['aggregate_row']
        require(isinstance(rowidx,int) and not isinstance(rowidx,bool) and 0<=rowidx<len(rows),'Invalid aggregate row')
        require(rowidx not in seen_rows,'Repeated aggregate index');seen_rows.add(rowidx)
        record=rows[rowidx]
        require((item['id'],item['level'],item['tag'])==(record['id'],record['level'],record['tag']),'Index identity differs from aggregate')
        require(re.fullmatch(r'[A-Za-z0-9_.-]+',item['tag']) is not None and item['tag'] not in ('.','..'),'Unsafe output tag')
        require(item['tag'] not in seen_tags,'Repeated output tag');seen_tags.add(item['tag'])
        name=Path(item['input_path']).name
        require(name in {item['tag']+'.inc',item['tag']+'.inp'},'Input basename differs from operator tag')
    selected=[x for x in ds['operators'] if x['id'] in set(ids)]
    require(selected,'No requested records')
    input_by_path={x['path']:x for x in ds['input_decks']}
    require(len(input_by_path)==len(ds['input_decks']),'Duplicate input hash paths')
    cache={};report=[]
    old={name:getattr(subprocess,name) for name in ('run','Popen','call','check_call','check_output')}
    output.mkdir(parents=True)
    try:
        for name in old:setattr(subprocess,name,reject_process)
        source=load_bound(root,index,ds['generator'],cache)
        if ds['formulation'] in {'PLANE183','SHELL281'}:
            base='continuum2d/continuum_fem.py' if ds['formulation']=='PLANE183' else 'shell3d/run_shell.py'
            underlying=load_bound(root,index,base,cache)
        for item in selected:
            r=rows[item['aggregate_row']]
            require((r['id'],r['level'])==(item['id'],item['level']),'Record identity mismatch')
            case=output/item['tag'];require(case.resolve().parent==output.resolve(),'Output escapes target');case.mkdir()
            formulation=ds['formulation'];level=r.get('mesh_level',r['level'])
            if formulation=='PLANE182':commands,meta=source.inp(r,level,case,r['tag'],keep=False)
            elif formulation=='SHELL181':commands,meta=source.input_text(r,level,case,r['tag'],keep=False)
            else:
                kind='2d' if formulation=='PLANE183' else '3d'
                commands,meta=source.input_text(r,level,kind,underlying,r['tag'],case,project=bool(r.get('project_ellipse',True)),keep_mesh=False)
            data=('\n'.join(commands)+'\n').encode('utf-8');expected=input_by_path[item['input_path']]
            path=case/Path(item['input_path']).name
            with path.open('xb') as f:f.write(data)
            actual=digest(normalized(data));match=actual==expected['normalized_utf8_lf_sha256']
            report.append(dict(id=r['id'],level=r['level'],tag=r['tag'],output=str(path.relative_to(output)),
                expected_normalized_sha256=expected['normalized_utf8_lf_sha256'],actual_normalized_sha256=actual,
                normalized_exact_match=match,geometry_metadata=meta))
    finally:
        for name,fn in old.items():setattr(subprocess,name,fn)
    result=dict(schema='apdl-regeneration-v1',created_utc=datetime.now(timezone.utc).isoformat(),dataset_id=dataset_id,
        numpy_version=np.__version__,python_version=sys.version.split()[0],geometry_ids=sorted(set(ids)),
        solver_executed=False,model_fitted=False,records=report,all_normalized_exact_match=all(x['normalized_exact_match'] for x in report),
        raw_windows_byte_equality_claimed=False,
        note='Output uses LF. Compare normalized hashes; original Windows raw-byte hashes remain distinct. Numerical-library/platform differences can change final printed digits; a mismatch remains a mismatch and requires explicit investigation.')
    unique_new(output/'regeneration_report.json',result)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--package',type=Path,required=True);p.add_argument('--index',type=Path,required=True)
    p.add_argument('--dataset',required=True);p.add_argument('--ids',nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=regenerate(a.package,read(a.index),a.dataset,a.ids,a.output)
    print(json.dumps({'operators':len(r['records']),'all_normalized_exact_match':r['all_normalized_exact_match'],'solver_executed':False}))
    raise SystemExit(0 if r['all_normalized_exact_match'] else 2)
if __name__=='__main__':main()
