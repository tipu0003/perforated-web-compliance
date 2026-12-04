#!/usr/bin/env python3
"""Index explicit FE stages without changing sources, executing FE, or loading models.

The controller supplies every dataset and worker log. Output is a new directory
outside the source tree. Raw port responses and metadata remain public exact-byte
artifacts; large input decks and private logs receive distinctly named hash records.
This is evidence preparation, not a scientific acceptance decision.
"""
from __future__ import annotations
import argparse, hashlib, json, math, re
from pathlib import Path, PurePosixPath
from datetime import datetime, timezone
import numpy as np

SCHEMA='compact-fe-evidence-v1'
SOURCE_EXTS={'.py','.json','.sha256','.csv','.npz','.npy','.joblib','.txt','.md','.flag','.png','.svg'}

def require(ok,message):
    if not ok:raise ValueError(message)
def digest(data):return hashlib.sha256(data).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def relative(name):
    name=str(name).replace('\\','/')
    p=PurePosixPath(name)
    require(name and not p.is_absolute() and not any(v in ('','..','.') or ':' in v for v in name.split('/')), 'Unsafe relative path')
    return p.as_posix()
def within(root,name):
    name=relative(name);p=Path(root).joinpath(*name.split('/'))
    require(p.resolve().is_relative_to(Path(root).resolve()),'Path escapes root')
    cur=Path(root)
    for piece in name.split('/'):
        cur/=piece
        require(not cur.is_symlink() and not (hasattr(cur,'is_junction') and cur.is_junction()),'Linked source path')
    return p
def normalized(raw):
    # Exact equivalent of UTF-8 read_text() universal-newline handling then encode().
    return raw.decode('utf-8').replace('\r\n','\n').replace('\r','\n').encode('utf-8')
def read_file(root,name):
    p=within(root,name);require(p.is_file(),'Missing source: '+str(name));b=p.read_bytes()
    return dict(path=relative(name),bytes=len(b),sha256=digest(b)),b
def file_info(root,name):return read_file(root,name)[0]
def unique_new(path,obj):
    path=Path(path)
    with path.open('x',encoding='utf-8',newline='\n') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')
def resolve_record_paths(stage,r):
    mode=stage['resolver'];base=relative(stage['raw_base'])
    require(re.fullmatch(r'[A-Za-z0-9_.-]+',r['tag']) is not None,'Unsafe response tag')
    if mode=='worker_tag':
        worker=int(r['worker']);require(worker>=0,'Invalid worker')
        override=stage.get('worker_base_overrides',{}).get(str(worker))
        folder=relative(override) if override else f'{base}/worker_{worker:02d}'
        raw=f'{folder}/{r["tag"]}.txt';inp=f'{folder}/{r["tag"]}{stage["input_suffix"]}'
    elif mode=='source_file':
        inp=f'{base}/{relative(r["source_file"])}';raw=str(PurePosixPath(inp).with_suffix('.txt'))
        require(PurePosixPath(inp).stem==r['tag'],'Source file tag mismatch')
    elif mode=='flat_tag':
        raw=f'{base}/{r["tag"]}.txt';inp=f'{base}/{r["tag"]}{stage["input_suffix"]}'
    else:raise ValueError('Unknown explicit resolver')
    return relative(raw),relative(inp)

def inspect_stage(root,stage):
    require(stage['formulation'] in {'PLANE182','SHELL181','PLANE183','SHELL281'},'Unknown formulation')
    n=3 if stage['formulation'].startswith('PLANE') else 6
    require(stage['input_suffix'] in {'.inc','.inp'},'Invalid input suffix')
    require(stage['reciprocity_tolerance']==(1e-6 if stage['formulation']=='PLANE182' else 1e-7),'Unexpected formulation tolerance')
    records,record_bytes=read_file(root,stage['records']);rows=json.loads(record_bytes.decode('utf-8-sig'))
    require(isinstance(rows,list) and rows,'Empty or invalid aggregate')
    require(len(rows)==stage['expected_operators'],'Operator count differs from explicit plan')
    outputs=[];seen=set();raw_sources={};input_seen=set();inputs=[]
    for i,r in enumerate(rows):
        key=(r['id'],r['level']);require(key not in seen,'Duplicate operator');seen.add(key)
        require(r['level'] in stage['levels'],'Unexpected mesh level')
        require(r['split'] in stage['splits'],'Unexpected split')
        rawname,inpname=resolve_record_paths(stage,r)
        require(rawname not in raw_sources and inpname not in input_seen,'Distinct operators share an acquisition path')
        input_seen.add(inpname)
        rawinfo,raw=read_file(root,rawname)
        values=np.asarray([float(x) for x in raw.split()],dtype=float)
        require(values.size==n*n and np.isfinite(values).all(),'Invalid raw operator entries')
        A=values.reshape(n,n).T;C=(A+A.T)/2;stored=np.asarray(r['C'],dtype=float)
        require(stored.shape==(n,n) and np.isfinite(stored).all(),'Invalid aggregate operator')
        require(np.array_equal(C,stored),'Raw response differs from aggregate: '+rawname)
        reciprocity=float(np.linalg.norm(A-A.T)/max(np.linalg.norm(A),np.finfo(float).tiny))
        require(reciprocity<=stage['reciprocity_tolerance'],'Reciprocity threshold exceeded')
        mineig=float(np.linalg.eigvalsh(C).min());require(mineig>0,'Non-positive operator')
        source=within(root,inpname).read_bytes();source_norm=normalized(source)
        inputinfo=dict(path=inpname,raw_bytes=len(source),raw_byte_sha256=digest(source),
                       normalized_utf8_lf_sha256=digest(source_norm),
                       normalized_hash_definition='UTF-8 decode, universal newline conversion, UTF-8 encode')
        if 'input_sha256' in r:
            require(r['input_sha256']==inputinfo['normalized_utf8_lf_sha256'],'Executed normalized input seal differs')
        outputs.append(dict(id=r['id'],level=r['level'],split=r['split'],tag=r['tag'],nports=n,
            aggregate_row=i,raw_port=rawname,raw_sha256=rawinfo['sha256'],input_path=inpname,
            reciprocity=reciprocity,minimum_eigenvalue=mineig,raw_matches_aggregate=True))
        raw_sources[rawname]=rawinfo;inputs.append(inputinfo)
    by_id={}
    for r in rows:
        by_id.setdefault(r['id'],[]).append(r)
    require(all({r['level'] for r in group}==set(stage['levels']) and len({r['split'] for r in group})==1 for group in by_id.values()),'Geometry has missing mesh levels or inconsistent splits')
    counts={s:len({r['id'] for r in rows if r['split']==s}) for s in sorted({r['split'] for r in rows})}
    require(counts==stage['expected_geometry_split_counts'],'Geometry split counts differ from plan')
    return dict(dataset_id=stage['dataset_id'],formulation=stage['formulation'],records=records,
        expected_operators=stage['expected_operators'],geometry_split_counts=counts,reciprocity_tolerance=stage['reciprocity_tolerance'],
        generator=stage['generator'],operators=outputs,input_decks=inputs,
        raw_port_files=list(raw_sources.values()),
        summary=dict(raw_matches_aggregate=all(x['raw_matches_aggregate'] for x in outputs),
          max_reciprocity=max(x['reciprocity'] for x in outputs),minimum_eigenvalue=min(x['minimum_eigenvalue'] for x in outputs)))

def log_diagnostics(raw):
    text=raw.decode('utf-8',errors='replace')
    errors=[int(x) for x in re.findall(r'NUMBER OF ERROR\s+MESSAGES ENCOUNTERED=\s*(\d+)',text)]
    warnings=[int(x) for x in re.findall(r'NUMBER OF WARNING MESSAGES ENCOUNTERED=\s*(\d+)',text)]
    blocks=re.split(r'(?=\*\*\*\s+(?:WARNING|ERROR)\s+\*\*\*)',text)
    diagnostics=[]
    for block in blocks[1:]:
        # Limit each event at the next command/report gap. No message body is exported:
        # exact original bytes are committed only through the private-log hash.
        block='\n'.join(block.splitlines()[:12])
        header=re.match(r'\*\*\*\s+(WARNING|ERROR)\s+\*\*\*',block)
        if not header:continue
        if re.search(r'aspect ratio',block,re.I):kind='element_aspect_ratio'
        elif re.search(r'shape testing|shape warning|shape test',block,re.I):kind='element_shape_summary'
        elif re.search(r'elapsed.*CPU|CPU.*elapsed|performance',block,re.I|re.S):kind='performance_advisory'
        elif re.search(r'entities requested.*VGET.*undefined',block,re.I|re.S):kind='undefined_derived_nodal_results'
        else:kind='unclassified_requires_review'
        diagnostics.append(dict(severity=header.group(1).lower(),category=kind,message_window_sha256=digest(block.encode())))
    return dict(error_summaries=errors,warning_summaries=warnings,
        literal_error_count=len(re.findall(r'\*\*\*\s+ERROR\s+\*\*\*',text)),
        literal_warning_count=len(re.findall(r'\*\*\*\s+WARNING\s+\*\*\*',text)),
        run_completed='RUN COMPLETED' in text,
        fatal_marker=bool(re.search(r'SIG\$SEGV|segmentation (?:fault|violation)|access violation|fatal error',text,re.I)),
        diagnostic_categories={k:sum(x['category']==k for x in diagnostics) for k in sorted({x['category'] for x in diagnostics})},
        diagnostics=diagnostics,
        scope='Diagnostic extraction only; classification never accepts a solve or suppresses an unknown warning')

def snapshot(root,config):
    require(config.get('schema_version')==1,'Unsupported config')
    require(config.get('stage')=='evidence_preparation_not_acceptance','Invalid scope')
    ids=[s['dataset_id'] for s in config['datasets']];require(len(ids)==len(set(ids)),'Duplicate dataset ids')
    stages=[inspect_stage(root,s) for s in config['datasets']]
    sources={}
    for name in config['generator_sources']:
        name=relative(name);sources[name]=file_info(root,name)
    for stage in stages:
        require(stage['generator'] in sources,'Generator missing from source allowlist')
    logs=[]
    for item in config['solver_logs']:
        name=relative(item['path']);info,log_bytes=read_file(root,name)
        status=file_info(root,item['status_file'])
        logs.append(dict(run_id=item['run_id'],private_original_log=info,
            status_file=status,diagnostic_extract=log_diagnostics(log_bytes),
            disposition='original log retained privately; public derivative is this structured evidence, not original bytes'))
    return dict(schema=SCHEMA,created_utc=datetime.now(timezone.utc).isoformat(),
        generator_sources=list(sources.values()),datasets=stages,solver_logs=logs,
        acceptance='not_decided_by_this_tool',
        input_deck_disposition='Regenerable input decks are indexed by exact raw-byte and normalized-text hashes; selected examples may be included separately.',
        public_review_complete=False,
        note='No private source-root path, raw log text, solver invocation or learned-model deserialization occurs in this index.')

def verify_package(root,index):
    require(index.get('schema')==SCHEMA,'Wrong index schema')
    results=[]
    for src in index['generator_sources']:
        require(file_info(root,src['path'])==src,'Generator source bytes changed')
    for ds in index['datasets']:
        info,record_bytes=read_file(root,ds['records']['path']);require(info==ds['records'],'Aggregate bytes changed')
        rows=json.loads(record_bytes.decode('utf-8-sig'))
        require(len(rows)==ds['expected_operators']==len(ds['operators']),'Aggregate length changed')
        require(all(isinstance(x['aggregate_row'],int) and not isinstance(x['aggregate_row'],bool) for x in ds['operators']),'Invalid aggregate row type')
        require({x['aggregate_row'] for x in ds['operators']}==set(range(len(rows))),'Incomplete or repeated aggregate coverage')
        require(len({(x['id'],x['level']) for x in ds['operators']})==len(rows),'Duplicate operator identity')
        require(len({x['raw_port'] for x in ds['operators']})==len(rows),'Distinct operators share a raw response file')
        for rec in ds['operators']:
            require(isinstance(rec['aggregate_row'],int) and not isinstance(rec['aggregate_row'],bool) and 0<=rec['aggregate_row']<len(rows),'Invalid aggregate row index')
            require(PurePosixPath(relative(rec['raw_port'])).name==rec['tag']+'.txt','Raw filename differs from tag')
            p=within(root,rec['raw_port']);b=p.read_bytes();require(digest(b)==rec['raw_sha256'],'Raw response bytes changed')
            n=3 if ds['formulation'].startswith('PLANE') else 6;require(rec['nports']==n,'Port dimension differs from formulation');v=np.asarray([float(x) for x in b.split()],dtype=float)
            require(v.size==n*n and np.isfinite(v).all(),'Invalid raw response')
            A=v.reshape(n,n).T;C=(A+A.T)/2;r=rows[rec['aggregate_row']]
            require((r['id'],r['level'],r['split'],r['tag'])==(rec['id'],rec['level'],rec['split'],rec['tag']),'Record identity changed')
            require(np.array_equal(C,np.asarray(r['C'])),'Raw/aggregate mismatch')
            require(np.linalg.eigvalsh(C).min()>0,'Nonpositive saved operator')
            require(np.linalg.norm(A-A.T)/max(np.linalg.norm(A),np.finfo(float).tiny)<=ds['reciprocity_tolerance'],'Reciprocity threshold exceeded')
        results.append(dict(dataset_id=ds['dataset_id'],operators=len(ds['operators']),raw_matches_aggregate=True))
    # Log derivatives report provenance; this verification cannot prove the contents
    # of a withheld original log. Original log hash verification requires private access.
    for item in index['solver_logs']:
        require(file_info(root,item['status_file']['path'])==item['status_file'],'Worker status changed')
    return dict(schema='compact-fe-replay-v1',verified_utc=datetime.now(timezone.utc).isoformat(),
        checked=True,datasets=results,input_decks_regenerated=False,private_logs_rechecked=False,
        scope='Exact public source/aggregate/raw/status bytes and reconstructed symmetric operators; no FE solve, model fit, input regeneration, or secret-log validation.')

def candidate_entries(index):
    entries={}
    def add(info,category,description):
        p=info['path'];old=entries.get(p)
        if old:require(old['sha256']==info['sha256'],'Conflicting candidate hash');return
        entries[p]=dict(source=p,path=p,category=category,sha256=info['sha256'],bytes=info['bytes'],
            origin='author',reviewed_public=False,description=description)
    for info in index['generator_sources']:add(info,'source','Immutable FE generator used by the indexed calculations')
    for ds in index['datasets']:
        add(ds['records'],'operator','Stored aggregate; acceptance remains a separate reviewed gate')
        for info in ds['raw_port_files']:add(info,'raw_port','Unmodified work-conjugate basis response output')
    for item in index['solver_logs']:add(item['status_file'],'solver_evidence','Unmodified worker execution status')
    return list(entries.values())

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['snapshot','verify'])
    p.add_argument('--root',type=Path,required=True);p.add_argument('--config',type=Path);p.add_argument('--index',type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=a.root.resolve();out=a.output.resolve()
    require(not out.exists(),'Refuse existing output')
    require(not out.is_relative_to(root) and not root.is_relative_to(out),'Output must be outside and not contain source/package root')
    if a.action=='snapshot':
        require(a.config is not None,'Config required');result=snapshot(root,read(a.config));out.mkdir(parents=True)
        unique_new(out/'compact_evidence_index.json',result)
        unique_new(out/'candidate_file_entries.json',candidate_entries(result))
    else:
        require(a.index is not None,'Index required');result=verify_package(root,read(a.index));out.parent.mkdir(parents=True,exist_ok=True);unique_new(out,result)
    print(json.dumps({'action':a.action,'datasets':len(result.get('datasets',[])),'acceptance':'separate_review_required'}))
if __name__=='__main__':main()
