"""Seal a seven-level shell dataset while preserving original P1 records.

This script never runs a solver, fits a model, selects a target, or reads labels
from another stage. Root authorizes each invocation after FE acceptance. The
reference-adoption decision must already be sealed by quadratic_campaign_v2.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,re,shutil
import numpy as np

P1_LEVELS={'coarse','mid','fine','extra'}
Q8_LEVELS={'quadratic_coarse','quadratic_mid','quadratic_reference'}
GEOMETRY=['L','cx','ry','rx','cy','B','tw','tf','hole','eccentric']
COUNTS={'development':320,'calibration':100,'test':192}

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def relative(base,name):
    # Manifests written on Windows retain backslashes when later archived on
    # another platform. Interpret them as separators, not filename characters.
    parts=str(name).replace('\\','/').split('/')
    require(not any(p in ('..','') for p in parts) and ':' not in parts[0], 'Expected a safe relative artifact path')
    return Path(base).joinpath(*parts)
def require(c,s):
    if not c:raise RuntimeError(s)
def sealed(p):
    p=Path(p);side=Path(str(p)+'.sha256')
    require(side.exists() and side.read_text().strip()==digest(p),'Missing/changed seal: '+str(p))
    return read(p)
def seal_new(p,obj):
    p=Path(p);side=Path(str(p)+'.sha256')
    require(not p.exists() and not side.exists(),'Refuse overwrite: '+str(p))
    with p.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')
    with side.open('x') as f:f.write(digest(p)+'\n')

def verify_decision(root):
    root=Path(root);base=root.parent;p=base/'quadratic_baseline'/'target_decision.json'
    d=sealed(p)
    require(d['case_family']=='shell3d' and d['reference_level']=='quadratic_reference','Wrong reference decision')
    require(d['model_selection_started'] is False and d['test_labels_used'] is False,'Reference was not chosen before model selection')
    require(d['threshold_pct']==.025 and len(d['audit_results'])==6,'Reference audit rule changed')
    require(max(r['fine_to_extra_worst_energy_pct'] for r in d['audit_results'])<=.025,'Reference-quality gate failed')
    require(digest(root/'designs_locked_v2.json')==d['ledger_sha256'],'Geometry ledger changed')
    for name,sha in d['source_sha256'].items():require(digest(relative(base,name))==sha,'FE generator changed after reference decision: '+name)
    for name,sha in d['audit_hashes'].items():require(digest(relative(base,d['audit_path'])/name)==sha,'Reference audit changed: '+name)
    return p,d

def verify_workers(folder):
    folder=Path(folder);statuses=[]
    for p in sorted(folder.glob('worker_*/status.json')):
        s=read(p)
        require(s.get('solver_ok') is True and s['returncode']==0,'Unaccepted solver: '+str(p))
        require(s['requested']==s['successful'] and not s.get('failed'),'Incomplete worker: '+str(p))
        require(s.get('errors') and not any(map(int,s['errors'])),'Solver error: '+str(p))
        require(s.get('warnings') and not any(map(int,s['warnings'])),'Solver warning requires review: '+str(p))
        require(not s.get('literal_error_marker',False) and s.get('literal_error_markers',0)==0,'Literal error marker: '+str(p))
        log=p.parent/'batch.out'
        require(log.exists(),'Missing ANSYS log: '+str(log))
        txt=log.read_text(errors='replace')
        errors=re.findall(r'NUMBER OF ERROR\s+MESSAGES ENCOUNTERED=\s*(\d+)',txt)
        require('RUN COMPLETED' in txt and '*** ERROR ***' not in txt and errors and not any(map(int,errors)),
                'ANSYS log fails independent completion check: '+str(log))
        statuses.append((p,s))
    require(statuses,'No worker evidence')
    return statuses

def validate_records(rows,levels,stage,ledger):
    by={}
    allowed={'development':{'train','fit','selection'},'calibration':{'calibration'},'test':{'test_ID','test_OOD','test_shift'}}[stage]
    for r in rows:
        gid=r['id'];lev=r['level'];require(lev in levels,'Unexpected operator level: '+lev)
        require(gid in ledger and r['split'] in allowed,'Geometry outside this stage')
        require(r['split']==ledger[gid]['split'],'Split differs from frozen geometry ledger')
        for k in GEOMETRY:
            if k in ledger[gid]:require(k in r and r[k]==ledger[gid][k],'Geometry value changed: '+gid+'/'+k)
        require(lev not in by.setdefault(gid,{}),'Duplicate operator: '+gid+'/'+lev)
        c=np.asarray(r['C']);require(c.shape==(6,6) and np.isfinite(c).all(),'Invalid operator dimensions or entries')
        require(np.linalg.norm(c-c.T)/max(np.linalg.norm(c),np.finfo(float).tiny)<1e-9,'Nonreciprocal operator')
        np.linalg.cholesky((c+c.T)/2)
        by[gid][lev]=r
    require(len(by)==COUNTS[stage],'Wrong geometry count')
    require(all(set(v)==levels for v in by.values()),'Missing level in at least one geometry')
    counts={s:sum(next(iter(v.values()))['split']==s for v in by.values()) for s in allowed}
    expected={'development':{'train':256,'selection':64},'calibration':{'calibration':100},'test':{'test_ID':128,'test_OOD':64}}[stage]
    require({k:v for k,v in counts.items() if v}==expected,'Unexpected stage partition')
    return by

def verify_merged(root,stage):
    root=Path(root);folder=root/stage;manifest=sealed(folder/'merge_manifest.json')
    require(manifest['stage']==stage and manifest['reference_level']=='quadratic_reference','Wrong merged stage/reference')
    decision,_=verify_decision(root)
    require(digest(decision)==manifest['reference_decision_sha256'],'Reference decision changed after merge')
    require(digest(folder/'records.json')==manifest['merged_records_sha256'],'Merged records changed')
    for name,sha in manifest['input_sha256'].items():require(digest(relative(root.parent,name))==sha,'Merged source artifact changed: '+name)
    return manifest

def merge(root,stage,q8_dir):
    root=Path(root).resolve();q8_dir=Path(q8_dir).resolve();folder=root/stage;base=root.parent
    require(stage in COUNTS,'Unknown stage')
    require(not (folder/'merge_manifest.json').exists(),'This stage is already merged')
    decision,d=verify_decision(root)
    if stage=='development':
        require(not (root/'locked_model_selection.json').exists(),'Development is already frozen')
        require(not (root/'test'/'records.json').exists(),'Test labels already exist before target-data selection')
        if (root/'calibration').exists():
            accepted=root/'calibration_generation_validation.json'
            require(accepted.exists(),'Wait for the original P1 calibration watcher to finish its development audit before merging')
            acceptance=read(accepted)
            require(acceptance.get('development_validation',{}).get('sha256')==digest(folder/'records.json'),
                    'P1 calibration acceptance did not audit these original development records')
    else:
        require((root/'locked_model_selection.json').exists(),'Freeze the correction before promoting held-out labels')
        lock=read(root/'locked_model_selection.json')
        require(lock['reference_level']=='quadratic_reference' and lock['reference_decision_sha256']==digest(decision),'Model uses another reference')
        if stage=='test':
            import calibrate_and_evaluate_policy as risk
            _,frozen=risk.verify_risk_freeze(root);risk.verify_calibration(root,frozen)
    require((q8_dir/'complete.flag').exists(),'Q8 campaign is incomplete')
    plan=sealed(q8_dir/'execution_plan.json');qsum=sealed(q8_dir/'summary.json');qrows=sealed(q8_dir/'records.json')
    require(plan['family']=='shell3d' and plan['stage']==stage,'Wrong Q8 campaign stage')
    require(plan['reference_decision_sha256']==digest(decision),'Q8 campaign used another reference decision')
    require(plan['source_sha256']==d['source_sha256'],'Q8 campaign generator hashes differ from reference decision')
    require(qsum['record_sha256']==digest(q8_dir/'records.json'),'Q8 record hash mismatch')
    qstatuses=verify_workers(q8_dir);pstatuses=verify_workers(folder)
    require(sum(s['successful'] for _,s in qstatuses)==COUNTS[stage]*3,'Incomplete Q8 worker evidence')
    require(sum(s['successful'] for _,s in pstatuses)==COUNTS[stage]*4,'Incomplete P1 worker evidence')
    p1path=folder/'records.json';prows=read(p1path)
    ledger_data=read(root/'designs_locked_v2.json');ledger={g['id']:g for g in ledger_data['designs']}
    pb=validate_records(prows,P1_LEVELS,stage,ledger);qb=validate_records(qrows,Q8_LEVELS,stage,ledger)
    require(set(pb)==set(qb),'P1 and Q8 geometry sets differ')
    for r in qrows:
        require(r.get('element')=='SHELL281','Q8 record has wrong element')
        source=relative(q8_dir,r['source_file']);require(source.exists(),'Missing Q8 APDL source')
        require(hashlib.sha256(source.read_text().encode()).hexdigest()==r['input_sha256'],'Q8 APDL differs from executed source')
    archive=folder/'records_p1.json'
    if archive.exists():require(archive.read_bytes()==p1path.read_bytes(),'Original P1 archive differs; inspect interrupted merge')
    else:
        with archive.open('xb') as f:f.write(p1path.read_bytes())
    merged=[]
    for gid in sorted(pb):
        for lev in ['coarse','mid','fine','extra']:merged.append(pb[gid][lev])
        for lev in ['quadratic_coarse','quadratic_mid','quadratic_reference']:merged.append(qb[gid][lev])
    inputs=[archive,q8_dir/'records.json',q8_dir/'execution_plan.json',q8_dir/'summary.json',decision,root/'designs_locked_v2.json']
    if stage=='development' and (root/'calibration_generation_validation.json').exists():inputs.append(root/'calibration_generation_validation.json')
    inputs += [p for p,_ in pstatuses+qstatuses]
    manifest=dict(schema_version=1,merged_utc=datetime.now(timezone.utc).isoformat(),stage=stage,
        reference_level='quadratic_reference',reference_decision_sha256=digest(decision),
        geometry_count=len(pb),operator_count=len(merged),original_p1_preserved='records_p1.json',
        input_sha256={str(p.relative_to(base)):digest(p) for p in inputs},
        intended_label_role={'development':'fit and selection','calibration':'risk calibration only','test':'independent confirmation only'}[stage],
        scope='Data assembly and integrity checks only; no prediction or model selection')
    temp=folder/'records_merged.tmp';require(not temp.exists(),'Interrupted merge temporary file exists')
    temp.write_text(json.dumps(merged,indent=2,allow_nan=False)+'\n');temp.replace(p1path)
    manifest['merged_records_sha256']=digest(p1path);seal_new(folder/'merge_manifest.json',manifest)
    return verify_merged(root,stage)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--stage',choices=list(COUNTS),required=True);p.add_argument('--q8-dir',type=Path,required=True)
    a=p.parse_args();print(json.dumps(merge(a.root,a.stage,a.q8_dir),indent=2))
