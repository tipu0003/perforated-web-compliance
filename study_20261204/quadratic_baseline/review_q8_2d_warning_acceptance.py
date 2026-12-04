"""Audit this exact retained Q8 comparator batch; optionally write a reviewed copy.

No FE solve, input modification, warning suppression, case exclusion or learning
metric inspection occurs. The original strict campaign rejection is preserved.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import argparse,hashlib,importlib.util,json,re,sys
import numpy as np

PLAN_SHA='744d638161e76b14cbbb9789046d0a41a5b18b10d8fc7654f98e8d64a6c831af'
LOG_SHA={
 'worker_00':'415bc63189533b5d4a476b095528cb5fc777a8a8dc973f884616896819ed9aa1',
 'worker_01':'225d4ca57f7c081ef36ef2c970f996b756b6fd247fc68da707e53dd0e36f1731'}
EXPECTED_ELEMENTS={
 '2d_dec04_test_shift_021_coarse':{43:20.4,44:20.4,69:21.15,70:21.15,95:21.95,96:21.95},
 '2d_dec04_test_shift_021_mid':{24:29.34,60:29.69,96:30.05,131:20.37,132:30.41,133:20.37,
                             167:21.09,168:30.76,169:21.09,203:21.85,204:31.12,205:21.85},
 '2d_dec04_test_shift_000_mid':{6:24.68,42:25.04,78:25.41,114:25.77,150:26.13,186:26.49}}

def require(condition,message):
    if not condition:raise RuntimeError(message)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def write_new(path,data):
    require(not path.exists(),'Preserve existing review file: '+str(path))
    path.write_text(json.dumps(data,indent=2)+'\n')
    path.with_suffix(path.suffix+'.sha256').write_text(sha(path)+'\n')

def warnings_in(log):
    lines=log.splitlines();active=None;rows=[]
    for i,line in enumerate(lines):
        m=re.search(r'CASE_START_(\S+)',line)
        if m:active=m.group(1)
        if re.search(r'\*\*\*\s+WARNING\s+\*\*\*',line,re.I):
            body=[]
            for later in lines[i+1:]:
                if not later.strip():break
                body.append(later.strip())
            message=' '.join(body);row=dict(line=i+1,case=active,message=message)
            m=re.search(r'Quadrilateral element (\d+) has an aspect ratio of ([\d.]+)',message)
            if m:row.update(kind='element_aspect_ratio',element_id=int(m.group(1)),aspect_ratio=float(m.group(2)))
            elif 'Previous testing revealed' in message:row['kind']='shape_warning_summary'
            elif 'elapsed time exceeds the CPU time' in message:row['kind']='elapsed_to_cpu_performance'
            else:raise RuntimeError('An unreviewed warning exists: '+message)
            rows.append(row)
        if 'CASE_END_' in line:active=None
    return rows

def audit_stage(stage,shape_path):
    planpath=stage/'execution_plan.json'
    require(sha(planpath)==PLAN_SHA,'This review applies only to the exact audited execution plan')
    sys.path.insert(0,str(stage.parent))
    try:
        spec=importlib.util.spec_from_file_location('sealed_q8_review',stage.parent/'quadratic_campaign_v2.py')
        driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)
        plan=driver.verify_plan(planpath)
    finally:sys.path.pop(0)
    require(plan['family']=='continuum2d' and plan['stage']=='test' and plan['levels']==['coarse','mid'],
            'Wrong comparator scope')
    shape=read(shape_path);tasks={t['tag']:t for t in plan['tasks']}
    shape_by={(r['id'],r['mesh_level']):r for r in shape['operators']}
    require(len(shape_by)==384 and all(r['positive_mapping'] for r in shape_by.values()),'Incomplete or failed geometric review')
    require(shape['source_sha256']['quadratic_baseline.py']==plan['source_sha256']['quadratic_baseline\\quadratic_baseline.py'],
            'Shape review used another Q8 generator')
    require(shape['source_sha256']['continuum_fem.py']==plan['source_sha256']['continuum2d\\continuum_fem.py'],
            'Shape review used another underlying mesh source')
    rows=[];workers=[];seen=set();element_warnings={};shape_summaries=set();performance=0
    for worker in ['worker_00','worker_01']:
        folder=stage/worker;status=read(folder/'status.json');log=(folder/'batch.out').read_text(errors='replace')
        require(sha(folder/'batch.out')==LOG_SHA[worker],'Full solver log changed after diagnostic review')
        require(status['returncode']==0 and status['run_completed'] and status['errors']==['0'], 'Solver did not complete cleanly')
        require(not re.search(r'\*\*\*\s+ERROR\s+\*\*\*|SIG\$SEGV|segmentation (?:violation|fault)|fatal error|access violation',log,re.I),
                'Error/fatal marker exists anywhere in the full log')
        require('RUN COMPLETED' in log,'Completion marker missing')
        warns=warnings_in(log)
        require(len(warns)=={'worker_00':21,'worker_01':8}[worker],'Warning inventory changed')
        for warning in warns:
            if warning['kind']=='element_aspect_ratio':
                tag=warning['case'];eid=warning['element_id']
                require(eid not in element_warnings.setdefault(tag,{}),'Duplicate element warning')
                element_warnings[tag][eid]=warning['aspect_ratio']
            elif warning['kind']=='shape_warning_summary':shape_summaries.add(warning['case'])
            else:
                require(warning['case'] is None,'Unexpected per-case performance warning')
                performance+=1
        manifest={r['tag']:r for r in read(folder/'manifest.json')};original=read(folder/'records.json')
        require(len(manifest)==len(original)==192,'Incomplete worker inventory')
        for record in original:
            tag=record['tag'];require(tag in tasks and tag not in seen,'Missing, extra or duplicate planned operator')
            seen.add(tag);task=tasks[tag]
            require(all(record[k]==v for k,v in task['geometry'].items()) and record['level']==task['mesh_level'],
                    'Record geometry differs from frozen plan')
            digest=hashlib.sha256((folder/(tag+'.inp')).read_text().encode()).hexdigest()
            require(digest==record['input_sha256']==manifest[tag]['input_sha256'],'APDL hash differs from recorded solve')
            raw=np.loadtxt(folder/(tag+'.txt')).reshape(3,3).T
            require(np.isfinite(raw).all(),'Nonfinite operator')
            C=(raw+raw.T)/2;ev=np.linalg.eigvalsh(C);rec=float(np.linalg.norm(raw-raw.T)/np.linalg.norm(raw))
            require(ev[0]>0 and rec<1e-7 and np.array_equal(C,np.asarray(record['C'])),'Operator algebra check failed')
            geometry=shape_by[record['id'],record['level']]
            require(geometry['nnodes']==record['nnodes'] and geometry['nelems']==record['nelems'] and record['minjac']>0,
                    'Geometric review does not match this operator')
            relevant=[w for w in warns if w['case']==tag]
            rows.append(dict(**record,mesh_level=record['level'],element='PLANE183',
                output_level=task['output_level'],source_stage=str(stage.resolve()),
                source_file=str((folder/(tag+'.inp')).relative_to(stage)),
                warning_review=dict(shape_warning=bool(relevant),warnings=relevant,
                    element_aspect_ratios=EXPECTED_ELEMENTS.get(tag,{}),positive_mapping_review=True,
                    worker_performance_advisory=True),
                raw_output_sha256=sha(folder/(tag+'.txt'))))
        workers.append(dict(worker=worker,status=status,full_log_sha256=sha(folder/'batch.out'),warnings=warns,
            records_sha256=sha(folder/'records.json'),manifest_sha256=sha(folder/'manifest.json')))
    require(seen==set(tasks) and len(rows)==384,'Planned dataset is incomplete')
    require(element_warnings==EXPECTED_ELEMENTS and shape_summaries==set(EXPECTED_ELEMENTS) and performance==2,
            'Warnings differ from the exact reviewed diagnostic inventory')
    for row in rows:
        row['level']=row.pop('output_level')
    rows.sort(key=lambda r:(r['id'],r['level']))
    report=dict(status='ELIGIBLE_FOR_EXPLICIT_REVIEWED_ACCEPTANCE',family='continuum2d',stage='test',operators=384,
        basis_solves=1152,plan_sha256=PLAN_SHA,shape_report_sha256=sha(shape_path),
        warning_headers=29,element_aspect_warnings=24,shape_summary_warnings=3,performance_warnings=2,
        affected_operators=3,affected_geometries=2,max_aspect_ratio_printed=31.12,workers=workers,
        unchanged_source_stage=str(stage.resolve()),original_strict_rejection_preserved=True,
        model_errors_inspected=False,cases_excluded=0,inputs_modified=0,solver_runs_started=0,
        limitations=['Mapping and algebra checks do not establish discretization accuracy or stress convergence.',
                     'All classical comparator errors must still include every held-out case.',
                     'Concurrent campaign elapsed times are not idle speedup measurements.'])
    return rows,report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-stage',type=Path,required=True)
    parser.add_argument('--shape-report',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--review-note')
    parser.add_argument('--write-reviewed-copy',action='store_true')
    args=parser.parse_args();rows,report=audit_stage(args.source_stage,args.shape_report)
    if args.write_reviewed_copy:
        require(args.output is not None and not args.output.exists(),'Use a new separate output directory')
        require(args.output.resolve()!=args.source_stage.resolve(),'Never replace the rejected source stage')
        require(args.review_note and len(args.review_note.strip())>=60,'Record the specific reviewed acceptance reason')
        args.output.mkdir(parents=True)
        report.update(status='ACCEPTED_AFTER_SPECIFIC_DIAGNOSTIC_REVIEW',review_note=args.review_note,
                      source_plan_sha256=PLAN_SHA)
        write_new(args.output/'records.json',rows);report['records_sha256']=sha(args.output/'records.json')
        write_new(args.output/'reviewed_acceptance.json',report)
        (args.output/'complete.flag').write_text('384 unchanged classical operators accepted after specific diagnostic review; 29 warning headers retained.\n')
    print(json.dumps({k:v for k,v in report.items() if k!='workers'},indent=2))

if __name__=='__main__':main()
