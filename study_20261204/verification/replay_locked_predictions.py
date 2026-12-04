#!/usr/bin/env python3
"""Replay trusted frozen models on their complete archived evaluation cohort.

No training/selection/solver API is called. Sources, models, versions, raw ports,
operator aggregates, identities and archived predictions are checked first. The
output is a new JSON report outside the package. Original solver logs are not
rechecked. Use trusted artifacts: importing Python/loading joblib executes code.
"""
import os
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.abc
import importlib.machinery
import json
from pathlib import Path
import platform
import posixpath
import re
import sys
sys.dont_write_bytecode=True
import joblib
import numpy as np
import scipy
import sklearn
from compact_research_evidence import within, read, verify_package, require, unique_new


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def normalize_dependency(case, name):
    require(isinstance(name,str) and ':' not in name and not name.startswith(('/', '\\')),'Absolute dependency path')
    return posixpath.normpath(posixpath.join(case,name.replace('\\','/')))


class BoundFiles:
    def __init__(self, package, manifest):
        self.root=Path(package).resolve(strict=True)
        if manifest.get('schema')=='frozen-replay-inputs-v1':
            self.entries=dict(manifest['files'])
        else:
            require(manifest.get('schema_version')==1 and manifest.get('extension')=='study_20261204','Unknown input manifest')
            rows=manifest['files']; self.entries={e['path']:e['sha256'] for e in rows}
            require(len(self.entries)==len(rows),'Duplicate manifest paths')
        require(self.entries,'Empty input manifest');self.observed={}
        for name,digest in self.entries.items():
            within(self.root,name)
            require(re.fullmatch('[0-9a-f]{64}',digest) is not None,'Invalid bound digest')
    def check(self, name, expected=None):
        p=within(self.root,name); name=p.relative_to(self.root).as_posix()
        require(name in self.entries,'Unbound replay input: '+name)
        value=sha(p)
        require(value==self.entries[name],'Changed replay input: '+name)
        if expected is not None:require(value==expected,'Lock dependency mismatch: '+name)
        self.observed[name]=value;return p
    def json(self, name):return read(self.check(name))
    def seal(self, name, side=None):
        p=self.check(name);side=self.check(side or name+'.sha256')
        require(side.read_text(encoding='ascii').strip()==sha(p),'Invalid seal: '+name)
        return read(p)
    def source_map(self, case, mapping):
        require(isinstance(mapping,dict) and mapping,'Missing locked sources')
        for name,expected in mapping.items():self.check(normalize_dependency(case,name),expected)


class BoundProjectImports(importlib.abc.MetaPathFinder):
    """Verify any imported module located inside this trusted project."""
    def __init__(self,bound):self.bound=bound
    def find_spec(self, fullname, path=None, target=None):
        spec=importlib.machinery.PathFinder.find_spec(fullname,path,target)
        if spec is not None and spec.origin and spec.origin not in ('built-in','frozen'):
            origin=Path(spec.origin).resolve()
            if origin.is_relative_to(self.bound.root):
                require(origin.suffix=='.py','Only source imports are supported inside the release')
                self.bound.check(origin.relative_to(self.bound.root).as_posix())
        return spec


def require_versions(lock, partial=False):
    wanted=lock['versions'] if partial else lock['environment']
    actual={name:module.__version__ for name,module in [('numpy',np),('scipy',scipy),('sklearn',sklearn),('joblib',joblib)]}
    require(all(wanted[name]==value for name,value in actual.items()),'Numerical library versions differ from the model lock')
    if not partial and 'python' in wanted:
        require(wanted['python']==platform.python_version(),'Python version differs from the model lock')
    return actual


def verify_raw_stage(bound,index,case,stage,rows):
    # Full compact replay checks all index-bound raw responses and status bytes.
    # Explicit manifest binding additionally ties that index to this trusted release.
    for ds in index['datasets']:
        for item in [ds['records'],*ds['raw_port_files']]:bound.check(item['path'],item['sha256'])
    for item in index['generator_sources']:bound.check(item['path'],item['sha256'])
    for item in index['solver_logs']:bound.check(item['status_file']['path'],item['status_file']['sha256'])
    raw_report=verify_package(bound.root,index)
    wanted=[f'{case}/{stage}/records.json'] if case=='continuum2d' else [f'shell3d/{stage}/records_p1.json',f'quadratic_baseline/q8_{stage}/records.json']
    original=[]
    for name in wanted:
        ds=[d for d in index['datasets'] if d['records']['path']==name]
        require(len(ds)==1,'Stage lacks a unique compact raw index: '+name)
        original.extend(bound.json(name))
    by={(r['id'],r['level']):r for r in original}
    require(len(by)==len(original)==len(rows),'Merged/raw stage coverage differs')
    require(len({(r['id'],r['level']) for r in rows})==len(rows),'Duplicate merged identity/level')
    require(all(by.get((r['id'],r['level']))==r for r in rows),'Merged stage differs from raw-bound original records')
    return raw_report


def compare_prediction(actual, archived, rtol, atol):
    a=np.asarray(actual);b=np.asarray(archived)
    require(a.shape==b.shape and a.ndim==3 and a.shape[-1]==a.shape[-2],'Prediction shape mismatch')
    same_nonfinite=bool(np.array_equal(np.isnan(a),np.isnan(b)) and np.array_equal(np.isposinf(a),np.isposinf(b)) and np.array_equal(np.isneginf(a),np.isneginf(b)))
    finite=np.isfinite(a)&np.isfinite(b)
    max_abs=float(np.max(abs(a[finite]-b[finite]))) if finite.any() else 0.
    denom=max(float(np.linalg.norm(b[finite])),np.finfo(float).tiny)
    rel=float(np.linalg.norm(a[finite]-b[finite])/denom)
    exact=bool(np.array_equal(a,b,equal_nan=True))
    close=bool(same_nonfinite and np.allclose(a,b,rtol=rtol,atol=atol,equal_nan=True))
    return dict(exact_equal_including_nan=exact,within_declared_tolerance=close,nonfinite_pattern_matches=same_nonfinite,
                maximum_absolute_difference=max_abs,relative_frobenius_difference_on_finite_entries=rel,
                nonfinite_values_replayed=int((~np.isfinite(a)).sum()),nonfinite_values_archived=int((~np.isfinite(b)).sum()))


def replay(package,manifest,index_name,case,stage,study,rtol,atol):
    require(case in ('continuum2d','shell3d') and stage in ('calibration','test'),'Unknown case/stage')
    require(study in ('full','partial') and (study=='full' or case=='shell3d' and stage=='test'),'Partial replay is shell test only')
    require(np.isfinite(rtol) and np.isfinite(atol) and rtol>=0 and atol>=0,'Invalid declared tolerance')
    bound=BoundFiles(package,manifest);index=bound.json(index_name)
    full=bound.seal(case+'/locked_model_selection.json',case+'/locked_model_selection.sha256')
    require(full['case_family']==case and full['calibration_used'] is False and full['test_used'] is False,'Invalid full-model label roles')
    bound.source_map(case,full['source_sha256']);versions=require_versions(full)
    record_name=f'{case}/{stage}/records.json';rows=bound.json(record_name)
    raw_report=verify_raw_stage(bound,index,case,stage,rows)
    # Check saved evaluation ties before importing project code or deserializing models.
    report_name=f'{case}/{stage}_evaluation/evaluation_report.json';evaluation=bound.json(report_name)
    bound.check(case+'/locked_model_selection.json',evaluation['lock_sha256'])
    bound.check(record_name,evaluation['data_sha256'])
    require(evaluation['reference_level']==full['reference_level'],'Evaluation reference differs')
    require(evaluation['primary_model']==full['primary_model'],'Evaluation primary differs')
    lock=full;pred_name=f'{case}/{stage}_evaluation/predictions.npz'
    if study=='partial':
        lock=bound.seal(case+'/locked_partial_studies.json');require_versions(lock,True)
        require(lock['calibration_used'] is False and lock['test_used'] is False and lock['risk_policy']=='none','Invalid partial-study roles')
        bound.check(case+'/locked_model_selection.json',lock['primary_lock_sha256'])
        require(lock['reference_level']==full['reference_level'] and lock['reference_decision_sha256']==full['reference_decision_sha256'],'Partial reference differs')
        bound.source_map(case,lock['source_sha256'])
        partial_report=bound.seal(case+'/partial_test_evaluation/evaluation_report.json')
        bound.check(case+'/locked_partial_studies.json',partial_report['partial_lock_sha256'])
        bound.check(record_name,partial_report['test_data_sha256'])
        pred_name=case+'/partial_test_evaluation/predictions.npz';bound.check(pred_name,partial_report['predictions_sha256'])
    model_path=bound.check(normalize_dependency(case,lock['model_file']),lock['model_sha256'])
    pred_path=bound.check(pred_name)
    # Both studies use these module names. A fresh process per invocation prevents
    # accidentally reusing a module imported for the other case family.
    for name in ('select_2d_models','freeze_and_evaluate','equivariant_models','gram_equivariant','freeze_partial_studies'):
        require(name not in sys.modules,'Start replay in a fresh process; project module already loaded: '+name)
    hook=BoundProjectImports(bound);sys.meta_path.insert(0,hook);sys.path.insert(0,str(bound.root/case))
    try:
        selection=importlib.import_module('select_2d_models');frozen=importlib.import_module('freeze_and_evaluate')
        selection.configure_case(case)
        allowed=('calibration',) if stage=='calibration' else ('test_ID','test_shift','test_OOD')
        ids,splits,x,mat=selection.load_records(bound.root/record_name,allowed_splits=allowed)
        require(not set(ids)&set(full['refit_ids']),'Evaluation identities overlap fitting')
        require(len(ids)==evaluation['count'],'Evaluation cohort count differs')
        require(not set(frozen.geometry_fingerprints(x))&set(full['refit_geometry_fingerprints']),'Evaluation geometry overlaps fitting')
        target=mat.pop(full['reference_level'])
        archived=np.load(pred_path,allow_pickle=False)
        require(np.array_equal(archived['ids'],ids) and np.array_equal(archived['splits'],splits),'Saved cohort order/identity differs')
        require(np.array_equal(archived['reference'],target),'Saved reference differs from raw-bound records')
        if 'geometry' in archived.files:require(np.array_equal(archived['geometry'],x),'Saved feature matrix differs')
        models=joblib.load(model_path)
        keys=lock['all_model_keys'] if study=='full' else list(lock['routes'])
        require(len(keys)==len(set(keys)),'Duplicate locked model key')
        require(isinstance(models,dict) and set(models)==set(keys),'Model artifact keys differ from lock')
        require(set(keys)<=set(archived.files),'Saved prediction keys incomplete')
        partial=importlib.import_module('freeze_partial_studies') if study=='partial' else None
        results=[];idx=np.arange(len(ids))
        for key in keys:
            failure=None
            if study=='partial':
                answer=partial.predict_route(models[key],lock['routes'][key],mat,x,ids)
            else:
                try:answer=models[key].predict(*frozen.inputs(key,mat,x,idx))
                except Exception as ex:
                    # Match the original shell evaluator's fixed raw Pinti failure policy.
                    if case!='shell3d' or 'pinti_' not in key:raise
                    answer=np.full_like(target,np.nan);failure=type(ex).__name__
            results.append(dict(model=key,numerical_failure_type=failure,**compare_prediction(answer,archived[key],rtol,atol)))
        fixed_excluded=sorted(set(archived.files)-set(keys)-{'ids','splits','geometry','reference'})
        archived.close()
    finally:
        sys.meta_path.remove(hook);sys.path.remove(str(bound.root/case))
    # Recheck every observed input after prediction; persistent changes cannot be
    # hidden by an earlier preflight hash. This is integrity checking, not a sandbox.
    for name,expected in list(bound.observed.items()):bound.check(name,expected)
    return dict(schema='frozen-prediction-replay-v1',completed_utc=datetime.now(timezone.utc).isoformat(),
                case_family=case,stage=stage,study=study,geometry_count=len(ids),query_cohort=ids.tolist(),model_count=len(keys),
                versions=versions,python=platform.python_version(),platform=platform.platform(),blas_threads=1,
                tolerance=dict(rtol=rtol,atol=atol),all_exact=all(r['exact_equal_including_nan'] for r in results),
                all_within_declared_tolerance=all(r['within_declared_tolerance'] for r in results),models=results,
                fixed_control_prediction_keys_not_replayed=fixed_excluded,raw_verification=raw_report,
                evidence_sha256=bound.observed,model_fit_called=False,solver_executed=False,selection_performed=False,
                archived_files_modified=False,private_solver_logs_rechecked=False,
                scope='Frozen learned-model prediction parity on the complete archived cohort. Fixed FE/extrapolation controls, policy calibration, graph runtime, statistical summaries and original solve acceptance are separate checks. Matching NaNs preserve failed raw comparators and do not establish valid predictions.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--package',type=Path,required=True);p.add_argument('--manifest',type=Path)
    p.add_argument('--index',default='verification/compact_evidence_index.json');p.add_argument('--case',choices=['continuum2d','shell3d'],required=True)
    p.add_argument('--stage',choices=['calibration','test'],default='test');p.add_argument('--study',choices=['full','partial'],default='full')
    p.add_argument('--rtol',type=float,default=1e-10);p.add_argument('--atol',type=float,default=1e-12);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=a.package.resolve(strict=True);out=a.output.resolve()
    require(not out.exists() and not out.is_relative_to(root),'Output must be a new file outside the package')
    manifest=read(a.manifest or root/'release_manifest.json')
    result=replay(root,manifest,a.index,a.case,a.stage,a.study,a.rtol,a.atol)
    unique_new(out,result)
    print(json.dumps({k:result[k] for k in ('model_count','geometry_count','all_exact','all_within_declared_tolerance')}))
    raise SystemExit(0 if result['all_within_declared_tolerance'] else 2)
if __name__=='__main__':main()
