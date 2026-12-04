"""Frozen shell inference with explicit P1/Q8 acquisition identities.

Only deployable model/route locks and fresh input operators are read. Quadratic
fine/reference operators are never model inputs. Restricted-label routes use the
frozen finalizer's label-free predict_route implementation, not guessed APIs.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys
import joblib
import numpy as np
import scipy
import sklearn
from timing_locked_model_adapter import geometry_features

PAIRS={'coarse_mid':('coarse','mid'),'mid_fine':('mid','fine'),
       'quadratic_coarse_mid':('quadratic_coarse','quadratic_mid')}
ANCHORS={'mid','fine','quadratic_mid'}


def require(condition,message):
    if not condition:raise ValueError(message)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_level(record):
    formulation=record.get('formulation')
    level=record['level']
    require(formulation in ('p1','q8'),'Acquisition records must identify P1 or Q8 formulation')
    if formulation=='q8':
        require(level in ('coarse','mid'),'Q8 fine/reference is not an inference input')
        return 'quadratic_'+level
    require(level in ('coarse','mid','fine'),'P1 reference/unknown level is not an inference input')
    return level


def partial_lock(config,model_file=None):
    path=Path(config['route_lock']).resolve()
    require(sha(path)==config['route_lock_sha256'],'Partial route lock changed')
    require(sha(path)==Path(str(path)+'.sha256').read_text().strip(),'Partial route seal changed')
    lock=json.loads(path.read_text());root=path.parent
    require(lock.get('calibration_used') is False and lock.get('test_used') is False,'Partial routes used evaluation labels')
    require(lock.get('risk_policy')=='none' and lock.get('no_automatic_partial_primary') is True,'Partial routes cannot inherit a primary risk policy')
    require(lock.get('reference_level')=='quadratic_reference','Unexpected partial target')
    primary_path=root/'locked_model_selection.json'
    require(sha(primary_path)==lock['primary_lock_sha256'],'Partial route belongs to another frozen primary study')
    require(sha(primary_path)==primary_path.with_suffix('.sha256').read_text().strip(),'Associated primary seal changed')
    primary=json.loads(primary_path.read_text())
    require(primary['reference_decision_sha256']==lock['reference_decision_sha256'],'Partial/full reference decisions differ')
    key=config['model_key'];require(key in lock['routes'],'Unknown frozen partial route')
    route=lock['routes'][key]
    require(key=='__'.join(str(route[k]) for k in ('study','strategy','pair','family')),'Partial route key differs from its metadata')
    require(route['study'] in ('response','projected') and route['strategy'] in ('random_three','vertical_three'),'Unknown partial study or strategy')
    require(route['pair'] in (*PAIRS,'three_mesh'),'Unknown partial acquisition route')
    if model_file is not None:
        require(Path(model_file).resolve()==(root/lock['model_file']).resolve(),'Partial route belongs to another model artifact')
        require(sha(model_file)==lock['model_sha256'],'Partial model artifact changed')
    require(lock['versions']=={n:m.__version__ for n,m in [('numpy',np),('scipy',scipy),('sklearn',sklearn),('joblib',joblib)]},'Partial numerical-library versions changed')
    require('freeze_partial_studies.py' in lock['source_sha256'],'Partial lock omits its prediction implementation')
    for name,expected in lock['source_sha256'].items():
        source=(root/name).resolve()
        require(source.suffix in ('.py','.json','.sha256') and source.name not in ('records.json','predictions.json'),'Only source/decision dependencies belong in the online partial source lock')
        require(sha(source)==expected,'Partial source changed: '+name)
        cached=sys.modules.get(source.stem)
        if source.suffix=='.py' and cached is not None and getattr(cached,'__file__',None):
            require(sha(cached.__file__)==expected,'Conflicting loaded partial module: '+name)
    # Data/selection archive hashes are provenance fields only; online inference
    # deliberately does not reopen those response or selection archives.
    return root,lock,route


def full_lock(config,model_file=None):
    path=Path(config['model_lock']).resolve();root=path.parent
    require(sha(path)==config['model_lock_sha256'],'Full model route lock changed')
    require(sha(path)==path.with_suffix('.sha256').read_text().strip(),'Full model route seal changed')
    lock=json.loads(path.read_text());key=config['model_key']
    require(lock.get('calibration_used') is False and lock.get('test_used') is False,'Full model used evaluation labels')
    require(lock['case_family']=='shell3d' and lock['reference_level']=='quadratic_reference','Unexpected frozen full-model family or target')
    require(key in lock['all_model_keys'] and key in lock['model_acquisition'],'Unknown frozen full-model route')
    require(all(lock['environment'][n]==m.__version__ for n,m in [('numpy',np),('scipy',scipy),('sklearn',sklearn),('joblib',joblib)]),'Full-model numerical-library versions changed')
    if model_file is not None:
        require(Path(model_file).resolve()==(root/lock['model_file']).resolve(),'Full route belongs to another model artifact')
        require(sha(model_file)==lock['model_sha256'],'Full model artifact changed')
    for name,expected in lock['source_sha256'].items():
        source=(root/name).resolve()
        require(source.suffix in ('.py','.json','.sha256') and source.name not in ('records.json','predictions.json'),'Online source lock cannot require raw response data')
        require(sha(source)==expected,'Full model source changed: '+name)
        cached=sys.modules.get(source.stem)
        if source.suffix=='.py' and cached is not None and getattr(cached,'__file__',None):
            require(sha(cached.__file__)==expected,'Conflicting loaded full-model module: '+name)
    return root,lock


def frozen_reference_hash(config):
    if 'case_root' in config and 'api' not in config:
        path=Path(config['case_root'])/'locked_model_selection.json'
        require(sha(path)==path.with_suffix('.sha256').read_text().strip(),'Primary route seal changed')
        return json.loads(path.read_text())['reference_decision_sha256']
    if config['api']=='locked_partial_route':return partial_lock(config)[1]['reference_decision_sha256']
    return full_lock(config)[1]['reference_decision_sha256']


def required_levels(config):
    if 'case_root' in config and 'api' not in config:
        path=Path(config['case_root'])/'locked_model_selection.json'
        require(sha(path)==path.with_suffix('.sha256').read_text().strip(),'Primary route seal changed')
        lock=json.loads(path.read_text());key=lock['primary_model'];pair=key.split('__')[0]
        require('pinti' not in key.lower(),'Batch-dependent graph cannot inherit the primary risk policy')
        return ['coarse','mid','fine'] if pair=='three_mesh' else list(PAIRS[pair])
    api=config['api']
    full=None
    if api!='locked_partial_route':_,full=full_lock(config)
    if api=='one_anchor_graph':
        require(config['anchor'] in ANCHORS,'Unknown one-anchor graph input')
        levels=[config['anchor']]
        require('pinti_' in config['model_key'],'One-anchor route requires a frozen Pinti model')
        require(levels==full['model_acquisition'][config['model_key']],'Graph anchor differs from frozen acquisition metadata')
        return levels
    if api=='locked_partial_route':
        _,_,route=partial_lock(config);pair=route['pair']
    else:
        require(api in ('full_two_mesh','full_three_mesh'),'Unknown frozen inference API; partial models require an explicit locked route')
        pair='three_mesh' if api=='full_three_mesh' else config['pair']
    levels=['coarse','mid','fine'] if pair=='three_mesh' else list(PAIRS[pair])
    if api=='locked_partial_route':
        require(levels==route['required_FE_levels'],'Partial input pair differs from frozen acquisition metadata')
    if full is not None:
        require('pinti_' not in config['model_key'],'Pinti models require their one-anchor graph route')
        require(levels==full['model_acquisition'][config['model_key']],'Model input pair differs from frozen acquisition metadata')
    return levels


def acquired_matrices(records,geometries,levels):
    ids=[g['id'] for g in geometries]
    require(len(ids)>0 and len(set(ids))==len(ids),'Unique query IDs required')
    by={}
    for r in records:
        level=canonical_level(r);key=(r['id'],level)
        require(r['id'] in ids and level in levels and key not in by and 'C' in r and r.get('rhs','basis')=='basis',
                'Unexpected, duplicate, partial or uncharged input operator')
        by[key]=r
    require(set(by)=={(gid,l) for gid in ids for l in levels},'Incomplete declared input acquisition')
    for g in geometries:
        for level in levels:
            require(all(by[g['id'],level].get(k)==v for k,v in g.items()),'Acquired operator geometry differs from query')
    matrices={level:np.asarray([by[gid,level]['C'] for gid in ids],float) for level in levels}
    for a in matrices.values():
        require(a.shape==(len(ids),6,6) and np.isfinite(a).all(),'Invalid shell operator dimensions or values')
        require(np.all(np.linalg.eigvalsh((a+a.swapaxes(-1,-2))/2)>0),'Input operators must be SPD')
    return matrices


def predict(model_file,records,geometries,config):
    require(config['family']=='shell3d','V3 is shell-only; preserve the frozen 2D adapter')
    require(all(g.get('split')=='selection' for g in geometries),'Timing uses the fixed selection geometries only')
    levels=required_levels(config);mat=acquired_matrices(records,geometries,levels)
    if config['api']=='locked_partial_route':source_root,_,_=partial_lock(config,model_file)
    else:source_root,_=full_lock(config,model_file)
    sys.path.insert(0,str(source_root))
    stored=joblib.load(model_file)
    model=stored[config['model_key']] if isinstance(stored,dict) else stored
    api=config['api'];ids=[g['id'] for g in geometries]
    metadata=dict(required_FE_levels=levels,reference_operator_read=False,actual_input_rhs_per_geometry=6*len(levels),
                  query_cohort_ids=ids,formulation_identity_preserved=True,raw_label_archives_opened=False)
    if api=='one_anchor_graph':
        anchor=config['anchor'];answer=model.predict(None,mat[anchor],None)
        metadata.update(batch_dependent=True,anchor_level=anchor,labeled_training_nodes=len(model.training_low_),
                        query_nodes=len(ids),graph_rebuilt_for_this_cohort=True,accuracy_cohort_equivalence_assumed=False)
        return dict(C=answer,metadata=metadata)
    x=geometry_features(geometries,'shell3d')
    if api=='locked_partial_route':
        root,lock,route=partial_lock(config,model_file)
        sys.path.insert(0,str(root));path=root/'freeze_partial_studies.py'
        spec=importlib.util.spec_from_file_location('timed_partial_finalizer',path)
        finalizer=importlib.util.module_from_spec(spec);spec.loader.exec_module(finalizer)
        answer=finalizer.predict_route(model,route,mat,x,ids)
        metadata.update(partial_route=route,partial_lock_sha256=sha(config['route_lock']),risk_policy='none',
                        reference_decision_sha256=lock['reference_decision_sha256'],
                        development_data_sha256=lock['development_data_sha256'],
                        production_training_reference_loads=lock['production_training_reference_loads'],
                        archived_benchmark_reference_loads=lock['archived_benchmark_reference_loads'],
                        campaign_three_rhs_budget_claim=False)
    elif api=='full_three_mesh':
        answer=model.predict(mat['coarse'],mat['mid'],mat['fine'],x)
    else:
        lo,hi=PAIRS[config['pair']]
        if isinstance(stored,dict):require(config['model_key'].split('__')[0]==config['pair'],'Full model key and acquisition pair differ')
        kw={'gram':np.eye(6)} if config.get('explicit_gram') else {}
        answer=model.predict(mat[lo],mat[hi],x,**kw)
    return dict(C=answer,metadata=metadata)
