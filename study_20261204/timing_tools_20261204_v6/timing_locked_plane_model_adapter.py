"""Hash-bound inference for the already frozen three-port plane study.

Reads only its model lock, named source files, trusted model artifact and fresh
acquisition records. No fitting, raw label archive or model-selection replay.
"""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import scipy,sklearn,joblib
import timing_locked_model_adapter as base

PAIRS={'coarse_mid':['coarse','mid'],'mid_fine':['mid','fine']}
EXPECTED_PRIMARY_LOCK='458a37a35ee676419709c509cb8fefca90622b62209767e8fcc343cc3eb3597d'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def require(ok,message):
    if not ok:raise ValueError(message)
def verify_config(config,production=True):
    require(config.get('family')=='2d','Only the plane study is permitted')
    path=Path(config['model_lock']).resolve();require(sha(path)==config['model_lock_sha256'],'Frozen plane model lock changed')
    if production:require(sha(path)==EXPECTED_PRIMARY_LOCK,'This timing recipe requires the original frozen plane lock')
    require(path.with_suffix('.sha256').read_text().strip()==sha(path),'Frozen plane lock sidecar changed')
    lock=json.loads(path.read_text());require(lock['case_family']=='continuum2d' and lock['reference_level']=='refined_reference','Wrong frozen plane study/reference')
    require(lock['calibration_used'] is False and lock['test_used'] is False,'Invalid original data roles')
    key=config['model_key'];require(key in lock['all_model_keys'],'Model is absent from the original freeze')
    pair=key.split('__')[0]
    if pair=='three_mesh':
        levels=['coarse','mid','fine'];require(config['api']=='full_three_mesh','Wrong three-mesh API')
    else:
        require(pair in PAIRS and config['api']=='full_two_mesh' and config.get('pair')==pair,'Wrong two-mesh acquisition route')
        levels=PAIRS[pair]
    require(config.get('explicit_gram',False)==('gram_equivariant' in key),'Gram convention differs from the frozen model')
    for name,h in lock['source_sha256'].items():require(sha(path.parent/name)==h,'Frozen plane inference source changed: '+name)
    for name,mod in [('numpy',np),('scipy',scipy),('sklearn',sklearn),('joblib',joblib)]:
        require(mod.__version__==lock['environment'][name],'Numerical library version differs from the frozen model: '+name)
    return path,lock,levels

def required_levels(config):return verify_config(config)[2]

def predict(model_file,records,geometries,config):
    path,lock,levels=verify_config(config);model_file=Path(model_file).resolve()
    require(model_file==path.parent/lock['model_file'] and sha(model_file)==lock['model_sha256'],'Wrong frozen plane model artifact')
    ids=[g['id'] for g in geometries];require(len(set(ids))==len(ids) and set(ids)<=set(lock['selection_ids']),'Only declared selection geometries may be timed')
    require(all(g.get('split')=='selection' for g in geometries),'Non-selection timing geometry')
    by={}
    for r in records:
        key=(r['id'],r['level']);require(key not in by and r['id'] in ids,'Duplicate or unexpected acquired operator')
        require(r.get('formulation')=='p1' and r.get('rhs')=='basis' and r['level'] in levels,'Uncharged, quadratic or reference input supplied to plane model')
        C=np.asarray(r['C']);require(C.shape==(3,3) and np.isfinite(C).all(),'Invalid acquired plane operator')
        by[key]=C
    require(set(by)=={(gid,level) for gid in ids for level in levels},'Acquired input levels do not match the charged workflow')
    # Fresh worker imports must resolve the original hash-verified model modules.
    for name,h in lock['source_sha256'].items():
        module=sys.modules.get(Path(name).stem)
        if module is not None and getattr(module,'__file__',None):require(sha(module.__file__)==h,'A different inference module is already loaded')
    sys.path.insert(0,str(path.parent))
    models=joblib.load(model_file);model=models[config['model_key']]
    matrices=lambda level:np.asarray([by[gid,level] for gid in ids]);x=base.geometry_features(geometries,'2d')
    if len(levels)==3:prediction=model.predict(*(matrices(l) for l in levels),x)
    else:
        kw={'gram':np.eye(3)} if config['explicit_gram'] else {}
        prediction=model.predict(matrices(levels[0]),matrices(levels[1]),x,**kw)
    return dict(C=prediction,metadata=dict(model_key=config['model_key'],required_FE_levels=levels,
        actual_input_rhs_per_geometry=3*len(levels),raw_label_archives_opened=False,model_refit=False,
        model_lock_sha256=sha(path),field_reconstruction_claim=False))
