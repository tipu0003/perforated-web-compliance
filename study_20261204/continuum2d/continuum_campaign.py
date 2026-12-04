import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
from pathlib import Path
import json, time, argparse, hashlib
import numpy as np
from scipy.stats import qmc
import continuum_fem as fem

ROOT=Path(__file__).resolve().parent
fem.root=ROOT
SPLITS=[('fit',256,120401,.12,.32),('selection',64,120402,.12,.32),('calibration',100,120403,.12,.32),('test_ID',128,120404,.12,.32),('test_shift',64,120405,.34,.40)]
LEVELS=['coarse','mid','fine','extra','refined_reference']

def verify_model_lock(selected):
    path=ROOT/'locked_model_selection.json'
    if not path.exists():raise RuntimeError('Final model selection must be locked before test labels are generated')
    lock=json.loads(path.read_text())
    if lock.get('case_family')!='continuum2d' or lock.get('reference_level')!='refined_reference':
        raise RuntimeError('Wrong model family or numerical reference in lock')
    if lock.get('test_used') is not False or lock.get('calibration_used') is not False:
        raise RuntimeError('Model selection used evaluation labels')
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    if digest(ROOT/lock['model_file'])!=lock['model_sha256']:
        raise RuntimeError('Locked model hash mismatch')
    for name,sha in lock['source_sha256'].items():
        if digest(ROOT/name)!=sha:raise RuntimeError('Locked model source changed: '+name)
    if digest(ROOT/'development'/'records.json')!=lock['development_data_sha256']:
        raise RuntimeError('Development data changed after selection')
    if {g['id'] for g in selected}&set(lock['refit_ids']):
        raise RuntimeError('Test and development identity overlap')
    return digest(path)

def designs():
    rows=[]
    for split,n,seed,lo,hi in SPLITS:
        samples=(qmc.LatinHypercube(5,seed=seed).random(n) if split in ['fit','selection'] else np.random.default_rng(seed).uniform(size=(n,5)))
        for i,v in enumerate(samples):
            L=5+5*v[0];ry=lo+(hi-lo)*v[2]
            rows.append(dict(id=f'dec04_{split}_{i:03d}',split=split,L=float(L),cx=float((.24+.52*v[1])*L),ry=float(ry),rx=float(ry*(.75+.65*v[3])),cy=float((2*v[4]-1)*min(.09,.475-ry))))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['development','calibration','test','reference_audit']);p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    gs=designs();encoded=json.dumps(gs,sort_keys=True,indent=2)
    path=ROOT/'campaign_designs_v2.json'
    if path.exists():assert path.read_text()==encoded
    else:path.write_text(encoded)
    (ROOT/'campaign_designs_v2.sha256').write_text(hashlib.sha256(encoded.encode()).hexdigest())
    if args.stage=='development':selected=[g for g in gs if g['split'] in ['fit','selection']]
    elif args.stage=='calibration':selected=[g for g in gs if g['split']=='calibration']
    else:
        selected=[g for g in gs if g['split'] in ['test_ID','test_shift']]
        verify_model_lock(selected)
    levels=LEVELS
    if args.stage=='reference_audit':
        selected=[g for g in selected if int(g['id'].split('_')[-1])%8==0]
        levels=['ultra_reference']
    start=time.perf_counter();rows=fem.execute([(g,l) for g in selected for l in levels],args.stage,workers=args.workers)
    if len(rows)!=len(selected)*len(levels):raise RuntimeError('Incomplete ANSYS campaign')
    summary=dict(stage=args.stage,geometries=len(selected),operators=len(rows),basis_solves=3*len(rows),elapsed_seconds=time.perf_counter()-start,design_sha256=hashlib.sha256(encoded.encode()).hexdigest())
    (ROOT/(args.stage+'_summary.json')).write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
