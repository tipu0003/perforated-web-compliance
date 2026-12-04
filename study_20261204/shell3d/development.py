"""Frozen shell design ledger and labelled development generation only."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
import json,hashlib,sys
from pathlib import Path
import numpy as np
from scipy.stats import qmc
import run_shell as fe
ROOT=Path(__file__).resolve().parent
SPLITS=[('train',256,61204101,.12,.32),('selection',64,61204102,.12,.32),('calibration',100,61204103,.12,.32),('test_ID',128,61204104,.12,.32),('test_OOD',64,61204105,.34,.39)]
def ledger():
    rows=[]
    for split,n,seed,lo,hi in SPLITS:
        draws=qmc.LatinHypercube(8,seed=seed).random(n) if split in ['train','selection'] else np.random.default_rng(seed).uniform(size=(n,8))
        for j,v in enumerate(draws):
            L=5+4*v[0];ry=lo+(hi-lo)*v[2]
            rows.append(dict(id=f'shell_{split}_{j:04d}',split=split,L=float(L),cx=float((.3+.35*v[1])*L),ry=float(ry),rx=float(ry*(.8+.55*v[3])),cy=float((2*v[4]-1)*min(.07,.46-ry)),B=float(.24+.21*v[5]),tw=float(.008+.008*v[6]),tf=float(.014+.010*v[7]),hole=True,eccentric=True))
    return rows
def freeze():
    obj=dict(version=2,protocol='Four independent ANSYS meshes; 6 work-conjugate FY/FZ ports; no calibration or test labels during development. Training/selection retain LHS; calibration and both tests use independent uniform draws. Version 2 changed only unsolved calibration/test coordinates before any labels, to support IID calibration assumptions. Original designs_locked.json preserves the version-1 ledger.',splits=SPLITS,features=['L','cx/L','ry','rx/ry','cy','B','tw','tf'],designs=ledger())
    text=json.dumps(obj,indent=2)+'\n';fn=ROOT/'designs_locked_v2.json'
    if fn.exists():
        assert fn.read_text()==text,'Frozen design ledger differs'
    else:fn.write_text(text)
    digest=hashlib.sha256(text.encode()).hexdigest();(ROOT/'designs_locked_v2.sha256').write_text(digest+'  designs_locked_v2.json\n')
    print('FROZEN',digest,len(obj['designs']),flush=True)
    return obj['designs']
if __name__=='__main__':
    rows=freeze()
    if len(sys.argv)>1 and sys.argv[1]=='development':
        selected=[r for r in rows if r['split'] in ['train','selection']]
        fe.execute([(g,lev) for g in selected for lev in ['coarse','mid','fine','extra']],'development',workers=4,keep=False)
