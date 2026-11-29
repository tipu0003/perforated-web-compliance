from pathlib import Path
import json,numpy as np
from scipy.stats import qmc
import sys, time
root=Path(__file__).resolve().parent
src=(root/'generate_fem.py').read_text()
# Preserve original single-fidelity experiment; extend only the resolution dictionary.
old="{'coarse':(.22,4),'fine':(.105,9),'extra':(.0525,18)}"
new="{'vcoarse':(.32,3),'coarse':(.22,4),'mid':(.15,6),'fine':(.105,9),'extra':(.0525,18)}"
assert old in src
(root/'fem_multilevel.py').write_text(src.replace(old,new))
from fem_multilevel import execute
original=json.loads((root/'designs.json').read_text())
def fresh():
    r=[]
    for split,n,seed,lo,hi in [('confirm_ID',64,7001,.12,.31),('confirm_OOD',64,7002,.32,.39)]:
        x=qmc.LatinHypercube(5,seed=seed).random(n)
        for j,v in enumerate(x):
            L=5+5*v[0];cx=(.24+.52*v[1])*L;ry=lo+(hi-lo)*v[2];aspect=.75+.65*v[3];cy=(2*v[4]-1)*min(.09,.475-ry)
            r.append(dict(id=f'{split}_{j:03d}',split=split,L=float(L),cx=float(cx),ry=float(ry),rx=float(ry*aspect),cy=float(cy)))
    return r
gs=fresh()
(root/'confirm_designs.json').write_text(json.dumps(gs,indent=2))
if sys.argv[1]=='develop':
    execute([(g,l) for g in original for l in ['vcoarse','mid']],'mf_develop',8)
elif sys.argv[1]=='confirm':
    execute([(g,l) for g in gs for l in ['vcoarse','coarse','mid','fine']],'mf_confirm',8)
elif sys.argv[1]=='extra':
    sel=[g for g in gs if int(g['id'][-3:]) in [0,5,10,15,20,25,30,35,40,45,50,55,60]]
    execute([(g,'extra') for g in sel],'mf_extra',6)
