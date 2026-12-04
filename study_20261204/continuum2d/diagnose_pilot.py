import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,numpy as np
from pathlib import Path
from select_2d_models import oracle_diagnostics
r=json.loads(Path('pilot/records.json').read_text());g={}
for x in r:g.setdefault(x['id'],{})[x['level']]=x
ids=sorted(g);m={l:np.array([g[i][l]['C'] for i in ids]) for l in ['coarse','mid','fine','extra','refined_reference']}
a=oracle_diagnostics(m,np.empty((len(ids),0)),np.arange(len(ids)))
z={p:{k:float(np.median([q[k] for q in a if q['pair']==p])) for k in ['relative_noncommuting_log_floor','relative_polynomial_log_floor','oracle_projection_energy_error']} for p in ['coarse_mid','mid_fine']}
Path('pilot_oracle_expressivity.json').write_text(json.dumps(z,indent=2));print(json.dumps(z,indent=2))
