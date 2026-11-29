from pathlib import Path
import json,time
from fem_multilevel import execute
root=Path(__file__).resolve().parent
gs=[g for g in json.loads((root/'confirm_designs.json').read_text()) if int(g['id'][-3:])%2==0]
start=time.perf_counter()
r=execute([(g,l) for g in gs for l in ['vcoarse','coarse']],'benchmark_vcoarse_plus_coarse',8)
elapsed=time.perf_counter()-start
assert len(r)==128
p=root/'MF_ML'/'benchmark_timing.json';a=json.loads(p.read_text())
a=[x for x in a if x['workflow']!='vcoarse_plus_coarse']
a.append(dict(workflow='vcoarse_plus_coarse',geometries=len(gs),models=len(r),elapsed_s=elapsed,wall_s_per_geometry=elapsed/len(gs),workers=8,solver_threads=2))
p.write_text(json.dumps(a,indent=2));print(a,flush=True)
