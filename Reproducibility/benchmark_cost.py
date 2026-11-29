from pathlib import Path
import json,time
from fem_multilevel import execute
root=Path(__file__).resolve().parent
gs=json.loads((root/'confirm_designs.json').read_text())
gs=[g for g in gs if int(g['id'][-3:])%2==0]
assert len(gs)==64
results=[]
# Matched batches with identical design set and eight two-thread worker processes.
# Timing includes geometry/mesh generation, solver launches, all three load cases and result parsing.
for name,levels in [('fine_only',['fine']),('coarse_plus_mid',['coarse','mid'])]:
    start=time.perf_counter()
    rows=execute([(g,l) for g in gs for l in levels],'benchmark_'+name,8)
    elapsed=time.perf_counter()-start
    results.append(dict(workflow=name,geometries=len(gs),models=len(rows),elapsed_s=elapsed,wall_s_per_geometry=elapsed/len(gs),workers=8,solver_threads=2))
    assert len(rows)==len(gs)*len(levels)
(root/'MF_ML'/'benchmark_timing.json').write_text(json.dumps(results,indent=2))
print('BENCHMARK',results,flush=True)
