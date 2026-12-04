from pathlib import Path
import json, subprocess, sys, time
root=Path(__file__).resolve().parent
deadline=time.monotonic()+7200
while not (root/'development'/'records.json').exists():
    if time.monotonic()>deadline:raise TimeoutError('Development campaign did not complete')
    time.sleep(10)
for folder in sorted((root/'development').glob('worker_*')):
    s=json.loads((folder/'worker_status.json').read_text())
    assert s['exit']==0 and s['requested']==s['successful'] and s['errors'] and not any(map(int,s['errors'])),s
    assert 'RUN COMPLETED' in (folder/'batch.out').read_text(errors='replace'),folder
print('Development solver evidence verified; generating independent calibration labels without examining them.',flush=True)
with (root/'calibration_execution.log').open('w') as log:
    p=subprocess.run([sys.executable,'-u','continuum_campaign.py','calibration','--workers','4'],cwd=root,stdout=log,stderr=subprocess.STDOUT)
if p.returncode:raise RuntimeError(('Calibration generation failed',p.returncode))
print('Calibration labels generated; remain unused until the model and score are frozen.',flush=True)
