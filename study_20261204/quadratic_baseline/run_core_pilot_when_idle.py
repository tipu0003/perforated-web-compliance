from pathlib import Path
import sys,time,subprocess,json
import quadratic_campaign_v2 as q
root=Path(__file__).resolve().parent
ready=root.parent/'shell3d'/'calibration_generation_validation.json'
last=None
while True:
 state=q.audit.process_groups(project=root.parent)
 status=(ready.exists(),state['group_count'],tuple(state['issues']))
 if status!=last:print('WAIT_IDLE',json.dumps({'validated_development_and_calibration':status[0],'solver_groups':status[1],'issues':state['issues']}),flush=True);last=status
 if ready.exists() and not state['groups'] and not state['issues']:break
 time.sleep(20)
(root/'core_pilot_running.flag').write_text('Root-authorized fixed core-count and throughput pilot; reserve workstation until complete.\n')
cmd=[sys.executable,'-u',str(root/'q8_core_pilot.py'),'--run','--watch','--no-ml-jobs-confirmed','--plan',str(root/'q8_core_pilot_plan.json'),'--dest',str(root/'q8_core_pilot_results')]
result=subprocess.run(cmd,cwd=root)
(root/'core_pilot_finished.json').write_text(json.dumps({'returncode':result.returncode,'command':cmd},indent=2))
if result.returncode:raise RuntimeError('Pilot failed; preserve outputs and inspect failure.json')
(root/'core_pilot_complete.flag').write_text('Fixed pilot completed; full campaign requires review of recommendation.json.\n')
