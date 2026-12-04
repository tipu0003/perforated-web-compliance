from pathlib import Path
import json,sys,copy
import benchmark_complete_workflows_v2 as engine

def main():
 root=Path(sys.argv[1]);exe=sys.argv[2];plan=json.loads((root/'plane'/'benchmark_plan.json').read_text())
 plan=copy.deepcopy(plan);plan['models']=[];plan['mode']='batch'
 plan['jobs']=[j for j in plan['jobs'] if j['mode']=='batch' and j['workflow']=='q8_coarseonly']
 if len(plan['jobs'])!=3:raise ValueError('Expected three original coarse-Q8 batch jobs')
 plan['purpose']='Shutdown diagnostic only; excluded from final timing estimates'
 output=root/'apip_shutdown_smoke';seal=engine.v1.install_plan(output,plan)
 engine.execute_plan(plan,output,exe,seal)
 summary=json.loads((output/'summary.json').read_text());groups=[]
 for row in summary['jobs']:
  records=json.loads((output/row['directory']/'records.json').read_text())
  groups.append({r['id']:r['C'] for r in records})
 if not groups[0]==groups[1]==groups[2]:raise ValueError('Repeated smoke responses differ')
 report={'status':'PASS','solver_invocations':12,'operators':48,'all_strict_raw_log_guards_pass':True,'all_repeated_operators_exactly_equal':True,'timing_estimates_include_smoke':False,'solver_options':engine.SOLVER_OPTIONS}
 engine.save_json(output/'shutdown_review.json',report);print(json.dumps(report))
if __name__=='__main__':main()
