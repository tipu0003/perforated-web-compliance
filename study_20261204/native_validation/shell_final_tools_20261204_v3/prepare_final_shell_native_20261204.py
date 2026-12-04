"""Prepare the locked eight-case native confirmation; never launch a solver."""
from pathlib import Path
import hashlib,json,subprocess,sys
import numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def write(p,v):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False)

def main():
    root=Path(sys.argv[1]).resolve();tools=Path(__file__).resolve().parent
    shell=root/'shell3d';native=root/'native_validation';dest=native/'shell_final_v3';basis=native/'shell_final_basis_v3'
    fixed=tools/'native_validation_selection_locked.json';selection=read(fixed)
    expected={shell/'run_shell.py':'efdd84d941975a75de6fc46e9b97f68eeb488d0ee2602f7a2d4dc8018a97cfba',
      root/'quadratic_baseline/quadratic_baseline.py':'3697b6dfa03e5ff29c01e00487caa50c8f3e2d7addd9d6bff3cfb5ddde05df17',
      tools/'quadratic_shell_native_adapter.py':'ad3140ce1ec6f41a219839cdf2567d48d88c1bab337c6021fd4c24c43e997adc',
      tools/'verify_shell_mixed_and_native_v3.py':'f45321e91b3ec5a2b08c34ca494f45e4bb9bdd3da6fa5713303f817cf8943cdc',
      fixed:'590dfc67a2513426e1bf645fbf9dd431247d87e8ac697245b0988d1398ce0f08'}
    for p,h in expected.items():require(sha(p)==h,'Frozen source changed: '+str(p))
    review=read(shell/'independent_confirmation_review.json');require(review['complete_without_mismatch'] and not review['issues'],'Independent confirmation review has not passed')
    require(not dest.exists() and not basis.exists(),'Preserve existing native preparation')
    q8=root/'quadratic_baseline/q8_test';extra=root/'quadratic_baseline/q8_reference_audit'
    require((q8/'complete.flag').exists() and (extra/'confirmation_complete.flag').exists(),'Accepted completion flags missing')
    summary=read(q8/'summary.json');audit=read(extra/'confirmation_validation.json')
    require(summary['operators']==576 and audit['operator_count']==24 and audit['status']=='accepted','Unexpected campaign membership/status')
    require(sha(q8/'records.json')==summary['record_sha256']=='4c805468e2931bd8b9b881e7d4e32eafc4459c10aec6c14feee7ecb6cc83f3f9','Q8 records changed')
    require(sha(extra/'records.json')==audit['records_sha256']=='406e2e31cf65ca0f8c635eee0112d5e84e7c5c5e6b14bd8e25f0ec756c6add0b','Extra records changed')
    require(sha(extra/'confirmation_validation.json')==(extra/'confirmation_validation.json.sha256').read_text().strip(),'Audit seal mismatch')
    for w in summary['worker_status']:
        require(w['solver_ok'] and w['run_completed'] and not w['failed'] and all(int(x)==0 for x in w['errors']+w['warnings']),'Unaccepted Q8 worker')
    for rel,h in audit['evidence_sha256'].items():require(sha(extra/rel)==h,'Changed audit solver evidence')
    records=read(q8/'records.json')+read(extra/'records.json');keys=[(r['id'],r['level']) for r in records]
    require(len(keys)==len(set(keys)),'Duplicate source operator')
    lookup=dict(zip(keys,records));selected=[]
    levels={'quadratic_reference':'fine','quadratic_audit_reference':'extra'}
    for geom in selection['shell']['geometries']:
        for level,mesh in levels.items():
            r=lookup[(geom['id'],level)];C=np.asarray(r['C'])
            require(all(r[k]==v for k,v in geom.items()),'Fixed geometry differs')
            require(r['element']=='SHELL281' and r['mesh_level']==mesh and r['nports']==6,'Incorrect formulation/mesh')
            require(C.shape==(6,6) and np.isfinite(C).all() and np.allclose(C,C.T,rtol=1e-12,atol=1e-12) and np.linalg.eigvalsh(C)[0]>0,'Invalid operator')
            selected.append(r)
    require(len(selected)==8,'Eight exact basis records required');basis.mkdir()
    write(basis/'records.json',selected)
    sourcefiles=[q8/'records.json',q8/'summary.json',extra/'records.json',extra/'confirmation_validation.json',shell/'independent_confirmation_review.json',fixed]
    write(basis/'source_manifest.json',{'source_sha256':{str(p):sha(p) for p in sourcefiles},'record_sha256':sha(basis/'records.json'),'keys':[(r['id'],r['level']) for r in selected],'record_values_changed':False,'selection_by_results':False})
    common=['--root',str(shell),'--formulation','shell281','--quadratic-module',str(root/'quadratic_baseline/quadratic_baseline.py'),'--records',str(basis/'records.json'),'--ids',','.join(selection['shell']['ids']),'--levels',','.join(levels),'--mesh-level-map',','.join(k+':'+v for k,v in levels.items()),'--plot-levels','quadratic_reference','--plot-loads','1','--deformation-scale','300','--gfile','2400','--workers','1','--np','2','--output',str(dest)]
    command=[sys.executable,str(tools/'verify_shell_mixed_and_native_v3.py')]
    proc=subprocess.run(command+['prepare']+common,capture_output=True,text=True)
    write(tools/'preparation_receipt.json',{'command':command+['prepare']+common,'returncode':proc.returncode,'stdout':proc.stdout,'stderr':proc.stderr,'solver_launches':0})
    require(proc.returncode==0,'Native preparation failed: '+proc.stderr)
    write(tools/'solve_command.json',command+['solve']+common)
    write(tools/'source_guard.json',{str(p):sha(p) for p in expected})
    print(proc.stdout)

if __name__=='__main__':main()
