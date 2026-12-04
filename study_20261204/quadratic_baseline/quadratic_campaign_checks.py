"""Solver-free checks of admission accounting and frozen task counts."""
import json,sys,types
from pathlib import Path
import quadratic_campaign as q
class FakeProc:
    def __init__(self,pid,ppid,name,cwd,cores):
        self.info=dict(pid=pid,ppid=ppid,name=name,cmdline=['solver','-np',str(cores)])
        self.pid=pid;self._cwd=cwd
    def cwd(self):return self._cwd
class Gone(Exception):pass
def main():
    root=q.BASE.resolve()
    ps=[FakeProc(10,1,'ANSYS241.exe',str(root/'x'),2),FakeProc(11,10,'ANSYS.exe',str(root/'x'),2),
        FakeProc(20,1,'ANSYS.exe',str(root/'y'),1),FakeProc(30,1,'ansyscl.exe','/outside',2)]
    saved=sys.modules.get('psutil');sys.modules['psutil']=types.SimpleNamespace(process_iter=lambda *a:ps,NoSuchProcess=Gone)
    out={}
    try:
        r=q.process_groups();assert r['group_count']==2 and r['total_cores']==3 and not r['issues']
        out['wrapper_child_deduplicated']=True;out['licensing_daemon_excluded']=True
        ps.append(FakeProc(40,1,'ANSYS241.exe','/outside',2));assert q.process_groups()['issues'];ps.pop()
        out['foreign_project_blocks']=True
        ps[1].info['cmdline']=['solver','-np','1'];assert q.process_groups()['issues']
        out['wrapper_child_core_mismatch_blocks']=True
        ps[1].info['cmdline']=['solver'];assert q.process_groups()['issues']
        out['unknown_core_count_blocks']=True
    finally:
        if saved is None:sys.modules.pop('psutil',None)
        else:sys.modules['psutil']=saved
    out['dataset_counts']={}
    for stage,n in [('development',320),('calibration',100),('test',192)]:
        plan=q.dataset_plan(stage,['coarse','mid','fine']);assert len(plan['tasks'])==n*3
        out['dataset_counts'][stage]=dict(geometries=n,operators=n*3,basis_solves=plan['required_solves'])
    plan=json.loads((q.ROOT/'quadratic_audit_plan.json').read_text())
    assert len(plan['tasks'])==18 and sum(not t['reuse_pilot'] for t in plan['tasks'])==14
    out['audit']=dict(total=18,new=14,reused=4,min_jacobian=min(t['metadata']['minjac'] for t in plan['tasks']))
    (q.ROOT/'quadratic_campaign_checks.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
