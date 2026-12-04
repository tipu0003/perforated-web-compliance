"""Synthetic artifact/guard checks only; no FE or model experiment is run."""
from pathlib import Path
import tempfile,json,hashlib
import numpy as np
from merge_q8_records import merge,verify_merged,validate_records,verify_workers,seal_new,digest

def write(p,obj):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2)+'\n')
def run():
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp);root=base/'shell3d';folder=root/'development';qroot=base/'quadratic_baseline';qdir=qroot/'q8_development'
        folder.mkdir(parents=True);qdir.mkdir(parents=True);audit=qroot/'audit_reference';audit.mkdir()
        (base/'fe_source.py').write_text('immutable FE source fixture\n')
        designs=[];p1=[];q8=[]
        for i in range(320):
            g=dict(id=f'g{i:03}',split='train' if i<256 else 'selection',L=5+i/1000,cx=3.,ry=.2,rx=.25,cy=.03,B=.3,tw=.012,tf=.018,hole=True,eccentric=True)
            designs.append(g)
            for j,lev in enumerate(['coarse','mid','fine','extra']):p1.append(dict(**g,level=lev,C=((1+.01*j)*np.eye(6)).tolist()))
            for j,lev in enumerate(['quadratic_coarse','quadratic_mid','quadratic_reference']):q8.append(dict(**g,level=lev,C=((1+.02*j)*np.eye(6)).tolist(),element='SHELL281',source_file='worker_00/model.inp',input_sha256=hashlib.sha256(b'synthetic APDL\n').hexdigest()))
        write(root/'designs_locked_v2.json',dict(designs=designs));write(folder/'records.json',p1)
        for name in ['plan.json','records.json','summary.json','audit_report.json']:write(audit/name,{'fixture':name})
        source={'fe_source.py':digest(base/'fe_source.py')}
        decision=dict(case_family='shell3d',reference_level='quadratic_reference',model_selection_started=False,test_labels_used=False,
            threshold_pct=.025,audit_results=[{'fine_to_extra_worst_energy_pct':.01}]*6,ledger_sha256=digest(root/'designs_locked_v2.json'),
            source_sha256=source,audit_path='quadratic_baseline/audit_reference',audit_hashes={n:digest(audit/n) for n in ['plan.json','records.json','summary.json','audit_report.json']})
        seal_new(qroot/'target_decision.json',decision)
        for dest,n in [(folder,1280),(qdir,960)]:
            w=dest/'worker_00';w.mkdir()
            write(w/'status.json',dict(solver_ok=True,returncode=0,requested=n,successful=n,errors=['0'],warnings=['0'],literal_error_markers=0,failed=[]))
            (w/'batch.out').write_text('NUMBER OF ERROR MESSAGES ENCOUNTERED= 0\nRUN COMPLETED\n')
            (w/'model.inp').write_text('synthetic APDL\n')
        seal_new(qdir/'records.json',q8)
        seal_new(qdir/'execution_plan.json',dict(family='shell3d',stage='development',reference_decision_sha256=digest(qroot/'target_decision.json'),source_sha256=source))
        seal_new(qdir/'summary.json',dict(record_sha256=digest(qdir/'records.json')));(qdir/'complete.flag').write_text('complete')
        old=digest(folder/'records.json');out=merge(root,'development',qdir)
        assert out['operator_count']==2240 and digest(folder/'records_p1.json')==old
        assert len(json.loads((folder/'records.json').read_text()))==2240
        assert verify_merged(root,'development')['geometry_count']==320
        import select_2d_models as selection
        ids,splits,features,matrices=selection.load_records(folder/'records.json')
        assert len(ids)==320 and sum(splits=='fit')==256 and sum(splits=='selection')==64
        assert features.shape==(320,8) and selection.REFERENCE_LEVEL=='quadratic_reference'
        assert set(matrices)=={'coarse','mid','fine','extra','quadratic_coarse','quadratic_mid','quadratic_reference'}
        from port_transfer_experiment import load_development
        _,_,_,partial_matrices=load_development(folder/'records.json')
        assert np.array_equal(partial_matrices['quadratic_reference'],matrices['quadratic_reference'])
        try:merge(root,'development',qdir)
        except RuntimeError:pass
        else:raise AssertionError('Repeated promotion was not rejected')
        (qdir/'records.json').write_text('[]')
        try:verify_merged(root,'development')
        except RuntimeError:pass
        else:raise AssertionError('Raw-source mutation was not detected')
        try:validate_records(p1+[p1[0]],{'coarse','mid','fine','extra'},'development',{g['id']:g for g in designs})
        except RuntimeError:pass
        else:raise AssertionError('Duplicate operator was not rejected')
        (folder/'worker_00'/'batch.out').write_text('NUMBER OF ERROR MESSAGES ENCOUNTERED= 0\n*** ERROR ***\nRUN COMPLETED\n')
        try:verify_workers(folder)
        except RuntimeError:pass
        else:raise AssertionError('Literal late error was not rejected')
    return {'status':'PASS','scope':'synthetic artifact guards; no FE calculations or research model fitting',
        'checks':['2240 operators assembled','original P1 bytes preserved','source mutation rejected','repeat merge rejected','duplicate record rejected','late literal ANSYS error rejected']}
if __name__=='__main__':print(json.dumps(run(),indent=2))
