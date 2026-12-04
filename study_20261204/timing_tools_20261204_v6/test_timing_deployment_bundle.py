import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import audit_complete_timing_evidence as audit
import prepare_shell_timing_manifest as recipe

class DeploymentTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);w=self.root/'job/worker_00';w.mkdir(parents=True)
        write=lambda p,obj:p.write_text(json.dumps(obj))
        inp=w/'g_p1_mid.inp';inp.write_text('SOLVE\n'*3)
        record=dict(id='g',level='mid',tag='g_p1_mid',input_sha256=audit.engine.sha(inp),rhs='basis',formulation='p1',C=np.eye(3).tolist())
        write(w/'manifest.json',[record]);write(w/'records.json',[record]);write(w/'status.json',dict(success=True,passed=True,warning_counts=[0]))
        np.savetxt(w/'g_p1_mid.txt',np.eye(3).T.ravel());(w/'batch.out').write_text('NUMBER OF ERROR MESSAGES ENCOUNTERED=0\nNUMBER OF WARNING MESSAGES ENCOUNTERED=0\nRUN COMPLETED')
        write(self.root/'job/records.json',[record]);spec=dict(formulation='p1',rhs='basis',levels=['mid'],actual_rhs_per_geometry=3)
        job=dict(index=0,mode='single',repetition=1,workflow='midonly',geometry_ids=['g'],acquisition=spec,workers=1,levels=['mid'])
        plan=dict(schema='complete-plane-q8-workflow-timing-v1',family='2d',jobs=[job],models=[dict(name='model',workflow='midonly')],projection=None)
        write(self.root/'benchmark_plan.json',plan)
        row=dict(job,status='complete',directory='job',fem_workflow_wall_seconds=5.,inference={'model':dict(complete_inference_wall_seconds=2.,sequential_complete_method_seconds=7.)})
        write(self.root/'summary.json',dict(status='complete',plan_sha256=audit.engine.sha(self.root/'benchmark_plan.json'),jobs=[row]))
        write(self.root/'job/model_predictions.json',dict(ids=['g'],C=[np.eye(3).tolist()],nonpositive_operator_count=0,nonsymmetric_operator_count=0))
    def tearDown(self):self.temp.cleanup()
    def run_audit(self):
        with patch.object(audit.engine,'verify_frozen_sources'):return audit.audit(self.root)
    def test_fixed_recipe_is_complete_unique_and_outcome_free(self):
        self.assertEqual((len(recipe.FULL_KEYS),len(recipe.PARTIAL_KEYS)),(17,16))
        self.assertEqual(len(set(recipe.FULL_KEYS+recipe.PARTIAL_KEYS)),33)
        self.assertTrue(all('quadratic_coarse_mid' in k for k in recipe.PARTIAL_KEYS))
    def test_complete_cost_and_actual_rhs(self):
        r=self.run_audit();self.assertEqual((r['status'],r['operators'],r['actual_rhs']),('PASS',1,3))
    def test_late_literal_warning_requires_review(self):
        p=self.root/'job/worker_00/batch.out';p.write_text(p.read_text()+'\n*** WARNING ***\nLate performance advisory')
        self.assertEqual(self.run_audit()['status'],'REVIEW_REQUIRED_LITERAL_WARNINGS')
    def test_raw_response_tamper_fails(self):
        np.savetxt(self.root/'job/worker_00/g_p1_mid.txt',2*np.eye(3).T.ravel())
        with self.assertRaisesRegex(ValueError,'raw output'):self.run_audit()
    def test_input_tamper_fails(self):
        p=self.root/'job/worker_00/g_p1_mid.inp';p.write_text(p.read_text()+'SOLVE\n')
        with self.assertRaisesRegex(ValueError,'input changed'):self.run_audit()
    def test_partial_acquisition_charge_fails(self):
        p=self.root/'summary.json';d=json.loads(p.read_text());d['jobs'][0]['inference']['model']['sequential_complete_method_seconds']=3.;p.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,'full measured acquisition'):self.run_audit()
    def test_failed_summary_cannot_be_reported(self):
        p=self.root/'summary.json';d=json.loads(p.read_text());d['status']='failed';p.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,'incomplete or failed'):self.run_audit()
if __name__=='__main__':unittest.main()
