"""Small protocol and dimension-transfer tests, without research FE labels."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
import contextlib
import io
import numpy as np
from port_transfer_experiment import projections, project, load_development, model_for
from equivariant_models import GlobalScalarCorrection, relative_energy_error
import port_transfer_experiment as experiment


class PartialPortProtocolTests(unittest.TestCase):
    def setUp(self):
        self.ids=np.array(['train_002','train_001','selection_003'])
        rng=np.random.default_rng(218)
        a=rng.normal(size=(3,6,6))
        self.h=a@a.swapaxes(-1,-2)+np.eye(6)

    def test_one_projection_is_orthonormal_and_order_independent(self):
        for strategy in ['vertical_three','random_three']:
            p=projections(self.ids,strategy)
            self.assertEqual(p.shape,(3,6,3))
            np.testing.assert_allclose(p.swapaxes(-1,-2)@p,np.broadcast_to(np.eye(3),(3,3,3)),atol=1e-14)
            np.testing.assert_array_equal(p[::-1],projections(self.ids[::-1],strategy))
        np.testing.assert_array_equal(projections(self.ids,'vertical_three')[0],np.eye(6)[:,:3])

    def test_projected_energy_matches_three_mixed_loads(self):
        p=projections(self.ids,'random_three');q=np.array([.4,-1.7,.8])
        target=project({'extra':self.h},p)['extra']
        left=np.einsum('i,nij,j->n',q,target,q)
        mixed=np.einsum('nij,j->ni',p,q)
        right=np.einsum('ni,nij,nj->n',mixed,self.h,mixed)
        np.testing.assert_allclose(left,right,rtol=1e-14)
        self.assertTrue(np.all(np.linalg.eigvalsh(target)>0))

    def test_calibration_and_test_records_are_refused(self):
        for split in ['calibration','test','shifted_test']:
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/'records.json';p.write_text(json.dumps([{'split':split}]))
                with patch('merge_q8_records.verify_merged',return_value={}),self.assertRaises((ValueError,RuntimeError)):
                    load_development(p)

    def test_known_scalar_law_survives_dimension_change(self):
        # All operators are proportional in this controlled case. Projection
        # therefore preserves the same log-correction coefficient exactly.
        low=.75*self.h;target=1.08*self.h
        for strategy in ['vertical_three','random_three']:
            p=projections(self.ids,strategy)
            z=project({'l':low,'h':self.h,'t':target},p)
            fitted=GlobalScalarCorrection().fit(z['l'],z['h'],z['t'])
            pred=fitted.predict(low,self.h)
            self.assertLess(float(np.max(relative_energy_error(pred,target))),1e-12)

    def test_gram_api_accepts_dimension_change_without_accuracy_promise(self):
        p=projections(self.ids,'random_three')
        z=project({'l':.75*self.h,'h':self.h,'t':1.08*self.h},p)
        x=np.zeros((3,8))
        mdl=model_for('gram',1e-4,.4,3).fit(z['l'],z['h'],z['t'],x,gram=np.eye(3))
        pred=mdl.predict(.75*self.h,self.h,x,gram=np.eye(6))
        self.assertEqual(pred.shape,(3,6,6))
        self.assertTrue(np.isfinite(pred).all())
        self.assertTrue(np.all(np.linalg.eigvalsh(pred)>0))
        with self.assertRaisesRegex(ValueError,'prediction must supply'):
            mdl.predict(.75*self.h,self.h,x)

    def test_end_to_end_lock_and_output_on_synthetic_operators(self):
        # Reduced grid only for this software test. No numerical research
        # outcome is taken from these artificial proportional operators.
        rng=np.random.default_rng(991);rows=[]
        for i in range(320):
            split='train' if i<256 else 'selection';a=rng.normal(size=(6,6))
            h=a@a.T+3*np.eye(6);v=rng.uniform(size=8)
            g=dict(id=f'{split}_{i:04d}',split=split,L=2+v[0],cx=.9,
                   ry=.2+.1*v[1],rx=.2+.1*v[2],cy=.01*v[3],
                   B=.3+.1*v[4],tw=.01+.005*v[5],tf=.02+.005*v[6])
            for lev,factor in [('coarse',.65),('mid',.8),('fine',.93),('extra',.97),('quadratic_coarse',.98),('quadratic_mid',.995),('quadratic_reference',1.)]:
                rows.append(dict(**g,level=lev,C=(factor*h).tolist()))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'development').mkdir()
            (root/'development'/'records.json').write_text(json.dumps(rows))
            argv=['port_transfer_experiment','--root',str(root),'--workers','1',
                  '--centers','4','--include-three-mesh']
            with patch('sys.argv',argv),patch.object(experiment,'RIDGES',(1e-4,)),\
                 patch.object(experiment,'GAMMA_MULTIPLIERS',(.4,)),patch('merge_q8_records.verify_merged',return_value={}),patch.object(experiment,'verify_study_protocol',return_value={}),contextlib.redirect_stdout(io.StringIO()):
                experiment.main()
            out=root/'partial_port_development'
            report=json.loads((out/'transfer_report.json').read_text())
            lock=json.loads((out/'projected_selection_lock.json').read_text())
            self.assertEqual(report['grid_trials'],20)
            self.assertEqual(len(lock),20)
            self.assertEqual(len(report['results']),32)
            self.assertEqual(report['selection_lock_sha256'],experiment.sha256(out/'projected_selection_lock.json'))
            self.assertTrue(all(r.get('transfer_status') in ('valid','input_baseline') for r in report['results']))
            with np.load(out/'projections.npz') as saved:
                self.assertEqual(saved['random_three'].shape,(320,6,3))
                self.assertEqual(saved['vertical_three'].shape,(320,6,3))


if __name__=='__main__':unittest.main()
