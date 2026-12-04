"""Tests use synthetic operators only, not research selection/test labels."""
import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile,json,contextlib,io
import numpy as np
from partial_response_models import PartialResponseCorrection, partial_response_error
from port_transfer_experiment import projections
import partial_response_experiment as experiment


class PartialResponseTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(417);n=14
        a=rng.normal(size=(n,6,6));self.h=a@a.swapaxes(-1,-2)+5*np.eye(6)
        self.low=.8*self.h;self.target=1.025*self.h
        self.x=rng.normal(size=(n,8));self.p=projections(np.arange(n),'random_three')
        self.y=self.target@self.p

    def test_zero_correction_returns_anchor(self):
        for fam in ['gram','spectral','learned_scalar','three_mesh','coordinate']:
            kw={'middle':.9*self.h} if fam=='three_mesh' else {}
            mdl=PartialResponseCorrection(family=fam,max_centers=4)
            mdl.fit(self.low,self.h,self.h@self.p,self.p,self.x,gram=np.eye(6),**kw)
            pred=mdl.predict(self.low,self.h,self.x,gram=np.eye(6),**kw)
            np.testing.assert_allclose(pred,self.h,rtol=1e-12,atol=1e-12)

    def test_response_fit_predicts_spd_and_retains_three_loads(self):
        mdl=PartialResponseCorrection(family='gram',max_centers=4)
        mdl.fit(self.low,self.h,self.y,self.p,self.x,gram=np.eye(6))
        pred=mdl.predict(self.low,self.h,self.x,gram=np.eye(6))
        self.assertEqual(mdl.training_loads_,3)
        self.assertTrue(np.all(np.linalg.eigvalsh(pred)>0))
        self.assertLess(float(np.max(partial_response_error(pred,self.h,self.y,self.p))),.001)
        # exp(delta)-1-delta is the explicitly retained linearization error.
        self.assertGreater(float(np.max(partial_response_error(pred,self.h,self.y,self.p))),1e-5)

    def test_physical_basis_equivariance_includes_partial_loads(self):
        rng=np.random.default_rng(9911);n=len(self.h)
        a=np.eye(6)[None]+.12*rng.normal(size=(n,6,6));at=a.swapaxes(-1,-2)
        ap=np.linalg.solve(a,self.p);ay=at@self.y;g=at@a
        low=at@self.low@a;h=at@self.h@a
        for fam in ['gram','spectral','learned_scalar','three_mesh']:
            kw={'middle':.9*self.h} if fam=='three_mesh' else {}
            kwa={'middle':at@(.9*self.h)@a} if fam=='three_mesh' else {}
            one=PartialResponseCorrection(family=fam,max_centers=5,ridge=1e-3)
            two=PartialResponseCorrection(family=fam,max_centers=5,ridge=1e-3)
            one.fit(self.low,self.h,self.y,self.p,self.x,gram=np.eye(6),**kw)
            two.fit(low,h,ay,ap,self.x,gram=g,**kwa)
            pred=one.predict(self.low,self.h,self.x,gram=np.eye(6),**kw)
            transformed=two.predict(low,h,self.x,gram=g,**kwa)
            np.testing.assert_allclose(transformed,at@pred@a,rtol=2e-9,atol=2e-9)
            e1=partial_response_error(pred,self.h,self.y,self.p)
            e2=partial_response_error(transformed,h,ay,ap)
            np.testing.assert_allclose(e1,e2,rtol=1e-6,atol=1e-10)

    def test_invalid_response_and_rank_deficient_loads_fail(self):
        mdl=PartialResponseCorrection(max_centers=4)
        with self.assertRaises(ValueError):mdl.fit(self.low,self.h,self.target,self.p,self.x)
        p=self.p.copy();p[:,:,1]=p[:,:,0]
        with self.assertRaisesRegex(ValueError,'full column rank'):
            mdl.fit(self.low,self.h,self.y,p,self.x)

    def test_rank_and_exponential_remainder_diagnostics(self):
        rng=np.random.default_rng(76);a=rng.normal(size=self.h.shape)
        low=.8*self.h+.03*a@a.swapaxes(-1,-2)
        for fam,expected_rank,expected_nullity in [('gram',6,0),('coordinate',15,6)]:
            mdl=PartialResponseCorrection(family=fam,max_centers=5)
            mdl.fit(low,self.h,self.y,self.p,self.x,gram=np.eye(6))
            d=mdl.diagnostics(low,self.h,self.y,self.p,self.x,gram=np.eye(6))
            np.testing.assert_array_equal(d['observed_design_rank'],expected_rank)
            np.testing.assert_array_equal(d['observed_design_nullity'],expected_nullity)
            self.assertTrue(np.all(d['exp_minus_linear_relative_response']<=d['exp_remainder_relative_response_bound']+1e-10))
            self.assertTrue(np.isfinite(d['observed_design_condition']).all())

    def test_end_to_end_uses_partial_selection_and_saves_lock(self):
        rng=np.random.default_rng(51);rows=[]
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
            argv=['partial_response_experiment','--root',str(root),'--workers','1',
                  '--centers','4','--include-three-mesh','--include-coordinate']
            with patch('sys.argv',argv),patch.object(experiment,'RIDGES',(1e-4,)),\
                 patch.object(experiment,'GAMMA_MULTIPLIERS',(.4,)),patch('merge_q8_records.verify_merged',return_value={}),patch.object(experiment,'verify_study_protocol',return_value={}),contextlib.redirect_stdout(io.StringIO()):
                experiment.main()
            out=root/'partial_response_development'
            report=json.loads((out/'response_report.json').read_text())
            lock=json.loads((out/'response_selection_lock.json').read_text())
            self.assertEqual(report['grid_trials'],26)
            self.assertEqual(len(lock),26)
            self.assertEqual(len(report['results']),29)
            self.assertEqual(report['selection_lock_sha256'],experiment.sha256(out/'response_selection_lock.json'))
            self.assertFalse(report['protocol']['full_target_used_for_fitting'])
            self.assertFalse(report['protocol']['full_target_used_for_selection'])
            with np.load(out/'partial_observations.npz') as saved:
                self.assertEqual(saved['random_three_Y'].shape,(320,6,3))
                np.testing.assert_array_equal(saved['random_three_P'][0],saved['random_three_P'][-1])

    def test_active_cap_is_included_in_fitting_remainder_bound(self):
        mdl=PartialResponseCorrection(family='gram',max_centers=4,cap=1e-3)
        mdl.fit(self.low,self.h,self.y,self.p,self.x,gram=np.eye(6))
        d=mdl.diagnostics(self.low,self.h,self.y,self.p,self.x,gram=np.eye(6))
        self.assertTrue(np.all(d['tangent_cap_active']))
        self.assertTrue(np.all(d['cap_shift_spectral_norm']>0))
        self.assertTrue(np.all(d['uncapped_tangent_frobenius_norm']>d['tangent_frobenius_norm']))
        self.assertTrue(np.all(d['exp_minus_uncapped_linear_relative_response']<=d['combined_remainder_bound']+1e-10))
        np.testing.assert_allclose(d['combined_remainder_bound'],
            d['exp_remainder_relative_response_bound']+d['cap_shift_relative_response_bound'])
        # The cap shift dominates here; the exponential-only remainder cannot
        # explain the difference from the uncapped expression used in fitting.
        self.assertTrue(np.all(d['exp_minus_uncapped_linear_relative_response']>d['exp_remainder_relative_response_bound']))


if __name__=='__main__':unittest.main()
