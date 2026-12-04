"""Synthetic guard, route and reference-change tests; no FE or research labels."""
import unittest,tempfile,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import generate_confirmation_q8 as confirm
import freeze_partial_studies as partial
from equivariant_models import relative_energy_error

class ConfirmationTests(unittest.TestCase):
    def test_fixed_audit_ids_match_original_modulo_rule(self):
        rows=[]
        for split,n in [('train',256),('selection',64),('calibration',100),('test_ID',128),('test_OOD',64)]:
            for i in range(n):
                # Distinct geometry coordinates across every role.
                j=len(rows)+1
                rows.append(dict(id=f'{split}_{i:03d}',split=split,L=float(j),cx=.4,ry=.2,rx=.3,cy=0.,B=.2,tw=.01,tf=.02,hole=True,eccentric=True))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);path=root/'designs_locked_v2.json';path.write_text(json.dumps(dict(version=2,designs=rows)))
            selected=confirm.designs(root,'q8_reference_audit')
            self.assertEqual(len(selected),24)
            self.assertEqual(sum(g['split']=='test_ID' for g in selected),16)
            self.assertTrue(all(int(g['id'].rsplit('_',1)[-1])%8==0 for g in selected))
            # A relabelled repeated physical geometry cannot pass on ID alone.
            old=rows[-1].copy();rows[-1].update({k:rows[0][k] for k in confirm.GEOMETRY})
            path.write_text(json.dumps(dict(version=2,designs=rows)))
            with self.assertRaisesRegex(RuntimeError,'duplicates'):confirm.designs(root,'p1_test')

    def test_freeze_routes_use_only_restricted_labels_and_predict_without_target(self):
        rng=np.random.default_rng(909);n=15;a=rng.normal(size=(n,6,6));h=a@a.swapaxes(-1,-2)+3*np.eye(6)
        ids=np.asarray([f'case_{i:03d}' for i in range(n)]);x=rng.normal(size=(n,8))
        mat={lev:k*h for lev,k in [('coarse',.8),('mid',.9),('fine',.97),('extra',.99),('quadratic_coarse',.99),('quadratic_mid',.999),('quadratic_reference',1.)]}
        cheap={k:v for k,v in mat.items() if k!='quadratic_reference'}
        for study,families in [('projected',['gram','spectral','learned_scalar','global_scalar','three_mesh']),('response',['gram','spectral','learned_scalar','coordinate','three_mesh'])]:
            for fam in families:
                route=dict(study=study,strategy='random_three',pair='three_mesh' if fam=='three_mesh' else 'mid_fine',family=fam,ridge=1e-3,gamma_multiplier=1.,centers=4)
                model=partial.refit_route(route,ids,x,mat)
                pred=partial.predict_route(model,route,cheap,x,ids)
                self.assertEqual(pred.shape,(n,6,6));self.assertTrue((np.linalg.eigvalsh(pred)>0).all())
                if study=='response':self.assertEqual(model.training_loads_,3)
                else:self.assertEqual(model.predict(cheap['mid'],cheap['fine'],x,**({'gram':np.eye(6)} if fam=='gram' else {})).shape,(n,6,6)) if fam!='three_mesh' else None

    def test_hidden_reference_block_does_not_change_partial_fits(self):
        rng=np.random.default_rng(51);n=12;a=rng.normal(size=(n,6,6));h=a@a.swapaxes(-1,-2)+4*np.eye(6)
        ids=np.asarray([f'case_{i:03d}' for i in range(n)]);x=rng.normal(size=(n,8))
        mat={lev:k*h for lev,k in [('coarse',.8),('mid',.9),('fine',.97),('quadratic_coarse',.98),('quadratic_mid',.995),('quadratic_reference',1.)]}
        changed={**mat,'quadratic_reference':mat['quadratic_reference']+np.diag([0.,0.,0.,7.,9.,11.])}
        cheap={k:v for k,v in mat.items() if k!='quadratic_reference'}
        for study,families in [('projected',['gram','spectral','learned_scalar','global_scalar','three_mesh']),('response',['gram','spectral','learned_scalar','coordinate','three_mesh'])]:
            for fam in families:
                route=dict(study=study,strategy='vertical_three',pair='three_mesh' if fam=='three_mesh' else 'mid_fine',family=fam,ridge=1e-3,gamma_multiplier=1.,centers=4)
                one=partial.refit_route(route,ids,x,mat);two=partial.refit_route(route,ids,x,changed)
                np.testing.assert_allclose(partial.predict_route(one,route,cheap,x),partial.predict_route(two,route,cheap,x),rtol=1e-13,atol=1e-13)

    def test_q8_input_routing_and_risk_features_exclude_reference(self):
        import freeze_and_evaluate as full
        from q8_study_protocol import PAIRS,required_fe_levels,richardson_orders
        n=4;h=np.broadcast_to(np.diag([2.,3.,4.,5.,6.,7.]),(n,6,6)).copy();x=np.zeros((n,8));idx=np.arange(n)
        mat={'quadratic_coarse':.98*h,'quadratic_mid':.995*h}
        xx=full.inputs('quadratic_coarse_mid__gram_equivariant',mat,x,idx)
        np.testing.assert_array_equal(xx[0],mat['quadratic_coarse']);np.testing.assert_array_equal(xx[1],mat['quadratic_mid'])
        f=full.risk_features('quadratic_coarse_mid__gram_equivariant',mat,x,idx,h)
        self.assertTrue(np.isfinite(f).all())
        self.assertEqual(required_fe_levels('quadratic_coarse_mid__gram_equivariant'),list(mat))
        self.assertEqual(required_fe_levels('quadratic_coarse_mid__pinti_tuned'),['quadratic_mid'])
        self.assertEqual(richardson_orders('quadratic_coarse_mid'),(2,4));self.assertEqual(richardson_orders('mid_fine'),(2,))
        px=full.inputs('quadratic_coarse_mid__pinti_tuned',{'quadratic_mid':.995*h},None,idx)
        self.assertIsNone(px[0]);self.assertIsNone(px[2])
        with self.assertRaises(ValueError):full.inputs('unknown__gram_equivariant',mat,x,idx)
        for pair,v in PAIRS.items():self.assertNotIn('quadratic_reference',v[:2])
        ids=np.asarray([f'q8_{i}' for i in idx]);training={**mat,'quadratic_reference':h}
        for study in ('response','projected'):
            route=dict(study=study,strategy='vertical_three',pair='quadratic_coarse_mid',family='gram',ridge=.001,gamma_multiplier=1.,centers=3)
            mdl=partial.refit_route(route,ids,x,training)
            pp=partial.predict_route(mdl,route,mat,x)
            self.assertEqual(pp.shape,h.shape)

    def test_fixed_q8_p4_controls_use_two_meshes_and_recover_nominal_laws(self):
        from q8_study_protocol import richardson_predictions
        h=np.broadcast_to(np.diag([2.,3.,4.,5.,6.,7.]),(4,6,6)).copy();hc,hm=.16,.08
        pp=richardson_predictions('quadratic_coarse_mid',(1-10*hc**4)*h,(1-10*hm**4)*h)
        self.assertEqual(len(pp),4)
        np.testing.assert_allclose(pp['quadratic_coarse_mid__Richardson_linear_p4'],h,rtol=1e-14,atol=1e-14)
        pp=richardson_predictions('quadratic_coarse_mid',np.exp(-10*hc**4)*h,np.exp(-10*hm**4)*h)
        np.testing.assert_allclose(pp['quadratic_coarse_mid__Richardson_log_p4'],h,rtol=1e-14,atol=1e-14)
        self.assertEqual(len(richardson_predictions('coarse_mid',.9*h,.98*h)),2)

    def test_complement_metrics_separate_hidden_block_and_rotate_invariantly(self):
        from partial_complement_diagnostics import block_errors
        n=4;ref=np.broadcast_to(np.diag([2.,3.,4.,5.,6.,7.]),(n,6,6)).copy();p=np.broadcast_to(np.eye(6)[:,:3],(n,6,3)).copy()
        pred=ref+np.diag([0.,0.,0.,1.,1.2,1.4]);values=block_errors(pred,ref,p)
        np.testing.assert_allclose(values['observed_block_energy_error'],0.,atol=1e-14)
        np.testing.assert_allclose(values['cross_block_scaled_error'],0.,atol=1e-14)
        np.testing.assert_allclose(values['complement_block_energy_error'],.2,atol=1e-14)
        rng=np.random.default_rng(610);rotation=np.linalg.qr(rng.normal(size=(3,3)))[0]
        for k,v in block_errors(pred,ref,p@rotation).items():np.testing.assert_allclose(v,values[k],atol=1e-13)

    def test_numerical_reference_bound_requires_no_continuum_assumption(self):
        rng=np.random.default_rng(9)
        for _ in range(30):
            a=rng.normal(size=(3,6,6));m=a@a.swapaxes(-1,-2)+np.eye(6);p,r,u=m
            eps=relative_energy_error(p[None],r[None])[0];eta=relative_energy_error(r[None],u[None])[0]
            direct=relative_energy_error(p[None],u[None])[0]
            self.assertLessEqual(direct,eps*(1+eta)+eta+1e-10)

    def test_audit_validation_rejects_duplicate_or_wrong_level(self):
        g=dict(id='test_ID_000',split='test_ID',L=1.,cx=.4,ry=.2,rx=.3,cy=0.,B=.2,tw=.01,tf=.02,hole=True,eccentric=True)
        row=dict(**g,C=np.eye(6).tolist(),level='quadratic_audit_reference',mesh_level='extra',element='SHELL281')
        confirm.validate_audit([row],[g])
        with self.assertRaises(RuntimeError):confirm.validate_audit([row,row],[g])
        with self.assertRaises(RuntimeError):confirm.validate_audit([dict(row,mesh_level='fine')],[g])

    def test_partial_freeze_seals_restricted_refits_and_rejects_mutation(self):
        import joblib,shutil
        import calibrate_and_evaluate_policy as risk
        rng=np.random.default_rng(119);n=320;ids=np.asarray([f'case_{i:03d}' for i in range(n)])
        x=rng.normal(size=(n,8));h=np.broadcast_to(np.diag([2.,3.,4.,5.,6.,7.]),(n,6,6)).copy()
        mat={lev:k*h for lev,k in [('coarse',.8),('mid',.9),('fine',.97),('quadratic_coarse',.98),('quadratic_mid',.995),('quadratic_reference',1.)]}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'shell3d';root.mkdir();(root/'development').mkdir()
            (root/'development'/'records.json').write_text('synthetic archived labels')
            (root/'locked_model_selection.json').write_text('{}')
            decision=Path(d)/'target_decision.json';decision.write_text('{}')
            for name in partial.SOURCES:shutil.copyfile(Path(partial.__file__).parent/name,root/name)
            for study,(folder,selection,models,report) in partial.STUDIES.items():
                out=root/folder;out.mkdir();key='vertical_three__mid_fine__gram'
                winner=dict(strategy='vertical_three',pair='mid_fine',family='gram',ridge=.001,gamma_multiplier=1.,score=.01)
                (out/selection).write_text(json.dumps({key:winner}))
                protocol=dict(acquisition_protocol=partial.verify_study_protocol(root),input_pairs={k:list(v) for k,v in partial.projected.PAIRS.items()},reference_level='quadratic_reference',source_sha256=partial.digest(root/'development'/'records.json'),
                    centers=4,strategies=['vertical_three'],full_target_used_for_fitting=False,full_target_used_for_selection=False,
                    training_ports=3,selection_ports=3,full_six_port_errors_used_for_selection=False)
                (out/'protocol.json').write_text(json.dumps(protocol))
                (out/report).write_text(json.dumps(dict(selection_lock_sha256=partial.digest(out/selection))))
                old={key:None}
                if study=='projected':old.update({'vertical_three__'+pair+'__global_scalar':None for pair in partial.projected.PAIRS})
                joblib.dump(old,out/models)
            primary=dict(reference_level='quadratic_reference',refit_ids=ids.tolist())
            with patch.object(partial,'verify_merged'),patch.object(partial,'verify_decision',return_value=(decision,{})),\
                 patch.object(partial,'load_stage',return_value=(ids,np.asarray(['fit']*256+['selection']*64),x,mat)),\
                 patch.object(risk,'verify_primary',return_value=primary):
                lock=partial.freeze(root)
                self.assertEqual(len(lock['routes']),5);self.assertEqual(lock['refit_n'],320)
                self.assertEqual(lock['risk_policy'],'none');self.assertFalse(lock['test_used'])
                (root/'partial_response_models.py').write_text('changed')
                with self.assertRaisesRegex(RuntimeError,'artifact changed'):partial.verify_lock(root)

    def test_stage_loader_explicitly_allows_confirmation_roles(self):
        import select_2d_models as selection
        with patch.object(partial,'verify_merged'),patch.object(selection,'load_records',return_value=('ok',)) as loader:
            self.assertEqual(partial.load_stage(Path('/not-a-data-path'),'test'),('ok',))
            self.assertEqual(loader.call_args.kwargs['allowed_splits'],('test_ID','test_OOD'))

if __name__=='__main__':unittest.main()
