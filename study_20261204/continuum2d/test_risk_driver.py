"""Synthetic-only integration checks; no project calibration/test data are read."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np

import calibrate_and_evaluate_policy as driver


def write_json(path, value):
    path.write_text(json.dumps(value))


def fake_primary(root):
    root.mkdir(exist_ok=True)
    rng = np.random.default_rng(94002)
    ids = np.array([f"dev_{i}" for i in range(320)])
    columns = ["feature_a", "feature_b", "feature_c"]
    np.savez_compressed(root / "uq_development_oof.npz", ids=ids,
        features=rng.normal(size=(320, 3)), error=np.full(320, 1e-4),
        fold=np.tile(np.arange(4), 80), feature_columns=columns)
    (root / "fake_primary.py").write_text("# synthetic primary source\n")
    joblib.dump({"toy_primary": "synthetic model placeholder"}, root / "locked_models.joblib")
    lock = dict(primary_model="toy_primary", case_family="synthetic",
        reference_level="reference", model_file="locked_models.joblib",
        model_sha256=driver.digest(root / "locked_models.joblib"),
        source_sha256={"fake_primary.py": driver.digest(root / "fake_primary.py")},
        calibration_used=False, test_used=False, refit_ids=ids.tolist(),
        uq_development_oof=dict(path="uq_development_oof.npz",
            sha256=driver.digest(root / "uq_development_oof.npz"),
            feature_columns=columns, hyperparameters_reselected=False))
    write_json(root / "locked_model_selection.json", lock)
    (root / "locked_model_selection.sha256").write_text(driver.digest(root / "locked_model_selection.json"))
    return lock


def fake_stage(root, stage, calibration_error=.001):
    n = 100 if stage == "calibration" else 120
    ids = np.array([stage + "_" + str(i) for i in range(n)])
    splits = np.array(["calibration"]*100 if stage == "calibration" else
                      ["test_ID"]*100 + ["test_OOD"]*20)
    features = np.ones((n, 3))
    if stage == "test":
        features[-1, 0] = np.inf
    errors = np.full(n, calibration_error)
    if stage == "test":
        errors[:10] = .008
        errors[100:] = .04
    reference = np.repeat(np.eye(3)[None, :, :], n, axis=0)
    predicted = reference.copy()
    predicted[:, 0, 0] += errors
    out = root / (stage + "_evaluation")
    out.mkdir()
    (root / stage).mkdir()
    write_json(root / stage / "records.json", {"synthetic_only": True})
    np.savez_compressed(out / "predictions.npz", ids=ids, splits=splits,
                        reference=reference, toy_primary=predicted)
    np.savez_compressed(out / "primary_risk_features.npz", ids=ids, splits=splits,
                        features=features, feature_columns=["feature_a", "feature_b", "feature_c"])
    write_json(out / "evaluation_report.json", dict(stage=stage, count=n,
        lock_sha256=driver.digest(root / "locked_model_selection.json"),
        data_sha256=driver.digest(root / stage / "records.json"),
        primary_model="toy_primary", case_family="synthetic", reference_level="reference"))
    return ids


class RiskDriverChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="synthetic_risk_driver_")
        self.root = Path(self.temp.name)
        fake_primary(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_full_pipeline_freezes_actions_before_labels_and_costs(self):
        frozen = driver.freeze_score(self.root)
        self.assertEqual(frozen["scorer_parameters"], driver.SCORER_PARAMETERS)
        self.assertEqual(len(frozen["thresholds"]), 8)
        self.assertTrue(all(np.isfinite(frozen["thresholds"])))
        self.assertFalse((self.root / "calibration_evaluation").exists())
        fake_stage(self.root, "calibration")
        original = driver.reference_errors

        def observe_calibration(*args):
            self.assertTrue((self.root / "risk_policy/calibration/scores_before_labels.npz").exists())
            return original(*args)

        with patch.object(driver, "reference_errors", side_effect=observe_calibration):
            calibrated = driver.calibrate_frozen(self.root)
        self.assertTrue(all(p["status"] == "certified_selective" for p in calibrated["policies"]))
        self.assertTrue(all(p["calibration_accepted"] == 100 for p in calibrated["policies"]))
        ids = fake_stage(self.root, "test")

        def observe_test(*args):
            path = self.root / "risk_policy/test_evaluation/decisions_before_labels_and_timings.npz"
            self.assertTrue(path.exists())
            return original(*args)

        with patch.object(driver, "reference_errors", side_effect=observe_test):
            report = driver.evaluate_frozen(self.root)
        id_metrics = [m for m in report["metrics"] if m["split"] == "test_ID"]
        ood_metrics = [m for m in report["metrics"] if m["split"] == "test_OOD"]
        self.assertEqual(id_metrics[0]["accepted_failures"], 10)
        self.assertEqual(id_metrics[0]["accepted"], 100)
        self.assertTrue(id_metrics[0]["calibration_guarantee_applicable"])
        self.assertFalse(ood_metrics[0]["calibration_guarantee_applicable"])
        self.assertEqual(ood_metrics[0]["nonfinite_scores_rejected"], 1)
        self.assertEqual(ood_metrics[0]["accepted"], 19)
        costs_path = self.root / "costs.npz"
        np.savez_compressed(costs_path, ids=ids, input_seconds=np.full(120, 2.),
                            reference_seconds=np.full(120, 10.), prediction_seconds=np.full(120, .2))
        costs = driver.report_costs(self.root, costs_path)
        first = costs["metrics"][0]["cost"]
        self.assertAlmostEqual(first["policy_total"], 220.)
        self.assertAlmostEqual(first["net_savings"], 780.)
        self.assertFalse(costs["decisions_changed"])
        for action in (driver.freeze_score, driver.calibrate_frozen, driver.evaluate_frozen):
            with self.assertRaisesRegex(RuntimeError, "already exists"):
                action(self.root)
        with self.assertRaisesRegex(RuntimeError, "already exists"):
            driver.report_costs(self.root, costs_path)

    def test_unsatisfied_bound_yields_honest_full_fallback(self):
        driver.freeze_score(self.root)
        fake_stage(self.root, "calibration", calibration_error=.10)
        calibrated = driver.calibrate_frozen(self.root)
        self.assertTrue(all(p["status"] == "always_fallback" for p in calibrated["policies"]))
        fake_stage(self.root, "test")
        report = driver.evaluate_frozen(self.root)
        self.assertTrue(all(m["accepted"] == 0 for m in report["metrics"]))
        self.assertTrue(all(m["full_policy_failures"] == 0 for m in report["metrics"]))
        self.assertTrue(all(m["accepted_conditional_failure_rate"] is None for m in report["metrics"]))

    def test_primary_and_scorer_hash_changes_are_rejected(self):
        driver.freeze_score(self.root)
        source = self.root / "fake_primary.py"
        original = source.read_bytes()
        source.write_bytes(original + b"# changed\n")
        with self.assertRaisesRegex(RuntimeError, "source changed"):
            driver.verify_risk_freeze(self.root)
        source.write_bytes(original)
        with (self.root / "risk_policy/risk_scorer.joblib").open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(RuntimeError, "risk artifact changed"):
            driver.verify_risk_freeze(self.root)

    def test_test_requires_prior_calibration_and_distinct_ids(self):
        driver.freeze_score(self.root)
        with self.assertRaises(FileNotFoundError):
            driver.evaluate_frozen(self.root)
        fake_stage(self.root, "calibration")
        driver.calibrate_frozen(self.root)
        fake_stage(self.root, "test")
        path = self.root / "test_evaluation/primary_risk_features.npz"
        with np.load(path) as archive:
            data = {k: archive[k] for k in archive.files}
        data["ids"][0] = "dev_0"
        np.savez_compressed(path, **data)
        with self.assertRaisesRegex(RuntimeError, "overlap"):
            driver.evaluate_frozen(self.root)

    def test_feature_schema_change_prevents_calibration(self):
        driver.freeze_score(self.root)
        fake_stage(self.root, "calibration")
        path = self.root / "calibration_evaluation/primary_risk_features.npz"
        with np.load(path) as archive:
            data = {k: archive[k] for k in archive.files}
        data["feature_columns"] = ["feature_c", "feature_b", "feature_a"]
        np.savez_compressed(path, **data)
        with self.assertRaisesRegex(ValueError, "names/order changed"):
            driver.calibrate_frozen(self.root)
        self.assertFalse((self.root / "risk_policy/calibration").exists())


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RiskDriverChecks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
