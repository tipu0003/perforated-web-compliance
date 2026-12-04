"""Freeze an error-ranking model, calibrate finite-grid policies, then test.

This driver never chooses a correction model. The correction model must already
be frozen by freeze_and_evaluate.py. Real-data phases require separate explicit
CLI invocations. See risk_driver_note.md for the IID and numerical-reference
scope. Inputs are trusted project files; do not load untrusted joblib files.
"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import scipy
from scipy.linalg import eigvalsh
import sklearn
from sklearn.ensemble import ExtraTreesRegressor

import selective_refinement as sr


ALPHA = 0.10
DELTA = 0.05
TOTAL_HYPOTHESES = 32
DEVELOPMENT_SIZE = 320
CALIBRATION_SIZE = 100
SCORER_PARAMETERS = dict(n_estimators=256, min_samples_leaf=8,
                         max_features=1.0, random_state=120406, n_jobs=1)
DRIVER_PATH = Path(__file__).resolve()
RISK_CORE_PATH = Path(sr.__file__).resolve()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write_json_new(path, content):
    """Exclusive creation: a completed or interrupted phase cannot be overwritten."""
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(content, stream, indent=2, allow_nan=False)
        stream.write("\n")


def seal_json(path, content):
    write_json_new(path, content)
    with Path(str(path) + ".sha256").open("x", encoding="ascii") as stream:
        stream.write(digest(path) + "\n")


def read_sealed(path):
    path = Path(path)
    expected = Path(str(path) + ".sha256").read_text().strip()
    if digest(path) != expected:
        raise RuntimeError("Sealed JSON hash mismatch: " + str(path))
    return json.loads(path.read_text())


def verify_primary(root):
    root = Path(root)
    lockpath = root / "locked_model_selection.json"
    lock = json.loads(lockpath.read_text())
    checksum = root / "locked_model_selection.sha256"
    if not checksum.exists() or checksum.read_text().strip() != digest(lockpath):
        raise RuntimeError("Primary selection lock checksum is missing or mismatched")
    if lock.get("calibration_used") is not False or lock.get("test_used") is not False:
        raise RuntimeError("Primary lock must declare no calibration or test selection")
    if digest(root / lock["model_file"]) != lock["model_sha256"]:
        raise RuntimeError("Frozen correction model changed")
    for name, expected in lock["source_sha256"].items():
        if digest(root / name) != expected:
            raise RuntimeError("Frozen correction source changed: " + name)
    uq = lock["uq_development_oof"]
    if digest(root / uq["path"]) != uq["sha256"]:
        raise RuntimeError("Frozen development OOF archive changed")
    return lock


def unique_ids(values, name):
    values = np.asarray(values).astype(str)
    if values.ndim != 1 or len(set(values.tolist())) != len(values):
        raise ValueError(name + " IDs must be a unique vector")
    return values


def feature_array(values, columns, expected_columns):
    features = np.asarray(values, dtype=float)
    if features.ndim != 2 or features.shape[1] != len(expected_columns):
        raise ValueError("Risk-feature dimensions changed")
    if np.asarray(columns).astype(str).tolist() != list(expected_columns):
        raise ValueError("Risk-feature names/order changed")
    return features


def positive_scores(model, features):
    """Rows with any nonfinite feature always require reference refinement."""
    features = np.asarray(features, dtype=float)
    scores = np.full(features.shape[0], np.inf)
    finite = np.isfinite(features).all(axis=1)
    if finite.any():
        with np.errstate(over="ignore", invalid="ignore"):
            scores[finite] = np.exp(model.predict(features[finite]))
    scores[(~np.isfinite(scores)) | (scores <= 0)] = np.inf
    return scores


def freeze_score(root):
    """Only development OOF features/errors are read in this phase."""
    root = Path(root)
    out = root / "risk_policy"
    if out.exists():
        raise RuntimeError("Risk directory already exists; refusing a new scorer freeze")
    lock = verify_primary(root)
    uq = lock["uq_development_oof"]
    with np.load(root / uq["path"], allow_pickle=False) as archive:
        ids = unique_ids(archive["ids"], "development")
        features = feature_array(archive["features"], archive["feature_columns"],
                                 uq["feature_columns"])
        errors = np.asarray(archive["error"], dtype=float)
        folds = np.asarray(archive["fold"])
    if len(ids) != DEVELOPMENT_SIZE or len(features) != len(ids):
        raise ValueError("Expected exactly 320 independent development geometries")
    if set(ids.tolist()) != set(map(str, lock["refit_ids"])):
        raise ValueError("OOF and frozen correction refit IDs differ")
    if (errors.shape != (len(ids),) or not np.isfinite(errors).all()
            or np.any(errors < 0) or not np.isfinite(features).all()):
        raise ValueError("Development features/errors must be finite with nonnegative errors")
    if folds.shape != (len(ids),) or set(folds.tolist()) != {0, 1, 2, 3}:
        raise ValueError("Expected the frozen four-fold OOF development archive")
    if uq.get("hyperparameters_reselected") is not False:
        raise ValueError("OOF metadata must state that hyperparameters were fixed")
    out.mkdir()  # An interrupted phase is visible and is never silently replaced.
    write_json_new(out / "freeze_started.json", dict(started_utc=stamp(),
                   primary_lock_sha256=digest(root / "locked_model_selection.json")))
    model = ExtraTreesRegressor(**SCORER_PARAMETERS)
    model.fit(features, np.log(np.maximum(errors, 1e-10)))
    scores = positive_scores(model, features)
    thresholds = sr.fixed_thresholds(scores)
    joblib.dump(model, out / "risk_scorer.joblib")
    np.savez_compressed(out / "development_scores.npz", ids=ids, scores=scores,
                        thresholds=thresholds,
                        quantiles=np.asarray(sr.DEFAULT_THRESHOLD_QUANTILES))
    frozen = dict(schema_version=1, frozen_utc=stamp(),
        primary_model=lock["primary_model"], case_family=lock["case_family"],
        reference_level=lock["reference_level"],
        primary_lock_sha256=digest(root / "locked_model_selection.json"),
        correction_model_sha256=lock["model_sha256"],
        correction_source_sha256=lock["source_sha256"],
        uq_development_path=uq["path"], uq_development_sha256=uq["sha256"],
        development_ids=ids.tolist(), development_size=len(ids),
        expected_calibration_size=CALIBRATION_SIZE,
        feature_columns=uq["feature_columns"],
        scorer="sklearn.ensemble.ExtraTreesRegressor", scorer_parameters=SCORER_PARAMETERS,
        target="log(max(OOF_relative_energy_error,1e-10))", score="exp(predicted_log_error)",
        scorer_file="risk_scorer.joblib", scorer_sha256=digest(out / "risk_scorer.joblib"),
        development_scores_sha256=digest(out / "development_scores.npz"),
        threshold_source="predictions of the fixed scorer on development OOF features only",
        threshold_quantiles=list(sr.DEFAULT_THRESHOLD_QUANTILES), thresholds=thresholds.tolist(),
        tolerances=list(sr.DEFAULT_TOLERANCES), alpha=ALPHA, delta=DELTA,
        total_hypotheses=TOTAL_HYPOTHESES,
        risk_source_sha256={"calibrate_and_evaluate_policy.py": digest(DRIVER_PATH),
                            "selective_refinement.py": digest(RISK_CORE_PATH)},
        versions={"numpy": np.__version__, "scipy": scipy.__version__,
                  "sklearn": sklearn.__version__, "joblib": joblib.__version__},
        calibration_labels_read=False, test_labels_read=False,
        nonfinite_features="infinite score; always reject",
        ranking_caveat="OOF-error regression is a heuristic ranking, not calibrated uncertainty",
        risk_scope="one fixed primary/scorer, four tolerances, eight fixed thresholds; independent IID calibration",
        continuum_guarantee=False, ood_guarantee=False)
    seal_json(out / "risk_freeze.json", frozen)
    return frozen


def verify_risk_freeze(root):
    root = Path(root)
    lock = verify_primary(root)
    out = root / "risk_policy"
    frozen = read_sealed(out / "risk_freeze.json")
    if frozen["primary_lock_sha256"] != digest(root / "locked_model_selection.json"):
        raise RuntimeError("Correction model selection changed after scorer freeze")
    if frozen["primary_model"] != lock["primary_model"]:
        raise RuntimeError("Primary model key mismatch")
    for path, key in [(out / frozen["scorer_file"], "scorer_sha256"),
                      (out / "development_scores.npz", "development_scores_sha256")]:
        if digest(path) != frozen[key]:
            raise RuntimeError("Frozen risk artifact changed: " + path.name)
    for path in (DRIVER_PATH, RISK_CORE_PATH):
        if digest(path) != frozen["risk_source_sha256"][path.name]:
            raise RuntimeError("Frozen risk implementation changed: " + path.name)
    if frozen["scorer_parameters"] != SCORER_PARAMETERS:
        raise RuntimeError("Risk scorer specification changed")
    if (frozen["tolerances"] != list(sr.DEFAULT_TOLERANCES)
            or frozen["threshold_quantiles"] != list(sr.DEFAULT_THRESHOLD_QUANTILES)
            or frozen["alpha"] != ALPHA or frozen["delta"] != DELTA
            or frozen["total_hypotheses"] != TOTAL_HYPOTHESES
            or len(frozen["thresholds"]) != 8):
        raise RuntimeError("Fixed risk-calibration specification changed")
    current_versions = {"numpy": np.__version__, "scipy": scipy.__version__,
                        "sklearn": sklearn.__version__, "joblib": joblib.__version__}
    if current_versions != frozen["versions"]:
        raise RuntimeError("Numerical-library versions changed after scorer freeze")
    return lock, frozen


def stage_features(root, stage, frozen, forbidden_ids):
    """Read the label-free finalizer sidecar; do not open predictions/reference."""
    directory = Path(root) / (stage + "_evaluation")
    report_path = directory / "evaluation_report.json"
    report = json.loads(report_path.read_text())
    if (report["lock_sha256"] != frozen["primary_lock_sha256"]
            or report["primary_model"] != frozen["primary_model"]
            or report["reference_level"] != frozen["reference_level"]
            or report["case_family"] != frozen["case_family"]
            or report["stage"] != stage):
        raise RuntimeError("Evaluation report does not match the frozen primary")
    if digest(Path(root) / stage / "records.json") != report["data_sha256"]:
        raise RuntimeError("Evaluation records changed after finalizer evaluation")
    path = directory / "primary_risk_features.npz"
    with np.load(path, allow_pickle=False) as archive:
        ids = unique_ids(archive["ids"], stage)
        splits = np.asarray(archive["splits"]).astype(str)
        features = feature_array(archive["features"], archive["feature_columns"],
                                 frozen["feature_columns"])
    if len(features) != len(ids) or splits.shape != (len(ids),) or not len(ids):
        raise ValueError("Evaluation IDs, splits and feature rows must match and be nonempty")
    if set(ids.tolist()) & set(forbidden_ids):
        raise RuntimeError("Development/calibration/test geometry IDs overlap")
    allowed = {"calibration"} if stage == "calibration" else {"test_ID", "test_shift", "test_OOD"}
    if not set(splits.tolist()) <= allowed:
        raise ValueError("Unexpected split for " + stage)
    if stage == "calibration" and len(ids) != frozen["expected_calibration_size"]:
        raise ValueError("Expected exactly 100 IID calibration cases")
    if report["count"] != len(ids):
        raise ValueError("Evaluation report case count differs from feature rows")
    return ids, splits, features, dict(
        features_sha256=digest(path), evaluation_report_sha256=digest(report_path),
        records_sha256=report["data_sha256"])


def reference_errors(path, ids, splits, model_key):
    """Read labels only after scores/actions have already been persisted."""
    with np.load(path, allow_pickle=False) as archive:
        if (not np.array_equal(archive["ids"].astype(str), ids)
                or not np.array_equal(archive["splits"].astype(str), splits)):
            raise ValueError("Prediction archive ordering differs from feature sidecar")
        predicted = np.asarray(archive[model_key], dtype=float)
        reference = np.asarray(archive["reference"], dtype=float)
    if (predicted.shape != reference.shape or predicted.ndim != 3
            or predicted.shape[0] != len(ids) or predicted.shape[1] != predicted.shape[2]):
        raise ValueError("Predicted/reference operator shapes do not agree")
    if not np.isfinite(predicted).all() or not np.isfinite(reference).all():
        raise ValueError("Invalid numerical operators; record solver/model failure separately")
    result = []
    for p, r in zip(predicted, reference):
        # Symmetrize only roundoff. Large asymmetry is an invalid operator.
        for matrix in (p, r):
            if np.linalg.norm(matrix-matrix.T) > 1e-8*max(np.linalg.norm(matrix), 1e-300):
                raise ValueError("Operator is not symmetric within relative tolerance")
        p, r = (p+p.T)/2, (r+r.T)/2
        if eigvalsh(p, check_finite=False)[0] <= 0:
            raise ValueError("Predicted operator is not positive definite")
        eigenvalues = eigvalsh(p, r, check_finite=False)
        result.append(float(np.max(np.abs(eigenvalues-1))))
    return np.asarray(result)


def calibrate_frozen(root):
    root = Path(root)
    _, frozen = verify_risk_freeze(root)
    out = root / "risk_policy" / "calibration"
    if out.exists():
        raise RuntimeError("Calibration phase already exists; refusing recalibration")
    ids, splits, features, evidence = stage_features(root, "calibration", frozen,
                                                    frozen["development_ids"])
    scorer = joblib.load(root / "risk_policy" / frozen["scorer_file"])
    scores = positive_scores(scorer, features)
    grid = np.asarray(frozen["thresholds"])
    out.mkdir()
    write_json_new(out / "started.json", dict(started_utc=stamp(), phase="calibration"))
    np.savez_compressed(out / "scores_before_labels.npz", ids=ids, splits=splits,
        scores=scores, thresholds=grid,
        threshold_acceptance=np.isfinite(scores)[None, :] & (scores[None, :] <= grid[:, None]))
    prediction_path = root / "calibration_evaluation" / "predictions.npz"
    errors = reference_errors(prediction_path, ids, splits, frozen["primary_model"])
    policies = [sr.calibrate(scores, errors, grid, eps, alpha=frozen["alpha"],
                            delta=frozen["delta"], total_hypotheses=frozen["total_hypotheses"])
                for eps in frozen["tolerances"]]
    accepted = np.stack([sr.acceptance_mask(policy, scores) for policy in policies])
    np.savez_compressed(out / "calibration_decisions.npz", ids=ids, splits=splits,
        scores=scores, errors=errors, tolerances=frozen["tolerances"],
        accepted=accepted, needs_refinement=~accepted)
    result = dict(schema_version=1, calibrated_utc=stamp(),
        risk_freeze_sha256=digest(root / "risk_policy" / "risk_freeze.json"),
        primary_model=frozen["primary_model"], calibration_ids=ids.tolist(),
        calibration_size=len(ids), policies=policies,
        predictions_sha256=digest(prediction_path),
        scores_before_labels_sha256=digest(out / "scores_before_labels.npz"),
        decisions_sha256=digest(out / "calibration_decisions.npz"), **evidence,
        selection="maximum calibration acceptance among simultaneously qualifying fixed thresholds",
        nominal_family_confidence=1-frozen["delta"],
        multiplicity_scope="32 threshold/tolerance pairs for this single frozen primary/scorer",
        calibration_design_assertion="100 independent identically distributed samples from the intended ID deployment law",
        cost_timing_used_for_threshold_selection=False, test_labels_read=False,
        all_fallback_is_valid=True, continuum_guarantee=False, ood_guarantee=False)
    seal_json(out / "calibrated_policies.json", result)
    return result


def verify_calibration(root, frozen):
    root = Path(root)
    out = root / "risk_policy" / "calibration"
    result = read_sealed(out / "calibrated_policies.json")
    if result["risk_freeze_sha256"] != digest(root / "risk_policy" / "risk_freeze.json"):
        raise RuntimeError("Risk freeze changed after calibration")
    checks = [(out / "scores_before_labels.npz", "scores_before_labels_sha256"),
              (out / "calibration_decisions.npz", "decisions_sha256"),
              (root / "calibration_evaluation" / "predictions.npz", "predictions_sha256"),
              (root / "calibration_evaluation" / "primary_risk_features.npz", "features_sha256"),
              (root / "calibration_evaluation" / "evaluation_report.json", "evaluation_report_sha256"),
              (root / "calibration" / "records.json", "records_sha256")]
    for path, key in checks:
        if digest(path) != result[key]:
            raise RuntimeError("Calibration artifact changed: " + str(path))
    if [p["eps"] for p in result["policies"]] != frozen["tolerances"]:
        raise RuntimeError("Calibrated policy tolerance grid changed")
    return result


def evaluate_frozen(root):
    root = Path(root)
    _, frozen = verify_risk_freeze(root)
    calibration = verify_calibration(root, frozen)
    out = root / "risk_policy" / "test_evaluation"
    if out.exists():
        raise RuntimeError("Test phase already exists; refusing repeated evaluation")
    forbidden = frozen["development_ids"] + calibration["calibration_ids"]
    ids, splits, features, evidence = stage_features(root, "test", frozen, forbidden)
    scorer = joblib.load(root / "risk_policy" / frozen["scorer_file"])
    scores = positive_scores(scorer, features)
    policies = calibration["policies"]
    accepted = np.stack([sr.acceptance_mask(policy, scores) for policy in policies])
    out.mkdir()
    write_json_new(out / "started.json", dict(started_utc=stamp(), phase="test"))
    # Decisions are immutable before any test reference labels or timings load.
    np.savez_compressed(out / "decisions_before_labels_and_timings.npz", ids=ids,
        splits=splits, scores=scores, tolerances=frozen["tolerances"],
        accepted=accepted, needs_refinement=~accepted)
    prediction_path = root / "test_evaluation" / "predictions.npz"
    errors = reference_errors(prediction_path, ids, splits, frozen["primary_model"])
    metrics = []
    for policy in policies:
        for split in sorted(set(splits.tolist())):
            mask = splits == split
            distribution = "iid" if split == "test_ID" else "shifted"
            metric = sr.evaluate_policy(policy, scores[mask], errors[mask], distribution=distribution)
            metrics.append(dict(eps=policy["eps"], split=split, **metric))
    np.savez_compressed(out / "test_errors.npz", ids=ids, splits=splits, errors=errors)
    result = dict(schema_version=1, evaluated_utc=stamp(), primary_model=frozen["primary_model"],
        risk_freeze_sha256=digest(root / "risk_policy" / "risk_freeze.json"),
        calibrated_policies_sha256=digest(root / "risk_policy" / "calibration" / "calibrated_policies.json"),
        predictions_sha256=digest(prediction_path),
        decisions_sha256=digest(out / "decisions_before_labels_and_timings.npz"),
        errors_sha256=digest(out / "test_errors.npz"), **evidence, metrics=metrics,
        test_selection_performed=False, timings_used_for_decisions=False,
        reporting="All four fixed tolerances and all splits are retained, including always-fallback policies",
        confidence_scope="Calibration family confidence is 95%; descriptive test intervals are pointwise 95%, not simultaneous",
        reference_scope="Fallback error is zero only relative to the specified numerical reference",
        ood_guarantee=False, continuum_guarantee=False)
    seal_json(out / "policy_test_report.json", result)
    return result


def report_costs(root, costs_path):
    """Optional later accounting; cannot change previously saved accept flags."""
    root, costs_path = Path(root), Path(costs_path)
    _, frozen = verify_risk_freeze(root)
    calibration = verify_calibration(root, frozen)
    out = root / "risk_policy" / "test_evaluation"
    destination = out / "cost_report.json"
    if destination.exists():
        raise RuntimeError("Cost report already exists; refusing overwrite")
    report = read_sealed(out / "policy_test_report.json")
    decisions_path = out / "decisions_before_labels_and_timings.npz"
    errors_path = out / "test_errors.npz"
    if digest(decisions_path) != report["decisions_sha256"] or digest(errors_path) != report["errors_sha256"]:
        raise RuntimeError("Saved test decisions/errors changed before cost reporting")
    with np.load(decisions_path, allow_pickle=False) as archive:
        ids, splits, scores, accepted = (archive[k] for k in ("ids", "splits", "scores", "accepted"))
    with np.load(errors_path, allow_pickle=False) as archive:
        errors = archive["errors"]
    with np.load(costs_path, allow_pickle=False) as archive:
        if not np.array_equal(archive["ids"].astype(str), ids):
            raise ValueError("Timing cases/order must exactly match frozen test decisions")
        costs = {k: np.asarray(archive[k], dtype=float) for k in
                 ("input_seconds", "reference_seconds", "prediction_seconds")}
    for name, values in costs.items():
        if values.shape != (len(ids),) or not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError(name + " must be finite, nonnegative, and per case")
    metrics = []
    for j, policy in enumerate(calibration["policies"]):
        if not np.array_equal(sr.acceptance_mask(policy, scores), accepted[j]):
            raise RuntimeError("Policy differs from previously persisted decisions")
        for split in sorted(set(splits.tolist())):
            mask = splits == split
            metric = sr.evaluate_policy(policy, scores[mask], errors[mask],
                distribution="iid" if split == "test_ID" else "shifted",
                input_cost=costs["input_seconds"][mask],
                reference_cost=costs["reference_seconds"][mask],
                prediction_cost=costs["prediction_seconds"][mask])
            metrics.append(dict(eps=policy["eps"], split=str(split), accepted=metric["accepted"],
                                fallback=metric["fallback"], cost=metric["cost"]))
    result = dict(cost_reported_utc=stamp(), costs_source_sha256=digest(costs_path),
                  decisions_sha256=report["decisions_sha256"],
                  policy_test_report_sha256=digest(out / "policy_test_report.json"), metrics=metrics,
                  decisions_changed=False, offline_cost_included=False,
                  prediction_cost_requirement="include correction, feature construction and risk scorer time",
                  accounting="every case pays all input FE and prediction costs; every rejected case also pays reference solve")
    seal_json(destination, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze-score", "calibrate", "evaluate", "report-costs"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--costs-npz", type=Path)
    args = parser.parse_args()
    if args.action == "report-costs":
        if args.costs_npz is None:
            parser.error("report-costs requires --costs-npz")
        result = report_costs(args.root, args.costs_npz)
    else:
        if args.costs_npz is not None:
            parser.error("--costs-npz is only valid with report-costs")
        result = {"freeze-score": freeze_score, "calibrate": calibrate_frozen,
                  "evaluate": evaluate_frozen}[args.action](args.root)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
