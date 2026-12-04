"""Finite-grid selective refinement with exact binomial calibration bounds.

The correction model, nonnegative score function, tolerance grid and threshold
grid must be fixed before independently sampled calibration labels are inspected.
Scores increase with predicted difficulty. Finite scores <= threshold are
accepted; all non-finite scores fall back to the numerical reference solution.

No continuum or distribution-shift guarantee is supplied. All errors and risk
claims are relative to the specified numerical reference on the calibration
distribution. This module never fits a correction or error-prediction model.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np
from scipy.stats import beta


DEFAULT_TOLERANCES = (0.0025, 0.005, 0.01, 0.02)
DEFAULT_THRESHOLD_QUANTILES = (0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 1.0)


def _count_pair(k, n):
    if isinstance(k, bool) or isinstance(n, bool) or int(k) != k or int(n) != n:
        raise ValueError("Binomial counts must be integers")
    k, n = int(k), int(n)
    if n < 0 or k < 0 or k > n:
        raise ValueError("Counts require 0 <= failures <= observations")
    return k, n


def clopper_pearson_upper(failures, observations, delta):
    """Exact one-sided upper confidence bound with confidence 1-delta.

    An empty accepted set has upper bound 1, never zero. Zero observed errors
    have bound 1-delta**(1/n), computed stably with expm1.
    """
    k, n = _count_pair(failures, observations)
    if not 0 < delta < 1:
        raise ValueError("delta must lie in (0,1)")
    if n == 0 or k == n:
        return 1.0
    if k == 0:
        return float(-np.expm1(np.log(delta)/n))
    return float(beta.ppf(1-delta, k+1, n-k))


def clopper_pearson_interval(failures, observations, confidence=0.95):
    """Two-sided exact descriptive interval; [0,1] for no observations."""
    k, n = _count_pair(failures, observations)
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie in (0,1)")
    if n == 0:
        return [0.0, 1.0]
    tail = (1-confidence)/2
    lower = 0.0 if k == 0 else float(beta.ppf(tail, k, n-k+1))
    upper = 1.0 if k == n else float(beta.ppf(1-tail, k+1, n-k))
    return [lower, upper]


def minimum_zero_failure_count(alpha=0.10, delta=0.05, total_hypotheses=32):
    """Minimum accepted count needed for certification when failures=0."""
    _validate_risk_inputs(alpha, delta, total_hypotheses)
    return int(math.ceil(math.log(delta/total_hypotheses)/math.log1p(-alpha)))


def _validate_risk_inputs(alpha, delta, total_hypotheses):
    if not 0 < alpha < 1 or not 0 < delta < 1:
        raise ValueError("alpha and delta must lie in (0,1)")
    if (isinstance(total_hypotheses, bool) or
            int(total_hypotheses) != total_hypotheses or total_hypotheses < 1):
        raise ValueError("total_hypotheses must be a positive integer")


def _scores(values, name="scores"):
    a = np.asarray(values, dtype=float)
    if a.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if np.any(a[np.isfinite(a)] < 0):
        raise ValueError(f"{name} must be nonnegative when finite")
    return a


def _errors(values, n):
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or len(a) != n or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError("errors must be a finite nonnegative vector matching scores")
    return a


def fixed_thresholds(scores_selection, quantiles=DEFAULT_THRESHOLD_QUANTILES):
    """Construct the grid from TRAINING/SELECTION scores, never calibration.

    Non-finite selection scores cannot define a finite threshold and are omitted
    from the quantile calculation. Duplicated quantiles remain in the grid;
    counting all of them in the family-wise allocation is conservative.
    """
    score = _scores(scores_selection, "scores_selection")
    score = score[np.isfinite(score)]
    q = np.asarray(quantiles, dtype=float)
    if len(score) == 0:
        raise ValueError("No finite selection scores to define thresholds")
    if q.ndim != 1 or not len(q) or not np.isfinite(q).all() or np.any((q < 0)|(q > 1)):
        raise ValueError("quantiles must be a nonempty vector in [0,1]")
    if np.any(np.diff(q) < 0):
        raise ValueError("quantiles must be sorted")
    return np.quantile(score, q, method="linear")


def calibrate(scores_cal, errors_cal, thresholds, eps, alpha=0.10,
              delta=0.05, total_hypotheses=32, acceptance_values=None):
    """Select a threshold using simultaneous one-sided exact risk bounds.

    total_hypotheses must cover EVERY inspected threshold/tolerance pair and
    any additional model/policy alternatives chosen using these calibration
    labels. The default 32 covers eight thresholds at four fixed tolerances for
    ONE already-fixed correction/score model. Independent IID calibration
    samples from the intended deployment distribution are required.

    acceptance_values optionally supplies a nonnegative, already-known cost
    avoided when each calibration case is accepted (e.g. reference solve time).
    Among qualified candidates select greatest estimated savings, then largest
    accepted count. Without values, select largest accepted count. If no bound
    qualifies, the policy is always_fallback and no accepted-risk claim is made.
    """
    _validate_risk_inputs(alpha, delta, total_hypotheses)
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a finite positive relative-error tolerance")
    scores = _scores(scores_cal, "scores_cal")
    errors = _errors(errors_cal, len(scores))
    grid = np.asarray(thresholds, dtype=float)
    if (grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all()
            or np.any(grid < 0)):
        raise ValueError("thresholds must be a nonempty finite nonnegative vector")
    if len(grid) > total_hypotheses:
        raise ValueError("total_hypotheses cannot be smaller than this threshold grid")
    if acceptance_values is None:
        values = np.ones(len(scores))
        criterion = "maximum_calibration_acceptance"
    else:
        values = np.asarray(acceptance_values, dtype=float)
        if values.ndim == 0:
            values = np.full(len(scores), float(values))
        if values.shape != scores.shape or not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("acceptance_values must be nonnegative finite costs matching scores")
        criterion = "maximum_estimated_avoided_reference_cost"
    allocated_delta = float(delta/total_hypotheses)
    records = []
    for i, threshold in enumerate(grid):
        accepted = np.isfinite(scores) & (scores <= threshold)
        n = int(accepted.sum())
        k = int(np.sum(accepted & (errors > eps)))
        upper = clopper_pearson_upper(k, n, allocated_delta)
        records.append({
            "grid_index": i, "threshold": float(threshold),
            "accepted": n, "failures": k,
            "empirical_conditional_failure_rate": float(k/n) if n else None,
            "conditional_failure_upper_bound": upper,
            "qualifies": bool(n > 0 and upper <= alpha),
            "selection_value": float(values[accepted].sum()),
        })
    eligible = [r for r in records if r["qualifies"]]
    selected = max(eligible, key=lambda r: (r["selection_value"], r["accepted"],
                                           r["threshold"], -r["grid_index"])) if eligible else None
    return {
        "status": "certified_selective" if selected is not None else "always_fallback",
        "threshold": selected["threshold"] if selected is not None else None,
        "selected_grid_index": selected["grid_index"] if selected is not None else None,
        "eps": float(eps), "alpha": float(alpha), "delta": float(delta),
        "total_hypotheses": int(total_hypotheses),
        "per_hypothesis_delta": allocated_delta,
        "calibration_size": len(scores),
        "calibration_nonfinite_scores": int(np.sum(~np.isfinite(scores))),
        "calibration_accepted": selected["accepted"] if selected else 0,
        "calibration_failures": selected["failures"] if selected else 0,
        "selected_conditional_failure_upper_bound": (
            selected["conditional_failure_upper_bound"] if selected else None),
        "eligible_thresholds": len(eligible),
        "selection_criterion": criterion,
        "thresholds": grid.tolist(),
        "threshold_grid_sha256": hashlib.sha256(
            json.dumps(grid.tolist(), separators=(",", ":")).encode()).hexdigest(),
        "threshold_diagnostics": records,
        "minimum_accepted_if_zero_failures": minimum_zero_failure_count(
            alpha, delta, total_hypotheses),
        "risk_scope": "conditional failure among accepted cases on the calibration distribution",
        "error_reference": "specified numerical reference, not exact continuum or physical truth",
        "assumptions": "fixed model, score and finite grid; independent IID calibration; multiplicity includes all choices",
        "ood_guarantee": False,
    }


def acceptance_mask(policy, scores):
    """Apply an already calibrated policy without any reference labels."""
    scores = _scores(scores)
    if policy["status"] == "always_fallback":
        return np.zeros(len(scores), dtype=bool)
    if policy["status"] != "certified_selective" or policy["threshold"] is None:
        raise ValueError("Unknown or malformed policy")
    threshold = float(policy["threshold"])
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Calibrated threshold must be finite and nonnegative")
    return np.isfinite(scores) & (scores <= threshold)


def _summary_error(errors):
    if not len(errors):
        return {"median": None, "p90": None, "maximum": None}
    return {"median": float(np.median(errors)),
            "p90": float(np.quantile(errors, .9)), "maximum": float(np.max(errors))}


def _cost_vector(value, n, name):
    result = np.asarray(value, dtype=float)
    if result.ndim == 0:
        result = np.full(n, float(result))
    if result.shape != (n,) or not np.isfinite(result).all() or np.any(result < 0):
        raise ValueError(f"{name} must be a nonnegative finite scalar or length-n vector")
    return result


def evaluate_policy(policy, scores_test, errors_test, confidence=0.95,
                    distribution="iid", input_cost=None, reference_cost=None,
                    prediction_cost=None):
    """Describe an untouched test sample; never select/refit the policy here.

    errors_test are errors of the correction BEFORE fallback, for every case.
    For fallback cases the final policy error is zero only relative to the same
    numerical reference. Solver failure must be handled separately upstream.
    Exact test intervals are descriptive and do not tune the policy.

    Optional costs must ALL be supplied in the same units (normally seconds).
    Every case pays input FE plus prediction cost; rejected cases additionally
    pay reference cost. Baseline direct FE pays reference cost alone.
    """
    if distribution not in {"iid", "shifted", "unspecified"}:
        raise ValueError("distribution must be iid, shifted or unspecified")
    scores = _scores(scores_test, "scores_test")
    errors = _errors(errors_test, len(scores))
    accepted = acceptance_mask(policy, scores)
    n = len(scores)
    na = int(accepted.sum())
    bad = accepted & (errors > policy["eps"])
    failures = int(bad.sum())
    final_errors = np.where(accepted, errors, 0.0)
    iid_scope = distribution == "iid" and policy["status"] == "certified_selective"
    result = {
        "policy_status": policy["status"], "test_distribution": distribution,
        "test_size": n, "accepted": na, "fallback": n-na,
        "acceptance_fraction": float(na/n) if n else None,
        "nonfinite_scores_rejected": int(np.sum(~np.isfinite(scores))),
        "accepted_failures": failures,
        "accepted_conditional_failure_rate": float(failures/na) if na else None,
        "accepted_conditional_failure_interval": clopper_pearson_interval(failures, na, confidence),
        "empirical_accepted_risk_exceeds_alpha": bool(failures/na > policy["alpha"]) if na else None,
        "full_policy_failures": failures,
        "full_policy_failure_rate": float(failures/n) if n else None,
        "full_policy_failure_interval": clopper_pearson_interval(failures, n, confidence),
        "interval_confidence": float(confidence),
        "interval_assumption": "independent IID test observations; intervals do not certify distribution transfer",
        "corrected_error_all_cases": _summary_error(errors),
        "corrected_error_accepted_cases": _summary_error(errors[accepted]),
        "final_policy_error_relative_to_numerical_reference": _summary_error(final_errors),
        "calibration_guarantee_applicable": iid_scope,
        "calibration_bound": policy["selected_conditional_failure_upper_bound"] if iid_scope else None,
        "ood_guarantee": False,
        "test_intervals_used_for_selection": False,
        "reference_scope": "fallback error is zero only against the specified numerical reference",
    }
    supplied = [input_cost is not None, reference_cost is not None, prediction_cost is not None]
    if any(supplied) and not all(supplied):
        raise ValueError("Supply input_cost, reference_cost and prediction_cost together")
    if all(supplied):
        inputs = _cost_vector(input_cost, n, "input_cost")
        reference = _cost_vector(reference_cost, n, "reference_cost")
        prediction = _cost_vector(prediction_cost, n, "prediction_cost")
        total = inputs + prediction + (~accepted)*reference
        baseline_sum, policy_sum = float(reference.sum()), float(total.sum())
        result["cost"] = {
            "input_total": float(inputs.sum()), "prediction_total": float(prediction.sum()),
            "fallback_reference_total": float(reference[~accepted].sum()),
            "policy_total": policy_sum, "direct_reference_total": baseline_sum,
            "net_savings": baseline_sum-policy_sum,
            "speedup_direct_over_policy": baseline_sum/policy_sum if policy_sum else None,
            "policy_mean": float(total.mean()) if n else None,
            "reference_mean": float(reference.mean()) if n else None,
            "accounting": "all inputs and predictions plus reference fallback; no offline cost included",
        }
    return result
