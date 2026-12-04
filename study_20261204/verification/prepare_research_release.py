#!/usr/bin/env python3
"""Audit and stage the 2026-12-04 research extension from an explicit allowlist.

Standard library only. Never executes project code, loads pickles, launches a
solver, changes source files, contacts GitHub, or writes inside an existing repo.
See release_export_plan.md for the recipe schema and the limits of verification.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import shutil
import sys

REPOSITORY = "https://github.com/tipu0003/perforated-web-compliance"
BASE_COMMIT = "d0df7540a396d146b3bd96613f08290e805c6411"
PREFIX = "study_20261204"
CAUTION_BYTES, HARD_BYTES = 20 * 1024**2, 100 * 1024**2
CATEGORIES = {"source", "design", "operator", "raw_port", "lock", "model",
              "statistics", "native_figure", "figure", "solver_evidence",
              "failed_provenance", "protocol", "verification", "documentation"}
SUFFIXES = {".py", ".json", ".csv", ".txt", ".inp", ".inc", ".mac", ".cdb",
            ".out", ".log", ".err", ".sha256", ".md", ".npz", ".npy",
            ".joblib", ".png", ".svg", ".flag", ".yaml", ".yml", ".toml"}
TEXT_SUFFIXES = SUFFIXES - {".npz", ".npy", ".joblib", ".png"}
RESERVED = {"README.md", "release_manifest.json", "SHA256SUMS", "release_verification.json"}
ENTRY_FIELDS = {"source", "path", "category", "sha256", "origin", "reviewed_public", "description", "large_file_reason", "bytes"}
GATES = {"plane_fe_acceptance", "plane_reference_audit", "plane_mixed_load_validation",
         "plane_native_plot_validation", "shell_fe_acceptance", "shell_reference_audit",
         "shell_mixed_load_validation", "shell_native_plot_validation",
         "independent_numerical_reproduction", "reported_statistics_reproduction",
         "publication_file_review"}
SECRET_PATTERNS = [
    re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(rb"\bgh[pousr]_[A-Za-z0-9]{25,}\b"),
    re.compile(rb"\bgithub_pat_[A-Za-z0-9_]{30,}\b"),
    re.compile(rb"\bAKIA[A-Z0-9]{16}\b"),
    re.compile(rb"(?i)(?:password|access_token|api_key|client_secret)\s*[:=]\s*[\"'][^\"'\s]{12,}[\"']"),
]

class ReleaseError(ValueError):
    pass


def require(value, message):
    if not value:
        raise ReleaseError(message)


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def safe_relative(value):
    require(isinstance(value, str) and value, "Empty/non-string relative path")
    # JSON manifests use portable forward slashes. Metadata references are
    # normalized separately, so original Windows seals can remain unchanged.
    require("\\" not in value and ":" not in value and "\x00" not in value,
            "Nonportable path: " + repr(value))
    parts = value.split("/")
    require(not value.startswith("/") and all(p not in ("", ".", "..") for p in parts),
            "Unsafe relative path: " + repr(value))
    for part in parts:
        require(not part.endswith((" ", ".")), "Ambiguous Windows path: " + value)
        require(not re.search(r'[<>"|?*\x00-\x1f]', part), "Invalid path component: " + value)
        require(part.split(".")[0].upper() not in {"CON", "PRN", "AUX", "NUL", *[f"COM{i}" for i in range(1, 10)], *[f"LPT{i}" for i in range(1, 10)]},
                "Reserved Windows path: " + value)
    return value


def safe_source(root, relative):
    safe_relative(relative)
    root = Path(root).resolve(strict=True)
    path = root
    for part in relative.split("/"):
        path = path / part
        require(not path.is_symlink(), "Symlink source is not allowed: " + relative)
        require(not getattr(path, "is_junction", lambda: False)(), "Junction source is not allowed: " + relative)
    require(path.resolve(strict=True).is_relative_to(root), "Source escapes root: " + relative)
    require(path.is_file(), "Expected a regular file: " + relative)
    return path


def metadata_path(base, value):
    require(isinstance(value, str) and value, "Invalid dependency path")
    value = value.replace("\\", "/")
    require(not value.startswith("/") and ":" not in value, "Absolute metadata dependency")
    return safe_relative(posixpath.normpath(posixpath.join(base, value)))


def read_json(path, allow_nonfinite=False):
    # Archived failed-comparator metrics may contain JSON NaN/Infinity. Keep
    # those original bytes; strict parsing remains required for the recipe.
    def reject(x):
        if allow_nonfinite:
            return {"NaN": float("nan"), "Infinity": float("inf"), "-Infinity": -float("inf")}[x]
        raise ReleaseError("Non-standard JSON constant: " + x)
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_constant=reject)


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def scan_generated_text(text, label):
    data = text.encode("utf-8")
    require(not any(pattern.search(data) for pattern in SECRET_PATTERNS), "Potential credential in generated " + label + "; value withheld")


def scan_file(path, entry):
    public = entry["path"]
    parts = {p.lower() for p in PurePosixPath(public).parts}
    require(not parts & {".git", ".ssh", ".aws", "__pycache__", "node_modules", "upload", "uploaded_papers", "bibliography_audit"},
            "Excluded directory in release: " + public)
    name = Path(public).name.lower()
    require(not name.startswith(".env") and "license_server" not in name and "credential" not in name,
            "Potential secret/configuration file: " + public)
    suffix = Path(public).suffix.lower()
    require(suffix in SUFFIXES or name in {"license", "licence", "notice"}, "Disallowed file type: " + public)
    require(entry.get("category") in CATEGORIES, "Unknown category: " + public)
    require(entry.get("origin") == "author" and entry.get("reviewed_public") is True,
            "Public ownership/content review missing: " + public)
    require(isinstance(entry.get("description"), str) and entry["description"].strip(), "Missing file purpose: " + public)
    size = path.stat().st_size
    require(size < HARD_BYTES, "File reaches/exceeds the 100 MiB release limit: " + public)
    if size > CAUTION_BYTES:
        require(isinstance(entry.get("large_file_reason"), str) and entry["large_file_reason"].strip(),
                "File exceeds 20 MiB without reviewed exception: " + public)
    if suffix in TEXT_SUFFIXES or name in {"license", "licence", "notice"}:
        # Chunked scan keeps memory bounded even for large solver logs.
        carry = b""
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                data = carry + block
                require(not any(pattern.search(data) for pattern in SECRET_PATTERNS),
                        "Potential credential found; review locally (value withheld): " + public)
                carry = data[-4096:]
    if entry["category"] == "native_figure":
        require(suffix == ".png", "Native figure must be an authored PNG: " + public)
        with path.open("rb") as stream:
            require(stream.read(8) == b"\x89PNG\r\n\x1a\n", "Invalid PNG signature: " + public)
    return size


class Audit:
    def __init__(self, recipe, source_root):
        self.recipe = recipe
        self.root = Path(source_root)
        self.entries = {}
        self.paths = {}
        self.hashes = {}
        self.sizes = {}
        self.errors = []
        self.passed = []

    def attempt(self, name, fn):
        try:
            fn()
            self.passed.append(name)
        except (ReleaseError, OSError, KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            self.errors.append({"check": name, "error": str(exc)})

    def file(self, name):
        name = safe_relative(name)
        require(name in self.paths, "Required file absent or invalid: " + name)
        return self.paths[name]

    def doc(self, name):
        return read_json(self.file(name), allow_nonfinite=True)

    def bind(self, expected, name):
        self.file(name)
        require(re.fullmatch(r"[0-9a-f]{64}", str(expected)) is not None,
                "Invalid dependency hash for " + name)
        require(expected == self.hashes[name], "Changed dependency: " + name)

    def hash_map(self, mapping, base):
        require(isinstance(mapping, dict) and mapping, "Missing dependency hash map")
        for name, expected in mapping.items():
            self.bind(expected, metadata_path(base, name))

    def seal(self, name, side=None):
        side = side or name + ".sha256"
        require(self.file(side).read_text(encoding="ascii").strip() == self.hashes[name], "Invalid/missing seal: " + name)

    def evaluate_report(self, base, stage, lock):
        name = f"{base}/{stage}_evaluation/evaluation_report.json"
        d = self.doc(name)
        require(d["stage"] == stage and d["reference_level"] == lock["reference_level"], "Evaluation stage/reference mismatch")
        require(d["case_family"] == lock["case_family"] and d["primary_model"] == lock["primary_model"], "Evaluation model/family mismatch")
        self.bind(d["lock_sha256"], base + "/locked_model_selection.json")
        self.bind(d["data_sha256"], f"{base}/{stage}/records.json")
        self.file(f"{base}/{stage}_evaluation/predictions.npz")
        rows = self.doc(f"{base}/{stage}/records.json")
        ids = {r["id"] for r in rows}
        require(len(ids) == d["count"], "Evaluation count does not match operators")
        require(not ids & set(lock["refit_ids"]), "Held-out identities overlap refit")
        split_by_id = {}
        seen = set()
        for r in rows:
            require((r["id"], r["level"]) not in seen, "Duplicate operator in " + stage)
            seen.add((r["id"], r["level"]))
            require(split_by_id.get(r["id"], r["split"]) == r["split"], "Geometry has inconsistent splits")
            split_by_id[r["id"]] = r["split"]
        require(dict(Counter(split_by_id.values())) == d["split_counts"], "Evaluation split counts mismatch")
        return ids

    def study(self, case):
        require(set(self.recipe["studies"]) == {"continuum2d", "shell3d"}, "Unknown/missing study recipe fields")
        spec = self.recipe["studies"][case]
        require(set(spec) == {"root"}, "Unknown study metadata; keep private annotations outside the recipe")
        base = safe_relative(spec["root"])
        reference = {"continuum2d": "refined_reference", "shell3d": "quadratic_reference"}[case]
        lname = base + "/locked_model_selection.json"
        lock = self.doc(lname)
        self.seal(lname, base + "/locked_model_selection.sha256")
        require(lock["case_family"] == case and lock["reference_level"] == reference, "Wrong locked family/reference")
        require(lock.get("calibration_used") is False and lock.get("test_used") is False, "Selector used held-out labels")
        require(lock.get("primary_model") in lock["all_model_keys"], "Primary is not in the locked models")
        require(isinstance(lock.get("selection_rationale"), str) and lock["selection_rationale"].strip(), "Primary selection rationale missing")
        require(len(set(lock["refit_ids"])) == lock["refit_n"], "Refit identities are missing/duplicated")
        require(set(lock["selection_ids"]) <= set(lock["refit_ids"]), "Selection/refit identity mismatch")
        self.bind(lock["model_sha256"], metadata_path(base, lock["model_file"]))
        self.bind(lock["development_data_sha256"], base + "/development/records.json")
        self.hash_map(lock["source_sha256"], base)
        self.bind(lock["uq_development_oof"]["sha256"], metadata_path(base, lock["uq_development_oof"]["path"]))
        selection = self.doc(base + "/development_models/selection_summary.json")
        self.bind(selection["data_sha256"], base + "/development/records.json")
        require(selection["selection_ids"] == lock["selection_ids"], "Selection identities changed after locking")
        calibration_ids = self.evaluate_report(base, "calibration", lock)
        test_ids = self.evaluate_report(base, "test", lock)
        require(not test_ids & calibration_ids, "Test identities overlap calibration")
        rname = base + "/risk_policy/risk_freeze.json"
        r = self.doc(rname)
        self.seal(rname)
        self.bind(r["primary_lock_sha256"], lname)
        self.bind(r["correction_model_sha256"], metadata_path(base, lock["model_file"]))
        require(r["calibration_labels_read"] is False and r["test_labels_read"] is False, "Risk ranking used held-out labels")
        require(r["primary_model"] == lock["primary_model"], "Risk primary differs")
        self.bind(r["scorer_sha256"], metadata_path(base + "/risk_policy", r["scorer_file"]))
        self.bind(r["development_scores_sha256"], base + "/risk_policy/development_scores.npz")
        self.hash_map(r["risk_source_sha256"], base)
        cname = base + "/risk_policy/calibration/calibrated_policies.json"
        c = self.doc(cname)
        self.seal(cname)
        self.bind(c["risk_freeze_sha256"], rname)
        require(c["test_labels_read"] is False and set(c["calibration_ids"]) == calibration_ids, "Invalid calibration identity/label roles")
        require(c["calibration_size"] == len(calibration_ids) == r["expected_calibration_size"], "Calibration count mismatch")
        for field, relative in {
            "predictions_sha256": "calibration_evaluation/predictions.npz",
            "features_sha256": "calibration_evaluation/primary_risk_features.npz",
            "evaluation_report_sha256": "calibration_evaluation/evaluation_report.json",
            "records_sha256": "calibration/records.json",
            "scores_before_labels_sha256": "risk_policy/calibration/scores_before_labels.npz",
            "decisions_sha256": "risk_policy/calibration/calibration_decisions.npz",
        }.items():
            self.bind(c[field], base + "/" + relative)
        tname = base + "/risk_policy/test_evaluation/policy_test_report.json"
        t = self.doc(tname)
        self.seal(tname)
        self.bind(t["risk_freeze_sha256"], rname)
        self.bind(t["calibrated_policies_sha256"], cname)
        require(t["test_selection_performed"] is False and t["timings_used_for_decisions"] is False, "Test policy was selected after labels/timings")
        for field, relative in {
            "predictions_sha256": "test_evaluation/predictions.npz",
            "features_sha256": "test_evaluation/primary_risk_features.npz",
            "evaluation_report_sha256": "test_evaluation/evaluation_report.json",
            "records_sha256": "test/records.json",
            "decisions_sha256": "risk_policy/test_evaluation/decisions_before_labels_and_timings.npz",
            "errors_sha256": "risk_policy/test_evaluation/test_errors.npz",
        }.items():
            self.bind(t[field], base + "/" + relative)
        require(t["ood_guarantee"] is False and t["continuum_guarantee"] is False, "Risk scope exceeds fixed numerical IID study")
        if case == "shell3d":
            self.shell(base, lock)

    def shell(self, base, lock):
        dname = "quadratic_baseline/target_decision.json"
        d = self.doc(dname)
        self.seal(dname)
        require(d["case_family"] == "shell3d" and d["reference_level"] == "quadratic_reference", "Wrong Q8 reference decision")
        require(d["model_selection_started"] is False and d["test_labels_used"] is False, "Q8 reference chosen after selection/test")
        require(d["threshold_pct"] == 0.025 and len(d["audit_results"]) == 6, "Q8 prespecified adoption rule changed")
        require(max(r["fine_to_extra_worst_energy_pct"] for r in d["audit_results"]) <= d["threshold_pct"], "Q8 adoption gate failed")
        self.bind(d["ledger_sha256"], base + "/designs_locked_v2.json")
        self.hash_map(d["source_sha256"], "")
        self.hash_map(d["audit_hashes"], safe_relative(d["audit_path"].replace("\\", "/")))
        self.bind(lock["reference_decision_sha256"], dname)
        self.bind(lock["merged_data_manifest_sha256"], base + "/development/merge_manifest.json")
        for stage in ("development", "calibration", "test"):
            mname = f"{base}/{stage}/merge_manifest.json"
            m = self.doc(mname)
            self.seal(mname)
            require(m["stage"] == stage and m["reference_level"] == "quadratic_reference", "Wrong Q8 merged stage")
            self.bind(m["reference_decision_sha256"], dname)
            self.bind(m["merged_records_sha256"], f"{base}/{stage}/records.json")
            self.hash_map(m["input_sha256"], "")
            self.file(f"{base}/{stage}/records_p1.json")
            qbase = "quadratic_baseline/q8_" + stage
            self.file(qbase + "/complete.flag")
            for suffix in ("execution_plan.json", "summary.json", "records.json"):
                self.doc(qbase + "/" + suffix)
                self.seal(qbase + "/" + suffix)
            self.bind(self.doc(qbase + "/summary.json")["record_sha256"], qbase + "/records.json")
        pname = base + "/locked_partial_studies.json"
        p = self.doc(pname)
        self.seal(pname)
        require(p["reference_level"] == "quadratic_reference" and p["calibration_used"] is False and p["test_used"] is False, "Partial study not independently frozen")
        require(p["no_automatic_partial_primary"] is True and p["risk_policy"] == "none", "Partial scope changed")
        self.bind(p["primary_lock_sha256"], base + "/locked_model_selection.json")
        self.bind(p["reference_decision_sha256"], dname)
        self.bind(p["model_sha256"], metadata_path(base, p["model_file"]))
        self.bind(p["development_data_sha256"], base + "/development/records.json")
        require(set(p["refit_ids"]) == set(lock["refit_ids"]), "Partial/full refit identities differ")
        self.hash_map(p["source_sha256"], base)
        self.hash_map(p["selection_artifact_sha256"], base)
        ename = base + "/partial_test_evaluation/evaluation_report.json"
        e = self.doc(ename)
        self.seal(ename)
        self.bind(e["partial_lock_sha256"], pname)
        self.bind(e["test_data_sha256"], base + "/test/records.json")
        self.bind(e["predictions_sha256"], base + "/partial_test_evaluation/predictions.npz")
        aname = base + "/q8_reference_audit_evaluation/report.json"
        a = self.doc(aname)
        self.seal(aname)
        self.bind(a["audit_records_sha256"], "quadratic_baseline/q8_reference_audit/records.json")
        self.hash_map(a["prediction_sha256"], base)
        require(a["selected_ids"] and a["rows"] > 0, "Missing final reference audit")
        self.file(base + "/q8_reference_audit_evaluation/direct_frozen_prediction_errors.csv")

    def gate(self, name):
        gates = self.recipe.get("gates", [])
        matches = [g for g in gates if g.get("id") == name]
        require(len(matches) == 1, "Missing/duplicate required gate: " + name)
        g = matches[0]
        require(set(g) <= {"id", "file", "evidence_base", "assertions"}, "Unknown gate recipe fields")
        value = self.doc(g["file"])
        require(value.get("gate_id") == name and value.get("status") == "passed" and value.get("completed") is True, "Gate lacks a named completed success certificate: " + name)
        require(isinstance(g.get("assertions"), list) and g["assertions"], "Gate has no explicit checks: " + name)
        for assertion in g["assertions"]:
            require(set(assertion) == {"pointer", "equals"}, "Unknown assertion fields")
            pointer = assertion["pointer"]
            require(isinstance(pointer, str) and pointer.startswith("/"), "Expected JSON pointer in gate")
            observed = value
            for part in pointer.split("/")[1:]:
                part = part.replace("~1", "/").replace("~0", "~")
                observed = observed[int(part)] if isinstance(observed, list) else observed[part]
            require(not isinstance(observed, float) or math.isfinite(observed), "Nonfinite gate acceptance value")
            require(observed == assertion["equals"] and type(observed) is type(assertion["equals"]), "Gate assertion failed: " + name + pointer)
        # Gates must bind the concrete input evidence, not merely contain pass=true.
        mapping = value.get("evidence_sha256")
        self.hash_map(mapping, g.get("evidence_base", ""))

    def provenance(self):
        p = self.doc(self.recipe["provenance_index"])
        require(p.get("inventory_review_complete") is True, "Run census has not been reviewed")
        require(isinstance(p.get("runs"), list) and p["runs"], "Run census missing")
        ids = set()
        stages = set()
        for run in p["runs"]:
            require(run["run_id"] not in ids, "Duplicate run in provenance census")
            ids.add(run["run_id"])
            require(run["status"] in {"accepted", "rejected", "superseded"}, "Unresolved run in release census")
            require(isinstance(run.get("reason"), str) and run["reason"].strip(), "Run acceptance/failure reason missing")
            evidence = run["evidence_files"]
            require(isinstance(evidence, list) and evidence, "Run has no raw evidence")
            for name in evidence:
                self.file(name)
            if run["status"] != "accepted":
                require(any(self.entries[n]["category"] == "failed_provenance" for n in evidence), "Rejected/superseded run lacks retained failure provenance")
            else:
                stages.add((run["case_family"], run["stage"]))
                require(run.get("operator_files") and run.get("raw_port_files"), "Accepted run lacks operators/raw ports")
                for name in run["operator_files"] + run["raw_port_files"]:
                    self.file(name)
        expected = {(case, stage) for case in ("continuum2d", "shell3d") for stage in ("development", "calibration", "test", "reference_audit")}
        require(expected <= stages, "Accepted stage missing from provenance census: " + repr(sorted(expected - stages)))

    def run(self):
        r = self.recipe
        require(set(r) <= {"schema_version", "repository", "base_commit", "extension", "release_status", "files", "studies", "gates", "provenance_index", "reproduction_guide"}, "Unknown top-level recipe fields; avoid publishing local-only metadata")
        require(r.get("schema_version") == 1, "Unsupported recipe schema")
        require(r.get("repository") == REPOSITORY and r.get("base_commit") == BASE_COMMIT and r.get("extension") == PREFIX, "Repository/base/extension mismatch")
        require(r.get("release_status") in {"draft", "final"}, "Invalid release status")
        require(isinstance(r.get("files"), list), "Explicit files list is required")
        names = set()
        for entry in r["files"]:
            def check(e=entry):
                require(set(e) <= ENTRY_FIELDS, "Unknown file-entry fields; keep private annotations outside the public recipe")
                public = safe_relative(e["path"])
                require(public.casefold() not in {p.casefold() for p in RESERVED} and public.casefold() not in names, "Duplicate/reserved release path: " + public)
                names.add(public.casefold())
                path = safe_source(self.root, e["source"])
                size = scan_file(path, e)
                actual = sha256(path)
                require(re.fullmatch(r"[0-9a-f]{64}", str(e.get("sha256"))) is not None and e["sha256"] == actual, "Missing/changed allowlist SHA-256: " + public)
                self.entries[public], self.paths[public], self.hashes[public], self.sizes[public] = e, path, actual, size
            self.attempt("file:" + str(entry.get("path", "?")), check)
        # Always report final readiness, including for a draft; never infer it
        # from the presence of a flag or a positive scientific result.
        for case in ("continuum2d", "shell3d"):
            self.attempt("locked-study:" + case, lambda c=case: self.study(c))
        for gate in sorted(GATES):
            self.attempt("gate:" + gate, lambda g=gate: self.gate(g))
        self.attempt("accepted-and-failed-run-census", self.provenance)
        self.attempt("reproduction-guide", lambda: self.file(r["reproduction_guide"]))
        self.attempt("exporter-included", lambda: require(any(v == sha256(Path(__file__)) for k, v in self.hashes.items() if self.entries[k]["category"] == "verification"), "The exact reviewed exporter must be included"))
        return {"schema_version": 1, "checked_utc": datetime.now(timezone.utc).isoformat(),
                "release_status": r["release_status"], "ready_for_final_export": not self.errors,
                "file_count": len(self.paths), "total_bytes": sum(self.sizes.values()),
                "files_over_20_MiB": [p for p, s in self.sizes.items() if s > CAUTION_BYTES],
                "category_counts": dict(Counter(e["category"] for e in self.entries.values())),
                "passed_checks": self.passed, "errors": self.errors,
                "scope": "Allowlist integrity, dependency locks, role declarations and supplied evidence gates; independent numerical checks are supplied evidence, not recomputed by this exporter."}


def make_readme(recipe, report):
    guide = recipe["reproduction_guide"]
    exporter_hash = sha256(Path(__file__))
    exporter = next(e["path"] for e in recipe["files"] if e["sha256"] == exporter_hash and e["category"] == "verification")
    return f"""# Retained-compliance study: 4 December 2026 extension

Rupesh Kumar Tipu, Department of Civil Engineering, Dayananda Sagar College of Engineering, Bengaluru, India. Correspondence: tipu0003@gmail.com.

This directory archives the separate two-dimensional continuum and six-port shell studies. The original repository study remains at commit `{BASE_COMMIT}`. Its geometry set, split, model and reported errors describe a different experiment and must not be pooled with this extension. The original repository files remain unchanged.

## Physical scope and units

The calculations concern small-displacement, static, linear-elastic retained compliance of perforated steel-web idealizations. The learned objects map specified work-conjugate loads to retained responses; they do not predict complete displacement or stress fields. Native field plots come from their recorded ANSYS solves or explicitly labelled mechanical reconstructions. The study does not establish yielding, buckling, contact, large-deformation or full-beam resistance predictions.

Geometry is in metres, forces in newtons and displacement in metres. Compliance arrays use nm/N. For a force vector `q` in N and a stored matrix `C`, retained displacement is `1e-9*C@q` metres and elastic work is `0.5e-9*q.T@C@q` joules. The material modulus is 200 GPa and Poisson ratio is 0.3. Basis loads have magnitude 10 kN. The plane problem has three ports; shell ports follow Y1, Y2, Y3, Z1, Z2, Z3. Signed interpolation weights enter both loads and observations; negative Q8 corner weights must be retained. Plane Q4 uses downward forces and negative vertical displacement observations; the plane Q8 comparator uses upward forces and positive observations. Their operator signs agree, while their physical fields have opposite loading directions. Shell basis forces and observations use positive Y or Z components.

Legacy `P1` names in filenames denote four-node PLANE182 or SHELL181 models, not triangular P1 elements. Quadratic models use PLANE183 or SHELL281. The plane primary numerical reference uses nominal mesh size 0.02625 m, with 0.01875 m for its further-refinement audit. The adopted shell reference is SHELL281 at nominal 0.04 m; the final reference audit uses 0.02 m. These are numerical reference solutions, not exact continuum truth. Risk statements concern the declared IID calibration law and fixed numerical target; shifted test cases and partial-label models have no corresponding risk certificate.

## Evidence and reproduction

The exact public file allowlist, byte sizes and SHA-256 hashes are in `release_manifest.json` and `SHA256SUMS`. The package contains {report['file_count']} allowlisted research files. The provenance census retains accepted, rejected and superseded research attempts with their reasons; failed runs do not enter accepted operator tables. No uploaded journal PDFs, ANSYS installation files, license configuration or complete solver database collection is included.

Start with [{guide}]({guide}) for the recorded source layout, Python versions, separately installed ANSYS requirements and explicit commands for verifying data, reproducing analysis, retraining and regenerating selected FE examples. Run expensive stages only in a separate working directory. Preserve stage boundaries and locked designs; freeze selection before calibration and test labels. Limit BLAS threads and reserve complete solver/core budgets before launching jobs. Training or FE commands are never run by the export script.

Verify this directory from its parent with the included exporter:

```text
python study_20261204/{exporter} verify --package study_20261204
```

Verification hashes files and checks named JSON dependencies without loading models. Joblib artifacts can execute code when deserialized; load only reviewed, trusted project artifacts in the recorded environment. The supplied independent numerical reproduction report separately checks saved operators, predictions, statistics and stated invariants. Export integrity alone does not establish scientific accuracy or general superiority.

## Interpretation

Selection and confirmation results include all prespecified competing methods and retained failures. Read all metrics, reference resolutions and acquisition costs together. A positive result in one metric does not imply superiority in every metric, geometry regime or cost setting. No DOI is assigned by this export. Cite the repository and the eventual immutable release commit when it exists.
"""


def export(recipe, audit, report, output):
    require(recipe["release_status"] == "final", "Draft recipes cannot be exported as final")
    require(report["ready_for_final_export"], "Final export blocked; inspect the audit errors")
    out = Path(output).absolute()
    require(not out.exists(), "Destination already exists; use a new staging directory")
    require(out.name == PREFIX, "Staging directory must be named " + PREFIX)
    for ancestor in out.parents:
        require(not ancestor.is_symlink() and not getattr(ancestor, "is_junction", lambda: False)(), "Symlink/junction in destination ancestry")
    resolved = out.resolve(strict=False)
    for ancestor in resolved.parents:
        require(not (ancestor / ".git").exists(), "Export into a new staging tree outside every git checkout")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir()
    # A failed copy leaves an incomplete directory; it is not auto-deleted.
    # Presence of release_verification.json with ready=true marks completion.
    for public in sorted(audit.paths):
        source = safe_source(audit.root, audit.entries[public]["source"])
        target = out.joinpath(*public.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
        require(sha256(target) == audit.hashes[public], "Source changed during copy: " + public)
    # Remove local source paths from the public recipe. Every public source
    # points to its own relative file, so the package can be audited on any OS.
    published = {k: v for k, v in recipe.items() if k != "files"}
    published["files"] = [{k: v for k, v in audit.entries[p].items() if k != "source"} | {"source": p, "bytes": audit.sizes[p]} for p in sorted(audit.entries)]
    scan_generated_text(json.dumps(published, ensure_ascii=False, allow_nan=False), "manifest")
    readme = make_readme(recipe, report)
    scan_generated_text(readme, "README")
    write_json(out / "release_manifest.json", published)
    with (out / "README.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(readme)
    checked = Audit(published, out).run()
    require(checked["ready_for_final_export"], "Staged dependency verification failed")
    write_json(out / "release_verification.json", checked)
    checksum_paths = sorted([*audit.paths, "README.md", "release_manifest.json", "release_verification.json"])
    with (out / "SHA256SUMS").open("x", encoding="utf-8", newline="\n") as stream:
        for name in checksum_paths:
            stream.write(sha256(out / name) + "  " + name + "\n")
    verify(out)
    return checked


def verify(package):
    root = Path(package).resolve(strict=True)
    require(root.name == PREFIX, "Unexpected extension directory")
    recipe = read_json(root / "release_manifest.json")
    require(recipe["release_status"] == "final", "Not a final release manifest")
    report = Audit(recipe, root).run()
    require(report["ready_for_final_export"], "Dependency audit failed: " + json.dumps(report["errors"]))
    listed = set()
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        safe_relative(name)
        require(name not in listed, "Duplicate checksum path")
        listed.add(name)
        require(sha256(safe_source(root, name)) == expected, "Checksum mismatch: " + name)
    expected_names = {e["path"] for e in recipe["files"]} | {"README.md", "release_manifest.json", "release_verification.json"}
    require(listed == expected_names, "Checksum inventory differs from manifest")
    actual = set()
    # Directory traversal is solely an unexpected-file check, never a copy list.
    for folder, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            p = Path(folder) / name
            require(not p.is_symlink() and not getattr(p, "is_junction", lambda: False)(), "Symlink/junction in package")
        for name in files:
            actual.add((Path(folder) / name).relative_to(root).as_posix())
    require(actual == expected_names | {"SHA256SUMS"}, "Unexpected/missing package files: " + repr(sorted(actual ^ (expected_names | {"SHA256SUMS"}))))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("audit", "export"):
        p = sub.add_parser(action)
        p.add_argument("--recipe", type=Path, required=True)
        p.add_argument("--source-root", type=Path, required=True)
        p.add_argument("--report", type=Path, help="New local audit JSON; never overwrite")
        if action == "export":
            p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("verify")
    p.add_argument("--package", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "verify":
            report = verify(args.package)
        else:
            recipe = read_json(args.recipe)
            audit = Audit(recipe, args.source_root)
            report = audit.run()
            if args.report:
                write_json(args.report, report)
            if args.action == "export":
                report = export(recipe, audit, report, args.output)
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0 if report["ready_for_final_export"] else 2
    except (ReleaseError, OSError, ValueError, KeyError, TypeError) as exc:
        print("Release blocked: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
