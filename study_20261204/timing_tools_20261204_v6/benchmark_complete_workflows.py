"""Portable, deliberately opt-in wall-time benchmark for complete FEM workflows.

Planning is the default and never launches ANSYS. Run only on an otherwise idle
workstation after the research jobs have finished. Example Windows commands:

  python benchmark_complete_workflows.py --family 2d --ledger campaign_designs_v2.json --output timing_2d
  python benchmark_complete_workflows.py --family 2d --ledger campaign_designs_v2.json --output timing_2d --run
  python benchmark_complete_workflows.py --family shell3d --ledger shell3d/designs_locked_v2.json --output timing_shell --run

Use --source explicitly if the generator lives elsewhere. Each workflow uses
fresh Python workers, one cold ANSYS invocation per worker, and unique files.
Both levels of a correction workflow run inside that one invocation. The
reported FEM wall time includes pool startup, imports, mesh/APDL generation,
input writes, ANSYS startup and solves, matrix parsing/validation, and evidence
writes. It excludes preflight, parent metadata setup and trained-model inference.
Inference must be measured separately and added before claiming method speedup.
No integer-second APDL case timer is used. There is no reference-label reading.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import platform
import random
import re
import statistics
import subprocess
import sys
import threading
import time
import traceback

# Set before any numerical module import, including imports in spawned workers.
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

SCHEMA = "complete-fem-workflow-timing-v1"
SEED = 2026120407
REPETITIONS = 3
WORKFLOWS = {
    "coarse_mid": ["coarse", "mid"],
    "mid_fine": ["mid", "fine"],
    "three_mesh": ["coarse", "mid", "fine"],
    "fineonly": ["fine"],
    "extraonly": ["extra"],
    "referenceonly": None,
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def save_json(path, value):
    """Atomic replacement of this run's own progress file, never solver evidence."""
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(encoded(value))
    temp.replace(path)


def load_generator(path):
    path = Path(path).resolve()
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("timing_fem_generator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_plan(family, ledger, source, mode):
    ledger = Path(ledger)
    if "v2" not in ledger.name.lower():
        raise ValueError("Use the independently sampled v2 design ledger.")
    raw = ledger.read_bytes()
    data = json.loads(raw)
    designs = data["designs"] if isinstance(data, dict) else data
    # Only geometry fields from selection enter this benchmark. No response files.
    selection = sorted((g for g in designs if g.get("split") == "selection"),
                       key=lambda g: g["id"])
    if len(selection) < 16 or len({g["id"] for g in selection}) != len(selection):
        raise ValueError("Expected at least 16 uniquely identified selection geometries.")
    rng = random.Random(SEED)
    chosen = sorted(rng.sample(selection, 16), key=lambda g: g["id"])
    singles = [chosen[i] for i in (0, 5, 10, 15)]
    levels = {k: (v if v else ["refined_reference" if family == "2d" else "extra"])
              for k, v in WORKFLOWS.items()}
    jobs = []
    modes = ["batch", "single"] if mode == "both" else [mode]
    for which in modes:
        for repetition in range(REPETITIONS):
            cases = [(name, None) for name in levels] if which == "batch" else [
                (name, g) for g in singles for name in levels]
            rng.shuffle(cases)
            for name, geometry in cases:
                jobs.append({"index": len(jobs), "mode": which,
                             "repetition": repetition + 1, "workflow": name,
                             "levels": levels[name], "workers": 4 if which == "batch" else 1,
                             "geometry_ids": [g["id"] for g in chosen] if geometry is None
                             else [geometry["id"]]})
    return {
        "schema": SCHEMA, "family": family, "seed": SEED,
        "repetitions": REPETITIONS, "mode": mode,
        "design_ledger_filename": ledger.name, "design_ledger_sha256": digest(raw),
        "generator_filename": Path(source).name,
        "generator_sha256": digest(Path(source).read_bytes()),
        "benchmark_script_sha256": digest(Path(__file__).read_bytes()),
        "selection_geometries": chosen, "single_query_ids": [g["id"] for g in singles],
        "solver_cores_per_process": 2, "batch_processes": 4,
        "reference_alias": "extraonly and referenceonly use the same mesh" if family == "shell3d" else None,
        "prediction_inference_included": False,
        "protocol": {
            "cold_start": "Fresh Python pool and fresh ANSYS process for every workflow worker; operating-system file cache is not flushed.",
            "paired_levels": "All levels for a geometry share a worker and one ANSYS invocation; a separate invocation is not charged for each mesh.",
            "batch_assignment": "Fixed round-robin assignment of the same 16 geometry IDs to four workers in every workflow and repetition.",
            "timing_scope": "FEM acquisition including Python worker startup/import, mesh and APDL generation, I/O, ANSYS startup, solves, parsing, validation and records writes.",
            "inference": "Excluded and explicitly null. Add separately measured feature/prediction/reconstruction cost for each proposed or competing learned method.",
            "idle_workstation": "No other ANSYS, training, model-selection or FEM campaign may run. An automatic preflight also screens known process names and scripts before every job.",
            "physical_cores": "Require at least eight physical cores for the fixed four-process/two-core batch protocol.",
            "warnings": "Preserve full solver trace and warning counts. Warnings remain flagged for review; nonzero exit, solver errors, missing completion or invalid matrices fail the run.",
            "measurement": "perf_counter wall time is primary; sampled cumulative process CPU time is supporting metadata and may miss very short child lifetimes.",
            "single_query": "Four selection IDs fixed before timing, each workflow with one cold worker, three randomized repetitions.",
            "no_adaptation": "No timing-based changes of geometry, workflow, repetitions or failed-run exclusion. Failed execution stays preserved; a new run requires a new output directory."
        },
        "jobs": jobs,
    }


def install_plan(output, plan):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "benchmark_plan.json"
    content = encoded(plan)
    if path.exists():
        if path.read_bytes() != content:
            raise RuntimeError("Existing immutable plan differs. Choose a new output directory.")
    else:
        if any(output.iterdir()):
            raise RuntimeError("A new plan requires an empty output directory; existing files are preserved.")
        with path.open("xb") as stream:
            stream.write(content)
        (output / "benchmark_plan.sha256").write_text(digest(content) + "\n")
    return digest(content)


def hardware_metadata():
    import psutil
    return {"physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "memory_total_bytes": psutil.virtual_memory().total,
            "memory_available_bytes": psutil.virtual_memory().available,
            "os": platform.system(), "os_release": platform.release(),
            "python_version": platform.python_version(),
            "psutil_version": psutil.__version__, "cpu_sampling_seconds": 0.1,
            "blas_threads": 1}


def preflight(workers):
    """Conservative process check. Do not expose unrelated command lines in logs."""
    import psutil
    metadata = hardware_metadata()
    if metadata["physical_cores"] is None or metadata["physical_cores"] < 2 * workers:
        raise RuntimeError("Insufficient known physical CPU cores for the locked parallel protocol.")
    conflicts = []
    known_jobs = re.compile(r"(?:continuum_|run_shell|shell_|select_|equivariant|"
                            r"benchmark_complete_workflows|fit_|train|calibrat|"
                            r"development|run_campaign|learning_curve|freeze_and_evaluate|"
                            r"graph_multifidelity|gram_equivariant|FEM_ML_Energy_Operator_20261129).*\.py", re.I)
    for process in psutil.process_iter(["pid", "name", "cmdline"]):
        if process.pid == os.getpid():
            continue
        try:
            name = (process.info["name"] or "").lower()
            command = " ".join(process.info["cmdline"] or [])
            ansys = bool(re.match(r"(?:ansys\d*|mapdl|ansys_solver|mechanical)(?:\.exe)?$", name))
            ml = ("python" in name or name.startswith("pypy")) and bool(known_jobs.search(command))
            if ansys or ml:
                conflicts.append({"pid": process.pid, "name": process.info["name"],
                                  "reason": "active ANSYS" if ansys else "active research Python job"})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    if conflicts:
        raise RuntimeError("Timing requires an idle workstation; conflicting processes: " + json.dumps(conflicts))
    return metadata


class CpuSampler:
    """Sum maximum observed user+system CPU per solver/child PID (not threads)."""
    def __init__(self, pid):
        import psutil
        self.psutil = psutil
        self.process = psutil.Process(pid)
        self.stop_event = threading.Event()
        self.maximum = {}
        self.peak_rss = 0
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self):
        try:
            processes = [self.process] + self.process.children(recursive=True)
        except (self.psutil.NoSuchProcess, self.psutil.AccessDenied):
            return
        rss = 0
        for process in processes:
            try:
                times = process.cpu_times()
                # Creation time disambiguates rare PID reuse.
                key = (process.pid, process.create_time())
                self.maximum[key] = max(self.maximum.get(key, 0), times.user + times.system)
                rss += process.memory_info().rss
            except (self.psutil.NoSuchProcess, self.psutil.AccessDenied):
                continue
        self.peak_rss = max(self.peak_rss, rss)

    def _run(self):
        while not self.stop_event.is_set():
            self._sample()
            self.stop_event.wait(0.1)

    def start(self):
        self.thread.start()

    def finish(self):
        self._sample()
        self.stop_event.set()
        self.thread.join()
        return {"solver_tree_sampled_cpu_seconds": sum(self.maximum.values()),
                "solver_tree_observed_processes": len(self.maximum),
                "solver_tree_peak_sampled_rss_bytes": self.peak_rss}


def worker_run(payload):
    """Top-level callable for Windows multiprocessing spawn."""
    started = time.perf_counter()
    python_cpu_start = time.process_time()
    source, family, executable, destination, wi, geometries, levels = payload
    job = Path(destination) / ("worker_%02d" % wi)
    job.mkdir(exist_ok=False)
    status = {"worker": wi, "geometry_ids": [g["id"] for g in geometries], "levels": levels}
    records = []
    try:
        import numpy as np
        generator = load_generator(source)
        generation_start = time.perf_counter()
        commands = ["/BATCH", "/NOPR"]
        requested = []
        for geometry in geometries:
            for level in levels:
                tag = geometry["id"] + "_" + level
                if not re.fullmatch(r"[A-Za-z0-9_]+", tag):
                    raise ValueError("Unsafe case identifier: " + tag)
                if family == "2d":
                    lines, metadata = generator.inp(geometry, level, job, tag, keep=False)
                    nports = 3
                else:
                    lines, metadata = generator.input_text(geometry, level, job, tag, keep=False)
                    nports = metadata["nports"]
                (job / (tag + ".inp")).write_text("\n".join(lines) + "\n")
                commands += ["/COM,CASE_START_" + tag, "/INPUT," + tag + ",inp", "/COM,CASE_END_" + tag]
                requested.append({**geometry, **metadata, "tag": tag, "level": level, "nports": nports})
        commands.append("/EXIT,NOSAVE")
        (job / "batch.inp").write_text("\n".join(commands) + "\n")
        save_json(job / "manifest.json", requested)
        status["generation_and_input_write_seconds"] = time.perf_counter() - generation_start
        solver_start = time.perf_counter()
        with (job / "launch.log").open("w") as stream:
            process = subprocess.Popen([executable, "-b", "-smp", "-np", "2", "-j", "batch",
                                        "-i", "batch.inp", "-o", "batch.out"], cwd=job,
                                       stdout=stream, stderr=subprocess.STDOUT)
            status["solver_pid"] = process.pid
            sampler = CpuSampler(process.pid)
            sampler.start()
            returncode = process.wait()
            status.update(sampler.finish())
        status["solver_invocation_wall_seconds"] = time.perf_counter() - solver_start
        status["solver_returncode"] = returncode
        parse_start = time.perf_counter()
        log = (job / "batch.out").read_text(errors="replace")
        errors = [int(x) for x in re.findall(r"NUMBER OF ERROR\s+MESSAGES ENCOUNTERED=\s*(\d+)", log)]
        warnings = [int(x) for x in re.findall(r"NUMBER OF WARNING\s+MESSAGES ENCOUNTERED=\s*(\d+)", log)]
        status.update(error_counts=errors, warning_counts=warnings,
                      completion_marker="RUN COMPLETED" in log,
                      warnings_need_review=bool(any(warnings)))
        if returncode != 0 or not errors or any(errors) or "RUN COMPLETED" not in log:
            raise RuntimeError("ANSYS exit/errors/completion validation failed; inspect preserved batch.out.")
        for item in requested:
            n = item["nports"]
            raw = np.loadtxt(job / (item["tag"] + ".txt")).reshape(n, n).T
            if not np.isfinite(raw).all():
                raise ValueError("Non-finite matrix " + item["tag"])
            matrix = (raw + raw.T) / 2
            denominator = np.linalg.norm(raw)
            reciprocity = float(np.linalg.norm(raw - raw.T) / denominator) if denominator > 0 else float("inf")
            eigenvalues = np.linalg.eigvalsh(matrix)
            if reciprocity > 1e-7 or eigenvalues[0] <= 0:
                raise ValueError("Reciprocity/SPD validation failed: " + item["tag"])
            records.append({**item, "C": matrix.tolist(), "reciprocity": reciprocity,
                            "min_eigen": float(eigenvalues[0]), "condition": float(eigenvalues[-1] / eigenvalues[0])})
        status["parse_and_validation_seconds"] = time.perf_counter() - parse_start
        status.update(success=True, requested=len(requested), successful=len(records))
    except BaseException as error:
        status.update(success=False, failure=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        save_json(job / "records.json", records)
        status["python_worker_cpu_seconds"] = time.process_time() - python_cpu_start
        status["worker_wall_seconds"] = time.perf_counter() - started
        save_json(job / "status.json", status)
    return records, status


def grouped_summary(jobs):
    grouped = {}
    for row in jobs:
        if row.get("status") != "complete":
            continue
        key = row["mode"] + ":" + row["workflow"]
        if row["mode"] == "single":
            key += ":" + row["geometry_ids"][0]
        grouped.setdefault(key, []).append(row["fem_workflow_wall_seconds"])
    return {key: {"n": len(values), "wall_seconds": values,
                  "median_seconds": statistics.median(values),
                  "minimum_seconds": min(values), "maximum_seconds": max(values),
                  "sample_standard_deviation_seconds": statistics.stdev(values) if len(values) > 1 else None}
            for key, values in grouped.items()}


def execute_plan(plan, output, source, executable, plan_sha):
    """Only called with explicit --run. Unique directories prevent stale reuse."""
    preflight(4 if plan["mode"] != "single" else 1)
    if not Path(executable).is_file():
        raise FileNotFoundError("ANSYS executable does not exist: " + executable)
    with (output / "execution.lock").open("x") as stream:
        stream.write(datetime.now(timezone.utc).isoformat() + "\n")
    summary = {"schema": SCHEMA, "plan_sha256": plan_sha, "status": "running",
               "started_utc": datetime.now(timezone.utc).isoformat(),
               "hardware": hardware_metadata(), "jobs": [],
               "prediction_inference_included": False, "inference_seconds": None,
               "warning_review_required": False}
    save_json(output / "summary.json", summary)
    geometries = {g["id"]: g for g in plan["selection_geometries"]}
    try:
        for job in plan["jobs"]:
            idle_metadata = preflight(job["workers"])
            name = "%03d_%s_r%d_%s" % (job["index"], job["mode"], job["repetition"], job["workflow"])
            destination = output / name
            destination.mkdir(exist_ok=False)
            ids = job["geometry_ids"]
            groups = [[geometries[k] for k in ids[i::job["workers"]]] for i in range(job["workers"])]
            payloads = [(str(source), plan["family"], executable, str(destination), i, group, job["levels"])
                        for i, group in enumerate(groups)]
            row = {**job, "directory": name, "status": "running",
                   "memory_available_before_bytes": idle_metadata["memory_available_bytes"],
                   "inference_seconds": None, "prediction_inference_included": False}
            summary["jobs"].append(row)
            save_json(output / "summary.json", summary)
            print("START " + json.dumps({k: job[k] for k in ("index", "mode", "repetition", "workflow")}), flush=True)
            started = time.perf_counter()
            records, statuses, failures = [], [], []
            # spawn also on Linux, making cold worker behavior match Windows.
            with ProcessPoolExecutor(max_workers=job["workers"], mp_context=multiprocessing.get_context("spawn")) as pool:
                futures = [pool.submit(worker_run, payload) for payload in payloads]
                for future in as_completed(futures):
                    try:
                        worker_records, worker_status = future.result()
                        records.extend(worker_records)
                        statuses.append(worker_status)
                    except BaseException as error:
                        failures.append(repr(error))
            # Let already-running workers finish; retain every trace after failure.
            save_json(destination / "records.json", sorted(records, key=lambda r: (r["id"], r["level"])))
            save_json(destination / "worker_statuses.json", sorted(statuses, key=lambda r: r["worker"]))
            row["fem_workflow_wall_seconds"] = time.perf_counter() - started
            row["amortized_wall_seconds_per_geometry"] = row["fem_workflow_wall_seconds"] / len(ids)
            row["solver_tree_sampled_cpu_seconds"] = sum(s["solver_tree_sampled_cpu_seconds"] for s in statuses)
            row["python_worker_cpu_seconds"] = sum(s["python_worker_cpu_seconds"] for s in statuses)
            row["operators_requested"] = len(ids) * len(job["levels"])
            row["operators_successful"] = len(records)
            row["basis_solves_requested"] = row["operators_requested"] * (3 if plan["family"] == "2d" else 6)
            row["warnings_need_review"] = any(s["warnings_need_review"] for s in statuses)
            summary["warning_review_required"] |= row["warnings_need_review"]
            row["status"] = "failed" if failures or len(records) != row["operators_requested"] else "complete"
            row["failures"] = failures
            save_json(destination / "timing_summary.json", row)
            summary["grouped"] = grouped_summary(summary["jobs"])
            save_json(output / "summary.json", summary)
            print("END " + json.dumps(row), flush=True)
            if row["status"] != "complete":
                raise RuntimeError("Failed workflow preserved: " + name)
        summary["status"] = "complete"
    except BaseException as error:
        summary.update(status="failed", failure=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        summary["ended_utc"] = datetime.now(timezone.utc).isoformat()
        save_json(output / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", choices=["2d", "shell3d"], required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="Path to continuum_fem.py or run_shell.py")
    parser.add_argument("--output", type=Path, required=True, help="New directory, or the identical plan-only directory")
    parser.add_argument("--mode", choices=["batch", "single", "both"], default="both")
    parser.add_argument("--ansys", help="Optional ANSYS executable override")
    parser.add_argument("--run", action="store_true", help="Explicitly launch the locked experiments; otherwise only create plan")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    source = (args.source or (root / "continuum_fem.py" if args.family == "2d" else root / "shell3d" / "run_shell.py")).resolve()
    output = args.output.resolve()
    plan = build_plan(args.family, args.ledger.resolve(), source, args.mode)
    plan_sha = install_plan(output, plan)
    print(json.dumps({"plan": str(output / "benchmark_plan.json"), "sha256": plan_sha,
                      "jobs": len(plan["jobs"]), "selection_ids": [g["id"] for g in plan["selection_geometries"]],
                      "solver_launched": False}), flush=True)
    if args.run:
        generator = load_generator(source)
        executable = args.ansys or getattr(generator, "exe" if args.family == "2d" else "EXE")
        execute_plan(plan, output, source, str(executable), plan_sha)
    else:
        print("PLAN ONLY. No solver started. Reuse the identical command with --run after all research jobs stop.", flush=True)


if __name__ == "__main__":
    main()
