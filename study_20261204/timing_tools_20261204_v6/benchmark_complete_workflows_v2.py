"""Plan-first complete FEM timing, Q8 controls, real three-RHS acquisition.

The v1 harness and frozen two-dimensional experiment are left unchanged.
Without --run this file writes a deterministic plan and starts no solver.
Model inference is opt-in through a hash-locked local adapter manifest; absent
offline cost evidence remains unknown rather than becoming zero.
"""
from __future__ import annotations

import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_name] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import importlib.util
import json
import math
import multiprocessing
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import time
import traceback

import benchmark_complete_workflows as v1

SCHEMA = 'complete-fem-workflow-timing-v2'
SOLVER_OPTIONS = ['-b', '-smp', '-np', '2', '-apip', 'off']
ROOT = Path(__file__).resolve().parent
PROJECTION_SEED = 412061
PROJECTION_ID = 'common_random_subspace'
save_json, encoded, digest = v1.save_json, v1.encoded, v1.digest


def sha(path):
    return digest(Path(path).read_bytes())


def load_module(path, name):
    path = Path(path).resolve()
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def common_projection():
    """Same algorithm/seed/identifier as partial_response_experiment.py."""
    import numpy as np
    import hashlib
    raw = hashlib.sha256(f'{PROJECTION_SEED}|{PROJECTION_ID}'.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(raw[:8], 'little'))
    q, r = np.linalg.qr(rng.normal(size=(6, 3)), mode='reduced')
    p = q * np.where(np.diag(r) >= 0, 1., -1.)[None, :]
    if not np.allclose(p.T @ p, np.eye(3), atol=1e-12):
        raise ValueError('Projection is not orthonormal')
    return p


def verify_projection_archive(path, ids, expected):
    import numpy as np
    with np.load(path, allow_pickle=False) as archive:
        stored_ids = archive['ids'].astype(str).tolist()
        if len(set(stored_ids)) != len(stored_ids):
            raise ValueError('Duplicate projection archive geometry IDs')
        projections = archive['random_three_P']
        for gid in ids:
            if gid not in stored_ids:
                raise ValueError('Timing geometry missing from saved projection: ' + gid)
            if not np.allclose(projections[stored_ids.index(gid)], expected, atol=1e-14, rtol=0):
                raise ValueError('Saved partial-response projection differs: ' + gid)


def adoption(path, validator, ledger):
    """Use the campaign owner's gate/hash validator, never infer adoption."""
    if path is None:
        return None
    if validator is None:
        raise ValueError('--q8-decision requires --decision-validator')
    obj = json.loads(Path(path).read_text())
    expected = Path(str(path) + '.sha256').read_text().strip().split()[0]
    if sha(path) != expected:
        raise ValueError('Q8 adoption seal mismatch')
    verify = load_module(validator, 'timing_target_validator').verify_decision
    verify(Path(path))  # Recomputes the six-case gate and source/audit hashes.
    for field, value in [('case_family', 'shell3d'), ('reference_level', 'quadratic_reference'),
                         ('element', 'SHELL281'), ('mesh_level', 'fine')]:
        if obj.get(field) != value:
            raise ValueError('Unexpected Q8 adoption field: ' + field)
    if obj.get('threshold_pct') != .025 or obj.get('test_labels_used') is not False:
        raise ValueError('Invalid Q8 reference gate or test-label statement')
    if obj.get('model_selection_started') is not False or obj.get('ledger_sha256') != sha(ledger):
        raise ValueError('Adoption must precede model selection and match the geometry ledger')
    rows = obj.get('audit_results', [])
    if len(rows) != 6 or len({r['id'] for r in rows}) != 6:
        raise ValueError('Six distinct prespecified audit geometries required')
    if any(not math.isfinite(r['fine_to_extra_worst_energy_pct']) or
           not 0 <= r['fine_to_extra_worst_energy_pct'] <= .025 for r in rows):
        raise ValueError('Quadratic reference audit gate did not pass')
    return {'decision': obj, 'path': str(Path(path).resolve()), 'sha256': sha(path),
            'validator_path': str(Path(validator).resolve()), 'validator_sha256': sha(validator)}


def read_pointer(value, pointer):
    if pointer == '':
        return value
    if not pointer.startswith('/'):
        raise ValueError('Evidence pointer must be an RFC6901 JSON pointer')
    for key in pointer[1:].split('/'):
        key = key.replace('~1', '/').replace('~0', '~')
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def locked_models(path):
    if path is None:
        return []
    path = Path(path).resolve()
    obj = json.loads(path.read_text())
    if obj.get('schema') != 'complete-fem-inference-manifest-v1':
        raise ValueError('Unknown inference manifest schema')
    models = []
    for item in obj['models']:
        row = dict(item)
        if not re.fullmatch('[A-Za-z0-9_]+', row['name']):
            raise ValueError('Unsafe model name')
        for field in ['adapter', 'model_file']:
            file = (path.parent / row[field]).resolve()
            if sha(file) != row[field + '_sha256']:
                raise ValueError('Frozen inference artifact changed: ' + field)
            row[field] = str(file)
        row['source_hashes'] = {str((path.parent / name).resolve()): value
                                for name, value in row.get('source_hashes', {}).items()}
        for name, expected in row['source_hashes'].items():
            if sha(name) != expected:
                raise ValueError('Inference dependency changed: ' + name)
        costs = {}
        for category, evidence in row.get('offline_evidence', {}).items():
            if category not in ['data_generation', 'training_and_selection']:
                raise ValueError('Use non-overlapping offline data_generation and training_and_selection costs')
            file = (path.parent / evidence['file']).resolve()
            if sha(file) != evidence['sha256']:
                raise ValueError('Offline timing evidence changed')
            seconds = read_pointer(json.loads(file.read_text()), evidence['json_pointer'])
            if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
                raise ValueError('Offline evidence must point to measured nonnegative wall seconds')
            if not evidence.get('scope'):
                raise ValueError('Offline evidence needs its measured scope')
            costs[category] = dict(evidence, file=str(file), wall_seconds=float(seconds))
        row['offline_costs'] = costs
        row['offline_total_seconds'] = (sum(r['wall_seconds'] for r in costs.values())
                                         if set(costs) == {'data_generation', 'training_and_selection'} else None)
        models.append(row)
    if len({r['name'] for r in models}) != len(models):
        raise ValueError('Duplicate inference model name')
    return models


def build_plan(family, ledger, source, mode='both', *, quadratic=None, adapter=None,
               decision=None, validator=None, anchor_plan=None, projection_archive=None,
               inference_manifest=None, allowed_idle_pids=()):
    base = v1.build_plan(family, ledger, source, mode)
    base['solver_command_options'] = list(SOLVER_OPTIONS)
    chosen = base['selection_geometries']
    ids = [g['id'] for g in chosen]
    if anchor_plan:
        anchor = json.loads(Path(anchor_plan).read_text())
        if anchor['selection_geometries'] != chosen or anchor['single_query_ids'] != base['single_query_ids']:
            raise ValueError('V2 timing cases differ from the existing fixed timing plan')
    if family != 'shell3d' and any(x is not None for x in [quadratic, adapter, decision, projection_archive]):
        raise ValueError('Q8 shell additions cannot alter the frozen two-dimensional timing study')
    selected = adoption(decision, validator, ledger) if decision else None
    workflows = {name: {'formulation': 'p1', 'levels': levels, 'rhs': 'basis',
                         'purpose': 'online_operator_acquisition'}
                 for name, levels in {j['workflow']: j['levels'] for j in base['jobs']}.items()}
    aliases = {}
    p = None
    if family == 'shell3d':
        if quadratic is None or adapter is None:
            raise ValueError('Shell v2 requires --quadratic-source and --q8-adapter')
        p = common_projection()
        if projection_archive:
            verify_projection_archive(projection_archive, ids, p)
        for level in ['coarse', 'mid']:
            workflows['q8_' + level + 'only'] = {'formulation': 'q8', 'levels': [level],
                'rhs': 'basis', 'purpose': 'online_operator_acquisition'}
        workflows['midonly'] = {'formulation': 'p1', 'levels': ['mid'], 'rhs': 'basis',
                               'purpose': 'one_anchor_graph_comparator_input'}
        if selected:
            workflows['referenceonly'] = {'formulation': 'q8', 'levels': ['fine'], 'rhs': 'basis',
                                          'purpose': 'online_operator_acquisition'}
            aliases['q8_referenceonly'] = 'referenceonly'
        else:
            workflows['q8_referenceonly'] = {'formulation': 'q8', 'levels': ['fine'], 'rhs': 'basis',
                'purpose': 'candidate_reference_timing_not_adoption'}
        workflows['reference3mixed'] = {'formulation': 'q8' if selected else 'p1',
            'levels': ['fine' if selected else 'extra'], 'rhs': 'random_three',
            'purpose': 'offline_reference_acquisition_only_not_a_full_operator'}
        if selected:
            aliases['q8_reference3mixed'] = 'reference3mixed'
        else:
            workflows['q8_reference3mixed'] = {'formulation': 'q8', 'levels': ['fine'],
                'rhs': 'random_three', 'purpose': 'candidate_partial_reference_acquisition_only'}
    models = locked_models(inference_manifest)
    for model in models:
        if model['workflow'] not in workflows or workflows[model['workflow']]['rhs'] != 'basis':
            raise ValueError('Inference must use a measured full-input workflow, not a partial reference label')
    sources = {'benchmark_v2': str(Path(__file__).resolve()), 'benchmark_v1': str(Path(v1.__file__).resolve()),
               'generator': str(Path(source).resolve()), 'geometry_ledger': str(Path(ledger).resolve())}
    if family == 'shell3d':
        sources.update(quadratic=str(Path(quadratic).resolve()), adapter=str(Path(adapter).resolve()),
                       projection_implementation=str((ROOT / 'port_transfer_experiment.py').resolve()),
                       partial_response_implementation=str((ROOT / 'partial_response_experiment.py').resolve()))
    if selected:
        sources.update(target_decision=selected['path'], decision_validator=selected['validator_path'])
    if projection_archive:
        sources['projection_archive'] = str(Path(projection_archive).resolve())
    if inference_manifest:
        sources['inference_manifest'] = str(Path(inference_manifest).resolve())
    # Keep v1's exact 2D job order. Shell additions use an independent ordering seed.
    jobs = base['jobs'] if family == '2d' else []
    if family == 'shell3d':
        rng = random.Random(v1.SEED + 200)
        for which in (['batch', 'single'] if mode == 'both' else [mode]):
            for repetition in range(1, 4):
                combinations = [(w, None) for w in workflows] if which == 'batch' else [
                    (w, gid) for gid in base['single_query_ids'] for w in workflows]
                rng.shuffle(combinations)
                for name, gid in combinations:
                    jobs.append({'index': len(jobs), 'mode': which, 'repetition': repetition,
                                 'workflow': name, 'levels': workflows[name]['levels'],
                                 'workers': 4 if which == 'batch' else 1,
                                 'geometry_ids': ids if gid is None else [gid]})
    for job in jobs:
        job['acquisition'] = workflows[job['workflow']]
    return {**base, 'schema': SCHEMA, 'jobs': jobs, 'workflows': workflows, 'workflow_aliases': aliases,
            'benchmark_script_sha256': sha(__file__),
            'legacy_benchmark_script_sha256': base['benchmark_script_sha256'],
            'model_inference_measured_separately': bool(models),
            'protocol': {**base['protocol'],
                'inference': 'FEM wall time excludes inference. Declared frozen models receive separately measured complete cold inference; method totals add the two measured stages.',
                'warnings': 'Any solver warning, error count, literal error or fatal marker fails the timing job and preserves evidence.',
                'idle_workstation': 'Reject other Python and supported solver processes, including new script names; allow only owned workers/control helpers and sealed control-service exceptions.'},
            'source_files': {key: {'path': value, 'sha256': sha(value)} for key, value in sources.items()},
            'target_adoption': selected, 'models': models,
            'allowed_idle_processes': list(allowed_idle_pids),
            'projection': None if p is None else {'seed': PROJECTION_SEED, 'identifier': PROJECTION_ID,
                'P': p.tolist(), 'shape': [6, 3], 'observed_ports': 6, 'actual_solver_rhs': 3,
                'saved_archive_verified': projection_archive is not None},
            'reference_alias': ('SHELL281 fine, explicitly adopted' if selected else base['reference_alias']),
            'inference_scope': 'Each declared model receives its own fresh single-thread Python process. Wall time includes pool startup, imports, artifact/record I/O, feature construction, prediction, reconstruction, validation and output writes. Measured separately and added to matched FEM acquisition.',
            'offline_scope': 'Complete measured data-generation and training/selection wall times require immutable evidence. Costs are charged in full to each standalone method; no inferred half-cost for three RHS. Missing evidence gives null amortization.',
            'q8_scope': 'SHELL281 coarse/mid/fine fixed controls; fine is only a candidate until a sealed six-geometry adoption gate passes. Native mixed adapter handles both 3- and 6-RHS Q8 generation.',
            'no_accuracy_claim': 'Timing alone cannot establish accuracy-matched superiority. Partial reference observations Y=C P are not a full six-port operator.'}


def inspect_solver_log(log, returncode):
    errors = [int(x) for x in re.findall(r'NUMBER OF ERROR\s+MESSAGES ENCOUNTERED=\s*(\d+)', log)]
    warnings = [int(x) for x in re.findall(r'NUMBER OF WARNING\s+MESSAGES ENCOUNTERED=\s*(\d+)', log)]
    literal = len(re.findall(r'\*\*\*\s+ERROR\s+\*\*\*', log, re.I))
    fatal = bool(re.search(r'SIG\$SEGV|segmentation (?:fault|violation)|access violation|fatal error', log, re.I))
    return dict(error_counts=errors, warning_counts=warnings, literal_error_markers=literal,
                fatal_marker=fatal, completion_marker='RUN COMPLETED' in log,
                passed=returncode == 0 and bool(errors) and not any(errors) and bool(warnings)
                       and not any(warnings) and literal == 0 and not fatal and 'RUN COMPLETED' in log)


def preflight(workers, allowed=(), owner_pid=None, destination=None):
    """Block every other Python job, not just filenames known at authoring time."""
    import psutil
    meta = v1.hardware_metadata()
    if meta['physical_cores'] is None or meta['physical_cores'] < 2 * workers or workers not in [1, 4]:
        raise RuntimeError('Insufficient known physical cores or unlocked worker allocation')
    self_process = psutil.Process(os.getpid())
    parents = {p.pid for p in self_process.parents()}
    owned = {os.getpid()}
    own_descendants = {p.pid for p in self_process.children(recursive=True)}
    owner_created = None
    if owner_pid is not None:
        owner = psutil.Process(owner_pid)
        if owner_pid not in parents:
            raise RuntimeError('Benchmark owner is not an ancestor of this worker')
        owner_created = owner.create_time()
        owned |= {p.pid for p in owner.children(recursive=True)} | {owner_pid}
    exempt = {}
    for item in allowed:
        process = psutil.Process(item['pid'])
        if abs(process.create_time() - item['create_time']) > .01:
            raise RuntimeError('Allowed control-process PID was reused')
        exempt[process.pid] = item
    conflicts = []
    for process in psutil.process_iter(['pid', 'name', 'cmdline']):
        if process.pid == os.getpid():
            continue
        try:
            name = (process.info['name'] or '').lower()
            args = process.info['cmdline'] or []
            ansys = bool(re.match(r'(?:ansys\d*|mapdl|ansys_solver|mechanical)(?:\.exe)?$', name))
            python = 'python' in name or name.startswith('pypy')
            other_solver = bool(re.match(r'(?:matlab|abaqus|abq.*|ccx)(?:\.exe)?$', name))
            if not (ansys or python or other_solver):
                continue
            # A sibling can start its solver after the initial descendants snapshot.
            # Resolve fresh ancestry before classifying that process as external.
            # Identity, ancestry, allocation and working-directory checks remain strict.
            if owner_pid is not None and process.pid not in owned and (ansys or python):
                if process.is_running() and any(parent.pid == owner_pid and
                        abs(parent.create_time() - owner_created) <= .01
                        for parent in process.parents()):
                    owned.add(process.pid)
            if ansys and process.pid in owned and destination is not None:
                indices = [i for i, arg in enumerate(args) if arg.lower() == '-np']
                if len(indices) != 1 or args[indices[0] + 1] != '2' or not Path(process.cwd()).resolve().is_relative_to(Path(destination).resolve()):
                    raise RuntimeError('Owned solver has inconsistent core allocation or working directory')
                continue
            known_research = bool(re.search(r'(?:quadratic|q8_|continuum_|run_shell|shell_campaign|select_|fit_|train|calibrat|benchmark_complete_workflows|partial_response|port_transfer|freeze_and_evaluate).*\.py', ' '.join(args), re.I))
            own_resource_tracker = (process.pid in own_descendants and
                                    'multiprocessing.resource_tracker' in ' '.join(args))
            if python and process.pid in exempt and known_research:
                raise RuntimeError('A research process cannot be exempted from the idle guard')
            if python and (process.pid in owned or own_resource_tracker or process.pid in exempt or (process.pid in parents and not known_research)):
                continue
            conflicts.append({'pid': process.pid, 'name': name, 'reason': 'other solver or Python process'})
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            conflicts.append({'pid': process.pid, 'reason': 'process identity inaccessible'})
    if conflicts:
        raise RuntimeError('Idle-workstation guard: ' + json.dumps(conflicts))
    return meta


def validate_response(raw, nports, rhs, projection=None):
    import numpy as np
    nloads = nports if rhs == 'basis' else 3
    flat = np.asarray(raw)
    if flat.size != nports * nloads or not np.isfinite(flat).all():
        raise ValueError('Wrong response dimensions or non-finite values')
    response = flat.reshape(nloads, nports).T
    checked = response if rhs == 'basis' else np.asarray(projection).T @ response
    denominator = np.linalg.norm(checked)
    reciprocity = float(np.linalg.norm(checked - checked.T) / denominator) if denominator else float('inf')
    sym = (checked + checked.T) / 2
    eig = np.linalg.eigvalsh(sym)
    if reciprocity > 1e-7 or eig[0] <= 0:
        raise ValueError('Reciprocity/positive-energy validation failed')
    out = {'reciprocity': reciprocity, 'minimum_checked_eigenvalue': float(eig[0]),
           'checked_condition': float(eig[-1] / eig[0]), 'checked_space': 'full' if rhs == 'basis' else 'P-transpose C P'}
    out.update({'C': sym.tolist()} if rhs == 'basis' else {'Y': response.tolist(), 'P': np.asarray(projection).tolist(),
                'projected_C': sym.tolist(), 'full_operator_identified': False})
    return out


def worker_run(payload):
    start, cpu = time.perf_counter(), time.process_time()
    job = Path(payload['destination']) / ('worker_%02d' % payload['worker'])
    job.mkdir(exist_ok=False)
    records, status = [], {'worker': payload['worker'], 'success': False}
    try:
        import numpy as np
        gen = load_module(payload['source'], 'timing_p1_source')
        spec = payload['acquisition']
        if spec['formulation'] == 'q8':
            adapter = load_module(payload['adapter'], 'timing_q8_adapter')
            gen = adapter.QuadraticShellAdapter(gen, payload['quadratic'])
        generation = time.perf_counter()
        commands, requests = ['/BATCH', '/NOPR'], []
        for geometry in payload['geometries']:
            for level in spec['levels']:
                tag = geometry['id'] + '_' + spec['formulation'] + '_' + level
                if not re.fullmatch('[A-Za-z0-9_]+', tag):
                    raise ValueError('Unsafe geometry identifier')
                if payload['family'] == '2d':
                    lines, md = gen.inp(geometry, level, job, tag, keep=False)
                    nports = 3
                else:
                    combinations = None if spec['rhs'] == 'basis' else np.asarray(payload['projection']).T
                    lines, md = gen.input_text(geometry, level, job, tag, keep=False,
                                               directions=('Y', 'Z'), combinations=combinations)
                    nports = 6
                if sum(line.strip().upper() == 'SOLVE' for line in lines) != (nports if spec['rhs'] == 'basis' else 3):
                    raise ValueError('Actual APDL SOLVE count differs from the locked RHS count')
                (job / (tag + '.inp')).write_text('\n'.join(lines) + '\n')
                commands += ['/COM,CASE_START_' + tag, '/INPUT,' + tag + ',inp', '/COM,CASE_END_' + tag]
                requests.append({**geometry, **md, 'tag': tag, 'level': level, 'nports': nports,
                                 'rhs': spec['rhs'], 'formulation': spec['formulation'], 'input_sha256': sha(job / (tag + '.inp'))})
        commands.append('/EXIT,NOSAVE')
        (job / 'batch.inp').write_text('\n'.join(commands) + '\n')
        save_json(job / 'manifest.json', requests)
        status['generation_and_input_write_seconds'] = time.perf_counter() - generation
        preflight(payload['workers'], payload['allowed'], payload['owner_pid'], payload['destination'])
        solver = time.perf_counter()
        with (job / 'launch.log').open('w') as stream:
            status['solver_command_options'] = list(SOLVER_OPTIONS)
            process = subprocess.Popen([payload['executable'], *SOLVER_OPTIONS, '-j', 'batch',
                                        '-i', 'batch.inp', '-o', 'batch.out'], cwd=job,
                                       stdout=stream, stderr=subprocess.STDOUT)
            sampler = v1.CpuSampler(process.pid); sampler.start()
            returncode = process.wait(); status.update(sampler.finish())
        status['solver_invocation_wall_seconds'] = time.perf_counter() - solver
        status.update(inspect_solver_log((job / 'batch.out').read_text(errors='replace'), returncode))
        if not status['passed']:
            raise RuntimeError('Solver warnings, literal errors, failure or incomplete run; evidence preserved')
        parse = time.perf_counter()
        for item in requests:
            checked = validate_response(np.loadtxt(job / (item['tag'] + '.txt')), item['nports'],
                                        spec['rhs'], payload['projection'])
            records.append({**item, **checked})
        status.update(success=True, parse_and_validation_seconds=time.perf_counter() - parse)
    except BaseException as error:
        status.update(failure=repr(error), traceback=traceback.format_exc()); raise
    finally:
        save_json(job / 'records.json', records)
        status.update(worker_wall_seconds=time.perf_counter() - start, python_worker_cpu_seconds=time.process_time() - cpu)
        save_json(job / 'status.json', status)
    return records, status


def inference_worker(payload):
    """Adapter predict(model_file, records, geometries, config) returns n×p×p."""
    start = time.perf_counter()
    import numpy as np
    model, geometry = payload['model'], payload['geometries']
    for field in ['adapter', 'model_file']:
        if sha(model[field]) != model[field + '_sha256']:
            raise ValueError('Frozen inference artifact changed')
    for filename, expected in model['source_hashes'].items():
        if sha(filename) != expected:
            raise ValueError('Frozen inference source changed')
    records = json.loads(Path(payload['records_file']).read_text())
    if {r['id'] for r in records} != {g['id'] for g in geometry}:
        raise ValueError('Inference input geometry IDs changed')
    adapter = load_module(model['adapter'], 'timed_inference_adapter')
    compute = time.perf_counter()
    answer = adapter.predict(Path(model['model_file']), records, geometry, model.get('config', {}))
    metadata = answer.get('metadata', {}) if isinstance(answer, dict) else {}
    prediction = np.asarray(answer['C'] if isinstance(answer, dict) else answer)
    compute_seconds = time.perf_counter() - compute
    n = 3 if payload['family'] == '2d' else 6
    if prediction.shape != (len(geometry), n, n):
        raise ValueError('Inference adapter returned wrong batch/port shape')
    finite = np.isfinite(prediction).all(axis=(1, 2))
    minimum = [float(np.linalg.eigvalsh((matrix + matrix.T) / 2)[0]) if good else None
               for matrix, good in zip(prediction, finite)]
    nonsymmetric = sum(bool(np.linalg.norm(matrix - matrix.T) > 1e-7 * max(np.linalg.norm(matrix), 1e-300))
                       for matrix, good in zip(prediction, finite) if good)
    invalid = int((~finite).sum()) + sum(value is not None and value <= 0 for value in minimum)
    # Competing additive models may be indefinite. Record that result without
    # quietly projecting to SPD or calling it a successful accurate operator.
    if not finite.all():
        raise ValueError('Inference returned non-finite predictions; failed trace preserved')
    save_json(payload['output_file'], {'ids': [g['id'] for g in geometry], 'C': prediction.tolist(),
                                      'adapter_call_seconds': compute_seconds,
                                      'nonpositive_operator_count': invalid, 'nonsymmetric_operator_count': nonsymmetric,
                                      'minimum_eigenvalues': minimum, 'model_metadata': metadata})
    return {'adapter_call_seconds': compute_seconds, 'worker_seconds': time.perf_counter() - start,
            'nonpositive_operator_count': invalid, 'nonsymmetric_operator_count': nonsymmetric,
            'model_metadata': metadata}


def verify_frozen_sources(plan):
    for item in plan['source_files'].values():
        if sha(item['path']) != item['sha256']:
            raise ValueError('Frozen timing source changed: ' + Path(item['path']).name)
    if plan['target_adoption']:
        info = plan['target_adoption']
        load_module(info['validator_path'], 'timing_live_decision').verify_decision(Path(info['path']))
    for model in plan['models']:
        for field in ['adapter', 'model_file']:
            if sha(model[field]) != model[field + '_sha256']:
                raise ValueError('Frozen model artifact changed')
        for filename, expected in model['source_hashes'].items():
            if sha(filename) != expected:
                raise ValueError('Frozen model dependency changed')
        for evidence in model['offline_costs'].values():
            if sha(evidence['file']) != evidence['sha256']:
                raise ValueError('Offline timing evidence changed after plan')


def amortization(offline, online_batch, reference_batch, batch_size=1, counts=(1, 10, 100, 1000, 10000)):
    saving = reference_batch - online_batch
    return {'offline_seconds': offline, 'batch_size': batch_size,
            'online_seconds_per_query_at_full_batch': online_batch / batch_size,
            'reference_seconds_per_query_at_full_batch': reference_batch / batch_size,
            'break_even_queries': None if offline is None or saving <= 0 else batch_size * max(1, math.ceil(offline / saving)),
            'reason': 'Offline evidence incomplete' if offline is None else 'No online saving' if saving <= 0 else 'Measured offline cost divided by measured per-query saving',
            'batch_assumption': 'Every nonempty partial batch is charged as a complete measured batch; no extrapolated one-query batch throughput.',
            'query_counts': [{'queries': n, 'charged_batches': math.ceil(n / batch_size),
                              'method_total_seconds': None if offline is None else offline + math.ceil(n / batch_size) * online_batch,
                              'reference_total_seconds': math.ceil(n / batch_size) * reference_batch} for n in counts]}


def summarize_methods(plan, rows):
    result = {}
    for model in plan['models']:
        groups = {}
        for row in rows:
            if row.get('status') != 'complete' or model['name'] not in row.get('inference', {}):
                continue
            key = row['mode'] + (':' + row['geometry_ids'][0] if row['mode'] == 'single' else '')
            groups.setdefault(key, []).append(row)
        for key, group in groups.items():
            references = [r for r in rows if r.get('status') == 'complete' and r['workflow'] == 'referenceonly'
                          and r['mode'] == group[0]['mode'] and r['geometry_ids'] == group[0]['geometry_ids']]
            if len(group) != 3 or len(references) != 3:
                continue
            n = len(group[0]['geometry_ids'])
            online = statistics.median(r['fem_workflow_wall_seconds'] + r['inference'][model['name']]['complete_inference_wall_seconds'] for r in group)
            reference = statistics.median(r['fem_workflow_wall_seconds'] for r in references)
            result[model['name'] + ':' + key] = amortization(model['offline_total_seconds'], online, reference, n)
            result[model['name'] + ':' + key]['prediction_validity'] = [
                {k: r['inference'][model['name']][k] for k in ['nonpositive_operator_count', 'nonsymmetric_operator_count']}
                for r in group]
    return result


def verify_partial_pairs(plan, rows, output):
    """Compare all six observed mixed responses with the separately solved basis."""
    import numpy as np
    reports = []
    mapping = {'reference3mixed': 'referenceonly', 'q8_reference3mixed': 'q8_referenceonly'}
    for row in rows:
        if row.get('status') != 'complete' or row['workflow'] not in mapping:
            continue
        basis_name = plan['workflow_aliases'].get(mapping[row['workflow']], mapping[row['workflow']])
        matches = [r for r in rows if r.get('status') == 'complete' and r['workflow'] == basis_name
                   and r['mode'] == row['mode'] and r['repetition'] == row['repetition']
                   and r['geometry_ids'] == row['geometry_ids']]
        if not matches:
            continue
        basis = {(r['id'], r['level']): r for r in json.loads((output / matches[0]['directory'] / 'records.json').read_text())}
        for partial in json.loads((output / row['directory'] / 'records.json').read_text()):
            full = basis[partial['id'], partial['level']]
            predicted = np.asarray(full['C']) @ np.asarray(partial['P'])
            denominator = np.linalg.norm(predicted)
            error = float(np.linalg.norm(np.asarray(partial['Y']) - predicted) / denominator) if denominator else float('inf')
            if not math.isfinite(error) or error > 1e-7:
                raise ValueError('Actual mixed/basis response mismatch: ' + partial['id'])
            reports.append({'id': partial['id'], 'mode': row['mode'], 'repetition': row['repetition'],
                            'workflow': row['workflow'], 'basis_workflow': basis_name,
                            'all_six_channel_relative_residual': error, 'threshold': 1e-7})
    return reports


def execute_plan(plan, output, executable, plan_sha):
    verify_frozen_sources(plan)
    preflight(4 if plan['mode'] != 'single' else 1, plan['allowed_idle_processes'])
    if not Path(executable).is_file():
        raise FileNotFoundError(executable)
    with (output / 'execution.lock').open('x') as stream:
        stream.write(datetime.now(timezone.utc).isoformat())
    summary = {'schema': SCHEMA, 'plan_sha256': plan_sha, 'status': 'running',
               'hardware': v1.hardware_metadata(), 'jobs': [], 'started_utc': datetime.now(timezone.utc).isoformat()}
    byid = {g['id']: g for g in plan['selection_geometries']}
    sources = {k: v['path'] for k, v in plan['source_files'].items()}
    try:
        for job in plan['jobs']:
            verify_frozen_sources(plan)
            preflight(job['workers'], plan['allowed_idle_processes'])
            name = '%03d_%s_r%d_%s' % (job['index'], job['mode'], job['repetition'], job['workflow'])
            dest = output / name; dest.mkdir(exist_ok=False)
            geometries = [byid[k] for k in job['geometry_ids']]
            row = dict(job, status='running', directory=name, inference={})
            summary['jobs'].append(row); save_json(output / 'summary.json', summary)
            print('START', name, flush=True)
            payloads = [dict(source=sources['generator'], family=plan['family'], quadratic=sources.get('quadratic'),
                adapter=sources.get('adapter'), destination=str(dest), worker=i, workers=job['workers'],
                executable=executable, geometries=geometries[i::job['workers']], acquisition=job['acquisition'],
                projection=None if plan['projection'] is None else plan['projection']['P'],
                allowed=plan['allowed_idle_processes'], owner_pid=os.getpid()) for i in range(job['workers'])]
            records, statuses, failures = [], [], []
            started = time.perf_counter()
            with ProcessPoolExecutor(max_workers=job['workers'], mp_context=multiprocessing.get_context('spawn')) as pool:
                for future in as_completed([pool.submit(worker_run, p) for p in payloads]):
                    try:
                        rr, ss = future.result(); records.extend(rr); statuses.append(ss)
                    except BaseException as error:
                        failures.append(repr(error))
            save_json(dest / 'records.json', sorted(records, key=lambda r: (r['id'], r['level'])))
            save_json(dest / 'worker_statuses.json', sorted(statuses, key=lambda s: s['worker']))
            row['fem_workflow_wall_seconds'] = time.perf_counter() - started
            row['amortized_wall_seconds_per_geometry'] = row['fem_workflow_wall_seconds'] / len(geometries)
            requested = len(geometries) * len(job['levels'])
            row.update(requested_records=requested, successful_records=len(records), failures=failures,
                       actual_rhs_requested=requested * (3 if job['acquisition']['rhs'] == 'random_three' or plan['family'] == '2d' else 6))
            row['status'] = 'failed' if failures or len(records) != requested else 'complete'
            save_json(dest / 'timing_summary.json', row)
            if row['status'] != 'complete':
                raise RuntimeError('Failed timing job preserved: ' + name)
            for model in [m for m in plan['models'] if m['workflow'] == job['workflow']]:
                preflight(1, plan['allowed_idle_processes'])
                start = time.perf_counter()
                with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn')) as pool:
                    measured = pool.submit(inference_worker, dict(model=model, geometries=geometries,
                        records_file=str(dest / 'records.json'), output_file=str(dest / (model['name'] + '_predictions.json')),
                        family=plan['family'])).result()
                measured['complete_inference_wall_seconds'] = time.perf_counter() - start
                measured['sequential_complete_method_seconds'] = row['fem_workflow_wall_seconds'] + measured['complete_inference_wall_seconds']
                row['inference'][model['name']] = measured
            save_json(dest / 'timing_summary.json', row)
            summary['grouped_fem'] = v1.grouped_summary(summary['jobs'])
            summary['method_amortization'] = summarize_methods(plan, summary['jobs'])
            summary['actual_mixed_basis_checks'] = verify_partial_pairs(plan, summary['jobs'], output)
            save_json(output / 'summary.json', summary)
            print('END', name, row['fem_workflow_wall_seconds'], flush=True)
        summary['status'] = 'complete'
    except BaseException as error:
        if summary['jobs']:
            summary['jobs'][-1]['status'] = 'failed'
            summary['jobs'][-1]['post_acquisition_failure'] = repr(error)
            save_json(output / summary['jobs'][-1]['directory'] / 'timing_summary.json', summary['jobs'][-1])
        summary.update(status='failed', failure=repr(error), traceback=traceback.format_exc()); raise
    finally:
        summary['ended_utc'] = datetime.now(timezone.utc).isoformat()
        save_json(output / 'summary.json', summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--family', choices=['2d', 'shell3d'], required=True)
    ap.add_argument('--ledger', type=Path, required=True)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--mode', choices=['both', 'batch', 'single'], default='both')
    ap.add_argument('--quadratic-source', type=Path)
    ap.add_argument('--q8-adapter', type=Path)
    ap.add_argument('--q8-decision', type=Path)
    ap.add_argument('--decision-validator', type=Path)
    ap.add_argument('--anchor-plan', type=Path)
    ap.add_argument('--projection-archive', type=Path)
    ap.add_argument('--inference-manifest', type=Path)
    ap.add_argument('--allow-idle-pid', action='append', type=int, default=[], help='Explicit control-service exception; PID and creation time are sealed. Never whitelist research jobs.')
    ap.add_argument('--ansys')
    ap.add_argument('--run', action='store_true')
    args = ap.parse_args()
    import psutil
    allowed = [{'pid': p, 'create_time': psutil.Process(p).create_time()} for p in args.allow_idle_pid]
    plan = build_plan(args.family, args.ledger, args.source, args.mode,
        quadratic=args.quadratic_source, adapter=args.q8_adapter, decision=args.q8_decision,
        validator=args.decision_validator, anchor_plan=args.anchor_plan,
        projection_archive=args.projection_archive, inference_manifest=args.inference_manifest,
        allowed_idle_pids=allowed)
    output = args.output.resolve(); plan_sha = v1.install_plan(output, plan)
    print(json.dumps({'plan': str(output / 'benchmark_plan.json'), 'sha256': plan_sha,
                      'jobs': len(plan['jobs']), 'solver_launched': False}), flush=True)
    if args.run:
        source = load_module(args.source, 'timing_cli_source')
        executable = args.ansys or getattr(source, 'exe' if args.family == '2d' else 'EXE')
        execute_plan(plan, output, str(executable), plan_sha)


if __name__ == '__main__':
    main()
