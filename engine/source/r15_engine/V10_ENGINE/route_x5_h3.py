from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, os, sys, time, traceback, types
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED_MAPPING = '08cf92b1c45c56a113cb458032f3caf1ecd82919d5d12f0fa945c5532800e5cb'
EXPECTED_LAMBDA = '7eaabc46b072c1d99534e60ed96b8b4d2323d8617e5345973800528f88706029'

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(16 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n', encoding='utf-8')

def load_engine():
    program = ROOT / 'PROGRAMS' / 'X5_H3' / 'PROGRAM'
    sys.path.insert(0, str(program))
    # The legacy helper writes to its historical R5R7W2 paths at import time.
    # Supply the two pure file utilities expected by the frozen engine so its
    # code remains byte-identical and all outputs stay in this run directory.
    common = types.ModuleType('common')
    common.sha256_file = lambda p, progress=False: sha(Path(p))
    def atomic_savez(path, **arrays):
        import numpy as np
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + '.tmp')
        with tmp.open('wb') as f: np.savez_compressed(f, **arrays)
        tmp.replace(path)
    common.atomic_savez = atomic_savez
    sys.modules['common'] = common
    path = program / 'core_engine.py'
    spec = importlib.util.spec_from_file_location('locked_x5_h3_core_engine', path)
    mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
    return mod, program

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-config', required=True, type=Path)
    ap.add_argument('--execution-config', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    receipt = {'market': 'X5', 'status': 'INIT', 'source_policy': 'PROVIDER_RAW_PLUS_FROZEN_PREOUTCOME_DESIGN',
               'uses_historical_event_cache_as_input': False, 'mapping_generator_recovered': False,
               'science_classification': 'POST_HOC_SENSITIVITY_ONLY', 'independent_confirmation': False}
    started = time.time()
    try:
        source_cfg = json.loads(a.source_config.read_text(encoding='utf-8-sig'))
        rows = source_cfg.get('markets', {}).get('X5', [])
        raw_rows = [r for r in rows if r.get('type') == 'PROVIDER_RAW' and r.get('role') == 'retailhero_original_zip']
        if len(raw_rows) != 1: raise RuntimeError('X5_PROVIDER_RAW_ROLE_MISSING_OR_DUPLICATE')
        raw = Path(os.path.expandvars(os.path.expanduser(raw_rows[0]['path'])))
        bind = json.loads(a.execution_config.read_text(encoding='utf-8-sig'))
        map_cfg = bind.get('x5_preoutcome_mapping', {})
        map_path = Path(os.path.expandvars(os.path.expanduser(map_cfg.get('path', ''))))
        lm = bind.get('x5_fixed_lambda_map', {})
        if not raw.is_file() or not map_path.is_file(): raise RuntimeError('X5_RAW_OR_FROZEN_MAPPING_MISSING')
        lambda_path = Path(os.path.expandvars(os.path.expanduser(lm.get('path', ''))))
        if not lambda_path.is_file(): raise RuntimeError('X5_FROZEN_LAMBDA_MAP_MISSING')
        map_sha = sha(map_path); lambda_sha = sha(lambda_path)
        if map_sha != EXPECTED_MAPPING or map_sha.lower() != str(raw_rows[0].get('preoutcome_mapping_sha256', EXPECTED_MAPPING)).lower():
            raise RuntimeError('X5_FROZEN_PREOUTCOME_MAPPING_HASH_MISMATCH')
        if lambda_sha != EXPECTED_LAMBDA or lambda_sha.lower() != str(lm.get('sha256', '')).lower():
            raise RuntimeError('X5_FROZEN_LAMBDA_MAP_HASH_MISMATCH')
        engine, program = load_engine()
        engine_sha = sha(program / 'core_engine.py')
        plan = json.loads((ROOT / 'PROGRAMS' / 'X5_H3' / 'CONTROL' / 'ANALYSIS_PLAN.json').read_text(encoding='utf-8'))
        source_cfg_h3 = json.loads((ROOT / 'PROGRAMS' / 'X5_H3' / 'CONTROL' / 'FROZEN_RUN_CONFIG.json').read_text(encoding='utf-8'))
        raw_expected = source_cfg_h3['expected_sha256']['raw']
        if raw_expected.lower() != str(raw_rows[0].get('sha256', '')).lower(): raise RuntimeError('X5_RAW_LOCK_CONFIG_MISMATCH')
        generated = a.out / 'GENERATED_THIS_RUN'
        generated.mkdir(parents=True, exist_ok=True)
        cache_path = generated / 'C_MAPPED_EVENTS_H3_RAW.npz'
        build = engine.build_augmented_cache(raw, map_path, cache_path, raw_expected, EXPECTED_MAPPING,
                                             lambda message: print(message, flush=True))
        cache = engine.load_cache(cache_path)
        validation = engine.validate_cache(cache)
        with lambda_path.open('r', encoding='utf-8-sig', newline='') as f:
            lambda_rows = list(csv.DictReader(f))
        fixed_maps = engine.lambda_map_from_rows(lambda_rows, cache['task_hash'])
        task_files = []
        selected_lambdas = []
        task_dir = a.out / 'PRIVATE_TASK_OUTPUTS'
        task_dir.mkdir(parents=True, exist_ok=True)
        for ti, (lo, hi) in enumerate(engine.task_slices(cache['task'], 200)):
            retuned, grid = engine.tune_task(cache, lo, hi)
            arr, anomalies = engine.score_task(cache, lo, hi, fixed_maps[ti], retuned)
            if anomalies: raise RuntimeError('X5_MASS_PRESERVE_ANOMALY')
            task_path = task_dir / f'task_{ti:03d}.npz'
            import numpy as np
            with task_path.open('wb') as f: np.savez_compressed(f, **arr)
            task_files.append(task_path)
            for setting in ('R_RAW', 'R_T30', 'R_T180'):
                selected_lambdas.append({'task_index': ti, 'task_hash': str(cache['task_hash'][ti]),
                                         'setting': setting, **{b: float(retuned[setting][b]) for b in engine.BINS}})
            if (ti + 1) % 25 == 0: print(f'X5_TASKS {ti + 1}/200', flush=True)
        metrics, hh, task = engine.aggregate_arm_metrics(task_files)
        expected = plan['expected_eval_counts']
        count_ok = len(hh) == int(expected['events']) and len(set(hh.tolist())) == int(expected['households']) and len(set(task.tolist())) == int(expected['tasks'])
        if not count_ok: raise RuntimeError('X5_FORMAL_POPULATION_COUNT_MISMATCH')
        contrasts = [tuple(x) for x in plan['contrasts']]
        boot_cfg = plan['bootstrap']; reps = int(boot_cfg['reps']); seed = int(boot_cfg['seed'])
        boot = engine.bootstrap_contrasts(task_files, contrasts, reps, seed,
                                          lambda message: print(message, flush=True))
        means = {r['setting']: float(r['mean_nll']) for r in metrics}
        contrast_rows = []
        import numpy as np
        for k, (left, right) in enumerate(contrasts):
            lo, hi = np.quantile(boot[:, k], [0.025, 0.975])
            contrast_rows.append({'left': left, 'right': right, 'difference_nll': means[left] - means[right],
                                  'ci_low': float(lo), 'ci_high': float(hi), 'bootstrap_reps': reps,
                                  'seed': seed, 'cluster': 'household', 'event_weighted': True,
                                  'condition_on_selected_lambda': True})
        for name, rows_out in (('ARM_METRICS.csv', metrics), ('PAIRED_CONTRASTS.csv', contrast_rows),
                               ('RETUNED_LAMBDA_MAPS.csv', selected_lambdas)):
            fields = list(dict.fromkeys(k for row in rows_out for k in row))
            with (a.out / name).open('w', encoding='utf-8-sig', newline='') as f:
                w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows_out)
        receipt.update({'status': 'PASS_RAW_SENSITIVITY_REPLAY', 'provider_raw_sha256': str(raw_rows[0]['sha256']),
                        'preoutcome_mapping_sha256': map_sha, 'fixed_lambda_map_sha256': lambda_sha,
                        'frozen_engine_sha256': engine_sha, 'fresh_cache_sha256': sha(cache_path),
                        'cache_build': build, 'cache_validation': validation,
                        'events': int(expected['events']), 'households': int(expected['households']), 'tasks': int(expected['tasks']),
                        'bootstrap': {'reps': reps, 'seed': seed, 'cluster': 'household', 'paired': True},
                        'contrasts': contrast_rows,
                        'mapping_generator_blocker': 'Original preoutcome mapping generator not found; only the SHA-locked mapping was used as frozen design input.',
                        'historical_results_used_as_input': False,
                        'source_program_sha256': {'core_engine.py': engine_sha,
                            'self_tests.py': sha(program / 'self_tests.py')},
                        'outputs': {'ARM_METRICS.csv': sha(a.out / 'ARM_METRICS.csv'),
                                    'PAIRED_CONTRASTS.csv': sha(a.out / 'PAIRED_CONTRASTS.csv'),
                                    'RETUNED_LAMBDA_MAPS.csv': sha(a.out / 'RETUNED_LAMBDA_MAPS.csv')},
                        'elapsed_seconds': round(time.time() - started, 3)})
        write_json(a.out / 'RECEIPT.json', receipt)
        print(json.dumps({'status': receipt['status'], 'events': receipt['events'], 'households': receipt['households'],
                          'contrasts': contrast_rows, 'elapsed_seconds': receipt['elapsed_seconds']}, sort_keys=True))
        return 3
    except Exception as e:
        receipt.update({'status': 'FAILED_ENGINEERING_RUN', 'error_type': type(e).__name__,
                        'error': str(e)[:500], 'traceback_tail': traceback.format_exc()[-2000:],
                        'elapsed_seconds': round(time.time() - started, 3)})
        write_json(a.out / 'RECEIPT.json', receipt)
        print(json.dumps({'status': receipt['status'], 'error_type': receipt['error_type'], 'error': receipt['error']}, sort_keys=True))
        return 2

if __name__ == '__main__': raise SystemExit(main())

