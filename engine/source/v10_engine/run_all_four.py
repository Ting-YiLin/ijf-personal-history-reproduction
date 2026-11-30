from __future__ import annotations

import csv
import datetime
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MARKETS = ('GROCERY', 'HM', 'X5', 'REES46')
LOCAL_ONLY = {
    'CONFIG/LOCAL_PROVIDER_SOURCES.json',
    'CONFIG/LOCAL_SCIENCE_BINDINGS.json',
    'CONFIG/LOCAL_EXECUTION_BINDINGS.json',
}


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def candidate_code_sha() -> str:
    h = hashlib.sha256()
    allowed = {'.py', '.bat', '.json', '.csv'}
    for path in sorted(ROOT.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in allowed:
            continue
        rel = path.relative_to(ROOT).as_posix()
        if rel in LOCAL_ONLY or rel in {'MANIFEST_SHA256.csv', 'CODE_SOURCE_MANIFEST.csv', 'SOURCE_LINEAGE.csv', 'CODE_CANDIDATE_MANIFEST.json'} \
                or rel.startswith(('RUNS/', 'LOCAL_TEST_TEMP/', 'PRIVATE_WORK/', '__pycache__/')):
            continue
        h.update(rel.encode('utf-8') + b'\0' + sha_file(path).encode('ascii') + b'\n')
    return h.hexdigest()


def output_sha(out_dir: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(out_dir.rglob('*')):
        if (not path.is_file() or path.name in {'RECEIPT.json', 'ENTRYPOINT.log', 'OUTPUT_SHA256.csv'}
                or path.suffix.lower() == '.pyc' or '__pycache__' in path.parts):
            continue
        rel = path.relative_to(out_dir).as_posix()
        h.update(rel.encode('utf-8') + b'\0' + sha_file(path).encode('ascii') + b'\n')
    return h.hexdigest()


def raw_sources_for(receipt: dict, config_rows: list) -> dict:
    checks = receipt.get('source_checks')
    if isinstance(checks, list):
        return {str(r.get('role', f'source_{i}')): {
            'expected_sha256': r.get('expected_sha256'),
            'observed_sha256': r.get('observed_sha256'),
            'exists': r.get('exists'),
            'hash_match': r.get('hash_match'),
        } for i, r in enumerate(checks)}
    for key in ('provider_raw_sha256', 'raw_source_sha256', 'raw_sha256_by_role', 'raw_sha256'):
        value = receipt.get(key)
        if value is not None:
            return value if isinstance(value, dict) else {'provider_raw': value}
    return {str(r.get('role', f'source_{i}')): {'expected_sha256': r.get('sha256'), 'observed_sha256': None}
            for i, r in enumerate(config_rows)}


def scoring_sources_for(receipt: dict) -> dict | None:
    found = {}
    for key in ('scoring_source_sha256', 'scorer_sha256', 'source_program_sha256', 'frozen_engine_sha256'):
        if key in receipt:
            found[key] = receipt[key]
    if receipt.get('frozen_science_engine_used') and receipt.get('engine_sha256'):
        found['frozen_science_engine'] = receipt['engine_sha256']
    return found or None


def stage_status_for(receipt: dict) -> dict:
    out = dict(receipt.get('stage_status', {})) if isinstance(receipt.get('stage_status'), dict) else {}
    keys = ('raw_loader', 'candidate_construction', 'group_count', 'single_events',
            'events', 'scoring', 'formal_evaluator', 'component_status',
            'mapping_generator_blocker', 'fresh_raw_event_build', 'h2_scoring', 'h3_sensitivity')
    out.update({key: receipt[key] for key in keys if key in receipt})
    return out


def source_missing(rows: list) -> list:
    missing = []
    for row in rows:
        path = Path(os.path.expandvars(os.path.expanduser(str(row.get('path', '')))))
        if not path.is_file():
            missing.append({'role': row.get('role'), 'expected_sha256': row.get('sha256'), 'exists': False})
    return missing


def expected_route_exit(status: str) -> int:
    if status == 'PASS_RAW_TO_RESULTS':
        return 0
    if status == 'PASS_RAW_PLUS_FROZEN_PREOUTCOME_DESIGN':
        return 0
    if status in {'PASS_RAW_OR_MAPPING_ONLY', 'PASS_RAW_SENSITIVITY_REPLAY', 'PASS_RAW_PARTIAL',
                  'PASS_CANDIDATE_SCORE_NOT_AUTHORITY'}:
        return 3
    if status.startswith('BLOCKED'):
        return 4
    return 2


def main() -> int:
    config = ROOT / 'CONFIG' / 'LOCAL_PROVIDER_SOURCES.json'
    science = ROOT / 'CONFIG' / 'LOCAL_SCIENCE_BINDINGS.json'
    execution = ROOT / 'CONFIG' / 'LOCAL_EXECUTION_BINDINGS.json'
    if not config.is_file() or not science.is_file() or not execution.is_file():
        print('BLOCKED_LOCAL_BINDING: verified local-only bindings are missing')
        return 2

    cfg = json.loads(config.read_text(encoding='utf-8-sig'))
    exec_cfg = json.loads(execution.read_text(encoding='utf-8-sig'))
    evidence_candidates = (ROOT / 'EVIDENCE', ROOT.parent / 'V6_WORKPACK' / 'EVIDENCE',
                           ROOT.parent / 'WORKPACK' / 'EVIDENCE')
    evidence_default = next((path for path in evidence_candidates if path.is_dir()), evidence_candidates[0])
    evidence_dir = Path(os.environ.get('IJF_V6_EVIDENCE_DIR', str(evidence_default)))
    grocery_python = os.environ.get('IJF_GROCERY_PYTHON') or exec_cfg.get('grocery_python') or sys.executable
    grocery_python = os.path.expandvars(os.path.expanduser(grocery_python))
    run_id = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_V10_DOWNSTREAM_FULL_RERUN'
    run_root = Path(os.environ.get('IJF_RUN_ROOT', str(ROOT / 'RUNS' / run_id)))
    run_root.mkdir(parents=True, exist_ok=False)
    temp_root = run_root / 'TEMP'
    temp_root.mkdir(parents=True, exist_ok=True)
    os.environ['TEMP'] = str(temp_root)
    os.environ['TMP'] = str(temp_root)
    tempfile.tempdir = str(temp_root)
    code_sha = candidate_code_sha()
    commands = {
        'GROCERY': [grocery_python, '-u', str(ROOT / 'route_grocery.py'), '--source-config', str(config), '--out', str(run_root / 'GROCERY'), '--evidence-dir', str(evidence_dir)],
        'HM': [sys.executable, '-u', str(ROOT / 'route_hm.py'), '--source-config', str(config), '--out', str(run_root / 'HM'), '--evidence-dir', str(evidence_dir)],
        'X5': [sys.executable, '-u', str(ROOT / 'route_x5_combined.py'), '--source-config', str(config), '--execution-config', str(execution), '--out', str(run_root / 'X5')],
        'REES46': [sys.executable, '-u', str(ROOT / 'route_rees46.py'), '--source-config', str(config), '--out', str(run_root / 'REES46')],
    }
    statuses = {}

    for market in MARKETS:
        started = time.time()
        market_dir = run_root / market
        market_dir.mkdir(parents=True, exist_ok=True)
        rows = cfg.get('markets', {}).get(market, [])
        missing = source_missing(rows)
        process_code = None
        if not rows or missing:
            receipt = {'market': market, 'status': 'BLOCKED_SOURCE', 'source_checks': missing,
                       'blocker': 'A required provider RAW source is not present.'}
            process_code = 4
            write_json(market_dir / 'RECEIPT.json', receipt)
            (market_dir / 'ENTRYPOINT.log').write_text('BLOCKED_SOURCE: required provider RAW source not present.\n', encoding='utf-8')
        else:
            print('MARKET_START ' + market, flush=True)
            log_path = market_dir / 'ENTRYPOINT.log'
            try:
                with log_path.open('w', encoding='utf-8') as log:
                    proc = subprocess.run(commands[market], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                          timeout=21600, check=False)
                process_code = proc.returncode
                receipt_path = market_dir / 'RECEIPT.json'
                if receipt_path.is_file():
                    receipt = json.loads(receipt_path.read_text(encoding='utf-8-sig'))
                else:
                    receipt = {'market': market, 'status': 'FAILED_ENGINEERING_RUN',
                               'error_type': 'MissingReceipt', 'error': 'route did not write a receipt'}
                    write_json(receipt_path, receipt)
            except subprocess.TimeoutExpired:
                process_code = 2
                receipt = {'market': market, 'status': 'FAILED_TIMEOUT', 'error_type': 'TimeoutExpired'}
                write_json(market_dir / 'RECEIPT.json', receipt)
            except Exception as exc:
                process_code = 2
                receipt = {'market': market, 'status': 'FAILED_ENGINEERING_RUN',
                           'error_type': type(exc).__name__}
                write_json(market_dir / 'RECEIPT.json', receipt)

        status = str(receipt.get('status', 'FAILED_ENGINEERING_RUN'))
        expected_code = expected_route_exit(status)
        code_mismatch = process_code != expected_code
        output_hash = output_sha(market_dir)
        receipt.update({
            'run_id': run_id,
            'candidate_code_sha': code_sha,
            'raw_source_sha': raw_sources_for(receipt, rows),
            'scoring_source_sha': scoring_sources_for(receipt),
            'stage_status': stage_status_for(receipt),
            'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'exit_code': process_code,
            'expected_exit_code': expected_code,
            'exit_code_match': not code_mismatch,
            'new_output_sha': output_hash,
            'comparison_to_R11': receipt.get('comparison_to_R11', 'NOT_REPORTED_BY_ROUTE'),
        })
        write_json(market_dir / 'RECEIPT.json', receipt)
        elapsed = round(time.time() - started, 3)
        statuses[market] = {'status': status, 'exit_code': process_code,
                            'expected_exit_code': expected_code, 'exit_code_match': not code_mismatch,
                            'receipt_sha256': sha_file(market_dir / 'RECEIPT.json'),
                            'new_output_sha': output_hash, 'elapsed_seconds': elapsed}
        print(f'MARKET_END {market} status={status} rc={process_code} elapsed={elapsed:.1f}s', flush=True)

    analysis_dir = run_root / 'ANALYSIS'
    analysis_log = analysis_dir / 'POSTPROCESS.log'
    analysis_script = ROOT / 'TOOLS' / 'v9_postprocess.py'
    try:
        analysis_dir.mkdir(parents=True, exist_ok=True)
        with analysis_log.open('w', encoding='utf-8') as log:
            post = subprocess.run([sys.executable, '-u', str(analysis_script), '--run-root', str(run_root)],
                                  cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=21600, check=False)
        analysis_status = json.loads((analysis_dir / 'POSTPROCESS_STATUS.json').read_text(encoding='utf-8-sig')) \
            if (analysis_dir / 'POSTPROCESS_STATUS.json').is_file() else {'status': 'FAILED_MISSING_STATUS'}
        analysis_status['exit_code'] = post.returncode
        analysis_status['receipt_sha256'] = sha_file(analysis_dir / 'POSTPROCESS_STATUS.json') \
            if (analysis_dir / 'POSTPROCESS_STATUS.json').is_file() else None
    except Exception as exc:
        analysis_status = {'status': 'FAILED_POSTPROCESS', 'error_type': type(exc).__name__,
                           'error': str(exc)[:400], 'exit_code': 2}
        analysis_log.parent.mkdir(parents=True, exist_ok=True)
        analysis_log.write_text(json.dumps(analysis_status, sort_keys=True) + '\n', encoding='utf-8')

    formal = sum(1 for row in statuses.values() if row['status'] in {'PASS_RAW_TO_RESULTS', 'PASS_RAW_PLUS_FROZEN_PREOUTCOME_DESIGN'})
    bad_status = any(row['status'].startswith('FAILED') for row in statuses.values())
    bad_exit = any(not row['exit_code_match'] for row in statuses.values())
    if bad_status or bad_exit or str(analysis_status.get('status', '')).startswith('FAILED'):
        status, exit_code = 'INTEGRITY_OR_ENGINEERING_ERROR', 2
    elif formal == 4 and analysis_status.get('status') == 'PASS':
        status, exit_code = 'PASS', 0
    elif formal > 0 or analysis_status.get('status') == 'PARTIAL':
        status, exit_code = 'PARTIAL', 3
    else:
        status, exit_code = 'BLOCKED', 4

    summary = {'run_id': run_id, 'status': status, 'exit_code': exit_code,
               'market_status': statuses, 'formal_raw_to_results_count': formal,
               'cross_market_analysis': analysis_status.get('status', 'NOT_RUN'),
               'analysis_receipt_sha256': analysis_status.get('receipt_sha256'),
               'science_authority': 'R11_IMMUTABLE',
               'input_policy': 'PROVIDER_RAW_ONLY_PLUS_LOCKED_PREOUTCOME_DESIGN',
               'publishing_status': 'PRIVATE_CANDIDATE_NOT_APPROVED'}
    write_json(run_root / 'SUMMARY.json', summary)
    with (run_root / 'MARKET_STATUS.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['market', 'status', 'exit_code', 'expected_exit_code', 'exit_code_match', 'elapsed_seconds', 'receipt_sha256', 'new_output_sha'])
        for market in MARKETS:
            row = statuses[market]
            w.writerow([market, row['status'], row['exit_code'], row['expected_exit_code'], row['exit_code_match'],
                        row['elapsed_seconds'], row['receipt_sha256'], row['new_output_sha']])
    print(json.dumps(summary, sort_keys=True), flush=True)
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
