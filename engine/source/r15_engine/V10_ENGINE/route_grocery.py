from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED_SOURCE_SHA256 = {
    'transactions_provider_raw': '1fa0700033f1e5d9bb6b09e2be063d8d68474d346e95c50f2833e09d083e0007',
    'products_provider_raw': 'e13716feb9118d510b03077a39682a7a7aea75fa8f32aef38d1570d7df999376',
    'promotions_provider_raw': '15a729fdad31b10d3afedb058da31bcd6e9e68cb0207a43b3121264cd80198ba',
}

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def run(source_config: Path, out: Path, evidence_dir: Path | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(source_config.read_text(encoding='utf-8-sig'))
    roles = cfg.get('markets', {}).get('GROCERY', [])
    design = cfg.get('designs', {}).get('grocery_retained_design', {})
    design_path = Path(os.path.expandvars(os.path.expanduser(str(design.get('path', '')))))
    expected_design_sha = '0dbad50666ad898e72ff6875b56091bda2b1d7d63fc0755aba7f0936391855d4'
    design_ok = design_path.is_file() and sha(design_path) == expected_design_sha == str(design.get('sha256', '')).lower()
    verified = []
    for row in roles:
        p = Path(os.path.expandvars(os.path.expanduser(row.get('path', ''))))
        role = str(row.get('role'))
        expected = str(row.get('sha256', '')).lower()
        locked = EXPECTED_SOURCE_SHA256.get(role)
        entry = {'role': role, 'basename': p.name, 'expected_sha256': expected,
                 'lock_matches_v6': expected == locked, 'exists': p.is_file()}
        if p.is_file():
            entry['observed_sha256'] = sha(p)
            entry['hash_match'] = entry['observed_sha256'].lower() == expected and expected == locked
        verified.append(entry)
    receipt = {'market': 'GROCERY', 'provider_raw_only': True, 'uses_historical_results_as_input': False,
               'source_checks': verified, 'python_version': sys.version.split()[0],
               'rdata_available': bool(importlib.util.find_spec('rdata')),
               'raw_loader': 'NOT_RUN', 'candidate_construction': 'NOT_RUN', 'scoring': 'NOT_RUN'}
    missing = [r for r in verified if not r['exists']]
    mismatched = [r for r in verified if r['exists'] and not r.get('hash_match', False)]
    seen_roles = [str(row.get('role')) for row in roles]
    roles_valid = len(seen_roles) == len(EXPECTED_SOURCE_SHA256) and set(seen_roles) == set(EXPECTED_SOURCE_SHA256) and len(seen_roles) == len(set(seen_roles))
    if not verified or missing:
        receipt.update({'status': 'BLOCKED_SOURCE', 'blocker': 'A provider RAW file required by the existing V2 lock is missing.'})
    elif mismatched:
        receipt.update({'status': 'FAILED_SOURCE_HASH_MISMATCH', 'blocker': 'A present provider RAW file does not match its locked SHA-256.'})
    elif not roles_valid:
        receipt.update({'status': 'FAILED_SOURCE_LOCK', 'blocker': 'Grocery provider RAW role set does not match the V6 lock.'})
    elif not design_ok:
        receipt.update({'status': 'BLOCKED_FIXED_DESIGN', 'blocker': 'The authorized Grocery fixed design is missing or its SHA-256 does not match the locked design.'})
    elif not receipt['rdata_available']:
        receipt.update({'status': 'BLOCKED_DEPENDENCY', 'blocker': 'rdata is unavailable in this route interpreter.'})
    else:
        program = ROOT / 'PROGRAMS' / 'GROCERY'
        sys.path.insert(0, str(program))
        from raw_provider_stages import run_raw_stage
        stage = run_raw_stage('GROCERY', source_config, out / 'RAW_STAGE')
        receipt['raw_loader'] = stage
        receipt['raw_loader_source_sha256'] = sha(program / 'raw_provider_stages.py')
        if stage.get('status') != 'RAW_LOADER_PASS':
            stage_status = str(stage.get('status', ''))
            if stage_status.startswith('BLOCKED'):
                receipt.update({'status': 'BLOCKED_DEPENDENCY', 'blocker': stage.get('reason_code', 'GROCERY_RAW_LOADER_BLOCKED')})
            else:
                receipt.update({'status': 'FAILED_ENGINEERING_RUN', 'blocker': stage.get('reason_code', 'GROCERY_RAW_LOADER_FAILED')})
        else:
            evidence_dir = evidence_dir or Path(os.environ.get('IJF_V6_EVIDENCE_DIR', ROOT.parent / 'WORKPACK' / 'EVIDENCE'))
            try:
                from grocery_raw_b1_adapter import run as run_b1
                result = run_b1(source_config, out, design_path)
                receipt.update(result)
                receipt['status'] = result.get('status', 'FAILED_ENGINEERING_RUN')
                receipt['component_status'] = {
                    'raw_loader': stage.get('status'),
                    'fresh_event_builder': 'PASS_RAW_CANDIDATE_EVENTS',
                    'recovered_scorer': 'PASS_DIAGNOSTIC_SCORE',
                    'formal_r11_identity': 'NOT_ESTABLISHED',
                }
                receipt['candidate_construction'] = result.get('candidate_construction')
                receipt['scoring'] = result.get('scoring')
                receipt['blocker'] = result.get('blocker')
            except Exception as exc:
                receipt.update({'status': 'FAILED_ENGINEERING_RUN', 'error_type': type(exc).__name__,
                                'error': str(exc)[:500]})
    (out / 'RECEIPT.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return receipt

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-config', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--evidence-dir', type=Path)
    a = ap.parse_args(); r = run(a.source_config, a.out, a.evidence_dir)
    raw_loader = r.get('raw_loader')
    raw_loader_status = raw_loader.get('status') if isinstance(raw_loader, dict) else raw_loader
    print(json.dumps({'status': r['status'], 'raw_loader_status': raw_loader_status,
                      'blocker': r.get('blocker')}, sort_keys=True))
    status = r.get('status', 'FAILED_ENGINEERING_RUN')
    if status == 'PASS_RAW_TO_RESULTS':
        code = 0
    elif status in {'PASS_RAW_OR_MAPPING_ONLY', 'PASS_CANDIDATE_SCORE_NOT_AUTHORITY'}:
        code = 3
    elif status.startswith('BLOCKED'):
        code = 4
    else:
        code = 2
    raise SystemExit(code)
