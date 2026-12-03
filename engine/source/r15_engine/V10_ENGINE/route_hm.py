from __future__ import annotations
import argparse, hashlib, json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED_TX = 'fff5e3b35c1b26016aa0bf2231be9525bc766eed32c94f1653420b465aef84fa'
EXPECTED_TX_ZIP = '5fcc90e80355e35aa04c04aa5c47587f4c6817eb3ba4ed3dc685b89a591559e3'
EXPECTED_ART = '25f21882053517f7684ea43f524225a9481a7bb9aab9cf0abfc7fe8c4576a72b'
EXPECTED_GROUPS = '4ebe967dc399a054deca3315761f46e20c0104ebd2bd0a605bab92ba847d72ea'
EXPECTED_GROUP_MANIFEST = '3de219afd118c8aec6c835825b6a536d0916d2a6e3f38f481446d178234bb95e'
EXPECTED_EVENTS_MANIFEST = '9e312488fd744ae7af16cb483cc6d2130f0e9dfb65baa2693fe4bd8237a6fb29'


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def find_role(source_cfg: dict, role: str) -> dict:
    rows = source_cfg.get('markets', {}).get('HM', [])
    matches = [r for r in rows if r.get('role') == role and r.get('type') == 'PROVIDER_RAW']
    if len(matches) != 1:
        raise RuntimeError('HM_PROVIDER_ROLE_MISSING_OR_DUPLICATE:' + role)
    row = matches[0]
    path = Path(os.path.expandvars(os.path.expanduser(row['path'])))
    if not path.is_file():
        raise RuntimeError('HM_PROVIDER_RAW_MISSING:' + role)
    got = sha(path)
    if got.lower() != str(row.get('sha256', '')).lower():
        raise RuntimeError('HM_PROVIDER_RAW_HASH_MISMATCH:' + role)
    return {'path': path, 'sha256': got, 'basename': path.name}


def copy_from_zip(raw_zip: Path, dest: Path) -> str:
    if sha(raw_zip) == EXPECTED_TX:
        shutil.copyfile(raw_zip, dest)
        if sha(dest) != EXPECTED_TX:
            raise RuntimeError("HM_CSV_COPY_HASH_MISMATCH")
        return EXPECTED_TX
    with zipfile.ZipFile(raw_zip) as z:
        members = [x for x in z.infolist() if Path(x.filename).name == 'transactions_train.csv']
        if len(members) != 1:
            raise RuntimeError('HM_TRANSACTION_MEMBER_NOT_UNIQUE')
        tmp = dest.with_suffix('.csv.tmp')
        h = hashlib.sha256()
        with z.open(members[0]) as src, tmp.open('wb') as dst:
            while True:
                b = src.read(8 * 1024 * 1024)
                if not b:
                    break
                h.update(b)
                dst.write(b)
        tmp.replace(dest)
        got = h.hexdigest()
        if got != EXPECTED_TX:
            raise RuntimeError('HM_EXTRACTED_TRANSACTION_HASH_MISMATCH')
        return got


def run(source_config: Path, out: Path, evidence_dir: Path | None = None) -> dict:
    started = time.time()
    receipt = {'market': 'HM', 'status': 'INIT', 'source_policy': 'PROVIDER_RAW_ONLY',
               'uses_historical_results_as_input': False, 'score_stage': 'NOT_RUN',
               'elapsed_seconds': None}
    try:
        cfg = json.loads(source_config.read_text(encoding='utf-8-sig'))
        tx = find_role(cfg, 'transactions_provider_raw')
        art = find_role(cfg, 'articles_provider_raw')
        if tx['sha256'] != EXPECTED_TX or art['sha256'] != EXPECTED_ART:
            raise RuntimeError('HM_PROVIDER_RAW_LOCK_MISMATCH')
        pack = out / 'HMPACK'
        src = ROOT / 'PROGRAMS' / 'HM' / 'HMPACK'
        pack.mkdir(parents=True, exist_ok=True)
        (pack / 'PROGRAM').mkdir(parents=True, exist_ok=True)
        for script in ('common.py', 'prepare_frozen_groups.py', 'prepare_event_shards.py'):
            shutil.copy2(src / 'PROGRAM' / script, pack / 'PROGRAM' / script)
        shutil.copytree(src / 'CFG', pack / 'CFG')
        (pack / 'INPUT').mkdir(parents=True, exist_ok=True)
        (pack / 'LOGS').mkdir(parents=True, exist_ok=True)
        tx_hash = copy_from_zip(tx['path'], pack / 'INPUT' / 'transactions_train.csv')
        shutil.copyfile(art['path'], pack / 'INPUT' / 'articles.csv')
        art_hash = sha(pack / 'INPUT' / 'articles.csv')
        if art_hash != EXPECTED_ART:
            raise RuntimeError('HM_ARTICLES_COPY_HASH_MISMATCH')
        child_env = os.environ.copy()
        program_path = str(pack / 'PROGRAM')
        existing_pythonpath = child_env.get('PYTHONPATH', '')
        child_env['PYTHONPATH'] = program_path + (os.pathsep + existing_pythonpath if existing_pythonpath else '')
        for script in ('prepare_frozen_groups.py', 'prepare_event_shards.py'):
            log_path = pack / 'LOGS' / (script.removesuffix('.py') + '.txt')
            with log_path.open('w', encoding='utf-8') as log:
                proc = subprocess.run([sys.executable, '-u', 'PROGRAM/' + script], cwd=pack, env=child_env,
                                      stdout=log, stderr=subprocess.STDOUT, timeout=21600, check=False)
            if proc.returncode != 0:
                raise RuntimeError('HM_COMPONENT_FAILED:' + script + ':exit=' + str(proc.returncode))
        prepared = json.loads((pack / 'STATE' / 'PREPARED.json').read_text(encoding='utf-8'))
        built = json.loads((pack / 'STATE' / 'EVENT_BUILD_DONE.json').read_text(encoding='utf-8'))
        observed = {'groups_csv_sha256': sha(pack / 'LOCAL' / 'groups.csv'),
                    'sku_map_sha256': sha(pack / 'LOCAL' / 'sku_to_group.json'),
                    'groups_manifest_sha256': prepared['primary_groups_local_sha256'],
                    'events_manifest_sha256': built['events_manifest_sha256']}
        if observed['groups_csv_sha256'] != EXPECTED_GROUPS or observed['groups_manifest_sha256'] != EXPECTED_GROUP_MANIFEST or observed['events_manifest_sha256'] != EXPECTED_EVENTS_MANIFEST:
            raise RuntimeError('HM_FROZEN_COMPONENT_HASH_MISMATCH')
        evidence_dir = evidence_dir or Path(os.environ.get('IJF_V6_EVIDENCE_DIR', ROOT.parent / 'WORKPACK' / 'EVIDENCE'))
        from PROGRAMS.HM.hm_b1_adapter import run as run_b1
        score = run_b1(pack, evidence_dir, out)
        receipt.update({
            **score,
            'status': score.get('status', 'FAILED_ENGINEERING_RUN'),
            'score_stage': 'PASS_CANDIDATE_SCORE_NOT_AUTHORITY',
            'raw_sha256': {'transactions_zip': None, 'transactions_input_representation': 'OFFICIAL_UNCOMPRESSED_CSV', 'transactions_csv': tx_hash, 'articles_csv': art_hash},
            'generated_sha256': observed,
            'group_count': int(built['group_count']),
            'single_events': int(built['single_events_total']),
            'ambiguous_excluded': int(built['ambiguous_excluded_total']),
            'same_date_state_rule': built['same_date_state_rule'],
            'component_source_sha256': {name: sha(src / 'PROGRAM' / name) for name in ('prepare_frozen_groups.py', 'prepare_event_shards.py', 'common.py')},
            'formal_evaluator': 'RECOVERED_EXACT_SCORER_HELPER_WITH_RAW_TUNE_ADAPTER',
            'development_only_scoring_program_invoked': False,
            'diagnostic_only': True,
            'blocker': score.get('blocker'),
        })
    except Exception as e:
        receipt.update({'status': 'FAILED_ENGINEERING_RUN', 'error_type': type(e).__name__, 'error': str(e)[:500]})
    finally:
        if 'pack' in locals() and pack.exists():
            shutil.rmtree(pack, ignore_errors=True)
    receipt['elapsed_seconds'] = round(time.time() - started, 3)
    write_json(out / 'RECEIPT.json', receipt)
    return receipt


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-config', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--evidence-dir', type=Path)
    a = ap.parse_args()
    r = run(a.source_config, a.out, a.evidence_dir)
    print(json.dumps(r, ensure_ascii=False, sort_keys=True))
    if r['status'] == 'PASS_RAW_TO_RESULTS':
        raise SystemExit(0)
    if r['status'] in {'PASS_RAW_OR_MAPPING_ONLY', 'PASS_RAW_SENSITIVITY_REPLAY', 'PASS_RAW_PARTIAL', 'PASS_CANDIDATE_SCORE_NOT_AUTHORITY'}:
        raise SystemExit(3)
    if r['status'].startswith('BLOCKED'):
        raise SystemExit(4)
    raise SystemExit(2)


