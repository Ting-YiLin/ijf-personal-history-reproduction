from __future__ import annotations
import argparse, importlib.util, json, os, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def paired_cache_dir(out: Path, resume_generated_from: Path | None) -> Path:
    if resume_generated_from is not None:
        return Path(resume_generated_from).resolve() / 'GENERATED_THIS_RUN'
    return out / 'GENERATED_THIS_RUN'

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-config', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--resume-generated-from', type=Path,
                    help='Reuse only hash-verified provider-RAW-derived purchase/mapping caches from a prior attempt')
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    p = ROOT / 'ENGINEERING_CANDIDATE' / 'rees46_route.py'
    spec = importlib.util.spec_from_file_location('locked_rees46_route', p)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
    started_utc = datetime.now(timezone.utc).isoformat()
    started = time.time()
    try:
        metrics, arrays = module.run(a.source_config, a.out, ROOT,
                                     resume_generated_from=a.resume_generated_from)
        report = json.loads((a.out / 'recomputed_science_report.json').read_text(encoding='utf-8-sig'))
        pair_module_path = ROOT / 'ENGINEERING_CANDIDATE' / 'v9_rees46_pairs.py'
        pair_spec = importlib.util.spec_from_file_location('v9_rees46_pairs', pair_module_path)
        pair_module = importlib.util.module_from_spec(pair_spec)
        sys.modules[pair_spec.name] = pair_module
        pair_spec.loader.exec_module(pair_module)
        pair_cache = paired_cache_dir(a.out, a.resume_generated_from)
        pair_receipt = pair_module.run(
            ROOT / 'CODE' / 'legacy' / 'src' / 'models' / 'rees46_transport_engine_frozen.py',
            pair_cache / 'purchase_events.bin',
            pair_cache / 'mapping.json',
            report['result']['lambda_map'],
            a.out / 'PAIR_LOSSES_PRIVATE.csv.gz',
            report['result'], event_arrays=arrays)
        metrics['paired_core'] = pair_receipt
        receipt = json.loads((a.out / 'lineage.json').read_text(encoding='utf-8'))
        receipt.update({'status': 'PASS_RAW_TO_RESULTS', 'metrics': metrics,
                        'elapsed_seconds': round(time.time() - started, 3),
                        'started_utc': started_utc,
                        'finished_utc': datetime.now(timezone.utc).isoformat(),
                        'frozen_engine_sha256': receipt.get('engine_sha256'),
                        'frozen_config_sha256': receipt.get('config_sha256'),
                        'generated_cache_resumed': bool(receipt.get('resumed_fresh_raw_derived_cache')),
                        'source_entry': 'V2 verified RAW route and frozen REES46 engine; unchanged'})
        (a.out / 'RECEIPT.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        print(json.dumps({'status': receipt['status'], 'metrics': metrics, 'elapsed_seconds': receipt['elapsed_seconds']}, sort_keys=True))
        return 0
    except Exception as e:
        receipt = {'market': 'REES46', 'status': 'FAILED_ENGINEERING_RUN', 'error_type': type(e).__name__,
                   'error': str(e)[:500], 'traceback_tail': traceback.format_exc()[-2000:],
                   'started_utc': started_utc,
                   'finished_utc': datetime.now(timezone.utc).isoformat(),
                   'elapsed_seconds': round(time.time() - started, 3)}
        (a.out / 'RECEIPT.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        print(json.dumps({'status': receipt['status'], 'error_type': receipt['error_type'], 'error': receipt['error']}, sort_keys=True))
        return 2

if __name__ == '__main__': raise SystemExit(main())
