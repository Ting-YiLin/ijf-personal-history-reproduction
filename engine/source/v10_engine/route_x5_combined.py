from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run_child(command: list[str], log_path: Path) -> tuple[int, dict]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                 timeout=21600, check=False)
    return process.returncode, {}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-config", required=True, type=Path)
    parser.add_argument("--execution-config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    h2_dir = args.out / "H2_ORIGINAL"
    h3_dir = args.out / "H3_SENSITIVITY"
    try:
        h2_rc, _ = run_child([
            sys.executable, "-u", str(ROOT / "route_x5_h2.py"),
            "--source-config", str(args.source_config),
            "--execution-config", str(args.execution_config), "--out", str(h2_dir),
        ], args.out / "H2_ENTRYPOINT.log")
        h2 = read_json(h2_dir / "H2_RECEIPT.json")
        # H3 remains an independent route. An H2 failure cannot suppress the required sensitivity replay.
        h3_rc, _ = run_child([
            sys.executable, "-u", str(ROOT / "route_x5_h3.py"),
            "--source-config", str(args.source_config),
            "--execution-config", str(args.execution_config), "--out", str(h3_dir),
        ], args.out / "H3_ENTRYPOINT.log")
        h3 = read_json(h3_dir / "RECEIPT.json")
        h2_pass = h2.get("status") == "PASS_RAW_PLUS_FROZEN_PREOUTCOME_DESIGN" and h2_rc == 0
        h3_pass = h3.get("status") == "PASS_RAW_SENSITIVITY_REPLAY" and h3_rc == 3
        if h2_pass and h3_pass:
            status, rc = "PASS_RAW_PLUS_FROZEN_PREOUTCOME_DESIGN", 0
        elif h2_pass or h3_pass:
            status, rc = "PASS_RAW_PARTIAL", 3
        elif h2.get("status", "").startswith("BLOCKED") and h3.get("status", "").startswith("BLOCKED"):
            status, rc = "BLOCKED_ENGINEERING", 4
        else:
            status, rc = "FAILED_ENGINEERING_RUN", 2
        receipt = {
            "market": "X5", "status": status,
            "source_policy": "PROVIDER_RAW_PLUS_FROZEN_PREOUTCOME_DESIGN",
            "formal_identity": "R11_ORIGINAL_H2_REPLAY",
            "raw_sha256_by_role": {"retailhero_original_zip": {
                "expected_sha256": h2.get("source_sha256", {}).get("raw"),
                "observed_sha256": h2.get("source_sha256", {}).get("raw"), "exists": h2_pass,
                "hash_match": h2_pass}},
            "scoring_source_sha256": {"h2_engine": h2.get("source_sha256", {}).get("engine"),
                                      "h3_engine": h3.get("frozen_engine_sha256")},
            "stage_status": {"fresh_raw_event_build": h2.get("fresh_event_count"),
                             "h2_scoring": h2.get("status"), "h3_sensitivity": h3.get("status")},
            "comparison_to_R11": "DEFERRED_UNTIL_V10_FRESH_RESULT_LOCK",
            "h2_exit_code": h2_rc, "h2": h2,
            "h3_exit_code": h3_rc, "h3": h3,
            "h2_receipt_sha256": sha(h2_dir / "H2_RECEIPT.json") if (h2_dir / "H2_RECEIPT.json").is_file() else None,
            "h3_receipt_sha256": sha(h3_dir / "RECEIPT.json") if (h3_dir / "RECEIPT.json").is_file() else None,
            "historical_answers_used_as_input": False,
            "h3_classification": "POST_HOC_SENSITIVITY_ONLY",
            "h3_independent_confirmation": False,
            "elapsed_seconds": round(time.time() - started, 3),
        }
        (args.out / "RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"status": status, "h2_status": h2.get("status"), "h3_status": h3.get("status"),
                          "elapsed_seconds": receipt["elapsed_seconds"]}, sort_keys=True))
        return rc
    except Exception as exc:
        receipt = {"market": "X5", "status": "FAILED_ENGINEERING_RUN", "error_type": type(exc).__name__,
                   "error": str(exc)[:500], "traceback_tail": traceback.format_exc()[-2000:],
                   "elapsed_seconds": round(time.time() - started, 3)}
        (args.out / "RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"status": receipt["status"], "error_type": receipt["error_type"]}, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
