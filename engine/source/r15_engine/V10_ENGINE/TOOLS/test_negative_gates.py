from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

from audit_run import MARKETS, audit, output_sha, route_exit, sha

ROOT = Path(__file__).resolve().parents[1]


def expect(condition: bool, label: str) -> dict:
    return {"test": label, "status": "PASS" if condition else "FAIL"}


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def invoke(command: list[str], env: dict, cwd: Path) -> tuple[int, dict]:
    returncode = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, check=False).returncode
    return returncode, {}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    work_parent = args.work.resolve()
    work = work_parent / ("NEGATIVE_GATES_" + uuid.uuid4().hex)
    work.mkdir(parents=True, exist_ok=True)
    temp = work / "TEMP"
    temp.mkdir(exist_ok=True)
    env = dict(__import__("os").environ)
    env["TEMP"] = str(temp)
    env["TMP"] = str(temp)
    rows = []
    dummy = work / "dummy_source.bin"
    dummy.write_bytes(b"negative-gate-only")

    missing_cfg = work / "missing_source.json"
    write_json(missing_cfg, {"markets": {"GROCERY": [{"role": "tx", "path": str(work / "absent.raw"), "sha256": "0"*64}]}})
    out = work / "missing_source_out"
    proc = subprocess.run([sys.executable, str(ROOT / "route_grocery.py"), "--source-config", str(missing_cfg), "--out", str(out)],
                          cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    receipt = json.loads((out / "RECEIPT.json").read_text(encoding="utf-8"))
    rows.append(expect(proc.returncode == 4 and receipt.get("status") == "BLOCKED_SOURCE", "missing_provider_source_blocks_rc4"))

    mismatch_cfg = work / "source_hash_mismatch.json"
    write_json(mismatch_cfg, {"markets": {"GROCERY": [{"role": "tx", "path": str(dummy), "sha256": "0"*64}]}})
    out = work / "source_hash_mismatch_out"
    proc = subprocess.run([sys.executable, str(ROOT / "route_grocery.py"), "--source-config", str(mismatch_cfg), "--out", str(out)],
                          cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    receipt = json.loads((out / "RECEIPT.json").read_text(encoding="utf-8"))
    rows.append(expect(proc.returncode == 2 and receipt.get("status") == "FAILED_SOURCE_HASH_MISMATCH", "source_sha_mismatch_fails_rc2"))

    h2_source = work / "h2_source.json"
    h2_binding = work / "h2_binding_missing_mapping.json"
    write_json(h2_source, {"markets": {"X5": [{"type": "PROVIDER_RAW", "role": "retailhero_original_zip",
                                                  "path": str(dummy), "sha256": "0"*64}]}})
    write_json(h2_binding, {"x5_preoutcome_mapping": {"path": str(work / "absent_mapping.json"), "sha256": "0"*64},
                            "x5_fixed_lambda_map": {"path": str(dummy), "sha256": "0"*64}})
    out = work / "missing_mapping_out"
    proc = subprocess.run([sys.executable, str(ROOT / "route_x5_h2.py"), "--source-config", str(h2_source),
                           "--execution-config", str(h2_binding), "--out", str(out)],
                          cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    receipt = json.loads((out / "H2_RECEIPT.json").read_text(encoding="utf-8"))
    rows.append(expect(proc.returncode == 2 and receipt.get("error") == "X5_H2_SOURCE_MISSING:mapping", "missing_preoutcome_mapping_fails_rc2"))

    # A fully self-consistent synthetic BLOCKED run must pass the independent audit.
    valid_run = work / "synthetic_valid_run"
    market_status = {}
    for market in MARKETS:
        folder = valid_run / market
        folder.mkdir(parents=True, exist_ok=True)
        r = {"market": market, "status": "BLOCKED_SOURCE", "exit_code": 4,
             "expected_exit_code": 4, "exit_code_match": True}
        receipt_path = folder / "RECEIPT.json"
        write_json(receipt_path, r)
        market_status[market] = {"status": "BLOCKED_SOURCE", "exit_code": 4, "expected_exit_code": 4,
                                 "exit_code_match": True, "receipt_sha256": sha(receipt_path),
                                 "new_output_sha": output_sha(folder)}
    write_json(valid_run / "SUMMARY.json", {"status": "BLOCKED", "exit_code": 4,
                                              "formal_raw_to_results_count": 0, "market_status": market_status})
    rows.append(expect(audit(valid_run)["status"] == "PASS", "valid_blocked_aggregate_is_auditable"))

    # Tampering with a result after receipt creation must be detected.
    (valid_run / "X5" / "tampered_output.csv").write_text("changed\n", encoding="utf-8")
    tamper = audit(valid_run)
    rows.append(expect(tamper["status"] == "FAIL" and any(x.endswith("OUTPUT_SHA_MISMATCH") for x in tamper["errors"]),
                       "tampered_output_fails_independent_sha_audit"))

    # The aggregate must never accept a false all-pass code over four blocked receipts.
    wrong_success = work / "wrong_global_success"
    import shutil
    shutil.copytree(valid_run, wrong_success)
    (wrong_success / "X5" / "tampered_output.csv").unlink(missing_ok=True)
    for market in MARKETS:
        folder = wrong_success / market
        receipt_path = folder / "RECEIPT.json"
        r = json.loads(receipt_path.read_text(encoding="utf-8"))
        write_json(receipt_path, r)
        market_status[market]["receipt_sha256"] = sha(receipt_path)
        market_status[market]["new_output_sha"] = output_sha(folder)
    write_json(wrong_success / "SUMMARY.json", {"status": "PASS", "exit_code": 0,
                                                   "formal_raw_to_results_count": 4, "market_status": market_status})
    wrong = audit(wrong_success)
    rows.append(expect(wrong["status"] == "FAIL" and "AGGREGATE_STATUS_MISMATCH" in wrong["errors"]
                       and "AGGREGATE_EXIT_CODE_MISMATCH" in wrong["errors"], "false_global_success_code_rejected"))

    result = {"status": "PASS" if all(row["status"] == "PASS" for row in rows) else "FAIL", "tests": rows}
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
