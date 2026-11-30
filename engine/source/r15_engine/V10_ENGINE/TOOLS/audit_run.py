from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

MARKETS = ("GROCERY", "HM", "X5", "REES46")
IGNORED = {"RECEIPT.json", "ENTRYPOINT.log", "OUTPUT_SHA256.csv"}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def output_sha(directory: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(directory.rglob("*")):
        if (not path.is_file() or path.name in IGNORED or path.suffix.lower() == ".pyc"
                or "__pycache__" in path.parts):
            continue
        relative = path.relative_to(directory).as_posix()
        h.update(relative.encode("utf-8") + b"\0" + sha(path).encode("ascii") + b"\n")
    return h.hexdigest()


def route_exit(status: str) -> int:
    if status in {"PASS_RAW_TO_RESULTS", "PASS_RAW_PLUS_FROZEN_PREOUTCOME_DESIGN"}:
        return 0
    if status in {"PASS_RAW_OR_MAPPING_ONLY", "PASS_RAW_SENSITIVITY_REPLAY", "PASS_RAW_PARTIAL",
                  "PASS_CANDIDATE_SCORE_NOT_AUTHORITY"}:
        return 3
    if status.startswith("BLOCKED"):
        return 4
    return 2


def audit(run_root: Path) -> dict:
    errors = []
    summary_path = run_root / "SUMMARY.json"
    if not summary_path.is_file():
        return {"status": "FAIL", "errors": ["SUMMARY_MISSING"]}
    summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))
    statuses = summary.get("market_status", {})
    receipts = {}
    formal = 0
    failed = False
    bad_exit = False
    for market in MARKETS:
        info = statuses.get(market)
        folder = run_root / market
        receipt_path = folder / "RECEIPT.json"
        if not isinstance(info, dict) or not receipt_path.is_file():
            errors.append(market + ":RECEIPT_OR_SUMMARY_MARKET_MISSING")
            failed = True
            continue
        receipt = json.loads(receipt_path.read_text(encoding="utf-8-sig"))
        status = str(receipt.get("status", "FAILED_ENGINEERING_RUN"))
        got_receipt_sha = sha(receipt_path)
        got_output_sha = output_sha(folder)
        expected_exit = route_exit(status)
        if info.get("receipt_sha256") != got_receipt_sha:
            errors.append(market + ":RECEIPT_SHA_MISMATCH")
        if info.get("new_output_sha") != got_output_sha:
            errors.append(market + ":OUTPUT_SHA_MISMATCH")
        if int(info.get("expected_exit_code", -1)) != expected_exit:
            errors.append(market + ":EXPECTED_EXIT_CODE_MISMATCH")
        if int(info.get("exit_code", -1)) != expected_exit or info.get("exit_code_match") is not True:
            errors.append(market + ":ROUTE_EXIT_MISMATCH")
            bad_exit = True
        if status in {"PASS_RAW_TO_RESULTS", "PASS_RAW_PLUS_FROZEN_PREOUTCOME_DESIGN"}:
            formal += 1
        if status.startswith("FAILED"):
            failed = True
        receipts[market] = {"status": status, "receipt_sha256": got_receipt_sha,
                            "output_sha256": got_output_sha, "expected_exit_code": expected_exit}
    if failed or bad_exit:
        expected_status, expected_code = "INTEGRITY_OR_ENGINEERING_ERROR", 2
    elif formal == 4:
        expected_status, expected_code = "PASS", 0
    elif formal > 0:
        expected_status, expected_code = "PARTIAL", 3
    else:
        expected_status, expected_code = "BLOCKED", 4
    if summary.get("status") != expected_status:
        errors.append("AGGREGATE_STATUS_MISMATCH")
    if int(summary.get("exit_code", -1)) != expected_code:
        errors.append("AGGREGATE_EXIT_CODE_MISMATCH")
    if int(summary.get("formal_raw_to_results_count", -1)) != formal:
        errors.append("FORMAL_MARKET_COUNT_MISMATCH")
    return {"status": "PASS" if not errors else "FAIL", "errors": errors,
            "expected_aggregate_status": expected_status, "expected_aggregate_exit_code": expected_code,
            "verified_market_receipts": receipts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    args = parser.parse_args()
    result = audit(args.run_root)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(0 if result["status"] == "PASS" else 2)
