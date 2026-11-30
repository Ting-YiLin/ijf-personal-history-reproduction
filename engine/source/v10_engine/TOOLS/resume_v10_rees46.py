"""Continue a failed V10 REES46 join from a hash-verified same-run RAW cache.

Copies already completed market outputs into a new run directory, reruns only the
REES46 scoring/pair-join adapter from fresh provider-RAW-derived intermediates,
then regenerates cross-market and V10 claim outputs. Historical answer files are
never read by this continuation.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARKETS = ("GROCERY", "HM", "X5", "REES46")
LOCAL_ONLY = {
    "CONFIG/LOCAL_PROVIDER_SOURCES.json",
    "CONFIG/LOCAL_SCIENCE_BINDINGS.json",
    "CONFIG/LOCAL_EXECUTION_BINDINGS.json",
}


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def candidate_code_sha() -> str:
    h = hashlib.sha256()
    allowed = {".py", ".bat", ".json", ".csv"}
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in allowed:
            continue
        rel = path.relative_to(ROOT).as_posix()
        if rel in LOCAL_ONLY or rel in {"MANIFEST_SHA256.csv", "CODE_SOURCE_MANIFEST.csv", "SOURCE_LINEAGE.csv", "CODE_CANDIDATE_MANIFEST.json"} \
                or rel.startswith(("RUNS/", "LOCAL_TEST_TEMP/", "PRIVATE_WORK/", "__pycache__/")):
            continue
        h.update(rel.encode("utf-8") + b"\0" + sha_file(path).encode("ascii") + b"\n")
    return h.hexdigest()


def output_sha(out_dir: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file() or path.name in {"RECEIPT.json", "ENTRYPOINT.log", "OUTPUT_SHA256.csv"} \
                or path.suffix.lower() == ".pyc" or "__pycache__" in path.parts:
            continue
        rel = path.relative_to(out_dir).as_posix()
        h.update(rel.encode("utf-8") + b"\0" + sha_file(path).encode("ascii") + b"\n")
    return h.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def expected_exit(status: str) -> int:
    if status in {"PASS_RAW_TO_RESULTS", "PASS_RAW_PLUS_FROZEN_PREOUTCOME_DESIGN"}:
        return 0
    if status in {"PASS_RAW_OR_MAPPING_ONLY", "PASS_RAW_SENSITIVITY_REPLAY", "PASS_RAW_PARTIAL",
                  "PASS_CANDIDATE_SCORE_NOT_AUTHORITY"}:
        return 3
    if status.startswith("BLOCKED"):
        return 4
    return 2


def stamp_market(market_dir: Path, run_id: str, code_sha: str, carried_from: str | None = None) -> dict:
    receipt_path = market_dir / "RECEIPT.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8-sig"))
    if carried_from:
        receipt["continued_from_run_id"] = carried_from
        receipt["continued_artifact_bytes_verified"] = True
        # Retain the candidate SHA that actually produced the carried market output.
        receipt["continuation_candidate_code_sha"] = code_sha
    receipt["run_id"] = run_id
    receipt["expected_exit_code"] = expected_exit(str(receipt.get("status", "FAILED_ENGINEERING_RUN")))
    receipt["exit_code_match"] = receipt.get("exit_code") == receipt["expected_exit_code"]
    receipt["new_output_sha"] = output_sha(market_dir)
    write_json(receipt_path, receipt)
    receipt_sha = sha_file(receipt_path)
    return {"status": receipt["status"], "exit_code": receipt.get("exit_code"),
            "expected_exit_code": receipt["expected_exit_code"],
            "exit_code_match": receipt["exit_code_match"], "receipt_sha256": receipt_sha,
            "new_output_sha": receipt["new_output_sha"], "elapsed_seconds": receipt.get("elapsed_seconds", 0)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prior-run", required=True, type=Path,
                    help="A V10 run with completed GROCERY/HM/X5 and a REES46 engineering failure")
    ap.add_argument("--run-id", default=None)
    a = ap.parse_args()
    prior = a.prior_run.resolve()
    prior_summary = json.loads((prior / "SUMMARY.json").read_text(encoding="utf-8-sig"))
    prior_rees_receipt = json.loads((prior / "REES46" / "RECEIPT.json").read_text(encoding="utf-8-sig"))
    if prior_rees_receipt.get("status") != "FAILED_ENGINEERING_RUN" or prior_rees_receipt.get("error") != "name 'arrays' is not defined":
        raise SystemExit("BLOCKED_PRIOR_RUN_NOT_MATCHED_TO_REES46_ARRAY_JOIN_FAILURE")
    prior_lineage_path = prior / "REES46" / "lineage.json"
    if not prior_lineage_path.is_file():
        raise SystemExit("BLOCKED_PRIOR_FRESH_REES46_LINEAGE_MISSING")
    for market in ("GROCERY", "HM", "X5"):
        old_dir = prior / market
        old_receipt = json.loads((old_dir / "RECEIPT.json").read_text(encoding="utf-8-sig"))
        if old_receipt.get("status", "").startswith("FAILED") or old_receipt.get("exit_code_match") is False:
            raise SystemExit(f"BLOCKED_PRIOR_COMPLETED_MARKET_INVALID:{market}")
        if output_sha(old_dir) != old_receipt.get("new_output_sha"):
            raise SystemExit(f"BLOCKED_PRIOR_OUTPUT_HASH_MISMATCH:{market}")

    run_id = a.run_id or datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_V10_REES46_ENGINEERING_CONTINUATION"
    run_root = ROOT / "RUNS" / run_id
    run_root.mkdir(parents=True, exist_ok=False)
    temp_root = run_root / "TEMP"
    temp_root.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(temp_root)
    os.environ["TMP"] = str(temp_root)
    tempfile.tempdir = str(temp_root)
    code_sha = candidate_code_sha()
    for market in ("GROCERY", "HM", "X5"):
        shutil.copytree(prior / market, run_root / market)

    statuses = {m: stamp_market(run_root / m, run_id, code_sha, prior.name) for m in ("GROCERY", "HM", "X5")}
    rees_dir = run_root / "REES46"
    rees_dir.mkdir()
    command = [sys.executable, "-u", str(ROOT / "route_rees46.py"),
               "--source-config", str(ROOT / "CONFIG" / "LOCAL_PROVIDER_SOURCES.json"),
               "--out", str(rees_dir), "--resume-generated-from", str(prior / "REES46")]
    started = time.time()
    with (rees_dir / "ENTRYPOINT.log").open("w", encoding="utf-8") as log:
        proc = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
    receipt_path = rees_dir / "RECEIPT.json"
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8-sig"))
    else:
        receipt = {"market": "REES46", "status": "FAILED_ENGINEERING_RUN", "error": "MissingReceipt"}
    receipt.update({"run_id": run_id, "continuation_from_run_id": prior.name,
                   "candidate_code_sha": code_sha, "exit_code": proc.returncode,
                   "expected_exit_code": expected_exit(str(receipt.get("status", "FAILED_ENGINEERING_RUN"))),
                   "elapsed_seconds": round(time.time() - started, 3)})
    receipt["exit_code_match"] = receipt["exit_code"] == receipt["expected_exit_code"]
    receipt["new_output_sha"] = output_sha(rees_dir)
    write_json(receipt_path, receipt)
    statuses["REES46"] = {"status": receipt["status"], "exit_code": receipt["exit_code"],
                          "expected_exit_code": receipt["expected_exit_code"],
                          "exit_code_match": receipt["exit_code_match"],
                          "receipt_sha256": sha_file(receipt_path), "new_output_sha": receipt["new_output_sha"],
                          "elapsed_seconds": receipt["elapsed_seconds"]}

    analysis_dir = run_root / "ANALYSIS"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    with (analysis_dir / "POSTPROCESS.log").open("w", encoding="utf-8") as log:
        post = subprocess.run([sys.executable, "-u", str(ROOT / "TOOLS" / "v9_postprocess.py"),
                               "--run-root", str(run_root)], cwd=ROOT, stdout=log,
                              stderr=subprocess.STDOUT, check=False)
    pp_status_path = analysis_dir / "POSTPROCESS_STATUS.json"
    pp_status = json.loads(pp_status_path.read_text(encoding="utf-8-sig")) if pp_status_path.is_file() else {"status": "FAILED_MISSING_STATUS"}
    pp_status["exit_code"] = post.returncode
    pp_status["receipt_sha256"] = sha_file(pp_status_path) if pp_status_path.is_file() else None

    formal = sum(1 for item in statuses.values() if item["status"] in {"PASS_RAW_TO_RESULTS", "PASS_RAW_PLUS_FROZEN_PREOUTCOME_DESIGN"})
    bad = any(item["status"].startswith("FAILED") or not item["exit_code_match"] for item in statuses.values())
    status = "INTEGRITY_OR_ENGINEERING_ERROR" if bad or str(pp_status.get("status", "")).startswith("FAILED") else (
        "PASS" if formal == 4 and pp_status.get("status") == "PASS" else "PARTIAL" if formal or pp_status.get("status") == "PARTIAL" else "BLOCKED")
    summary = {"run_id": run_id, "status": status, "exit_code": 2 if status == "INTEGRITY_OR_ENGINEERING_ERROR" else 0 if status == "PASS" else 3 if status == "PARTIAL" else 4,
               "market_status": statuses, "formal_raw_to_results_count": formal,
               "cross_market_analysis": pp_status.get("status"), "analysis_receipt_sha256": pp_status.get("receipt_sha256"),
               "science_authority": "V9_APPROVED_METHOD_BASELINE", "input_policy": "PROVIDER_RAW_ONLY_PLUS_LOCKED_PREOUTCOME_DESIGN",
               "continued_from_run_id": prior.name, "publishing_status": "PRIVATE_CANDIDATE_NOT_APPROVED"}
    write_json(run_root / "SUMMARY.json", summary)
    with (run_root / "MARKET_STATUS.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(["market", "status", "exit_code", "expected_exit_code", "exit_code_match", "elapsed_seconds", "receipt_sha256", "new_output_sha"])
        for market in MARKETS:
            row = statuses[market]
            w.writerow([market, row["status"], row["exit_code"], row["expected_exit_code"], row["exit_code_match"], row["elapsed_seconds"], row["receipt_sha256"], row["new_output_sha"]])

    locked_receipt = {"run_id": run_id, "status_at_analysis_start": summary["status"],
                      "continued_from_run_id": prior.name, "science_authority": summary["science_authority"],
                      "input_policy": summary["input_policy"], "market_status": statuses,
                      "postprocess_status": pp_status.get("status"),
                      "postprocess_receipt_sha256": pp_status.get("receipt_sha256"),
                      "candidate_code_sha": code_sha}
    write_json(run_root / "V10_RUN_RECEIPT_LOCKED.json", locked_receipt)

    h3 = subprocess.run([sys.executable, "-u", str(ROOT / "TOOLS" / "h3_v10_paired_ci.py"),
                         "--h3-root", str(run_root / "X5" / "H3_SENSITIVITY"),
                         "--output", str(analysis_dir / "V10_H3_PAIRED_CI.csv"),
                         "--receipt", str(analysis_dir / "V10_H3_PAIRED_CI_RECEIPT.json")],
                        cwd=ROOT, check=False)
    h3_receipt_path = analysis_dir / "V10_H3_PAIRED_CI_RECEIPT.json"
    if h3_receipt_path.is_file():
        locked_receipt["h3_v10_paired_ci_status"] = json.loads(h3_receipt_path.read_text(encoding="utf-8-sig")).get("status")
        locked_receipt["h3_v10_paired_ci_receipt_sha256"] = sha_file(h3_receipt_path)
        write_json(run_root / "V10_RUN_RECEIPT_LOCKED.json", locked_receipt)

    analyzer = subprocess.run([sys.executable, "-u", str(ROOT / "TOOLS" / "v10_fresh_analysis.py"),
                               "--run-root", str(run_root)], cwd=ROOT, check=False)
    fresh_path = analysis_dir / "V10_FRESH_ANALYSIS_STATUS.json"
    fresh = json.loads(fresh_path.read_text(encoding="utf-8-sig")) if fresh_path.is_file() else {"status": "FAILED_MISSING_ANALYSIS_RECEIPT"}
    summary.update({"fresh_analysis_status": fresh.get("status"),
                    "fresh_analysis_exit_code": analyzer.returncode,
                    "fresh_results_lock_sha256": fresh.get("lock_sha256"),
                    "fresh_claim_counts": fresh.get("claims")})
    if h3.returncode == 2 or analyzer.returncode not in (0, 3) or fresh.get("status", "").startswith("FAILED"):
        summary["status"] = "INTEGRITY_OR_ENGINEERING_ERROR"; summary["exit_code"] = 2
    elif summary["status"] == "PASS" and fresh.get("status") != "PASS":
        summary["status"] = "PARTIAL"; summary["exit_code"] = 3
    write_json(run_root / "SUMMARY.json", summary)
    final = {"status": summary["status"], "run_id": run_id, "run_root": f"RUNS/{run_id}",
             "continued_from_run_id": prior.name, "market_status": statuses,
             "postprocess": pp_status.get("status"), "fresh_analysis": fresh.get("status"),
             "fresh_results_lock_sha256": fresh.get("lock_sha256"), "fresh_claim_counts": fresh.get("claims"),
             "h3_v10_paired_ci_exit_code": h3.returncode,
             "historical_comparison": "deferred until fresh lock audit completes"}
    write_json(run_root / "V10_FINAL_STATUS.json", final)
    print(json.dumps(final, ensure_ascii=False, indent=2))
    return int(summary["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
