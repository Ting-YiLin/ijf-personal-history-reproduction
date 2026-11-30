"""Bind newly generated stage receipts without weakening historical validators."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

SAFE_FIELDS = {
    "schema", "run_id", "stage", "market", "arm", "status", "inputs_sha256",
    "code_sha256", "science_lock_sha256", "environment_sha256", "outputs",
    "event_count", "event_fingerprint", "candidate_count", "nll", "anchor_nll",
    "created_utc", "historical_reference_sha256", "receipt_kind", "exit_code",
    "fit_count", "elapsed_seconds", "command_sha256", "runtime",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def make_fresh_receipt(*, run_id: str, stage: str, market: str, arm: str,
                       input_hashes: dict[str, str], code_hashes: dict[str, str],
                       science_lock_sha256: str, environment_sha256: str,
                       outputs: dict[str, Path], event_count: int | None = None,
                       event_fingerprint: str | None = None,
                       candidate_count: int | None = None, nll: float | None = None,
                       anchor_nll: float | None = None,
                       historical_reference_sha256: str | None = None,
                       created_utc: str = "", exit_code: int = 0,
                       fit_count: int | None = None, elapsed_seconds: float | None = None,
                       command_sha256: str | None = None, runtime: dict | None = None) -> dict:
    """Create a new-run receipt. Historical digest is an annotation, never a gate."""
    output_records = {name: {"sha256": sha256_file(path), "bytes": Path(path).stat().st_size}
                      for name, path in sorted(outputs.items())}
    rec = {
        "schema": "fresh-run-stage-receipt-v1", "run_id": run_id, "stage": stage,
        "market": market, "arm": arm, "status": "PASS", "inputs_sha256": dict(sorted(input_hashes.items())),
        "code_sha256": dict(sorted(code_hashes.items())), "science_lock_sha256": science_lock_sha256,
        "environment_sha256": environment_sha256, "outputs": output_records,
        "event_count": event_count, "event_fingerprint": event_fingerprint,
        "candidate_count": candidate_count, "nll": nll, "anchor_nll": anchor_nll,
        "created_utc": created_utc, "historical_reference_sha256": historical_reference_sha256,
        "receipt_kind": "FRESH_BINDING_HISTORICAL_HASH_IS_REFERENCE_ONLY",
        "exit_code": exit_code, "fit_count": fit_count,
        "elapsed_seconds": elapsed_seconds, "command_sha256": command_sha256,
        "runtime": runtime or {},
    }
    if set(rec) - SAFE_FIELDS:
        raise ValueError("UNSAFE_RECEIPT_FIELD")
    return rec


def validate_fresh_receipt(receipt: dict, *, expected_run_id: str,
                           expected_stage: str, expected_market: str, expected_arm: str,
                           expected_inputs: dict[str, str], expected_code_hashes: dict[str, str],
                           expected_science_lock_sha256: str, expected_environment_sha256: str,
                           expected_outputs: dict[str, Path], expected_events: int | None = None,
                           expected_event_fingerprint: str | None = None,
                           expected_candidates: int | None = None,
                           nll_tolerance: float = 1e-8) -> None:
    if set(receipt) - SAFE_FIELDS:
        raise ValueError("UNSAFE_RECEIPT_FIELD")
    if receipt.get("schema") != "fresh-run-stage-receipt-v1" or receipt.get("status") != "PASS":
        raise ValueError("INVALID_RECEIPT_STATUS_OR_SCHEMA")
    if receipt.get("receipt_kind") != "FRESH_BINDING_HISTORICAL_HASH_IS_REFERENCE_ONLY":
        raise ValueError("WRONG_RECEIPT_KIND")
    for key, expected in (("run_id", expected_run_id), ("stage", expected_stage),
                          ("market", expected_market), ("arm", expected_arm),
                          ("science_lock_sha256", expected_science_lock_sha256),
                          ("environment_sha256", expected_environment_sha256)):
        if not isinstance(expected, str) or not expected or receipt.get(key) != expected:
            raise ValueError("RECEIPT_IDENTITY_MISMATCH:" + key)
    if receipt.get("exit_code") != 0:
        raise ValueError("NONZERO_EXIT_CODE")
    if receipt.get("code_sha256") != dict(sorted(expected_code_hashes.items())):
        raise ValueError("PROGRAM_CODE_BINDING_MISMATCH")
    elapsed = receipt.get("elapsed_seconds")
    if elapsed is not None and (isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed < 0):
        raise ValueError("INVALID_ELAPSED_SECONDS")
    fits = receipt.get("fit_count")
    if fits is not None and (isinstance(fits, bool) or not isinstance(fits, int) or fits < 0):
        raise ValueError("INVALID_FIT_COUNT")
    if receipt.get("inputs_sha256") != dict(sorted(expected_inputs.items())):
        raise ValueError("INPUT_BINDING_MISMATCH")
    expected_names = set(expected_outputs)
    if set(receipt.get("outputs", {})) != expected_names:
        raise ValueError("OUTPUT_SET_MISMATCH")
    for name, path in expected_outputs.items():
        v = receipt["outputs"][name]
        if v.get("sha256") != sha256_file(path) or v.get("bytes") != Path(path).stat().st_size:
            raise ValueError("FRESH_OUTPUT_HASH_MISMATCH:" + name)
    if expected_events is not None and receipt.get("event_count") != expected_events:
        raise ValueError("EVENT_COUNT_MISMATCH")
    if expected_event_fingerprint is not None and receipt.get("event_fingerprint") != expected_event_fingerprint:
        raise ValueError("EVENT_FINGERPRINT_MISMATCH")
    if expected_candidates is not None and receipt.get("candidate_count") != expected_candidates:
        raise ValueError("CANDIDATE_COUNT_MISMATCH")
    if not math.isfinite(nll_tolerance) or nll_tolerance < 0:
        raise ValueError("INVALID_NLL_TOLERANCE")
    for key in ("nll", "anchor_nll"):
        v = receipt.get(key)
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0):
            raise ValueError("NONFINITE_OR_INVALID_NLL:" + key)
    if receipt.get("anchor_nll") is not None:
        if receipt.get("nll") is None:
            raise ValueError("MISSING_NLL")
        if abs(receipt["nll"] - receipt["anchor_nll"]) > nll_tolerance:
            raise ValueError("NLL_ANCHOR_MISMATCH")
    # Deliberately do not compare a fresh output's SHA against historical_reference_sha256.


def canonical_receipt_hash(receipt: dict) -> str:
    encoded = json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_event_identity(expected_count: int, actual_count: int,
                            expected_fingerprint: str, actual_fingerprint: str) -> None:
    if expected_count != actual_count:
        raise ValueError("EVENT_COUNT_MISMATCH")
    if expected_fingerprint != actual_fingerprint:
        raise ValueError("EVENT_FINGERPRINT_MISMATCH")


def validate_arm_set(expected_arms: set[str], actual_arms: set[str]) -> None:
    if expected_arms != actual_arms:
        missing = sorted(expected_arms - actual_arms)
        extra = sorted(actual_arms - expected_arms)
        raise ValueError("ARM_SET_MISMATCH:missing=" + ",".join(missing) + ";extra=" + ",".join(extra))
