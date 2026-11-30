from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROGRAM = ROOT / "PROGRAMS" / "X5_H2"
EXPECTED = {
    "raw": "866ace4ff511aa3ad548efba204b61c48048f020ba327616fafc2939c1e00362",
    "mapping": "08cf92b1c45c56a113cb458032f3caf1ecd82919d5d12f0fa945c5532800e5cb",
    "lambda": "7eaabc46b072c1d99534e60ed96b8b4d2323d8617e5345973800528f88706029",
    "engine": "691cce382d17e6485cde635658cf899d7a428c5c11d5e5ec565429f1d0addf37",
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_logged(command: list[str], cwd: Path, log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.run(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                                 timeout=21600, check=False)
    return process.returncode


def run(source_config: Path, execution_config: Path, out: Path) -> dict:
    started = time.time()
    receipt = {
        "market": "X5", "status": "INIT",
        "source_policy": "PROVIDER_RAW_PLUS_FROZEN_PREOUTCOME_DESIGN",
        "formal_identity": "R11_ORIGINAL_H2_REPLAY",
        "uses_historical_event_cache_as_input": False,
        "historical_answers_used_as_input": False,
    }
    try:
        source = json.loads(source_config.read_text(encoding="utf-8-sig"))
        execution = json.loads(execution_config.read_text(encoding="utf-8-sig"))
        rows = [r for r in source.get("markets", {}).get("X5", [])
                if r.get("role") == "retailhero_original_zip" and r.get("type") == "PROVIDER_RAW"]
        if len(rows) != 1:
            raise RuntimeError("X5_PROVIDER_RAW_ROLE_MISSING_OR_DUPLICATE")
        raw = Path(os.path.expandvars(os.path.expanduser(rows[0]["path"])))
        binding = execution.get("x5_preoutcome_mapping", {})
        lambda_binding = execution.get("x5_fixed_lambda_map", {})
        mapping = Path(os.path.expandvars(os.path.expanduser(binding.get("path", ""))))
        lambda_map = Path(os.path.expandvars(os.path.expanduser(lambda_binding.get("path", ""))))
        engine = PROGRAM / "x5_science_engine_frozen.py"
        files = {"raw": raw, "mapping": mapping, "lambda": lambda_map, "engine": engine}
        for role, path in files.items():
            if not path.is_file():
                raise RuntimeError("X5_H2_SOURCE_MISSING:" + role)
        actual = {}
        for role in ("engine", "mapping", "lambda", "raw"):
            path = files[role]
            actual[role] = sha(path)
            if actual[role].lower() != EXPECTED[role]:
                raise RuntimeError("X5_H2_SOURCE_HASH_MISMATCH:" + role)
        if actual["raw"].lower() != str(rows[0].get("sha256", "")).lower():
            raise RuntimeError("X5_H2_PROVIDER_LOCK_MISMATCH")
        if actual["mapping"].lower() != str(binding.get("sha256", "")).lower():
            raise RuntimeError("X5_H2_MAPPING_BINDING_MISMATCH")
        if actual["lambda"].lower() != str(lambda_binding.get("sha256", "")).lower():
            raise RuntimeError("X5_H2_LAMBDA_BINDING_MISMATCH")

        generated = out / "GENERATED_THIS_RUN"
        generated.mkdir(parents=True, exist_ok=True)
        cache = generated / "X5_ORIGINAL_H2_RAW_CACHE.npz"
        build_receipt = generated / "BUILD_RECEIPT.json"
        build_script = PROGRAM / "scripts" / "build_x5_cache_a_raw.py"
        replay_script = PROGRAM / "scripts" / "replay_x5_original.py"
        rc_build = run_logged([
            sys.executable, "-u", str(build_script), "--engine", str(engine), "--raw-zip", str(raw),
            "--mapping", str(mapping), "--out-cache", str(cache), "--receipt", str(build_receipt),
        ], PROGRAM, out / "BUILD_RAW_CACHE.log")
        if rc_build != 0 or not build_receipt.is_file():
            raise RuntimeError("X5_H2_RAW_CACHE_BUILD_FAILED:exit=" + str(rc_build))
        build = json.loads(build_receipt.read_text(encoding="utf-8-sig"))
        if build.get("status") != "PASS":
            raise RuntimeError("X5_H2_RAW_CACHE_NOT_LOCKED")

        loss_file = generated / "X5_ORIGINAL_H2_LOSS_MATRIX.csv.gz"
        replay_receipt_path = generated / "REPLAY_RECEIPT.json"
        rc_replay = run_logged([
            sys.executable, "-u", str(replay_script), "--engine", str(engine), "--cache", str(cache),
            "--lambda-map", str(lambda_map), "--out", str(loss_file), "--receipt", str(replay_receipt_path),
        ], PROGRAM, out / "REPLAY_H2.log")
        if rc_replay != 0 or not replay_receipt_path.is_file():
            raise RuntimeError("X5_H2_ORIGINAL_REPLAY_FAILED:exit=" + str(rc_replay))
        replay = json.loads(replay_receipt_path.read_text(encoding="utf-8-sig"))
        if replay.get("status") != "PASS":
            raise RuntimeError("X5_H2_ORIGINAL_REPLAY_NOT_PASS")
        receipt.update({
            "status": "PASS_RAW_PLUS_FROZEN_PREOUTCOME_DESIGN",
            "source_sha256": actual,
            "fresh_cache_sha256": build.get("actual_cache_sha256"),
            "fresh_cache_expected_sha256": build.get("expected_cache_sha256"),
            "fresh_event_count": build.get("builder_result", {}).get("mapped_events"),
            "fresh_task_count": build.get("builder_result", {}).get("tasks"),
            "replay": replay,
            "outputs": {"loss_matrix_sha256": sha(loss_file), "loss_matrix_bytes": loss_file.stat().st_size},
            "command_contract": "R11 build_x5_cache_a_raw.py then replay_x5_original.py; all outputs generated in this run",
        })
    except Exception as exc:
        receipt.update({"status": "FAILED_ENGINEERING_RUN", "error_type": type(exc).__name__,
                        "error": str(exc)[:500], "traceback_tail": traceback.format_exc()[-2000:]})
    receipt["elapsed_seconds"] = round(time.time() - started, 3)
    write_json(out / "H2_RECEIPT.json", receipt)
    print(json.dumps({"status": receipt["status"], "elapsed_seconds": receipt["elapsed_seconds"]}, sort_keys=True))
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-config", required=True, type=Path)
    parser.add_argument("--execution-config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.source_config, args.execution_config, args.out)
    if result["status"] == "PASS_RAW_PLUS_FROZEN_PREOUTCOME_DESIGN":
        raise SystemExit(0)
    if result["status"].startswith("BLOCKED"):
        raise SystemExit(4)
    raise SystemExit(2)
