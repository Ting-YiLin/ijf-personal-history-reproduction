"""Fail-isolated checkpoint primitives for future stage adapters."""
from __future__ import annotations
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Callable


def _canonical_sha(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".part", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n"); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try: os.unlink(tmp)
        except OSError: pass
        raise


class StageEngine:
    """Runs independent jobs sequentially; failures don't cancel other jobs."""
    def __init__(self, checkpoint_dir: Path, *, resume: bool = False):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.resume = resume

    def run(self, jobs: list[dict], handlers: dict[str, Callable[[dict], dict]]) -> list[dict]:
        results = []
        for job in jobs:
            key = f"{job['stage']}__{job['market']}__{job.get('arm','ALL')}"
            fingerprint = _canonical_sha({k: job.get(k) for k in ("stage", "market", "arm", "inputs", "code", "science", "environment")})
            checkpoint = self.checkpoint_dir / (key + ".json")
            if self.resume and checkpoint.is_file():
                try:
                    old = json.loads(checkpoint.read_text(encoding="utf-8"))
                    if old.get("status") == "PASS" and old.get("fingerprint") == fingerprint:
                        results.append({"job": key, "status": "SKIPPED_MATCHING_CHECKPOINT", "fingerprint": fingerprint})
                        continue
                except Exception:
                    pass
            handler = handlers.get(job["stage"])
            start = time.perf_counter()
            try:
                if handler is None:
                    result = {"status": "BLOCKED_MISSING_ADAPTER"}
                else:
                    result = handler(job)
                    if not isinstance(result, dict):
                        raise TypeError("ADAPTER_MUST_RETURN_DICT")
                    result.setdefault("status", "PASS")
                record = {"job": key, "fingerprint": fingerprint, "status": result["status"],
                          "elapsed_seconds": time.perf_counter() - start, "result": result}
            except BaseException as exc:
                record = {"job": key, "fingerprint": fingerprint, "status": "FAILED",
                          "elapsed_seconds": time.perf_counter() - start, "error_type": type(exc).__name__}
            # PASS checkpoints are resumable. Blocked/failed rows are preserved but rerun on resume.
            _atomic_json(checkpoint, record)
            results.append({"job": key, "status": record["status"], "fingerprint": fingerprint})
        return results

