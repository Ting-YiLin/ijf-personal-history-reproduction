"""Lock fresh S9.4 aggregate bytes before manuscript comparison."""
import hashlib
import json
from pathlib import Path

LOCK = "V5_CLOSURE/SAFE/FRESH_CLOSURE_LOCK.json"
AGGREGATE = "V5_CLOSURE/SAFE/S9_4_GRID12_CLOSURE.csv"
STATUS = "LOCKED_V5_CLOSURE_OUTPUTS_BEFORE_REFERENCE_COMPARISON"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_grid12_lock(run, sources):
    run = Path(run)
    run_id = read(run / "SUMMARY.json")["run_id"]
    if run.name != run_id or not sources:
        raise ValueError("RUN_OR_SOURCE_IDENTITY")
    aggregate = run / AGGREGATE
    lock_path = run / LOCK
    entry = {"path": AGGREGATE, "sha256": digest(aggregate), "bytes": aggregate.stat().st_size}
    if lock_path.exists():
        lock = read(lock_path)
        if (lock.get("run_id") != run_id or lock.get("status") != STATUS
                or lock.get("reference_comparison_performed") is not False):
            raise ValueError("EXISTING_LOCK_INVALID")
        previous = lock["locked_files"]
        if any(row["path"] == AGGREGATE and row != entry for row in previous):
            raise ValueError("EXISTING_GRID12_LOCK_CONFLICT")
        entries = [row for row in previous if row["path"] != AGGREGATE]
        merged_sources = dict(lock["sources"])
        for key, value in sources.items():
            if key in merged_sources and merged_sources[key] != value:
                raise ValueError("EXISTING_SOURCE_CONFLICT")
            merged_sources[key] = value
    else:
        entries, merged_sources = [], sources
    lock = {"status": STATUS, "run_id": run_id, "sources": merged_sources,
            "locked_files": [*entries, entry], "reference_comparison_performed": False}
    pending = lock_path.with_suffix(".tmp")
    pending.write_text(json.dumps(lock, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    pending.replace(lock_path)
    return lock


def authorized_aggregate(run, relative_path):
    """Return whether the current run lock authenticates this aggregate."""
    run = Path(run)
    try:
        lock = read(run / LOCK)
        summary = read(run / "SUMMARY.json")
        if (lock.get("status") != STATUS or lock.get("run_id") != run.name
                or summary.get("run_id") != run.name
                or lock.get("reference_comparison_performed") is not False):
            return False
        entries = [row for row in lock["locked_files"] if row["path"] == relative_path]
        artifact = run / relative_path
        return len(entries) == 1 and entries[0]["bytes"] == artifact.stat().st_size and entries[0]["sha256"] == digest(artifact)
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return False
