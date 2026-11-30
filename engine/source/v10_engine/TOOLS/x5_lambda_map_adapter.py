"""Convert same-run X5 task/depth tuning rows to the frozen R15 map schema.

The input is generated from provider RAW and the approved pre-outcome task map.
This adapter only reshapes the 600 task-by-depth records into one row per task;
it never reads an archived lambda map.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path


BINS = ("0_2", "3_9", "10_plus")
EXPECTED_TASKS = 200
REQUIRED = {"task_index", "task_hash", "depth_bin", "tune_events", "lambda_source", "selected_lambda_new_candidate"}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_map(source: Path, output: Path, receipt_path: Path | None = None) -> dict:
    source = Path(source)
    output = Path(output)
    with source.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        missing = sorted(REQUIRED - fields)
        if missing:
            raise ValueError("X5_LAMBDA_SOURCE_COLUMNS_MISSING:" + ",".join(missing))
        rows = list(reader)

    if len(rows) != EXPECTED_TASKS * len(BINS):
        raise ValueError("X5_LAMBDA_SOURCE_ROW_COUNT")
    tasks: dict[int, dict] = {}
    seen: set[tuple[int, str]] = set()
    fitted_cells = fallback_cells = 0
    for row in rows:
        try:
            task_index = int(row["task_index"])
            tune_events = int(row["tune_events"])
            lam = float(row["selected_lambda_new_candidate"])
        except (TypeError, ValueError) as exc:
            raise ValueError("X5_LAMBDA_SOURCE_INVALID_NUMERIC") from exc
        task_hash = str(row["task_hash"])
        band = str(row["depth_bin"])
        origin = str(row["lambda_source"])
        if not 0 <= task_index < EXPECTED_TASKS or band not in BINS or not task_hash:
            raise ValueError("X5_LAMBDA_SOURCE_INVALID_IDENTITY")
        if tune_events < 0 or not math.isfinite(lam) or lam <= 0:
            raise ValueError("X5_LAMBDA_SOURCE_INVALID_VALUE")
        if origin == "FITTED_TUNE" and tune_events > 0:
            fitted_cells += 1
        elif origin == "FALLBACK_NO_TUNE_EVENTS" and tune_events == 0:
            fallback_cells += 1
        else:
            raise ValueError("X5_LAMBDA_SOURCE_ORIGIN_EVENT_MISMATCH")
        key = (task_index, band)
        if key in seen:
            raise ValueError("X5_LAMBDA_SOURCE_DUPLICATE_TASK_BAND")
        seen.add(key)
        task = tasks.setdefault(task_index, {"task_hash": task_hash, "values": {}})
        if task["task_hash"] != task_hash:
            raise ValueError("X5_LAMBDA_TASK_HASH_INCONSISTENT")
        task["values"][band] = lam

    expected = {(i, band) for i in range(EXPECTED_TASKS) for band in BINS}
    if seen != expected or set(tasks) != set(range(EXPECTED_TASKS)):
        raise ValueError("X5_LAMBDA_SOURCE_TASK_BAND_COVERAGE")
    if fitted_cells + fallback_cells != len(rows):
        raise ValueError("X5_LAMBDA_SOURCE_CELL_CLASSIFICATION")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("task_index", "task_hash", *BINS))
        for task_index in range(EXPECTED_TASKS):
            task = tasks[task_index]
            writer.writerow((task_index, task["task_hash"], *(format(task["values"][band], ".17g") for band in BINS)))

    receipt = {
        "status": "PASS_X5_FRESH_RAW_LAMBDA_MAP_NORMALIZED",
        "source_artifact": "SHAREABLE_AGGREGATES_REVIEW_RIGHTS/X5_LAMBDA_FITTED_FALLBACK_ORIGIN.csv",
        "source_sha256": sha(source),
        "output_artifact": "PRIVATE_DO_NOT_PUBLISH/FRESH_B1_LAMBDA_MAP.csv",
        "output_sha256": sha(output),
        "source_rows": len(rows),
        "tasks": len(tasks),
        "bands_per_task": len(BINS),
        "fitted_cells": fitted_cells,
        "fallback_cells": fallback_cells,
        "archived_map_used_as_input": False,
        "task_hashes_and_selected_lambda_values_preserved": True,
    }
    if receipt_path is not None:
        receipt_path = Path(receipt_path)
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return receipt


def synthetic_acceptance() -> dict:
    """Exercise exact shape conversion and reject missing/duplicate cells."""
    import tempfile

    temp_parent = Path(__file__).resolve().parents[2] / ".gate_test_tmp"
    temp_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="x5-lambda-adapter-", dir=temp_parent) as tmp:
        root = Path(tmp)
        source = root / "source.csv"
        output = root / "normalized.csv"
        with source.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(("task_index", "task_hash", "depth_bin", "tune_events", "lambda_source", "selected_lambda_new_candidate"))
            for task in range(EXPECTED_TASKS):
                for band_ix, band in enumerate(BINS):
                    writer.writerow((task, f"task-hash-{task:03d}", band, 10, "FITTED_TUNE", 1 + band_ix))
        receipt = build_map(source, output)
        with output.open(encoding="utf-8", newline="") as f:
            mapped = list(csv.DictReader(f))
        shape_ok = (len(mapped) == EXPECTED_TASKS and list(mapped[0]) == ["task_index", "task_hash", *BINS]
                    and mapped[-1]["task_hash"] == "task-hash-199" and mapped[0]["10_plus"] == "3")
        invalid_rejected = False
        with source.open("r", encoding="utf-8", newline="") as f:
            raw = list(csv.reader(f))
        with source.open("w", encoding="utf-8", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(raw[:-1])
        try:
            build_map(source, root / "invalid.csv")
        except ValueError as exc:
            invalid_rejected = str(exc) == "X5_LAMBDA_SOURCE_ROW_COUNT"
        passed = receipt["tasks"] == EXPECTED_TASKS and shape_ok and invalid_rejected
        return {"status": "PASS_SYNTHETIC_X5_LAMBDA_MAP_ADAPTER" if passed else "FAIL_SYNTHETIC_X5_LAMBDA_MAP_ADAPTER",
                "tasks": receipt["tasks"], "source_rows": receipt["source_rows"],
                "normalized_shape_valid": shape_ok, "missing_cell_rejected": invalid_rejected}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(build_map(args.source, args.output, args.receipt), ensure_ascii=False, indent=2))
