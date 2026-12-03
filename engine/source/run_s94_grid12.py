"""Run the V25 S9.4 sensitivity branch using an existing same-run grid9."""
import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys

from s94_closure_lock import AGGREGATE, authorized_aggregate, read, write_grid12_lock
from v5_closure import calculate_grid12_cells, raw_hashes_for, source_code_hashes

ROOT = Path(__file__).resolve().parent
MARKETS = ("GROCERY", "REES46")


def run_grid12_comparisons(run):
    run = Path(run).resolve()
    if read(run / "SUMMARY.json").get("run_id") != run.name:
        raise ValueError("RUN_ID_MISMATCH")
    if (run / "FINAL_VALIDATION/FINAL_TABLE_TRACE.csv").exists():
        raise ValueError("COMPARE_ALREADY_STARTED")
    if authorized_aggregate(run, AGGREGATE):
        return
    cfg = run / "PRIVATE/SOURCE_CONFIG.json"
    frozen = Path(read(cfg)["designs"]["rees_frozen_config"]["path"])
    private = run / "V5_CLOSURE/PRIVATE/GRID12"
    grid = private / "engine"
    for market in MARKETS:
        if not (run / market / "PAIR_LOSSES_PRIVATE.csv.gz").is_file():
            raise FileNotFoundError("SAME_RUN_GRID9_REQUIRED:" + market)
    shutil.copytree(ROOT / "v10_engine", grid)
    shutil.copytree(ROOT / "grid12_overrides", grid, dirs_exist_ok=True)
    env = {**os.environ, "IJF_REES46_FROZEN_CONFIG": str(frozen)}
    for market in MARKETS:
        args = ["--resume-generated-from", run / market] if market == "REES46" else []
        command = [sys.executable, "-u", grid / f"route_{market.lower()}.py",
                   "--source-config", cfg, "--out", private / market, *args]
        result = subprocess.run([str(arg) for arg in command], cwd=grid, env=env, check=False)
        if result.returncode not in ((0, 3) if market == "GROCERY" else (0,)):
            raise RuntimeError("GRID12_ROUTE_FAILED:" + market)
    raw = {market: raw_hashes_for(cfg, market) for market in MARKETS}
    code = source_code_hashes(ROOT, frozen, grid_root=grid)
    rows, receipts = calculate_grid12_cells(run, {m: private / m for m in MARKETS}, code, raw)
    if len(rows) != 8 or any(r["status"] != "PASS" for r in rows):
        raise ValueError("S94_AGGREGATES_NOT_READY")
    if {market: r["events"] for market, r in receipts.items()} != {"GROCERY": 40574, "REES46": 87466}:
        raise ValueError("S94_EVENT_COUNT_MISMATCH")
    out = run / AGGREGATE
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_grid12_lock(run, {"code_sha256": code, "raw_source_sha256": raw})
    if not authorized_aggregate(run, AGGREGATE):
        raise ValueError("S94_LOCK_VERIFICATION_FAILED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    run_grid12_comparisons(parser.parse_args().run)
