"""Build and execute isolated commands for the recovered V10 market routes.

This adapter does not perform source conversion or claim that these routes
complete the R16 DAG. It binds each recovered command to the existing source
config, and runs each market in its own output directory so one failure cannot
skip the other routes.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

ROUTE_FILES = {
    "GROCERY": "route_grocery.py",
    "HM": "route_hm.py",
    "X5": "route_x5_combined.py",
    "REES46": "route_rees46.py",
}


def plan_markets(root: Path, markets: list[str], execution_config_available: bool) -> dict:
    """Describe required command inputs without exposing private paths or running a route."""
    root = Path(root).resolve()
    plans = []
    for market in markets:
        script = root / ROUTE_FILES.get(market, "__invalid__")
        missing = []
        if market not in ROUTE_FILES or not script.is_file():
            missing.append("route_script")
        if market == "X5" and not execution_config_available:
            missing.append("execution_config")
        plans.append({"market": market,
                      "route_script": ROUTE_FILES.get(market),
                      "required_arguments": ["--source-config", "--out"] + (["--execution-config"] if market == "X5" else []),
                      "status": "READY_TO_DISPATCH" if not missing else "BLOCKED_ADAPTER_INPUT",
                      "missing_inputs": missing,
                      "receipt_contract": "<market output>/RECEIPT.json",
                      "output_isolated": True})
    return {"status": "PLAN_ONLY", "dispatch_scope": "RECOVERED_MARKET_ROUTES_ONLY; not full R16 DAG",
            "raw_started": False, "fits_executed": 0, "markets": plans}


def build_command(root: Path, market: str, source_config: Path,
                  execution_config: Path | None, out: Path,
                  python_exe: str | None = None) -> list[str]:
    root = Path(root).resolve()
    source_config = Path(source_config).resolve()
    out = Path(out).resolve()
    if market not in ROUTE_FILES:
        raise ValueError(f"UNKNOWN_MARKET:{market}")
    if not source_config.is_file():
        raise FileNotFoundError("SOURCE_CONFIG_MISSING")
    script = root / ROUTE_FILES[market]
    if not script.is_file():
        raise FileNotFoundError(f"ROUTE_SCRIPT_MISSING:{market}")
    interpreter = python_exe or sys.executable
    command = [interpreter, "-u", str(script), "--source-config", str(source_config), "--out", str(out)]
    if market == "X5":
        if execution_config is None or not Path(execution_config).is_file():
            raise FileNotFoundError("X5_EXECUTION_CONFIG_MISSING")
        command += ["--execution-config", str(Path(execution_config).resolve())]
    return command


def _receipt_status(path: Path) -> str:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        status = value.get("status")
        return status if isinstance(status, str) else "BLOCKED_INVALID_RECEIPT"
    except Exception:
        return "BLOCKED_MISSING_OR_INVALID_RECEIPT"


def dispatch_markets(root: Path, source_config: Path, execution_config: Path | None,
                     out: Path, markets: list[str],
                     python_by_market: dict[str, str] | None = None,
                     process_runner: Callable = subprocess.run,
                     synthetic_test: bool = False) -> dict:
    """Run each selected route separately and report per-market outcomes."""
    root, out = Path(root).resolve(), Path(out).resolve()
    python_by_market = python_by_market or {}
    results = []
    started = time.perf_counter()
    for market in markets:
        route_out = out / market
        route_out.mkdir(parents=True, exist_ok=True)
        row = {"market": market, "output_slot": market, "fits_executed": 0,
               "synthetic": synthetic_test, "status": "INIT"}
        try:
            command = build_command(root, market, source_config, execution_config,
                                    route_out, python_by_market.get(market))
            row["command_contract"] = ["python", "-u", ROUTE_FILES[market],
                                       "--source-config", "<private binding>",
                                       "--out", f"<run output>/{market}"] + (
                                           ["--execution-config", "<private execution binding>"] if market == "X5" else [])
            proc = process_runner(command, cwd=root, check=False, timeout=21600,
                                  env={**os.environ, "PYTHONUTF8": "1"})
            row["exit_code"] = int(proc.returncode)
            row["receipt_status"] = _receipt_status(route_out / "RECEIPT.json")
            if row["exit_code"] == 0 and row["receipt_status"].startswith("PASS"):
                row["status"] = ("SYNTHETIC_DISPATCH_PASS_NOT_RAW" if synthetic_test
                                 else "ROUTE_PASS_REQUIRES_DOWNSTREAM_VALIDATION")
            elif row["receipt_status"].startswith("BLOCKED"):
                row["status"] = row["receipt_status"]
            else:
                row["status"] = "FAILED_ROUTE"
        except FileNotFoundError as exc:
            row.update(status="BLOCKED_ADAPTER_INPUT", blocker=str(exc))
        except subprocess.TimeoutExpired:
            row.update(status="FAILED_TIMEOUT", blocker="ROUTE_TIMEOUT")
        except Exception as exc:
            row.update(status="FAILED_DISPATCH", error_type=type(exc).__name__)
        results.append(row)
    passed = sum(row["status"] in ("ROUTE_PASS_REQUIRES_DOWNSTREAM_VALIDATION",
                                   "SYNTHETIC_DISPATCH_PASS_NOT_RAW") for row in results)
    return {"status": "ROUTE_DISPATCH_COMPLETE" if all(r["status"].startswith(("ROUTE_PASS", "BLOCKED", "FAILED")) for r in results) else "FAILED_DISPATCH",
            "dispatch_scope": "RECOVERED_MARKET_ROUTES_ONLY; not full R16 DAG",
            "selected_markets": list(markets), "results": results,
            "passed_routes": passed, "fits_executed": 0,
            "elapsed_seconds": round(time.perf_counter() - started, 6),
            "raw_or_synthetic": "REAL_ROUTE_DISPATCH; this entrypoint does not synthesize source files"}
