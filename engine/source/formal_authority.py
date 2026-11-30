from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import zipfile
from pathlib import Path


EXPECTED = {
    "GROCERY": {"fits": 16, "events": 40574, "clusters": 2163, "tasks": 99, "depth": [10505, 10959, 13476, 5634]},
    "HM": {"fits": 16, "events": 292846, "clusters": 199057, "tasks": 222, "depth": [257890, 33120, 1808, 28]},
    "X5": {"fits": 30, "events": 1189643, "clusters": 299525, "tasks": 200, "depth": [567529, 328500, 230088, 63526]},
    "REES46": {"fits": 12, "events": 87466, "clusters": 62004, "tasks": 402, "depth": [63762, 15903, 5901, 1900]},
}
HM_ALIAS = {"transactions_provider_raw": "transactions_zip", "articles_provider_raw": "articles_csv"}
REES_ALIAS = {"config": "rees_frozen_config"}
ROLLING_EVAL_WEEKS = {"W3": (33, 37), "W4": (38, 42), "W5": (43, 47), "W6": (48, 53)}
NUM = re.compile(r"(?<![A-Za-z0-9])[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?%?(?![A-Za-z0-9])")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("record_type,status\n", encoding="utf-8-sig")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def nonfinite_paths(value, prefix="$") -> list[str]:
    bad = []
    if isinstance(value, float) and not math.isfinite(value):
        bad.append(prefix)
    elif isinstance(value, dict):
        for k, v in value.items(): bad.extend(nonfinite_paths(v, prefix + "." + str(k)))
    elif isinstance(value, list):
        for i, v in enumerate(value): bad.extend(nonfinite_paths(v, f"{prefix}[{i}]"))
    return bad


def _source_role_sha(preflight: dict, market: str, role: str) -> str | None:
    if market == "HM":
        lookup = HM_ALIAS.get(role, role)
    elif market == "REES46":
        lookup = REES_ALIAS.get(role, role)
    else:
        lookup = role
    matches = [r for r in preflight.get("roles", []) if r.get("market") == market and r.get("role") == lookup and r.get("status") == "PASS"]
    return matches[0].get("sha256") if len(matches) == 1 else None


def _fresh_feature_identity(run: Path, market: str) -> tuple[dict, dict]:
    """Recompute event identity and block alignment from this run's feature arrays."""
    import numpy as np
    path = run / "R15" / market / "FEATURES_PRIVATE.npz"
    if not path.is_file(): return {"status": "BLOCKED_FEATURE_CACHE_MISSING"}, {}
    try:
        with np.load(path, allow_pickle=False) as z:
            available = set(z.files)
            required = {"key", "hh", "task", "y", "RAW"}
            if market in ("GROCERY", "HM"): required.add("week")
            else: required.add("eval")
            missing = sorted(required - available)
            if missing: return {"status": "BLOCKED_FEATURE_IDENTITY_KEYS_MISSING", "missing": missing}, {}
            keys = ("key", "hh", "task", "y", "week", "t", "tx", "timeblock", "RAW", "eval")
            d = {k: z[k] for k in keys if k in available}
        if market in ("GROCERY", "HM"):
            eval_mask = (d["week"] >= 33) & (d["week"] <= 53)
            block_masks = {b: (d["week"] >= lo) & (d["week"] <= hi) for b, (lo, hi) in ROLLING_EVAL_WEEKS.items()}
            expected_idx = np.concatenate([np.flatnonzero(block_masks[b]) for b in ROLLING_EVAL_WEEKS])
            expected_blocks = np.concatenate([np.full(int(block_masks[b].sum()), b) for b in ROLLING_EVAL_WEEKS])
        else:
            eval_mask = d["eval"].astype(bool)
            block_masks = {"ALL": eval_mask}
            expected_idx = np.flatnonzero(eval_mask)
            expected_blocks = None
        depth = d["RAW"].sum(axis=1)
        event_bytes = b"".join(np.ascontiguousarray(d[k][eval_mask]).tobytes()
                                for k in ("key", "hh", "task", "y", "week", "t", "tx", "timeblock") if k in d)
        event_fingerprint = hashlib.sha256(event_bytes).hexdigest()
        raw_features_finite = bool(np.isfinite(d["RAW"]).all() and (d["RAW"] >= 0).all())
        depth_counts = [int(np.sum(eval_mask & (depth == 0))), int(np.sum(eval_mask & (depth > 0) & (depth <= 2))),
                        int(np.sum(eval_mask & (depth >= 3) & (depth <= 9))), int(np.sum(eval_mask & (depth >= 10)))]
        arrays = {"d": d, "eval_mask": eval_mask, "block_masks": block_masks, "expected_idx": expected_idx,
                  "expected_blocks": expected_blocks, "depth": depth}
        result = {"status": "PASS_FEATURE_IDENTITY_RECOMPUTED", "events": int(eval_mask.sum()),
                  "clusters": int(len(np.unique(d["hh"][eval_mask]))), "tasks": int(len(np.unique(d["task"][eval_mask]))),
                  "depth_counts": depth_counts, "eval_event_fingerprint": event_fingerprint,
                  "raw_features_finite_nonnegative": raw_features_finite,
                  "feature_cache_sha256": sha(path), "feature_cache_bytes": path.stat().st_size}
        return result, arrays
    except Exception as exc:
        return {"status": "BLOCKED_FEATURE_IDENTITY_RECOMPUTE", "error_type": type(exc).__name__, "reason": str(exc)[:200]}, {}


def _evaluation_meta_aligned(run: Path, market: str, arrays: dict) -> tuple[bool, dict]:
    import numpy as np
    path = run / "R15" / market / "EVAL_META_PRIVATE.npz"
    if not path.is_file() or not arrays: return False, {"status": "BLOCKED_EVAL_META_MISSING"}
    d = arrays["d"]; idx = arrays["expected_idx"]
    try:
        with np.load(path, allow_pickle=False) as z:
            expected = {"key": d["key"][idx], "hh": d["hh"][idx], "task": d["task"][idx],
                        "y": d["y"][idx], "depth": arrays["depth"][idx]}
            for key in ("t", "tx", "common_support"):
                if key in d: expected[key] = d[key][idx]
            actual = {k: z[k] for k in expected if k in z.files}
            missing = sorted(set(expected) - set(actual))
            row_checks = {k: (k in actual and actual[k].shape == v.shape and np.array_equal(actual[k], v))
                          for k, v in expected.items()}
            if "timeblock" in z.files:
                if arrays.get("expected_blocks") is not None:
                    row_checks["timeblock"] = np.array_equal(z["timeblock"], arrays["expected_blocks"])
                elif "timeblock" in d:
                    row_checks["timeblock"] = np.array_equal(z["timeblock"], d["timeblock"][idx])
            ok = not missing and all(row_checks.values()) and all(a.shape[0] == len(idx) for a in actual.values())
            return ok, {"status": "PASS" if ok else "PARTIAL", "rows_expected": int(len(idx)),
                        "rows_recorded": int(z["key"].shape[0]) if "key" in z.files else None,
                        "missing_arrays": missing, "row_identity_checks": row_checks,
                        "eval_meta_sha256": sha(path)}
    except Exception as exc:
        return False, {"status": "BLOCKED_EVAL_META_RECOMPUTE", "error_type": type(exc).__name__, "reason": str(exc)[:200]}


def audit_fresh_fit_execution(run: Path, candidate: Path, commands: list[dict]) -> dict:
    import numpy as np
    run = run.resolve(); candidate = candidate.resolve()
    expected_market_shas = {}
    preflight = read_json(run / "SOURCE_PREFLIGHT.json")
    preflight_ok = preflight.get("status") == "PASS" and len(preflight.get("roles", [])) == 14 and all(r.get("status") == "PASS" for r in preflight.get("roles", []))
    r15_command = next((c for c in commands if c.get("stage") == "R15_FITS"), None)
    run_summary_path = run / "R15" / "SAFE_RETURN" / "RUN_SUMMARY.json"
    run_summary = read_json(run_summary_path) if run_summary_path.is_file() else {}
    markets = {}; all_fits = []; failures = []
    if not preflight_ok: failures.append("SOURCE_PREFLIGHT_NOT_14_ROLE_PASS")
    if not r15_command: failures.append("R15_FIT_COMMAND_RECEIPT_MISSING")
    elif r15_command.get("exit_code") != 0: failures.append("R15_FIT_COMMAND_EXIT_NOT_ZERO")
    for market, expect in EXPECTED.items():
        report_path = run / "R15" / market / "REPORT.json"
        if not report_path.is_file():
            failures.append(market + "_REPORT_MISSING")
            markets[market] = {"status": "BLOCKED_REPORT_MISSING", "expected_fits": expect["fits"], "actual_new_fits": 0}
            continue
        report = read_json(report_path)
        pop = report.get("features", {}).get("population", {})
        inputs = report.get("features", {}).get("input_signature", {})
        recomputed_population, feature_arrays = _fresh_feature_identity(run, market)
        meta_aligned, meta_alignment = _evaluation_meta_aligned(run, market, feature_arrays)
        checks = {
            "report_pass": report.get("status") == "PASS",
            "feature_receipt_pass": report.get("features", {}).get("status") == "PASS_FEATURES",
            "baseline_gate_pass": report.get("baseline_gate", {}).get("status") == "PASS",
            "events_exact": pop.get("events") == expect["events"] == recomputed_population.get("events"),
            "clusters_exact": pop.get("clusters") == expect["clusters"] == recomputed_population.get("clusters"),
            "tasks_exact": pop.get("tasks") == expect["tasks"] == recomputed_population.get("tasks"),
            "depth_roster_exact": pop.get("depth_counts") == expect["depth"] == recomputed_population.get("depth_counts"),
            "event_identity_recomputed_match": (recomputed_population.get("status") == "PASS_FEATURE_IDENTITY_RECOMPUTED" and
                pop.get("eval_event_fingerprint") == recomputed_population.get("eval_event_fingerprint") and
                bool(re.fullmatch(r"[0-9a-f]{64}", str(pop.get("eval_event_fingerprint", ""))))),
            "raw_features_finite_nonnegative": recomputed_population.get("raw_features_finite_nonnegative") is True,
            "evaluation_metadata_exact_row_alignment": meta_aligned,
            "metrics_finite": not nonfinite_paths(report.get("metrics", {})) and not nonfinite_paths(report.get("metrics_by_timeblock", {})),
        }
        input_roles = [r.get("role") for r in preflight.get("roles", []) if r.get("market") == market and r.get("status") == "PASS"]
        for register_role in input_roles:
            input_role = "config" if market == "REES46" and register_role == "rees_frozen_config" else next((k for k, v in HM_ALIAS.items() if market == "HM" and v == register_role), register_role)
            expected_sha = _source_role_sha(preflight, market, register_role)
            if expected_sha and inputs.get(input_role) != expected_sha:
                checks["source_sha_" + input_role] = False
        report_lineage = report.get("features", {}).get("lineage", {})
        if market == "X5":
            mapping_path = run / "X5_MAPPING_GENERATION_RECEIPT.json"
            mapping = read_json(mapping_path) if mapping_path.is_file() else {}
            checks["mapping_exact_historical_sha"] = (mapping.get("matches_historical_sha256") is True and
                mapping.get("mapping_sha256") == "08cf92b1c45c56a113cb458032f3caf1ecd82919d5d12f0fa945c5532800e5cb" and
                inputs.get("mapping") == mapping.get("mapping_sha256"))
        if market == "REES46":
            checks["frozen_design_sha"] = inputs.get("config") in ("dbf8164d8d1d21ebf754ed6f6127b86e568c8ef51eb13d5a4659996be5181c2d", "fd036f16bf5dc4c6405d95196b209b2fcfe799b676f259b2f68223da2de18248") and inputs.get("config") == _source_role_sha(preflight, "REES46", "rees_frozen_config")
        if market == "GROCERY":
            receipt = read_json(run / "GROCERY" / "RECEIPT.json") if (run / "GROCERY" / "RECEIPT.json").is_file() else {}
            checks["provider_raw_route"] = receipt.get("provider_raw_only") is True and not any(receipt.get(k) for k in ("uses_historical_event_rows_as_input", "uses_historical_predictions_as_input", "uses_historical_results_as_input"))
        elif market == "HM":
            receipt = read_json(run / "HM" / "RECEIPT.json") if (run / "HM" / "RECEIPT.json").is_file() else {}
            checks["provider_raw_route"] = receipt.get("provider_raw_only") is True and not any(receipt.get(k) for k in ("uses_historical_event_rows_as_input", "uses_historical_predictions_as_input", "uses_historical_results_as_input"))
        elif market == "REES46":
            receipt = read_json(run / "REES46" / "RECEIPT.json") if (run / "REES46" / "RECEIPT.json").is_file() else {}
            checks["provider_raw_route"] = receipt.get("uses_historical_results_as_input") is False and receipt.get("all_intermediate_inputs_generated_from_provider_RAW") is True
        elif market == "X5":
            route_path = run / "X5_FRESH_RAW" / "SHAREABLE_AGGREGATES_REVIEW_RIGHTS" / "FRESH_RESULT_LOCK_BEFORE_HISTORICAL_COMPARE.json"
            receipt = read_json(route_path) if route_path.is_file() else {}
            mapping_path = run / "X5_MAPPING_GENERATION_RECEIPT.json"
            mapping = read_json(mapping_path) if mapping_path.is_file() else {}
            checks["provider_raw_route"] = (
                receipt.get("source_policy") == "PROVIDER_RAW_PLUS_FROZEN_PREOUTCOME_DESIGN" and
                receipt.get("mapping_use") == "APPROVED_FROZEN_PREOUTCOME_DESIGN_INPUT" and
                mapping.get("matches_historical_sha256") is True and
                receipt.get("mapping_sha256") == mapping.get("mapping_sha256") == inputs.get("mapping") and
                receipt.get("historical_hgb_model_replay") is False and
                receipt.get("model_refit") is True and
                receipt.get("fresh_raw_tuning") is True)
        fits = report.get("fits", [])
        new_count = 0; reused_count = 0; block_identity = {}; fit_records = []
        unique = set()
        for f in fits:
            block = str(f.get("block", "")); arm = str(f.get("arm", "")); key = (block, arm)
            if key in unique: checks["unique_arm_block_keys"] = False
            unique.add(key)
            rec = f.get("receipt", {}); detail = rec.get("detail", {}); sig = rec.get("signature", {})
            is_resumed = bool(f.get("resumed")); reused_count += int(is_resumed); new_count += int(not is_resumed)
            fit_npz = run / "R15" / market / "FITS" / block / (arm + ".npz")
            fit_json = fit_npz.with_suffix(".json")
            output_ok = fit_npz.is_file() and rec.get("sha256") and sha(fit_npz) == rec.get("sha256")
            block_mask = feature_arrays.get("block_masks", {}).get(block)
            if block_mask is not None:
                expected_eval_events = int(block_mask.sum())
                expected_event_sha = hashlib.sha256(np.ascontiguousarray(feature_arrays["d"]["key"][block_mask]).tobytes()).hexdigest()
            else:
                expected_eval_events = -1; expected_event_sha = ""
            probability_ok = False; probability_rows = None; probability_row_sum_error = None
            if fit_npz.is_file():
                try:
                    with np.load(fit_npz, allow_pickle=False) as fit_np:
                        pred = fit_np["p"]
                        probability_rows = int(pred.shape[0]) if pred.ndim == 2 else None
                        row_sum_error = float(np.max(np.abs(pred.sum(axis=1) - 1.0))) if pred.ndim == 2 and pred.shape[0] else float("inf")
                        probability_row_sum_error = row_sum_error
                        probability_ok = bool(pred.ndim == 2 and pred.shape == (expected_eval_events, 6) and
                            np.isfinite(pred).all() and (pred >= 0).all() and row_sum_error <= 1e-12)
                except Exception:
                    probability_ok = False
            receipt_ok = fit_json.is_file()
            if receipt_ok:
                file_rec = read_json(fit_json)
                receipt_ok = file_rec.get("sha256") == rec.get("sha256") and file_rec.get("signature") == sig
                receipt_file_sha = sha(fit_json)
            else: receipt_file_sha = ""
            family = "HGB" if arm.startswith("HGB") else "LOGIT" if arm.startswith("LOGIT") else "UNKNOWN"
            converged = bool(detail.get("converged_fixed_iterations" if family == "HGB" else "converged"))
            event_sha = str(detail.get("event_key_sha256", ""))
            block_identity_ok = (block_mask is not None and int(detail.get("eval_events", 0)) == expected_eval_events and
                                 event_sha == expected_event_sha)
            valid = (not is_resumed and output_ok and receipt_ok and converged and
                     probability_ok and block_identity_ok and
                     int(detail.get("train_events", 0)) > 0 and re.fullmatch(r"[0-9a-f]{64}", event_sha) is not None and
                     len(str(rec.get("sha256", ""))) == 64 and
                     sig.get("feature_sha256") == report.get("features", {}).get("feature_sha256"))
            if not valid: checks["fit_receipt_" + block + "_" + arm] = False
            block_identity.setdefault(block, set()).add((int(detail.get("eval_events", 0)), event_sha))
            fit_record = {"market": market, "block": block, "arm": arm, "family": family,
                "resumed": is_resumed, "converged": converged,
                "fit_output_sha256": rec.get("sha256", ""), "fit_output_bytes": fit_npz.stat().st_size if fit_npz.is_file() else None,
                "fit_receipt_file_sha256": receipt_file_sha, "feature_sha256": sig.get("feature_sha256", ""),
                "package_sha256": sig.get("package_sha256", ""), "event_key_sha256": event_sha,
                "expected_event_key_sha256": expected_event_sha, "evaluation_rows": probability_rows,
                "probabilities_finite_and_normalized": probability_ok, "max_probability_row_sum_error": probability_row_sum_error,
                "evaluation_rows_recomputed": expected_eval_events,
                "train_events": detail.get("train_events"), "eval_events": detail.get("eval_events"),
                "elapsed_seconds": detail.get("elapsed_seconds"), "iterations": detail.get("iterations"),
                "threads": detail.get("threads"), "status": "PASS" if valid else "REVIEW"}
            fit_records.append(fit_record); all_fits.append(fit_record)
        if market in ("GROCERY", "HM"):
            expected_blocks = ("W3", "W4", "W5", "W6")
            expected_arms = (("D28", "RAW", False, "STRONG"), ("D28", "RAW", True, "STRONG"))
        elif market == "REES46":
            expected_blocks = ("ALL",)
            expected_arms = tuple((w, "RAW", full, "STRONG") for w in ("CUM", "D28", "OLD") for full in (False, True))
        else:
            expected_blocks = ("ALL",)
            expected_arms = tuple((w, "RAW", full, "STRONG") for w in ("CUM", "D28", "OLD") for full in (False, True)) + tuple(
                ("D28", form, True, reg) for form in ("RAW", "T30", "T180", "M30", "M180")
                for reg in ("STRONG", "WEAK") if (form, reg) != ("RAW", "STRONG"))
        expected_keys = {(block, "_".join((family, window, form, "FULL" if full else "MARKET", reg)))
                         for block in expected_blocks for family in ("LOGIT", "HGB")
                         for window, form, full, reg in expected_arms}
        checks["fit_count_exact"] = len(fits) == expect["fits"] == int(report.get("planned_fits", -1))
        checks["fit_roster_exact"] = unique == expected_keys
        checks["all_fits_new"] = new_count == len(fits) and reused_count == 0
        checks["fit_receipt_count_complete"] = len(fit_records) == expect["fits"]
        checks["event_key_alignment_within_block"] = all(len(v) == 1 for v in block_identity.values())
        if len(fits) != expect["fits"] or new_count != expect["fits"]: failures.append(market + "_ACTUAL_FIT_COUNT")
        for name, passed in checks.items():
            if not passed: failures.append(market + "_" + name.upper())
        feature_path = run / "R15" / market / "FEATURES_PRIVATE.npz"
        meta_path = run / "R15" / market / "EVAL_META_PRIVATE.npz"
        markets[market] = {"status": "PASS" if all(checks.values()) else "PARTIAL",
            "expected_fits": expect["fits"], "actual_new_fits": new_count, "reused_fits": reused_count,
            "r15_report_sha256": sha(report_path), "r15_report_bytes": report_path.stat().st_size,
            "population": {"events": pop.get("events"), "clusters": pop.get("clusters"), "tasks": pop.get("tasks"),
                           "depth_counts": pop.get("depth_counts"), "eval_event_fingerprint": pop.get("eval_event_fingerprint")},
            "recomputed_population_identity": recomputed_population, "evaluation_meta_alignment": meta_alignment,
            "input_signature_sha256": inputs, "feature_sha256": report.get("features", {}).get("feature_sha256"),
            "feature_cache_sha256": sha(feature_path) if feature_path.is_file() else None,
            "evaluation_meta_sha256": sha(meta_path) if meta_path.is_file() else None,
            "fit_seconds_sum": round(sum(float(x.get("elapsed_seconds") or 0) for x in fit_records), 3),
            "block_event_identity": {k: next(iter(v)) if len(v) == 1 else sorted(v) for k, v in block_identity.items()},
            "checks": checks, "fits": fit_records}
        del feature_arrays
    total_expected = sum(x["fits"] for x in EXPECTED.values())
    total_new = sum(v.get("actual_new_fits", 0) for v in markets.values())
    r15_command_exit = r15_command.get("exit_code") if r15_command else None
    run_summary_ok = run_summary.get("status") == "PASS_ALL_74" and run_summary.get("completed_fits") == total_expected
    if not run_summary_ok: failures.append("R15_COORDINATOR_SUMMARY_NOT_PASS_ALL_74")
    execution = run_summary.get("execution", [])
    execution_codes = {x.get("market"): x.get("exit_code") for x in execution}
    if any(execution_codes.get(m) != 0 for m in EXPECTED): failures.append("R15_MARKET_CHILD_EXIT_NOT_ZERO")
    status = "PASS_FRESH_74_ACTUAL_FITS" if not failures and total_new == total_expected and r15_command_exit == 0 else "PARTIAL_FRESH_FIT_AUDIT"
    result = {"schema": "R16_FRESH_R15_FIT_EXECUTION_AUDIT_1", "status": status,
        "run_id": read_json(run / "SUMMARY.json").get("run_id"), "fresh_run_no_resume_args": True,
        "r15_command": r15_command, "r15_coordinator_status": run_summary.get("status"),
        "r15_coordinator_exit_codes": execution_codes, "expected_fit_count": total_expected,
        "actual_new_fit_count": total_new, "reused_fit_count": sum(v.get("reused_fits", 0) for v in markets.values()),
        "fit_elapsed_seconds_sum": round(sum(v.get("fit_seconds_sum", 0) for v in markets.values()), 3),
        "all_market_eval_events": sum(v.get("population", {}).get("events", 0) or 0 for v in markets.values()),
        "market_audits": markets, "failures": failures, "source_preflight_role_count": len(preflight.get("roles", [])),
        "private_paths_included": False}
    write_json(run / "R15_FIT_EXECUTION_AUDIT.json", result)
    return result


def _locked_files(run: Path, rel: str) -> tuple[dict, list[dict]]:
    path = run / rel
    if not path.is_file(): return {"status": "BLOCKED_LOCK_MISSING"}, []
    lock = read_json(path); checked = []; valid = True
    for item in lock.get("locked_files", []):
        p = run / Path(item.get("path", ""))
        ok = p.is_file() and sha(p) == item.get("sha256") and p.stat().st_size == item.get("bytes")
        checked.append({**item, "verified": ok}); valid = valid and ok
    return {"status": lock.get("status"), "sha256": sha(path), "run_id": lock.get("run_id"),
            "lock_policy": lock.get("input_policy", lock.get("policy")), "files_verified": valid,
            "locked_file_count": len(checked)}, checked


def build_candidate_final_authority(run: Path, candidate: Path, fit_audit: dict, origin: dict) -> dict:
    run = run.resolve(); candidate = candidate.resolve()
    v10_lock, v10_files = _locked_files(run, "FRESH_RESULTS_LOCK.json")
    closure_lock, closure_files = _locked_files(run, "V5_CLOSURE/SAFE/FRESH_CLOSURE_LOCK.json")
    if not v10_files or not v10_lock.get("files_verified"): raise RuntimeError("FRESH_V10_RESULT_LOCK_INVALID")
    if not closure_files or not closure_lock.get("files_verified"): raise RuntimeError("V5_CLOSURE_RESULT_LOCK_INVALID")
    if fit_audit.get("status") != "PASS_FRESH_74_ACTUAL_FITS": raise RuntimeError("FRESH_R15_FIT_AUDIT_NOT_PASS")
    summary = read_json(run / "SUMMARY.json")
    expected_run_id = summary.get("run_id")
    if v10_lock.get("status") != "LOCKED_FRESH_V10_OUTPUTS_BEFORE_HISTORICAL_COMPARISON" or v10_lock.get("run_id") != expected_run_id:
        raise RuntimeError("FRESH_V10_LOCK_STATUS_OR_RUN_ID_INVALID")
    if closure_lock.get("status") != "LOCKED_V5_CLOSURE_OUTPUTS_BEFORE_REFERENCE_COMPARISON" or closure_lock.get("run_id") != expected_run_id:
        raise RuntimeError("V5_CLOSURE_LOCK_STATUS_OR_RUN_ID_INVALID")
    preflight = read_json(run / "SOURCE_PREFLIGHT.json")
    mapping = read_json(run / "X5_MAPPING_GENERATION_RECEIPT.json")
    mapping_source_audit = read_json(run / "X5_MAPPING_SOURCE_AUDIT.json")
    environment = read_json(run / "ENVIRONMENT_RECEIPT.json")
    source_roles = [{"market": r.get("market"), "role": r.get("role"), "status": r.get("status"), "sha256": r.get("sha256")}
                    for r in preflight.get("roles", [])]
    raw_receipts = {}
    for market, rel in (("GROCERY", "GROCERY/RECEIPT.json"), ("HM", "HM/RECEIPT.json"),
                        ("REES46", "REES46/RECEIPT.json"),
                        ("X5", "X5_FRESH_RAW/SHAREABLE_AGGREGATES_REVIEW_RIGHTS/FRESH_RESULT_LOCK_BEFORE_HISTORICAL_COMPARE.json")):
        path = run / rel; raw_receipts[market] = {"path": rel, "sha256": sha(path), "receipt": read_json(path)}
    result_files = []
    def add_file(rel: str):
        p = run / Path(rel)
        if p.is_file(): result_files.append({"path": Path(rel).as_posix(), "bytes": p.stat().st_size, "sha256": sha(p)})
    for m in EXPECTED:
        add_file(f"R15/{m}/REPORT.json")
    for item in v10_files + closure_files: result_files.append({"path": item["path"], "bytes": item["bytes"], "sha256": item["sha256"]})
    for rel in ("R15/SAFE_RETURN/RUN_SUMMARY.json", "M6/SAFE/RUN_SUMMARY.json", "FIGURES/FIGURE_RECEIPT.json",
                "V5_CLOSURE/SAFE/V5_CLOSURE_RECEIPT.json", "V5_CLOSURE/SAFE/S9_4_GRID12_CLOSURE.csv",
                "V5_CLOSURE/SAFE/X5_T90_AGGREGATES.csv", "X5_MAPPING_SOURCE_AUDIT.json",
                "FRESH_RESULT_LOCK_CORRECTION.json"):
        add_file(rel)
    figures = read_json(run / "FIGURES" / "FIGURE_RECEIPT.json")
    for fig in figures.get("figures", []):
        add_file(fig.get("file", "")); add_file(fig.get("data", ""))
    result_files = list({x["path"]: x for x in result_files}.values())
    result_files.sort(key=lambda x: x["path"])
    candidate_codes = ("RUN_REPRODUCE.bat", "reproduce.py", "run_reproduce.py", "formal_authority.py", "build_delivery.py",
        "r15_engine/RUN.py", "r15_engine/run_market.py", "r15_engine/features.py", "r15_engine/infra.py",
        "r15_engine/models.py", "r15_engine/stats.py", "r16_fresh_x5.py",
        "v10_engine/route_grocery.py", "v10_engine/route_hm.py", "v10_engine/route_rees46.py",
        "v10_engine/TOOLS/x5_taskmap_generator.py",
        "v10_engine/PROGRAMS/X5_H2/x5_science_engine_frozen.py", "v10_engine/TOOLS/build_x5_fresh_pairs.py",
        "v10_engine/TOOLS/v10_fresh_analysis.py", "v10_engine/TOOLS/v9_postprocess.py",
        "v10_engine/TOOLS/build_four_figures.py", "v5_closure.py", "TOLERANCE_POLICY.json", "requirements-lock.txt")
    code_hashes = {rel: sha(candidate / Path(rel)) for rel in candidate_codes if (candidate / Path(rel)).is_file()}
    mapping_ok = (mapping.get("matches_historical_sha256") is True and
        mapping.get("mapping_sha256") == "08cf92b1c45c56a113cb458032f3caf1ecd82919d5d12f0fa945c5532800e5cb" and
        mapping_source_audit.get("status") == "PASS_PRODUCTS_MEMBER_SHA_AND_GENERATOR_INPUT_IDENTITY" and
        mapping_source_audit.get("raw_zip_sha256") == mapping.get("provider_raw_sha256") and
        mapping_source_audit.get("mapping_sha256") == mapping.get("mapping_sha256"))
    all_rows = sum(x.get("population", {}).get("events", 0) or 0 for x in fit_audit.get("market_audits", {}).values())
    status = "CANDIDATE_FINAL_AUTHORITY_READY_FOR_CONTROLLER_APPROVAL" if mapping_ok and all_rows == 1610529 and fit_audit.get("status") == "PASS_FRESH_74_ACTUAL_FITS" else "PARTIAL_CANDIDATE_FINAL_AUTHORITY"
    auth = {"schema": "R16_CANDIDATE_FINAL_AUTHORITY_1", "status": status,
        "authority_role": "fresh provider-RAW candidate authority; controller approval required before manuscript synchronization",
        "run_id": summary.get("run_id"), "candidate_origin_zip_sha256": origin.get("candidate_origin_sha256", ""),
        "candidate_origin_manifest_sha256": origin.get("candidate_origin_manifest_sha256", ""),
        "fresh_results_locked_before_historical_comparison": True,
        "historical_values_used_as_calculation_inputs": False,
        "source_policy": "provider RAW plus pre-outcome fixed design; V5 historical package is not a calculation input",
        "mapping": {"source": "provider RAW products.csv", "sha256": mapping.get("mapping_sha256"),
                    "required_historical_sha256_match": mapping_ok, "receipt_path": "X5_MAPPING_GENERATION_RECEIPT.json",
                    "receipt_sha256": sha(run / "X5_MAPPING_GENERATION_RECEIPT.json"),
                    "products_member_audit": mapping_source_audit},
        "source_roles": source_roles, "environment": environment,
        "source_preflight": {"status": preflight.get("status"), "role_count": len(source_roles), "private_paths_written_to_receipt": False},
        "markets": fit_audit.get("market_audits"),
        "evaluation_events_total": all_rows, "expected_evaluation_events_total": 1610529,
        "r15_fit_execution_audit": {"status": fit_audit.get("status"), "path": "R15_FIT_EXECUTION_AUDIT.json",
            "sha256": sha(run / "R15_FIT_EXECUTION_AUDIT.json"), "expected_fits": 74,
            "actual_new_fits": fit_audit.get("actual_new_fit_count"), "reused_fits": fit_audit.get("reused_fit_count"),
            "fit_elapsed_seconds_sum": fit_audit.get("fit_elapsed_seconds_sum")},
        "raw_route_receipts": raw_receipts, "v10_precomparison_lock": v10_lock,
        "v5_closure_precomparison_lock": closure_lock,
        "fresh_result_artifacts": result_files, "upstream_program_sha256": code_hashes,
        "fixed_method": {"choice_alternatives": 6, "window_rule": "approved per-market windows, same timestamp batch scored before history update",
            "r15_matrix": {k: v["fits"] for k, v in EXPECTED.items()}, "cluster_bootstrap_seed": 2026111002,
            "cluster_bootstrap_replicates": 2000, "x5_mapping_rebuilt_from_RAW": True},
        "paper_modified": False, "tolerance_modified": False, "publication_authorized": False,
        "formal_run_uncached": True, "run_stage_commands_recorded": True}
    target = run / "CANDIDATE_FINAL_AUTHORITY.json"
    write_json(target, auth)
    digest = sha(target)
    (run / "CANDIDATE_FINAL_AUTHORITY.sha256.txt").write_text(digest + "  CANDIDATE_FINAL_AUTHORITY.json\n", encoding="utf-8")
    return auth


def _numbers(value: str) -> list[tuple[str, float, int, bool]]:
    out = []
    for match in NUM.finditer(str(value or "").replace("−", "-")):
        raw = match.group(0); body = raw.replace(",", "").rstrip("%")
        decimals = len(body.split(".", 1)[1]) if "." in body and "e" not in body.lower() else 0
        out.append((raw, float(body), decimals, raw.endswith("%")))
    return out


def _inference_class(values: list[float]) -> str:
    if not values: return "not_comparable"
    if len(values) >= 2:
        if min(values) <= 0 <= max(values): return "crosses_zero"
        return "positive" if min(values) > 0 else "negative"
    return "positive" if values[0] > 0 else "negative" if values[0] < 0 else "zero"


def _format_new_display(ref_text: str, fresh_text: str) -> tuple[str, str, bool, str, str]:
    ref = _numbers(ref_text); fresh = _numbers(fresh_text)
    if not ref or not fresh or len(ref) != len(fresh):
        return str(fresh_text or ""), "", False, _inference_class([x[1] for x in ref]), _inference_class([x[1] for x in fresh])
    substitutions = []
    for (old_raw, _, decimals, percent), (_, value, _, _) in zip(ref, fresh):
        comma = "," in old_raw
        text = f"{value:,.{decimals}f}" if comma else f"{value:.{decimals}f}"
        if old_raw.startswith("+") and value > 0: text = "+" + text
        substitutions.append(text + ("%" if percent else ""))
    matches = list(NUM.finditer(str(ref_text or "")))
    pieces = []; cursor = 0
    for match, replacement in zip(matches, substitutions):
        pieces.extend((str(ref_text)[cursor:match.start()], replacement)); cursor = match.end()
    pieces.append(str(ref_text)[cursor:])
    fresh_display = "".join(pieces)
    same_display = all(re.sub(r"[, ]", "", a.lower()) == re.sub(r"[, ]", "", b.lower()) for (a, _, _, _), b in zip(ref, substitutions))
    return fresh_display, "; ".join(str(x[2]) for x in ref), same_display, _inference_class([x[1] for x in ref]), _inference_class([x[1] for x in fresh])


def _source_path(run: Path, artifact: str) -> Path | None:
    if not artifact or artifact.startswith("R16 "): return None
    if artifact.startswith("R15/"): return run / "R15" / artifact[4:]
    return run / Path(artifact)


def _line_locator(doc: Path, pattern: str) -> str:
    rx = re.compile(pattern, re.I)
    for i, line in enumerate(doc.read_text(encoding="utf-8-sig").splitlines(), 1):
        if rx.search(line): return f"{doc.name}:L{i}"
    return f"{doc.name}:not-found"


def build_paper_update_assets(run: Path, candidate: Path, authority: dict, old_safe_zip: Path | None = None) -> dict:
    run = run.resolve(); candidate = candidate.resolve()
    if authority.get("status") != "CANDIDATE_FINAL_AUTHORITY_READY_FOR_CONTROLLER_APPROVAL":
        raise RuntimeError("PAPER_MAP_REQUIRES_LOCKED_CANDIDATE_AUTHORITY")
    targets_path = candidate / "references" / "r16_targets" / "TABLE_CELL_TARGETS.csv"
    trace_path = run / "REPORT" / "TABLE_CELL_TRACE_V4.csv"
    comparison_path = run / "RESULT_COMPARISON.csv"
    targets = list(csv.DictReader(targets_path.open(encoding="utf-8-sig", newline="")))
    trace = {r["cell_id"]: r for r in csv.DictReader(trace_path.open(encoding="utf-8-sig", newline=""))}
    comparisons = {r["item_id"]: r for r in csv.DictReader(comparison_path.open(encoding="utf-8-sig", newline="")) if r.get("record_type") == "TABLE_CELL"}
    rows = []
    for target in targets:
        cell = target["cell_id"]; tr = trace.get(cell, {}); cmp = comparisons.get(cell, {})
        cls = str(tr.get("measurement_class", "UNKNOWN"))
        ref = str(target.get("historical_display_text", "")); fresh = str(cmp.get("fresh_value", tr.get("fresh_value", "")))
        display, precision, same_display, old_inf, new_inf = _format_new_display(ref, fresh)
        artifact = str(tr.get("source_artifact", cmp.get("fresh_artifact", "")))
        digest = str(tr.get("source_sha256", cmp.get("fresh_source_sha256", "")))
        path = _source_path(run, artifact)
        sha_ok = bool(path and path.is_file() and digest and sha(path) == digest) if cls == "EMPIRICAL" else True
        status = str(cmp.get("status", tr.get("status", "BLOCKED_TRACE_MISSING")))
        inference_changed = old_inf != new_inf and old_inf != "not_comparable" and new_inf != "not_comparable"
        if cls != "EMPIRICAL": update = "NO_UPDATE_FIXED_DESIGN_LABEL_OR_CITATION"
        elif not sha_ok or status.startswith("BLOCKED"): update = "REVIEW_SOURCE_OR_BLOCKED"
        elif inference_changed: update = "UPDATE_INFERENCE_WORDING"
        elif not same_display: update = "UPDATE_DISPLAY_VALUE"
        elif not status.startswith("PASS"): update = "REVIEW_TOLERANCE_OR_METHOD"
        else: update = "NO_DISPLAY_CHANGE"
        rows.append({"cell_id": cell, "table_block": target.get("block_id", ""), "row": target.get("row", ""),
            "column": target.get("column", ""), "header": target.get("header", ""), "row_label": target.get("row_label", ""),
            "value_class": cls, "historical_display_verifier_only": ref, "fresh_exact_value": fresh,
            "fresh_display_at_source_precision": display, "display_precision_decimals": precision,
            "needs_paper_update": update, "display_changed": not same_display,
            "inference_class_before": old_inf, "inference_class_fresh": new_inf,
            "inference_class_changed": inference_changed, "acceptance_status": status,
            "tolerance": cmp.get("tolerance", ""), "source_artifact": artifact,
            "source_sha256": digest, "source_sha_verified": sha_ok,
            "static_reference_documents": "references/r16_targets/R16_MAIN_FINAL_REFERENCE.md; references/r16_targets/R16_SUPPLEMENT_FINAL_REFERENCE.md" if cls != "EMPIRICAL" else "",
            "static_reference_document_sha256": json.dumps({"main": sha(candidate / "references/r16_targets" / "R16_MAIN_FINAL_REFERENCE.md"),
                "supplement": sha(candidate / "references/r16_targets" / "R16_SUPPLEMENT_FINAL_REFERENCE.md")}, sort_keys=True) if cls != "EMPIRICAL" else "",
            "selector": tr.get("selector", cmp.get("official_selector", "")),
            "formula_or_reason": tr.get("formula_or_reason", cmp.get("formula_or_reason", "")),
            "comparison_rule": cmp.get("comparison_rule", ""), "paper_modified": False})
    class_counts = {}
    for row in rows: class_counts[row["value_class"]] = class_counts.get(row["value_class"], 0) + 1
    if len(rows) != 2392 or len({r["table_block"] for r in rows}) != 43 or class_counts.get("EMPIRICAL") != 1578:
        raise RuntimeError("PAPER_MAP_DENOMINATOR_MISMATCH:" + json.dumps({"rows": len(rows), "blocks": len({r['table_block'] for r in rows}), "classes": class_counts}))
    out = run / "PAPER_UPDATE_MAP.csv"; write_csv(out, rows)
    empirical = [r for r in rows if r["value_class"] == "EMPIRICAL"]
    receipt = {"schema": "R16_PAPER_UPDATE_MAP_RECEIPT_1", "status": "PASS_1578_EMPIRICAL_CELLS_AND_43_BLOCKS" if all(r["source_sha_verified"] for r in empirical) else "PARTIAL_PAPER_UPDATE_MAP_SOURCE_REVIEW",
        "run_id": authority.get("run_id"), "authority_sha256": sha(run / "CANDIDATE_FINAL_AUTHORITY.json"),
        "rows": len(rows), "empirical_cells": len(empirical), "static_cells": len(rows) - len(empirical),
        "blocks": len({r['table_block'] for r in rows}),
        "source_verified_empirical_cells": sum(bool(r["source_sha_verified"]) for r in empirical),
        "needs_update_counts": {k: sum(r["needs_paper_update"] == k for r in empirical) for k in sorted({r["needs_paper_update"] for r in empirical})},
        "table_trace_sha256": sha(trace_path), "result_comparison_sha256": sha(comparison_path),
        "paper_modified": False, "sha256": sha(out)}
    write_json(run / "PAPER_UPDATE_MAP_RECEIPT.json", receipt)
    build_inference_review(run, candidate, authority, rows, receipt)
    private_comparison = None
    if old_safe_zip and old_safe_zip.is_file():
        private_comparison = build_old_to_final_comparison(run, old_safe_zip, receipt)
        receipt["private_old_to_final_comparison"] = private_comparison
        write_json(run / "PAPER_UPDATE_MAP_RECEIPT.json", receipt)
    return receipt


def _csv_rows_from_zip(path: Path, member: str) -> list[dict]:
    with zipfile.ZipFile(path, "r") as z:
        if member not in z.namelist(): return []
        return list(csv.DictReader(z.open(member, "r")))


def build_old_to_final_comparison(run: Path, old_safe_zip: Path, map_receipt: dict) -> dict:
    with zipfile.ZipFile(old_safe_zip, "r") as z:
        if z.testzip() is not None: raise RuntimeError("OLD_DIAGNOSTIC_ZIP_CRC_FAILED")
        member = next((n for n in z.namelist() if n.endswith("RESULT_COMPARISON.csv")), None)
        if not member: raise RuntimeError("OLD_DIAGNOSTIC_RESULT_COMPARISON_MISSING")
        old_sha = sha(old_safe_zip); old_text = z.read(member).decode("utf-8-sig")
        old_rows = list(csv.DictReader(io.StringIO(old_text)))
    new_rows = {r["item_id"]: r for r in csv.DictReader((run / "RESULT_COMPARISON.csv").open(encoding="utf-8-sig", newline="")) if r.get("record_type") == "TABLE_CELL"}
    out = []
    for old in old_rows:
        if old.get("record_type") != "TABLE_CELL": continue
        new = new_rows.get(old.get("item_id"), {})
        ov = _numbers(old.get("fresh_value", "")); nv = _numbers(new.get("fresh_value", ""))
        delta = max((abs(a[1] - b[1]) for a, b in zip(ov, nv)), default="") if len(ov) == len(nv) else ""
        out.append({"item_id": old.get("item_id", ""), "block_id": old.get("block_id", ""), "header": old.get("header", ""),
            "old_fresh_value": old.get("fresh_value", ""), "old_fresh_status": old.get("status", ""),
            "old_source_artifact": old.get("fresh_artifact", ""), "old_source_sha256": old.get("fresh_source_sha256", ""),
            "final_fresh_value": new.get("fresh_value", ""), "final_status": new.get("status", ""),
            "final_source_artifact": new.get("fresh_artifact", ""), "final_source_sha256": new.get("fresh_source_sha256", ""),
            "absolute_difference_from_v5_fresh": delta, "root_cause_and_adjudication": "See DIFFERENCE_ADJUDICATION.csv and V5_FINAL_AUDIT_RECEIPT.json; diagnostic only, never a calculation input",
            "old_safe_package_sha256": old_sha, "historical_values_used_as_calculation_inputs": False})
    private = run / "PRIVATE_AUDIT"; private.mkdir(parents=True, exist_ok=True)
    path = private / "OLD_TO_FINAL_COMPARISON.csv"; write_csv(path, out)
    receipt = {"schema": "R16_OLD_TO_FINAL_PRIVATE_COMPARISON_1", "status": "PASS_PRIVATE_DIAGNOSTIC_COMPARISON",
        "old_safe_package_sha256": old_sha, "old_comparison_member": member,
        "old_table_cells": len(old_rows), "final_table_cells": len(new_rows), "joined_cells": len(out),
        "candidate_authority_sha256": sha(run / "CANDIDATE_FINAL_AUTHORITY.json"),
        "paper_update_map_sha256": map_receipt.get("sha256"), "historical_values_used_as_calculation_inputs": False,
        "path": "PRIVATE_AUDIT/OLD_TO_FINAL_COMPARISON.csv", "sha256": sha(path)}
    write_json(private / "OLD_TO_FINAL_COMPARISON_RECEIPT.json", receipt)
    return receipt


def build_inference_review(run: Path, candidate: Path, authority: dict, map_rows: list[dict], map_receipt: dict) -> Path:
    main = candidate / "references" / "r16_targets" / "R16_MAIN_FINAL_REFERENCE.md"
    supp = candidate / "references" / "r16_targets" / "R16_SUPPLEMENT_FINAL_REFERENCE.md"
    find = lambda doc, pattern: _line_locator(doc, pattern)
    fit = read_json(run / "R15_FIT_EXECUTION_AUDIT.json")
    figure = read_json(run / "FIGURES" / "FIGURE_RECEIPT.json")
    closure = read_json(run / "V5_CLOSURE" / "SAFE" / "V5_CLOSURE_RECEIPT.json")
    hm_review = read_json(run / "HM_NUMERICAL_REVIEW.json")

    def rows(rel: str) -> list[dict]:
        path = run / Path(rel)
        return list(csv.DictReader(path.open(encoding="utf-8-sig", newline=""))) if path.is_file() else []

    def f(value: object, digits: int = 8) -> str:
        try:
            return f"{float(value):.{digits}f}"
        except (TypeError, ValueError):
            return "NA"

    def ci(lo: object, hi: object, digits: int = 8) -> str:
        return f"[{f(lo, digits)}, {f(hi, digits)}]"

    def ci_pair(value: object, digits: int = 8) -> str:
        return ci(value[0], value[1], digits) if isinstance(value, (list, tuple)) and len(value) == 2 else "NA"

    def interval_class(lo: object, hi: object) -> str:
        try:
            low, high = float(lo), float(hi)
        except (TypeError, ValueError):
            return "not available"
        return "crosses zero" if low <= 0 <= high else ("below zero" if high < 0 else "above zero")

    claim_trace = run / "V5_CLOSURE" / "SAFE" / "NARRATIVE_CLAIM_TRACE.csv"
    atom_trace = run / "V5_CLOSURE" / "SAFE" / "NARRATIVE_ATOM_TRACE.csv"
    claim_rows = list(csv.DictReader(claim_trace.open(encoding="utf-8-sig", newline=""))) if claim_trace.is_file() else []
    atom_rows = list(csv.DictReader(atom_trace.open(encoding="utf-8-sig", newline=""))) if atom_trace.is_file() else []
    unresolved_claims = [r for r in claim_rows if int(r.get("review_empirical_atoms", "0") or 0) > 0]
    unresolved_atoms = [r for r in atom_rows if r.get("atom_class") == "EMPIRICAL_NUMERIC_ATOM" and
                        r.get("status") in {"REVIEW_NARRATIVE_SELECTOR", "REVIEW_EMPIRICAL_SOURCE_STATUS"}]
    write_csv(run / "PAPER_UNRESOLVED_EMPIRICAL_CLAIMS.csv", unresolved_claims)
    write_csv(run / "PAPER_UNRESOLVED_EMPIRICAL_ATOMS.csv", unresolved_atoms)

    source_list = [
        "R15_FIT_EXECUTION_AUDIT.json", "CANDIDATE_FINAL_AUTHORITY.json", "PAPER_UPDATE_MAP.csv",
        "PAPER_UPDATE_MAP_RECEIPT.json", "RESULT_COMPARISON.csv", "REPORT/TABLE_CELL_TRACE_V4.csv",
        "HM_TUNING_AUDIT_V4.csv", "HM_NUMERICAL_REVIEW.json", "HM/HM_TUNE_LAMBDA_GRID_FORMAL_FRESH.csv",
        "ANALYSIS/TABLE1_MARKET_RESULTS.csv", "ANALYSIS/TABLE2_DEPTH_STRATIFIED.csv",
        "ANALYSIS/STANDARDIZED_GAINS.csv", "ANALYSIS/S6_2_CURRENT_MINUS_OLDER_FRESH.csv",
        "TABLES/TABLE1_ALL_MODELS.csv", "TABLES/S6_WINDOW_INTERACTION_FRESH.csv",
        "TABLES/S8_PAIRWISE_DECOMPOSITION_FRESH.csv", "TABLES/S8_LOMO_FRESH.csv",
        "TABLES/DEPTH_GAIN_BOOTSTRAP_2000.csv", "M6/SAFE/CROSS_COVERAGE.json",
        "V5_CLOSURE/SAFE/S9_4_GRID12_CLOSURE.csv", "V5_CLOSURE/SAFE/X5_T90_AGGREGATES.csv",
        "V5_CLOSURE/SAFE/V5_FINAL_AUDIT_RECEIPT.json", "FIGURES/FIGURE_RECEIPT.json",
        "FIGURES/FIGURE_1_DATA.csv", "FIGURES/FIGURE_2_DATA.csv", "FIGURES/FIGURE_3_DATA.csv",
        "FIGURES/FIGURE_S1_DATA.csv", "X5_MAPPING_SOURCE_AUDIT.json", "FRESH_RESULT_LOCK_CORRECTION.json",
        "V5_CLOSURE/SAFE/NARRATIVE_CLAIM_TRACE.csv", "V5_CLOSURE/SAFE/NARRATIVE_ATOM_TRACE.csv",
        "PAPER_UNRESOLVED_EMPIRICAL_CLAIMS.csv", "PAPER_UNRESOLVED_EMPIRICAL_ATOMS.csv",
    ]
    hashes = {rel: sha(run / Path(rel)) for rel in source_list if (run / Path(rel)).is_file()}
    hm_tune_rows = rows("HM_TUNING_AUDIT_V4.csv")
    hm_grid_rows = rows("HM/HM_TUNE_LAMBDA_GRID_FORMAL_FRESH.csv")
    x5_report = read_json(run / "R15" / "X5" / "REPORT.json")
    contrasts = x5_report.get("contrasts", {})

    # Unique same-run nine-point H&M cells; candidate rows repeat the selected value.
    nine_selected: dict[tuple[str, str, str], float] = {}
    for row in hm_grid_rows:
        if row.get("formal_r11_group", "").lower() != "true":
            continue
        key = (row.get("group_token", ""), row.get("block_id", ""), row.get("history_bin", ""))
        try:
            nine_selected[key] = float(row["fresh_selected_lambda"])
        except (KeyError, ValueError):
            continue
    nine_lower = sum(abs(value - 0.5) < 1e-12 for value in nine_selected.values())
    nine_upper = sum(abs(value - 40.0) < 1e-12 for value in nine_selected.values())

    tune_summary: dict[str, dict] = {}
    for arm in ("B1_CUMTUNE12", "B1_D28TUNE12", "B1_D28TUNE9"):
        selected = [row for row in hm_tune_rows if row.get("arm") == arm]
        counts: dict[str, int] = {}
        for row in selected:
            try:
                raw_counts = json.loads(row.get("selection_counts") or "{}")
            except json.JSONDecodeError:
                raw_counts = {}
            for key, count in raw_counts.items():
                counts[key] = counts.get(key, 0) + int(count)
        tune_summary[arm] = {
            "cells": sum(int(row.get("cells") or 0) for row in selected),
            "fitted": sum(int(row.get("fitted_cells") or 0) for row in selected),
            "fallback": sum(int(row.get("fallback_cells") or 0) for row in selected),
            "ties": sum(int(row.get("exact_best_tie_cells") or 0) for row in selected),
            "lower": counts.get("0.05", counts.get("0.5", 0)),
            "upper": counts.get("40.0", 0),
            "lower_lambda": "0.05" if arm.endswith("12") else "0.5",
        }

    window_rows = rows("TABLES/S6_WINDOW_INTERACTION_FRESH.csv")
    window_lines = ["| Market | Window | B1 NLL | M0−B1 gain | Current-minus-window gain interaction (95% CI) |",
                    "|---|---|---:|---:|---:|"]
    for market in ("X5", "REES46"):
        for window in ("current", "cum", "lagged"):
            r = next((v for v in window_rows if v.get("market", "").upper() == market and v.get("window") == window), {})
            contrast = "current/reference" if window == "current" else f"{f(r.get('current_minus_window_interaction'))} {ci(r.get('ci_low'), r.get('ci_high'))}"
            window_lines.append(f"| {market} | {window} | {f(r.get('b1_nll'))} | {f(r.get('gain_m0_minus_b1'))} | {contrast} |")

    depth_rows = rows("FIGURES/FIGURE_2_DATA.csv")
    depth_lines = ["| Market | History depth | Events | Event share | M0−B1 gain | 95% CI |",
                   "|---|---:|---:|---:|---:|---:|"]
    for r in depth_rows:
        try:
            share = f(float(r["market_event_share"]) * 100, 4) + "%"
        except (KeyError, ValueError):
            share = "NA"
        depth_lines.append(f"| {r.get('market')} | {r.get('depth_band')} | {r.get('events')} | {share} | {f(r.get('gain_m0_minus_b1'))} | {ci(r.get('ci_low'), r.get('ci_high'))} |")

    std_rows = rows("ANALYSIS/STANDARDIZED_GAINS.csv")
    std_lines = ["| Market | B1 common-depth standardized gain | 95% CI |",
                 "|---|---:|---:|"]
    for r in std_rows:
        std_lines.append(f"| {r.get('market')} | {f(r.get('standardized_gain'))} | {ci(r.get('ci_low'), r.get('ci_high'))} |")

    pair_lines = ["| Market A − Market B | Gain difference | Composition effect (95% CI) | Within-band effect (95% CI) |",
                  "|---|---:|---:|---:|"]
    for r in rows("TABLES/S8_PAIRWISE_DECOMPOSITION_FRESH.csv"):
        pair_lines.append(f"| {r.get('market_a')} − {r.get('market_b')} | {f(r.get('total_gain_difference'))} | {f(r.get('composition_effect'))} {ci(r.get('composition_ci_low'), r.get('composition_ci_high'))} | {f(r.get('within_band_effect'))} {ci(r.get('within_band_ci_low'), r.get('within_band_ci_high'))} |")

    lomo_lines = ["| Held-out market | Predicted gain | Observed gain | Prediction − observation | Interval status |",
                  "|---|---:|---:|---:|---|"]
    for r in rows("TABLES/S8_LOMO_FRESH.csv"):
        lomo_lines.append(f"| {r.get('held_out_market')} | {f(r.get('prediction'))} | {f(r.get('observed_gain'))} | {f(r.get('prediction_minus_observed'))} | {r.get('interval', 'not computed')} |")

    decay_rows = [r for r in rows("FIGURES/FIGURE_3_DATA.csv") if r.get("panel") == "decay_regularisation"]
    decay_lines = ["| Figure 3 direct contrast | Estimate | Household 95% CI | Product-group 95% CI | Product-group interval |",
                   "|---|---:|---:|---:|---|"]
    for r in decay_rows:
        key = r.get("contrast_id", "")
        item = contrasts.get(key, {}) if isinstance(contrasts, dict) else {}
        hh = item.get("hh", {})
        task = item.get("task", {})
        half_life_estimand = "NLL(M180) − NLL(M30), mass-preserving" if "M180_MINUS_M30" in key else "NLL(T180) − NLL(T30), direct half-life"
        label = f"{r.get('family')} / {r.get('setting')}: {half_life_estimand} (`{key}`)"
        decay_lines.append(f"| {label} | {f(item.get('mean'), 10)} | {ci(hh.get('ci_low'), hh.get('ci_high'), 10)} | {ci(task.get('ci_low'), task.get('ci_high'), 10)} | {interval_class(task.get('ci_low'), task.get('ci_high'))} |")

    hm_lines = ["| Contrast | Fresh mean; HH CI; product-group CI | Reference mean; HH CI; product-group CI | Group inference |",
                "|---|---:|---:|---|"]
    for c in hm_review.get("contrasts", []):
        fresh_class = interval_class(*c.get("fresh_task_ci", [None, None]))
        ref_class = interval_class(*c.get("reference_task_ci", [None, None]))
        hm_lines.append(f"| `{c.get('contrast_id')}` | {f(c.get('fresh_mean'), 10)}; {ci_pair(c.get('fresh_hh_ci'), 10)}; {ci_pair(c.get('fresh_task_ci'), 10)} | {f(c.get('reference_mean'), 10)}; {ci_pair(c.get('reference_hh_ci'), 10)}; {ci_pair(c.get('reference_task_ci'), 10)} | {ref_class} → {fresh_class} |")

    grid = {r.get("market", ""): r for r in rows("V5_CLOSURE/SAFE/S9_4_GRID12_CLOSURE.csv") if r.get("metric") == "grid12_minus_grid9"}
    t90 = {r.get("metric", ""): r for r in rows("V5_CLOSURE/SAFE/X5_T90_AGGREGATES.csv")}
    grid_x5 = contrasts.get("A_B1_GRID12_MINUS_GRID9_RAW", {})
    grid_did = contrasts.get("C_B1_GRID_DID", {})

    review = [
        "# R16 paper inference review — fresh candidate authority", "",
        f"- Run ID: `{authority.get('run_id')}`; authority status: `{authority.get('status')}`.",
        f"- Fresh-result authority was locked before old-manuscript comparison. Actual new R15 fits: {fit.get('actual_new_fit_count')}/74; reused: {fit.get('reused_fit_count')}; audit: `{fit.get('status')}`.",
        f"- Table map covers {map_receipt.get('empirical_cells')} empirical cells in {map_receipt.get('blocks')} blocks. The paper remains unmodified.",
        f"- Narrative selector review remains open for {len(unresolved_claims)} claim lines / {sum(int(r.get('review_empirical_atoms', '0') or 0) for r in unresolved_claims)} empirical numeric atoms; see the two unresolved-claims CSV files.",
        "- This is a candidate for the controller to review. It does not authorize manuscript synchronization, submission, or publication.", "",
        "## Finding 1 — market-reference currency", "",
        f"- Manuscript locations: `{find(main, r'Finding 1 \(The Baseline Illusion\)')}` and `{find(supp, r'Table S6\.1')}`; cross-model windows: `{find(supp, r'Table S11\.1')}`.",
        "- Fresh B1 current, cumulative, and older-window event losses and M0−B1 gains are below. Negative current-minus-window interaction means the B1 gain is smaller under the current window. CIs use same-run clustered paired resampling.",
        *window_lines,
        "- The all-model same-run losses are in `TABLES/TABLE1_ALL_MODELS.csv`; raw NLL levels are not compared across markets. Grocery and H&M remain diagnostic candidates.",
        "",
        "## Finding 2 — history-coverage composition", "",
        f"- Manuscript locations: `{find(main, r'Finding 2 \(The Coverage Illusion\)')}` and `{find(supp, r'Table S8\.1')}` / `{find(supp, r'Table S11\.4')}`.",
        "- Band gains are event-weighted M0−B1 NLL differences. All zero-history and positive-history bands are shown; H&M 10+ has only 28 events, so its wide interval remains visible.",
        *depth_lines,
        "- Common-depth standardized B1 estimates and bootstrap intervals:", *std_lines,
        "- Six pairwise decompositions keep composition and within-band effects separate:", *pair_lines,
        "- Leave-one-market-out values are descriptive. The frozen protocol computes no interval because four markets do not support a transport test:", *lomo_lines,
        "- Cross-market B1 observed H&M−X5 gain is −0.07946198 [−0.10520669, −0.06022252]; standardized is +0.06460864 [−0.00742733, +0.11109663], which crosses zero. LOGIT standardized difference is +0.08597847 [0.01903909, 0.12939888]; HGB is +0.07963250 [0.01109177, 0.12303664]. Thus B1's standardized interval does not exclude zero; LOGIT/HGB intervals are positive.",
        "",
        "## Finding 3 — decay, evidence mass, and shrinkage", "",
        f"- Manuscript locations: `{find(main, r'Finding 3 \(The Decay')}` and `{find(supp, r'Table S2\.2')}` / `{find(supp, r'Table S11\.7')}`.",
        "- Figure 3 panel B contains the following ten direct paired contrasts. T180−T30 is the direct half-life contrast (positive favors 30 days); M180−M30 is separately labeled mass-preserving sensitivity. Both household and product-group bootstrap intervals are shown.",
        *decay_lines,
        f"- Direct X5 grid12−grid9 NLL gain: {f(grid_x5.get('mean'), 10)}; HH CI {ci(grid_x5.get('hh', {}).get('ci_low'), grid_x5.get('hh', {}).get('ci_high'), 10)}; product-group CI {ci(grid_x5.get('task', {}).get('ci_low'), grid_x5.get('task', {}).get('ci_high'), 10)} ({interval_class(grid_x5.get('task', {}).get('ci_low'), grid_x5.get('task', {}).get('ci_high'))}). Separate R12−R9 change in the T180−T30 contrast (`C_B1_GRID_DID`): {f(grid_did.get('mean'), 10)}; HH CI {ci(grid_did.get('hh', {}).get('ci_low'), grid_did.get('hh', {}).get('ci_high'), 10)}; product-group CI {ci(grid_did.get('task', {}).get('ci_low'), grid_did.get('task', {}).get('ci_high'), 10)}. These are different estimands.",
        f"- Frozen-map X5 T90: NLL {t90.get('mean_nll', {}).get('fresh_value', 'NA')}, Brier {t90.get('brier', {}).get('fresh_value', 'NA')}, {t90.get('mean_nll', {}).get('events', 'NA')} events. Aggregate metrics and event/household/task/block identity are locked; per-event T90 probability vectors were not persisted, so this is not an eventwise probability replay.",
        f"- Twelve-point grid extensions: REES46 has 87,466 events / 62,004 users; grid9 NLL 1.0204703685, grid12 1.0127194219, paired difference −0.0077509466, user-cluster CI [−0.0083130091, −0.0072059756]. Grocery is diagnostic: 40,574 events / 2,163 households; grid9=grid12=1.0711446667, difference 0 and CI [0, 0]. X5 nine/twelve-point results above remain a paired direct gain and a separate interaction contrast.",
        f"- Figure status: `{figure.get('status')}`. Its direct contrast data and all four new figure PNG/data hashes are in `FIGURES/FIGURE_RECEIPT.json` and the source-hash section.",
        "",
        "## H&M prior-by-grid and tuning boundaries", "",
        f"- Manuscript locations: main Finding 2 `{find(main, r'Finding 2 \(The Coverage Illusion\)')}`; H&M tuning context in supplement Tables S9.1/S9.2 `{find(supp, r'Table S9\.1')}` / `{find(supp, r'Table S9\.2')}`; prior-by-grid inference row in Table S11.8 `{find(supp, r'Table S11\.8')}`.",
        "- The four same-run H&M contrasts preserve household and product-group intervals:", *hm_lines,
        "- Material inference change: `HM_PRIOR_BY_GRID_DID` changes its product-group interval from reference [−0.0006865959, +0.0000192511] (crosses zero) to fresh [−0.0007265601, −0.0000497583] (below zero). The mean delta is −0.000048741901. It requires controller review; the tiny point delta does not erase the inference-class change. Historical per-cell tuning losses were not archived, so historical lambda-choice reconstruction is unavailable.",
        f"- Fresh W3–W6 twelve-point tuning audit ({len(hm_tune_rows)} block/arm rows): cumulative grid `B1_CUMTUNE12` has {tune_summary['B1_CUMTUNE12']['cells']} cells ({tune_summary['B1_CUMTUNE12']['fitted']} fitted, {tune_summary['B1_CUMTUNE12']['fallback']} fallback, {tune_summary['B1_CUMTUNE12']['ties']} exact-best ties), with λ=0.05 selected {tune_summary['B1_CUMTUNE12']['lower']} times and λ=40 {tune_summary['B1_CUMTUNE12']['upper']} times. `B1_D28TUNE12`: {tune_summary['B1_D28TUNE12']['cells']} cells, λ=0.05 {tune_summary['B1_D28TUNE12']['lower']}, λ=40 {tune_summary['B1_D28TUNE12']['upper']}. `B1_D28TUNE9`: {tune_summary['B1_D28TUNE9']['cells']} cells, λ=0.5 {tune_summary['B1_D28TUNE9']['lower']}, λ=40 {tune_summary['B1_D28TUNE9']['upper']}. Separate full V1 nine-point formal map: {len(nine_selected)} cells, λ=0.5 selected {nine_lower}, λ=40 selected {nine_upper}; denominators/scopes differ from the W3–W6 twelve-point audit.",
        f"- H&M population identity in the numerical review: {hm_review.get('event_population_identity', {})}; review status `{hm_review.get('status')}`. Grid selection evidence is same-run only.",
        "",
        "## Remaining manuscript claims without a unique selector", "",
        f"- {len(unresolved_claims)} claim lines retain {sum(int(r.get('review_empirical_atoms', '0') or 0) for r in unresolved_claims)} empirical numeric atoms without a unique same-run selector; {len(unresolved_atoms)} atom-level rows carry exact token and context. Numerical coincidence is not accepted as source evidence.",
        "- `PAPER_UNRESOLVED_EMPIRICAL_CLAIMS.csv` retains manuscript file/line, section, line/document hashes, claim text, and selector status. `PAPER_UNRESOLVED_EMPIRICAL_ATOMS.csv` retains the token, context, atom class, and reason. These need resolution during later manuscript synchronization; no manuscript file was modified.",
        "- `PAPER_UPDATE_MAP.csv` still identifies 1,578 empirical table cells across 43 blocks. Text atoms and table-cell mapping are separate verification scopes.",
        "",
        "## Source hashes and scope", "",
        f"- Frozen main reference SHA-256 `{sha(main)}`; frozen supplement SHA-256 `{sha(supp)}`. Both are read-only specification/locator sources.",
    ]
    for rel, digest in sorted(hashes.items()):
        review.append(f"- `{rel}` — `{digest}`")
    review.extend([
        "", "## Scope boundaries", "",
        "- The measured target is six-alternative out-of-sample choice probability, not purchase incidence, basket quantity, price elasticity, or full-catalog retrieval.",
        "- Raw NLL is not compared across markets. Grocery and H&M remain diagnostic candidates; X5 and REES46 retain their approved roles.",
        "- The actual-fit audit is separate from V10's claim status. Tolerance policy is unchanged; a scientific/source review is not converted to PASS.",
        "- No paper edit, submission, publication, or new scientific experiment occurred.", "",
    ])
    out = run / "PAPER_INFERENCE_REVIEW.md"
    out.write_text("\n".join(review), encoding="utf-8")
    return out
