from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

TASK = Path(os.environ.get("R16_STAGE2_TASK_ROOT", Path.cwd()))
AUTHORITY_WORK_ROOT = Path(os.environ["R16_AUTHORITY_WORK_ROOT"])
RUN = Path(os.environ["R16_FORMAL_RUN_ROOT"])
CANDIDATE = Path(os.environ.get("R16_CANDIDATE_ROOT", AUTHORITY_WORK_ROOT / "CANDIDATE"))
OUT = Path(os.environ["R16_EVIDENCE_OUTPUT"])


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def array_sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def close(a: float, b: float, tol: float = 1e-12) -> bool:
    return bool(abs(float(a) - float(b)) <= tol)


def module_from(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load frozen bootstrap engine")
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def b4_x5() -> dict:
    root = RUN / "X5_FRESH_RAW"
    lock_path = root / "SHAREABLE_AGGREGATES_REVIEW_RIGHTS" / "FRESH_RESULT_LOCK_BEFORE_HISTORICAL_COMPARE.json"
    metrics_path = root / "SHAREABLE_AGGREGATES_REVIEW_RIGHTS" / "X5_FRESH_RAW_MODEL_METRICS.csv"
    lambdas_path = root / "SHAREABLE_AGGREGATES_REVIEW_RIGHTS" / "X5_LAMBDA_FITTED_FALLBACK_ORIGIN.csv"
    event_path = root / "PRIVATE_DO_NOT_PUBLISH" / "X5_EVENT_LOSSES_PRIVATE.npz"
    config_path = CANDIDATE / "x5_r16_config.json"
    engine_path = CANDIDATE / "r15_engine" / "V10_ENGINE" / "PROGRAMS" / "X5_H2" / "x5_science_engine_frozen.py"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    x5_config = json.loads(config_path.read_text(encoding="utf-8"))
    metrics = pd.read_csv(metrics_path)
    ldf = pd.read_csv(lambdas_path)
    with np.load(event_path, allow_pickle=False) as z:
        cur = z["nll_hgb_cur"].astype(np.float64)
        cum = z["nll_hgb_cum"].astype(np.float64)
        hh = z["hh"]
        task = z["task"]
    if not np.isfinite(cur).all() or not np.isfinite(cum).all() or len(cur) != 1_189_643:
        raise ValueError("X5 HGB event loss population or finite check failed")
    delta = cur - cum
    nll_cur = float(cur.mean()); nll_cum = float(cum.mean()); delta_mean = float(delta.mean())
    if not (close(nll_cur, lock["hgb_current_nll"]) and close(nll_cum, lock["hgb_cumulative_nll"]) and close(delta_mean, lock["current_minus_cumulative"])):
        raise ValueError("X5 HGB event losses do not reproduce locked point estimates")
    if len(np.unique(hh)) != 299_525 or len(np.unique(task)) != 200:
        raise ValueError("X5 HGB household/task counts mismatch")
    if sha(config_path) != lock["config_sha256"] or sha(engine_path) != lock["engine_sha256"]:
        raise ValueError("X5 HGB bootstrap design or frozen engine SHA mismatch")
    reps = int(x5_config["bootstrap_reps"]); seed = int(x5_config["bootstrap_seed"])
    engine = module_from(engine_path, "r16_closure_x5_frozen_bootstrap")
    boot = engine.cluster_bootstrap_mean(delta, hh, reps, seed)
    replay_ci = [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]
    if reps != 2000 or not all(close(a, b, 1e-13) for a, b in zip(replay_ci, lock["cluster_bootstrap_ci95"])):
        raise ValueError("X5 HGB locked paired cluster CI did not replay")
    if len(ldf) != 600 or not (ldf["lambda_source"].eq("FITTED_TUNE").sum() == 415 and ldf["lambda_source"].eq("FALLBACK_NO_TUNE_EVENTS").sum() == 185):
        raise ValueError("X5 lambda ledger total or fitted/fallback counts mismatch")
    fitted = ldf.loc[ldf["lambda_source"].eq("FITTED_TUNE"), "selected_lambda_new_candidate"]
    fitted = pd.to_numeric(fitted, errors="raise")
    if int(np.isclose(fitted, 0.5, rtol=0, atol=0).sum()) != 314 or int(np.isclose(fitted, 40.0, rtol=0, atol=0).sum()) != 8 or int(fitted.nunique()) != 8:
        raise ValueError("X5 fitted-lambda count diagnostics mismatch")
    overall = metrics[(metrics.scope == "overall") & (metrics.block == "ALL")]
    metric_selectors = [("HGB_CURRENT_D28", "mean_nll"), ("HGB_CURRENT_D28", "brier"),
                        ("HGB_CUM", "mean_nll"), ("HGB_CUM", "brier")]
    metric_checks = []
    for model, metric in metric_selectors:
        q = overall[(overall.model == model) & (overall.metric == metric)]
        if len(q) != 1 or int(q.iloc[0].events) != 1_189_643 or not np.isfinite(float(q.iloc[0].value)):
            raise ValueError("X5 shareable HGB metric row mismatch")
        if metric == "mean_nll":
            expected = nll_cur if model == "HGB_CURRENT_D28" else nll_cum
            if not close(float(q.iloc[0].value), expected):
                raise ValueError("X5 shareable HGB mean NLL does not replay from event losses")
        metric_checks.append({"model": model, "metric": metric, "value": float(q.iloc[0].value),
                              "events": int(q.iloc[0].events),
                              "verification": "event-loss mean replay" if metric == "mean_nll" else "same-run hash-locked aggregate row"})
    return {
        "status": "PASS_LOCKED_FRESH_HGB_AGGREGATE_AND_EVENT_MEAN_REPLAY",
        "protocol_label": lock["protocol_label"], "historical_hgb_model_replay": lock["historical_hgb_model_replay"],
        "model_refit": lock["model_refit"], "historical_415_claim_reproduced": lock["historical_415_claim_reproduced"],
        "events": int(len(cur)), "households": int(len(np.unique(hh))), "tasks": int(len(np.unique(task))),
        "hgb_current_nll": nll_cur, "hgb_cumulative_nll": nll_cum, "current_minus_cumulative": delta_mean,
        "locked_household_cluster_bootstrap_ci95": lock["cluster_bootstrap_ci95"], "replayed_household_cluster_bootstrap_ci95": replay_ci,
        "bootstrap_reps": reps, "bootstrap_seed": seed, "bootstrap_seed_source": "hash-verified same-run x5_r16_config.json",
        "new_lambda_ledger": {"cells": int(len(ldf)), "fitted_tune": 415, "fallback_no_tune_events": 185,
                              "fitted_lambda_0_5": 314, "fitted_lambda_0_5_denominator": 415,
                              "fitted_lambda_40": 8, "fitted_lambda_40_denominator": 415,
                              "distinct_fitted_lambda_values": 8},
        "metric_checks": metric_checks,
        "sources": {"lock_sha256": sha(lock_path), "metrics_sha256": sha(metrics_path),
                    "lambda_ledger_sha256": sha(lambdas_path), "event_losses_sha256": sha(event_path),
                    "config_sha256": sha(config_path), "engine_sha256": sha(engine_path),
                    "raw_sha256": lock["raw_sha256"]},
    }


def b4_rees46() -> dict:
    market = RUN / "REES46"
    meta_path = RUN / "R15" / "REES46" / "EVAL_META_PRIVATE.npz"
    pair_path = market / "PAIR_LOSSES_PRIVATE.csv.gz"
    metric_path = market / "metrics.json"
    report_path = market / "recomputed_science_report.json"
    receipt_path = market / "RECEIPT.json"
    config_path = Path(os.environ["R16_REES_CONFIG"])
    engine_path = CANDIDATE / "grid12_success" / "CODE" / "legacy" / "src" / "models" / "rees46_transport_engine_frozen.py"
    metrics = json.loads(metric_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))["result"]
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    pieces = []
    usecols = ["market", "method_id", "model_id", "event_key", "cluster_id", "task_id", "history_depth", "y",
               "b1_nll_current", "b1_nll_cum", "b1_nll_lagged", "hgb_current_nll", "hgb_cum_nll"]
    types = {"market": "category", "method_id": "category", "model_id": "category", "event_key": "int64", "cluster_id": "uint64",
             "task_id": "string", "history_depth": "int16", "y": "int8", "b1_nll_current": "float64", "b1_nll_cum": "float64",
             "b1_nll_lagged": "float64", "hgb_current_nll": "float64", "hgb_cum_nll": "float64"}
    for chunk in pd.read_csv(pair_path, compression="gzip", usecols=usecols, dtype=types, chunksize=100_000):
        s = chunk.loc[(chunk["market"].astype(str) == "REES46") & (chunk["method_id"].astype(str) == "V9_REES46_RAW") & (chunk["model_id"].astype(str) == "B1_CURRENT_D28")]
        if len(s): pieces.append(s)
    frame = pd.concat(pieces, ignore_index=True)
    with np.load(meta_path, allow_pickle=False) as z:
        meta = {k: z[k] for k in z.files}
    n = len(frame)
    if n != 87_466 or not np.array_equal(frame["event_key"].to_numpy(), np.arange(n, dtype=np.int64)):
        raise ValueError("REES46 local paired event-key sequence mismatch")
    if not np.array_equal(frame["cluster_id"].to_numpy(dtype=np.uint64), meta["hh"].astype(np.uint64)):
        raise ValueError("REES46 HGB household event-order identity mismatch")
    if not np.array_equal(frame["history_depth"].to_numpy(dtype=np.int16), meta["depth"].astype(np.int16)) or not np.array_equal(frame["y"].to_numpy(dtype=np.int8), meta["y"].astype(np.int8)):
        raise ValueError("REES46 HGB depth/label event-order identity mismatch")
    task = frame["task_id"].astype(str).to_numpy()
    task_meta = np.asarray([str(int(x)) for x in meta["task"]], dtype=str)
    pairs = pd.DataFrame({"source_category": task, "meta_task": task_meta}).drop_duplicates()
    if len(pairs) != len(set(task)) or pairs.source_category.nunique() != pairs.meta_task.nunique() or pairs.meta_task.nunique() != len(np.unique(meta["task"])):
        raise ValueError("REES46 category-to-task mapping mismatch")
    cur = frame["hgb_current_nll"].to_numpy(dtype=np.float64)
    cum = frame["hgb_cum_nll"].to_numpy(dtype=np.float64)
    if not np.isfinite(cur).all() or not np.isfinite(cum).all():
        raise ValueError("REES46 HGB event losses are not finite")
    d4 = cur - cum
    cur_mean, cum_mean, delta = float(cur.mean()), float(cum.mean()), float(d4.mean())
    hh_count = len(np.unique(meta["hh"]))
    h4 = report["H4"]
    if not (close(cur_mean, metrics["hgb_current_nll"]) and close(cum_mean, metrics["hgb_cum_nll"]) and
            close(delta, h4["hgb_current_minus_cum_nll"]) and n == int(metrics["n_eval_events"]) and hh_count == int(metrics["n_formal_users"])):
        raise ValueError("REES46 paired HGB means do not reproduce same-run metrics/report")
    if receipt.get("status") != "PASS_RAW_TO_RESULTS" or not receipt.get("frozen_science_engine_used") or receipt.get("uses_historical_results_as_input"):
        raise ValueError("REES46 same-run route receipt is not a valid frozen RAW route")
    if sha(config_path) != receipt["frozen_config_sha256"] or sha(engine_path) != receipt["frozen_engine_sha256"]:
        raise ValueError("REES46 frozen config or engine SHA mismatch")
    rees_cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
    reps = int(rees_cfg["bootstrap_reps"]); seed = int(rees_cfg["bootstrap_seed"])
    engine = module_from(engine_path, "r16_closure_rees46_frozen_bootstrap")
    d1 = frame["b1_nll_current"].to_numpy(dtype=np.float64) - frame["b1_nll_cum"].to_numpy(dtype=np.float64)
    d2 = frame["b1_nll_current"].to_numpy(dtype=np.float64) - frame["b1_nll_lagged"].to_numpy(dtype=np.float64)
    boot = engine.cluster_bootstrap_multi(np.column_stack([d1, d2, d4]), meta["hh"], reps, seed + 2)
    replay_ci = [float(np.quantile(boot[:, 2], .025)), float(np.quantile(boot[:, 2], .975))]
    if reps != 2000 or not all(close(a, b, 1e-13) for a, b in zip(replay_ci, h4["bootstrap_ci"])):
        raise ValueError("REES46 H4 paired household cluster CI did not replay")
    return {
        "status": "PASS_SAME_RUN_REPORT_AND_PAIR_LOSS_MEAN_REPLAY",
        "events": n, "households": hh_count, "categories": int(len(np.unique(meta["task"]))),
        "hgb_current_nll": cur_mean, "hgb_cumulative_nll": cum_mean, "current_minus_cumulative": delta,
        "locked_household_cluster_bootstrap_ci95": h4["bootstrap_ci"],
        "replayed_household_cluster_bootstrap_ci95": replay_ci,
        "bootstrap_reps": reps, "bootstrap_seed": seed, "bootstrap_draw_seed": seed + 2,
        "bootstrap_method": "same-run frozen engine: cluster_bootstrap_multi on paired current-minus-cumulative, current-minus-lagged and HGB current-minus-cumulative NLL; household clusters; H4 is the third column",
        "bootstrap_draw_seed": seed + 2,
        "sources": {"metrics_sha256": sha(metric_path), "science_report_sha256": sha(report_path),
                    "receipt_sha256": sha(receipt_path), "pair_losses_sha256": sha(pair_path),
                    "eval_meta_sha256": sha(meta_path), "frozen_engine_sha256": receipt["frozen_engine_sha256"],
                    "frozen_config_sha256": sha(config_path)},
    }


def b4_t90() -> dict:
    cache_path = RUN / "X5_FRESH_RAW/PRIVATE_DO_NOT_PUBLISH/X5_RAW_REBUILT_CACHE.npz"
    event_path = RUN / "X5_FRESH_RAW/PRIVATE_DO_NOT_PUBLISH/X5_EVENT_LOSSES_PRIVATE.npz"
    meta_path = RUN / "R15" / "X5" / "EVAL_META_PRIVATE.npz"
    aggregate_path = RUN / "V5_CLOSURE/SAFE/X5_T90_AGGREGATES.csv"
    candidate_closure = CANDIDATE / "v5_closure.py"
    aggregate = pd.read_csv(aggregate_path)
    ag = aggregate.loc[(aggregate.market == "X5") & (aggregate.model_id == "B1_CURRENT_D28_T90_FIXED")]
    if len(ag) != 2 or set(ag.metric) != {"mean_nll", "brier"}:
        raise ValueError("T90 locked aggregate rows missing")
    with np.load(cache_path, allow_pickle=False) as z:
        cache = {k: z[k] for k in z.files}
    with np.load(meta_path, allow_pickle=False) as z:
        meta = {k: z[k] for k in z.files}
    with np.load(event_path, allow_pickle=False) as z:
        loss = {k: z[k] for k in z.files}
    week = cache["week"].astype(np.int16)
    m = (week >= 11) & (week <= 16)
    wk_counts = {str(int(w)): int((week == w).sum()) for w in range(11, 17)}
    week_order = [cache[k][m] for k in ("hh", "task", "y", "t")]
    meta_order = [meta[k] for k in ("hh", "task", "y", "t")]
    checks = {k: bool(np.array_equal(a, b)) for k, a, b in zip(("household", "task", "label", "timestamp"), week_order, meta_order)}
    if int(m.sum()) != 1_189_643 or len(meta["key"]) != 1_189_643 or not all(checks.values()):
        raise ValueError("X5 T90 actual week population does not align exactly to R15 EVAL_META")
    blocks = np.select([meta["timeblock"] <= 12, meta["timeblock"] <= 14], [0, 1], default=2).astype(np.int8)
    loss_checks = {"household": np.array_equal(loss["hh"], meta["hh"]),
                   "task": np.array_equal(loss["task"], meta["task"]),
                   "block": np.array_equal(loss["block"], blocks)}
    if not all(loss_checks.values()):
        raise ValueError("X5 event-loss identity does not align to EVAL_META population")
    actual_hh = int(len(np.unique(meta["hh"])))
    actual_tasks = int(len(np.unique(meta["task"])))
    if actual_hh != 299_525 or actual_tasks != 200:
        raise ValueError("X5 T90 population household/task counts mismatch")
    rows = {str(r.metric): {"value": float(r.fresh_value), "events": int(r.events), "status": str(r.status)} for r in ag.itertuples()}
    if any(v["events"] != 1_189_643 or v["status"] != "PASS" for v in rows.values()):
        raise ValueError("T90 locked aggregate denominator or status mismatch")
    key_fp = array_sha(np.asarray(meta["key"], dtype="<i8"))
    tuple_fp = array_sha(np.column_stack([cache["hh"][m].astype("<u8"), cache["task"][m].astype("<i2"), cache["y"][m].astype("i1"), cache["t"][m].astype("<i8")]))
    event_loss_fp = array_sha(np.column_stack([loss["hh"].astype("<u8"), loss["task"].astype("<i2"), loss["block"].astype("i1")]))
    code = candidate_closure.read_text(encoding="utf-8")
    return {
        "status": "PASS_WEEK_IDENTITY_AGGREGATE_ONLY", "eventwise_probability_replay": False,
        "aggregate_only_limitation": "the locked T90 NLL/Brier are verified by source locks and exact denominator/population identity; per-event T90 probability vectors were not persisted",
        "cache_window_candidate_events_11_28": int(((week >= 11) & (week <= 28)).sum()),
        "actual_score_population": {"first_week": 11, "last_week": 16, "events": int(m.sum()), "households": actual_hh, "tasks": actual_tasks,
                                    "week_counts": wk_counts, "identity_with_eval_meta": checks,
                                    "identity_with_event_losses": loss_checks,
                                    "r15_key_fingerprint_sha256": key_fp, "cache_event_tuple_fingerprint_sha256": tuple_fp,
                                    "event_loss_identity_fingerprint_sha256": event_loss_fp},
        "locked_t90_aggregates": rows,
        "interpretation": "the audit text says EVAL weeks 11–28, but the locked scored population is exactly formal R15 weeks 11–16; the wider string is not evidence that extra weeks were scored",
        "code_fragments": {"same_timestamp_batch_update_order_present": "state.update_batch(batch);i=j" in code,
                           "week_11_16_filter_present": "not 11<=week<=16" in code,
                           "week_11_28_audit_fragment_present": "not (11<=w<=28)" in code},
        "sources": {"raw_cache_sha256": sha(cache_path), "eval_meta_sha256": sha(meta_path),
                    "event_losses_sha256": sha(event_path), "t90_aggregate_sha256": sha(aggregate_path),
                    "closure_code_sha256": sha(candidate_closure)},
    }


def main() -> None:
    tick = time.perf_counter()
    x5 = b4_x5(); rees = b4_rees46(); t90 = b4_t90()
    elapsed = round(time.perf_counter() - tick, 3)
    overall = "PASS" if t90["status"] == "PASS_WEEK_IDENTITY_AGGREGATE_ONLY" and x5["status"].startswith("PASS") and rees["status"].startswith("PASS") else "REVIEW"
    (OUT / "B4_X5_HGB_LEDGER.json").write_text(json.dumps(x5, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    (OUT / "B4_H4_PAIRED_CI.json").write_text(json.dumps({"status": overall, "X5": x5, "REES46": rees}, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    (OUT / "B4_T90_WEEK_IDENTITY.json").write_text(json.dumps(t90, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    (OUT / "B4_TASK_TIMING.json").write_text(json.dumps({"stage": "B4_HGB_LEDGER_H4_T90_POSTPROCESSING", "wall_seconds": elapsed}, indent=2) + "\n", encoding="utf-8")
    source_metrics = RUN / "X5_FRESH_RAW" / "SHAREABLE_AGGREGATES_REVIEW_RIGHTS" / "X5_FRESH_RAW_MODEL_METRICS.csv"
    pd.read_csv(source_metrics).to_csv(OUT / "X5_FRESH_RAW_MODEL_METRICS.csv", index=False, encoding="utf-8-sig")
    rows = []
    for item in x5["metric_checks"]:
        rows.append({"market": "X5", "metric": item["model"] + "_" + item["metric"], "value": item["value"], "events": item["events"]})
    for m, p in (("X5", x5), ("REES46", rees)):
        rows.append({"market": m, "metric": "H4_current_minus_cumulative", "value": p["current_minus_cumulative"], "events": p["events"]})
    for metric, value in (("HGB_CURRENT_mean_nll", rees["hgb_current_nll"]), ("HGB_CUM_mean_nll", rees["hgb_cumulative_nll"])):
        rows.append({"market": "REES46", "metric": metric, "value": value, "events": rees["events"]})
    for metric, item in t90["locked_t90_aggregates"].items():
        rows.append({"market": "X5", "metric": "T90_" + metric, "value": item["value"], "events": item["events"]})
    pd.DataFrame(rows).to_csv(OUT / "B4_FRESH_HGB_T90_METRICS.csv", index=False, encoding="utf-8-sig")
    ci_rows = []
    for market_name, result in (("X5", x5), ("REES46", rees)):
        ci = result["replayed_household_cluster_bootstrap_ci95"]
        ci_rows.append({"market": market_name, "contrast": "HGB_CURRENT_MINUS_CUMULATIVE_NLL",
                        "estimate": result["current_minus_cumulative"], "ci95_low": ci[0], "ci95_high": ci[1],
                        "events": result["events"], "household_clusters": result["households"],
                        "bootstrap_reps": result["bootstrap_reps"], "seed": result["bootstrap_seed"],
                        "draw_seed": result.get("bootstrap_draw_seed", result["bootstrap_seed"]),
                        "method": "paired event loss; household cluster bootstrap using original frozen engine"})
    pd.DataFrame(ci_rows).to_csv(OUT / "B4_H4_PAIRED_CI.csv", index=False, encoding="utf-8-sig")
    print(json.dumps({"status": overall, "x5_status": x5["status"], "rees46_status": rees["status"], "t90_status": t90["status"],
                      "lambda_ledger": x5["new_lambda_ledger"], "t90_weeks": t90["actual_score_population"]["week_counts"],
                      "t90_event_count": t90["actual_score_population"]["events"]}, indent=2))


if __name__ == "__main__":
    main()
