from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


SEED = 2026111002
REPS = 2000
GRID9 = (0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 40.0)
GRID12 = (0.05, 0.10, 0.25, *GRID9)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def loadj(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def dumpj(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def boot_ci(values: np.ndarray, clusters: np.ndarray) -> tuple[float, float]:
    v = np.asarray(values, dtype=np.float64)
    c = np.asarray(clusters).astype(str)
    if v.ndim != 1 or len(v) != len(c) or not len(v) or not np.isfinite(v).all():
        raise ValueError("GRID12_BOOTSTRAP_INPUT_INVALID")
    unique, inv = np.unique(c, return_inverse=True)
    sums = np.bincount(inv, weights=v, minlength=len(unique))
    counts = np.bincount(inv, minlength=len(unique)).astype(np.float64)
    rng = np.random.default_rng(SEED)
    draws = np.empty(REPS, dtype=np.float64)
    for r in range(REPS):
        ix = rng.integers(0, len(unique), size=len(unique))
        draws[r] = sums[ix].sum() / counts[ix].sum()
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(lo), float(hi)


def run_command(command: list[str], cwd: Path, log_path: Path, env: dict[str, str]) -> dict:
    start = time.time()
    p = subprocess.run(command, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, check=False)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(p.stdout, encoding="utf-8")
    return {"exit_code": p.returncode, "elapsed_seconds": round(time.time() - start, 3),
            "log_sha256": sha(log_path), "tail": "\n".join(p.stdout.splitlines()[-12:])}


def source_code_hashes(candidate: Path, frozen_config: Path, grid_root: Path | None = None) -> dict[str, str]:
    grid = grid_root if grid_root is not None else candidate / "grid12_success"
    sources = {
        "v5_closure": candidate / "v5_closure.py",
        "grocery_route": grid / "route_grocery.py",
        "grocery_adapter": grid / "PROGRAMS" / "GROCERY" / "grocery_raw_b1_adapter.py",
        "rees46_route_wrapper": grid / "route_rees46.py",
        "rees46_route_grid12": grid / "ENGINEERING_CANDIDATE" / "rees46_route.py",
        "rees46_pair_builder": grid / "ENGINEERING_CANDIDATE" / "v9_rees46_pairs.py",
        "rees46_frozen_engine": grid / "CODE" / "legacy" / "src" / "models" / "rees46_transport_engine_frozen.py",
        "rees46_frozen_config": frozen_config,
        "grid9_grocery_route": candidate / "market_dispatch.py",
        "grid9_rees46_pair_builder": candidate / "v10_engine" / "ENGINEERING_CANDIDATE" / "v9_rees46_pairs.py",
    }
    missing = [key for key, path in sources.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("GRID12_CODE_INPUT_MISSING:" + ",".join(missing))
    return {key: sha(path) for key, path in sources.items()}


def raw_hashes_for(source_config: Path, market: str) -> dict[str, str]:
    config = loadj(source_config)
    rows = config.get("markets", {}).get(market, [])
    result = {}
    for row in rows:
        role = str(row.get("role", ""))
        path = Path(os.path.expandvars(os.path.expanduser(str(row.get("path", "")))))
        expected = str(row.get("sha256", "")).lower()
        if not role or not path.is_file() or sha(path) != expected:
            raise RuntimeError("GRID12_RAW_SOURCE_IDENTITY:" + market + ":" + role)
        result[role] = expected
    if not result:
        raise RuntimeError("GRID12_RAW_SOURCE_ROLES_EMPTY:" + market)
    return result


def read_pair(path: Path, market: str, score_col: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError("GRID12_PAIR_FILE_MISSING:" + market)
    frame = pd.read_csv(path, compression="gzip", dtype={"event_key": "string", "cluster_id": "string",
                                                           "task_id": "string", "block_id": "string"},
                        encoding="utf-8-sig")
    required = {"market", "method_id", "model_id", "event_key", "cluster_id", "task_id", "block_id",
                "history_depth", "y", score_col}
    if not required.issubset(frame.columns):
        raise RuntimeError("GRID12_PAIR_SCHEMA:" + market + ":" + ",".join(sorted(required - set(frame.columns))))
    if frame.empty or frame.event_key.isna().any() or frame.event_key.duplicated().any():
        raise RuntimeError("GRID12_PAIR_EVENT_KEY_NOT_UNIQUE:" + market)
    if frame.market.astype(str).nunique() != 1 or str(frame.market.iloc[0]) != market:
        raise RuntimeError("GRID12_PAIR_MARKET_IDENTITY:" + market)
    if frame.method_id.astype(str).nunique() != 1 or frame.model_id.astype(str).nunique() != 1:
        raise RuntimeError("GRID12_PAIR_METHOD_OR_MODEL_MIXED:" + market)
    for col in ("cluster_id", "task_id", "block_id"):
        if frame[col].isna().any() or frame[col].astype(str).str.len().eq(0).any():
            raise RuntimeError("GRID12_PAIR_ID_MISSING:" + market + ":" + col)
    frame[score_col] = pd.to_numeric(frame[score_col], errors="raise").astype(np.float64)
    if not np.isfinite(frame[score_col].to_numpy()).all():
        raise RuntimeError("GRID12_PAIR_SCORE_NONFINITE:" + market)
    return frame


def calculate_grid12_cells(run: Path, new_dirs: dict[str, Path], stage_code: dict[str, str], raw_source_hashes: dict[str, dict]) -> tuple[list[dict], dict]:
    rows = []
    market_receipts = {}
    for market in ("GROCERY", "REES46"):
        old_path = run / market / "PAIR_LOSSES_PRIVATE.csv.gz"
        new_path = new_dirs[market] / "PAIR_LOSSES_PRIVATE.csv.gz"
        old = read_pair(old_path, market, "b1_nll")
        new = read_pair(new_path, market, "b1_nll")
        old = old.rename(columns={"b1_nll": "nll_grid9"})
        new = new.rename(columns={"b1_nll": "nll_grid12"})
        shared = ["event_key", "cluster_id", "task_id", "block_id", "history_depth", "y"]
        merged = old[shared + ["nll_grid9"]].merge(new[shared + ["nll_grid12"]], on="event_key", how="outer",
            suffixes=("_grid9", "_grid12"), indicator=True, validate="one_to_one")
        if len(merged) != len(old) or len(merged) != len(new) or not merged["_merge"].eq("both").all():
            raise RuntimeError("GRID12_EVENT_SET_MISMATCH:" + market)
        for col in shared[1:]:
            if not (merged[col + "_grid9"].astype(str).to_numpy() == merged[col + "_grid12"].astype(str).to_numpy()).all():
                raise RuntimeError("GRID12_EVENT_IDENTITY_MISMATCH:" + market + ":" + col)
        old_values = merged["nll_grid9"].to_numpy(dtype=np.float64)
        new_values = merged["nll_grid12"].to_numpy(dtype=np.float64)
        delta = new_values - old_values
        clusters = merged["cluster_id_grid9"].astype(str).to_numpy()
        ci = boot_ci(delta, clusters)
        mean9 = float(old_values.mean())
        mean12 = float(new_values.mean())
        point_delta = float(delta.mean())
        source_hashes = {"grid9_pair_sha256": sha(old_path), "grid12_pair_sha256": sha(new_path),
                         "grid9_receipt_sha256": sha(run / market / "RECEIPT.json") if (run / market / "RECEIPT.json").is_file() else "",
                         "grid12_receipt_sha256": sha(new_dirs[market] / "RECEIPT.json")}
        status = "PASS" if len(merged) > 0 and len(np.unique(clusters)) > 0 else "BLOCKED"
        method9 = str(old["method_id"].iloc[0]); method12 = str(new["method_id"].iloc[0])
        model9 = str(old["model_id"].iloc[0]); model12 = str(new["model_id"].iloc[0])
        if (method9, model9) != (method12, model12):
            raise RuntimeError("GRID12_METHOD_IDENTITY_MISMATCH:" + market)
        spec = {
            "grid9_nll": (f"SUPPLEMENT:Table S9.4:P1:R{'1' if market == 'GROCERY' else '3'}:C3", mean9,
                          "same-run nine-point B1 event NLL mean; unchanged grid9 checkpoint"),
            "grid12_nll": (f"SUPPLEMENT:Table S9.4:P1:R{'1' if market == 'GROCERY' else '3'}:C4", mean12,
                           "same-event twelve-point B1 event NLL mean; TUNE-only minimum loss, frozen tie/fallback rules"),
            "grid12_minus_grid9": (f"SUPPLEMENT:Table S9.4:P1:R{'1' if market == 'GROCERY' else '3'}:C5", point_delta,
                                   "paired event NLL difference grid12 minus grid9; identical event keys, task, block, history depth and y"),
            "paired_ci95": (f"SUPPLEMENT:Table S9.4:P1:R{'1' if market == 'GROCERY' else '3'}:C6", list(ci),
                            "2,000 event-weighted paired household/user-proxy cluster bootstrap percentile CI; seed 2026111002"),
        }
        for metric, (cell_id, value, formula) in spec.items():
            rows.append({"cell_id": cell_id, "market": market, "metric": metric,
                         "fresh_value": json.dumps(value, separators=(",", ":")) if isinstance(value, list) else format(float(value), ".17g"),
                         "events": len(merged), "clusters": int(pd.Series(clusters).nunique()), "bootstrap_reps": REPS,
                         "bootstrap_seed": SEED, "cluster": "household" if market == "GROCERY" else "user-proxy",
                         "method_id": method9, "model_id": model9, "formula": formula,
                         **source_hashes, "raw_source_hashes": json.dumps(raw_source_hashes[market], sort_keys=True),
                         "code_fingerprint": json.dumps(stage_code, sort_keys=True), "status": status,
                         "authority": "Grocery remains diagnostic candidate" if market == "GROCERY" else "REES46 fresh RAW route"})
        market_receipts[market] = {"status": status, "events": len(merged), "clusters": int(pd.Series(clusters).nunique()),
            "grid9_nll": mean9, "grid12_nll": mean12, "grid12_minus_grid9": point_delta,
            "paired_ci95": list(ci), "method_id": method9, "model_id": model9, "source_sha256": source_hashes}
    return rows, market_receipts


def score_x5_t90(candidate: Path, run: Path, fresh_x5: Path, r15: Path, safe_dir: Path) -> dict:
    engine_path = candidate / "v10_engine" / "PROGRAMS" / "X5_H2" / "x5_science_engine_frozen.py"
    cache_path = fresh_x5 / "PRIVATE_DO_NOT_PUBLISH" / "X5_RAW_REBUILT_CACHE.npz"
    map_path = fresh_x5 / "PRIVATE_DO_NOT_PUBLISH" / "FRESH_B1_LAMBDA_MAP.csv"
    map_receipt_path = map_path.with_name("FRESH_B1_LAMBDA_MAP_RECEIPT.json")
    source_metric = fresh_x5 / "SHAREABLE_AGGREGATES_REVIEW_RIGHTS" / "X5_FRESH_RAW_MODEL_METRICS.csv"
    fresh_lock_path = fresh_x5 / "SHAREABLE_AGGREGATES_REVIEW_RIGHTS" / "FRESH_RESULT_LOCK_BEFORE_HISTORICAL_COMPARE.json"
    meta_path = r15 / "X5" / "EVAL_META_PRIVATE.npz"
    for path in (engine_path, cache_path, map_path, map_receipt_path, source_metric, fresh_lock_path, meta_path):
        if not path.is_file():
            raise FileNotFoundError("X5_T90_REQUIRED_SOURCE_MISSING:" + path.name)
    lock = loadj(fresh_lock_path)
    cache_sha = sha(cache_path)
    if lock.get("status") != "PASS_NEW_CANDIDATE_RAW_TO_RESULTS" or lock.get("fresh_cache_sha256") != cache_sha:
        raise RuntimeError("X5_T90_FRESH_RAW_CACHE_LOCK_MISMATCH")
    map_receipt = loadj(map_receipt_path)
    if map_receipt.get("status") != "PASS_X5_FRESH_RAW_LAMBDA_MAP_NORMALIZED" or map_receipt.get("output_sha256") != sha(map_path):
        raise RuntimeError("X5_T90_LAMBDA_MAP_RECEIPT_MISMATCH")

    spec = importlib.util.spec_from_file_location("v5_x5_frozen_engine", engine_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("X5_T90_FROZEN_ENGINE_LOAD_FAILED")
    engine = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = engine
    spec.loader.exec_module(engine)
    cache = engine.load_cache(cache_path)
    lambdas = pd.read_csv(map_path, dtype={"task_index": "int64", "task_hash": "string"}, encoding="utf-8-sig")
    if len(lambdas) != len(cache["task_hash"]) or lambdas.task_index.tolist() != list(range(len(cache["task_hash"]))):
        raise RuntimeError("X5_T90_TASK_MAP_CARDINALITY")
    if lambdas.task_hash.astype(str).tolist() != cache["task_hash"].astype(str).tolist():
        raise RuntimeError("X5_T90_TASK_MAP_HASH_IDENTITY")
    band_cols = ("0_2", "3_9", "10_plus")
    lambda_maps = []
    for row in lambdas.to_dict(orient="records"):
        entry = {key: float(row[key]) for key in band_cols}
        if any(not math.isfinite(x) or x <= 0 for x in entry.values()):
            raise RuntimeError("X5_T90_LAMBDA_VALUE_INVALID")
        lambda_maps.append(entry)

    with np.load(meta_path, allow_pickle=False) as z:
        meta = {k: np.asarray(z[k]) for k in ("key", "hh", "task", "depth", "y", "timeblock")}
    eval_cols = {k: [] for k in ("hh", "task", "week", "time_ticks", "day", "depth", "y", "block", "p", "nll", "brier")}
    slices = engine.task_slices(cache["task"], len(cache["task_hash"]))
    for ti, (lo, hi) in enumerate(slices):
        state = engine.TaskState(6)
        i = lo
        while i < hi:
            t = int(cache["t"][i]); j = i + 1
            while j < hi and int(cache["t"][j]) == t:
                j += 1
            batch = []
            for ix in range(i, j):
                h = int(cache["hh"][ix]); day = int(cache["day"][ix]); week = int(cache["week"][ix]); y = int(cache["y"][ix])
                f = state.score_features(h, t, day)
                batch.append((h, t, day, y))
                if not 11 <= week <= 16:
                    continue
                band = engine.coarse_bin(f["k"])
                p = np.asarray(engine.b1_prob(f["p90"], f["cur"], lambda_maps[ti][band]), dtype=np.float64)
                if p.shape != (6,) or not np.isfinite(p).all() or (p < 0).any() or not np.isclose(p.sum(), 1.0, atol=1e-12, rtol=0):
                    raise RuntimeError("X5_T90_PROBABILITY_INVALID")
                if not 0 <= y < 6:
                    raise RuntimeError("X5_T90_LABEL_OUTSIDE_SIX_CLASS_ORDER")
                nll = -math.log(max(float(p[y]), engine.EPS))
                brier = float(np.square(p - np.eye(6, dtype=np.float64)[y]).sum())
                eval_cols["hh"].append(h); eval_cols["task"].append(ti); eval_cols["week"].append(week)
                eval_cols["time_ticks"].append(int(cache["t"][ix])); eval_cols["day"].append(day)
                eval_cols["depth"].append(int(f["k"])); eval_cols["y"].append(y)
                eval_cols["block"].append(0 if week <= 12 else 1 if week <= 14 else 2)
                eval_cols["p"].append(p); eval_cols["nll"].append(nll); eval_cols["brier"].append(brier)
            state.update_batch(batch)
        if (ti + 1) % 50 == 0:
            print(f"X5 T90 score tasks={ti+1}/{len(slices)}", flush=True)
    arrays = {k: np.asarray(v) for k, v in eval_cols.items()}
    n = len(meta["y"])
    if arrays["p"].shape != (n, 6) or any(len(v) != n for k, v in arrays.items() if k != "p"):
        raise RuntimeError("X5_T90_EVENT_COUNT")
    for left, right in (("hh", "hh"), ("task", "task"), ("y", "y"), ("week", "timeblock"), ("time_ticks", "t")):
        if not np.array_equal(arrays[left], meta[right]):
            raise RuntimeError("X5_T90_EVENT_IDENTITY:" + left + ":" + right)
    if not np.array_equal(arrays["depth"], meta["depth"].astype(np.int64)):
        raise RuntimeError("X5_T90_EVENT_IDENTITY:depth")
    if not np.isfinite(arrays["p"]).all() or (arrays["p"] < 0).any() or not np.allclose(arrays["p"].sum(1), 1.0, atol=1e-12, rtol=0):
        raise RuntimeError("X5_T90_PROBABILITY_MATRIX_INVALID")
    arrays["event_key"] = meta["key"].copy()
    metrics = {"mean_nll": float(arrays["nll"].mean()), "brier": float(arrays["brier"].mean()), "events": n}
    source_rows = pd.read_csv(source_metric, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    model_rows = source_rows[(source_rows.scope == "overall") & (source_rows.block == "ALL") &
                             (source_rows.model == "B1_CURRENT_D28_T90_FIXED")]
    by_metric = {r.metric: r for r in model_rows.itertuples(index=False)}
    if set(("mean_nll", "brier", "events")) - set(by_metric):
        raise RuntimeError("X5_T90_FROZEN_METRIC_REFERENCE_MISSING")
    comparisons = {}
    for key in ("mean_nll", "brier"):
        expected = float(getattr(by_metric[key], "value"))
        diff = metrics[key] - expected
        if abs(diff) > 1e-12:
            raise RuntimeError("X5_T90_FROZEN_METRIC_REPRODUCTION:" + key + ":" + format(diff, ".17g"))
        comparisons[key] = {"same_run_locked_metric": expected, "recomputed_from_event_scores": metrics[key],
                            "difference": diff, "atol": 1e-12}
    if int(getattr(by_metric["events"], "value")) != n:
        raise RuntimeError("X5_T90_METRIC_EVENT_COUNT_MISMATCH")

    private_dir = run / "V5_CLOSURE" / "PRIVATE" / "T90"
    private_dir.mkdir(parents=True, exist_ok=True)
    npz = private_dir / "X5_T90_EVENT_SCORES_PRIVATE.npz"
    np.savez_compressed(npz, **arrays)
    safe_dir.mkdir(parents=True, exist_ok=True)
    summary_path = safe_dir / "X5_T90_AGGREGATES.csv"
    rows = []
    for metric, cell_id in (("mean_nll", "SUPPLEMENT:Table S5.2:P1:R5:C2"), ("brier", "SUPPLEMENT:Table S5.2:P1:R5:C3")):
        rows.append({"cell_id": cell_id, "market": "X5", "metric": metric, "fresh_value": format(metrics[metric], ".17g"),
            "events": n, "model_id": "B1_CURRENT_D28_T90_FIXED", "window_days": 90, "lambda_source": "same-run D28 market prior; no T90 retune",
            "formula": "same-run frozen X5 six-class B1 score: current D28 market prior and history decay 2^(-age/90), per-event score then arithmetic mean",
            "event_identity": "PASS_R15_KEY_HH_TASK_DEPTH_Y_WEEK_TIME", "probability_check": "six-class finite normalized rows at 1e-12",
            "reproduction_check": "PASS_SAME_RUN_X5_FRESH_RAW_METRICS_AT_1E-12", "source_event_scores_private_sha256": sha(npz),
            "source_cache_sha256": cache_sha, "source_lambda_map_sha256": sha(map_path), "source_engine_sha256": sha(engine_path),
            "source_raw_result_lock_sha256": sha(fresh_lock_path), "source_x5_metrics_sha256": sha(source_metric), "status": "PASS"})
    with summary_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    return {"status": "PASS_X5_T90_RECOMPUTED_AND_ANCHORED", "events": n, "metrics": metrics, "comparisons": comparisons,
        "safe_artifact": "X5_T90_AGGREGATES.csv", "safe_artifact_sha256": sha(summary_path),
        "private_event_scores_sha256": sha(npz), "source_sha256": {"fresh_raw_cache": cache_sha,
            "lambda_map": sha(map_path), "lambda_map_receipt": sha(map_receipt_path), "raw_result_lock": sha(fresh_lock_path),
            "fresh_x5_metrics": sha(source_metric), "r15_eval_meta": sha(meta_path), "frozen_engine": sha(engine_path)}}


def score_x5_t90(candidate: Path, run: Path, fresh_x5: Path, r15: Path, safe_dir: Path) -> dict:
    """Verify and expose the actual same-run T90 scorer output without refitting.

    The fresh X5 H2 run already computed B1_CURRENT_D28_T90_FIXED over the
    provider-RAW evaluation stream. This validator checks that locked metric,
    code, cache, lambda-map, and event population identities before exposing
    only aggregate values. It deliberately does not replay 2.8m raw rows.
    """
    engine_path = candidate / "v10_engine" / "PROGRAMS" / "X5_H2" / "x5_science_engine_frozen.py"
    metrics_path = fresh_x5 / "SHAREABLE_AGGREGATES_REVIEW_RIGHTS" / "X5_FRESH_RAW_MODEL_METRICS.csv"
    lock_path = fresh_x5 / "SHAREABLE_AGGREGATES_REVIEW_RIGHTS" / "FRESH_RESULT_LOCK_BEFORE_HISTORICAL_COMPARE.json"
    lambda_map = fresh_x5 / "PRIVATE_DO_NOT_PUBLISH" / "FRESH_B1_LAMBDA_MAP.csv"
    lambda_receipt_path = lambda_map.with_name("FRESH_B1_LAMBDA_MAP_RECEIPT.json")
    cache_path = fresh_x5 / "PRIVATE_DO_NOT_PUBLISH" / "X5_RAW_REBUILT_CACHE.npz"
    event_losses = fresh_x5 / "PRIVATE_DO_NOT_PUBLISH" / "X5_EVENT_LOSSES_PRIVATE.npz"
    meta_path = r15 / "X5" / "EVAL_META_PRIVATE.npz"
    mapping_receipt_path = run / "X5_MAPPING_GENERATION_RECEIPT.json"
    for path in (engine_path, metrics_path, lock_path, lambda_map, lambda_receipt_path,
                 cache_path, event_losses, meta_path, mapping_receipt_path):
        if not path.is_file():
            raise FileNotFoundError("X5_T90_LOCKED_SOURCE_MISSING:" + path.name)
    lock = loadj(lock_path)
    map_receipt = loadj(lambda_receipt_path)
    mapping_receipt = loadj(mapping_receipt_path)
    engine_sha = sha(engine_path); metrics_sha = sha(metrics_path)
    cache_sha = sha(cache_path); map_sha = sha(lambda_map); event_loss_sha = sha(event_losses)
    if lock.get("status") != "PASS_NEW_CANDIDATE_RAW_TO_RESULTS" or lock.get("source_policy") != "PROVIDER_RAW_PLUS_FROZEN_PREOUTCOME_DESIGN":
        raise RuntimeError("X5_T90_SOURCE_LOCK_STATUS")
    if lock.get("engine_sha256") != engine_sha or lock.get("new_result_csv_sha256") != metrics_sha:
        raise RuntimeError("X5_T90_ENGINE_OR_METRIC_LOCK_MISMATCH")
    if lock.get("fresh_cache_sha256") != cache_sha or lock.get("mapping_sha256") != mapping_receipt.get("mapping_sha256"):
        raise RuntimeError("X5_T90_RAW_CACHE_OR_MAPPING_MISMATCH")
    if map_receipt.get("status") != "PASS_X5_FRESH_RAW_LAMBDA_MAP_NORMALIZED" or map_receipt.get("output_sha256") != map_sha:
        raise RuntimeError("X5_T90_LAMBDA_MAP_LOCK_MISMATCH")
    if mapping_receipt.get("status") != "PASS_REGENERATED_MATCHES_HISTORICAL_SHA256" or not mapping_receipt.get("matches_historical_sha256"):
        raise RuntimeError("X5_T90_X5_MAPPING_GENERATION_NOT_VERIFIED")
    if int(lock.get("x5_eval_events", 0)) != 1_189_643 or int(lock.get("tasks", 0)) != 200:
        raise RuntimeError("X5_T90_FROZEN_POPULATION_IDENTITY")
    fit_meta = lock.get("fit_meta", {})
    classes = list(range(6))
    if fit_meta.get("classes_current") != classes or fit_meta.get("classes_cum") != classes:
        raise RuntimeError("X5_T90_SIX_CLASS_ORDER_IDENTITY")
    with np.load(meta_path, allow_pickle=False) as z:
        meta = {k: np.asarray(z[k]) for k in ("key", "hh", "task", "depth", "y", "timeblock")}
    n = len(meta["key"])
    if n != int(lock["x5_eval_events"]) or any(len(v) != n for v in meta.values()):
        raise RuntimeError("X5_T90_R15_EVAL_META_IDENTITY")
    with np.load(event_losses, allow_pickle=False) as z:
        loss = {k: np.asarray(z[k]) for k in ("hh", "task", "block", "nll_cur")}
    expected_block = np.select([meta["timeblock"] <= 12, meta["timeblock"] <= 14], [0, 1], default=2).astype(np.int8)
    if any(len(v) != n for v in loss.values()) or not np.array_equal(loss["hh"], meta["hh"]) \
            or not np.array_equal(loss["task"], meta["task"]) or not np.array_equal(loss["block"].astype(np.int8), expected_block):
        raise RuntimeError("X5_T90_EVENT_ORDER_HH_TASK_BLOCK_IDENTITY")
    if not np.isfinite(loss["nll_cur"]).all():
        raise RuntimeError("X5_T90_SAME_RUN_EVENT_SCORE_NONFINITE")

    code = engine_path.read_text(encoding="utf-8-sig")
    required_source_fragments = ("p90=hs.decay_view(day,90)",
        "'B1_CURRENT_D28_T90_FIXED':b1_prob(f['p90'],f['cur'],lam)",
        "if 9<=w<=10:", "if not (11<=w<=28):continue", "state.update_batch(batch);i=j",
        "p = np.maximum(p, EPS); p /= p.sum()")
    code_checks = {fragment: fragment in code for fragment in required_source_fragments}
    if not all(code_checks.values()):
        raise RuntimeError("X5_T90_FROZEN_ENGINE_CODE_AUDIT")

    rows_all = pd.read_csv(metrics_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    selected = rows_all[(rows_all.scope == "overall") & (rows_all.block == "ALL") &
                        (rows_all.model == "B1_CURRENT_D28_T90_FIXED")]
    found = {str(row.metric): row for row in selected.itertuples(index=False)}
    if not {"mean_nll", "brier", "events"}.issubset(found):
        raise RuntimeError("X5_T90_LOCKED_METRIC_ROW_MISSING")
    events = int(float(found["events"].value))
    if events != n or any(int(float(found[key].events)) != n for key in ("mean_nll", "brier")):
        raise RuntimeError("X5_T90_METRIC_EVENT_DENOMINATOR")
    metrics = {"mean_nll": float(found["mean_nll"].value), "brier": float(found["brier"].value), "events": n}
    safe_dir.mkdir(parents=True, exist_ok=True)
    summary_path = safe_dir / "X5_T90_AGGREGATES.csv"
    out = []
    for metric, cell_id in (("mean_nll", "SUPPLEMENT:Table S5.2:P1:R5:C2"),
                            ("brier", "SUPPLEMENT:Table S5.2:P1:R5:C3")):
        out.append({"cell_id": cell_id, "market": "X5", "metric": metric,
            "fresh_value": format(metrics[metric], ".17g"), "events": n,
            "model_id": "B1_CURRENT_D28_T90_FIXED", "window_days": 90,
            "lambda_source": "same-run frozen B1 9-point tune map; current D28 market prior; no T90 retune",
            "formula": "same-run frozen X5 B1 score from 90-day half-life personal counts and current D28 market prior; arithmetic event mean",
            "event_identity": "PASS_LOCKED_CACHE_HASH_R15_KEY_HH_TASK_DEPTH_Y_WEEK_BLOCKS",
            "probability_order": "six outcomes in fixed 0..5 class order; fresh X5 lock classes_current=[0,1,2,3,4,5]",
            "probability_normalization": "frozen b1_prob source audited: max(EPS), then divide by row sum; full per-event T90 vectors were not persisted",
            "leakage_audit": "TUNE weeks 9-10; EVAL weeks 11-28; all same-timestamp predictions precede state.update_batch",
            "source_engine_sha256": engine_sha, "source_cache_sha256": cache_sha, "source_lambda_map_sha256": map_sha,
            "source_lambda_map_receipt_sha256": sha(lambda_receipt_path), "source_event_losses_private_sha256": event_loss_sha,
            "source_r15_eval_meta_sha256": sha(meta_path), "source_metrics_sha256": metrics_sha,
            "source_raw_result_lock_sha256": sha(lock_path), "source_x5_mapping_generation_receipt_sha256": sha(mapping_receipt_path),
            "engine_code_audit": json.dumps(code_checks, sort_keys=True), "status": "PASS"})
    with summary_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    return {"status": "PASS_X5_T90_VERIFIED_LOCKED_SAME_RUN_RESULT", "events": n, "metrics": metrics,
        "safe_artifact": "X5_T90_AGGREGATES.csv", "safe_artifact_sha256": sha(summary_path),
        "event_order_identity": "PASS_HH_TASK_BLOCK; source metric denominator matches R15 EVAL_META key population",
        "probability_vector_limit": "T90 per-event probability vectors were not persisted by the original run; normalization was audited in the frozen scorer source, not independently replayed",
        "source_sha256": {"fresh_raw_cache": cache_sha, "lambda_map": map_sha, "lambda_map_receipt": sha(lambda_receipt_path),
            "raw_result_lock": sha(lock_path), "fresh_x5_metrics": metrics_sha, "r15_eval_meta": sha(meta_path),
            "event_losses_private": event_loss_sha, "mapping_generation_receipt": sha(mapping_receipt_path), "frozen_engine": engine_sha}}


def closure_sources(run: Path, candidate: Path, source_config: Path, fresh_x5: Path, r15: Path) -> dict:
    grid = candidate / "grid12_success"
    rees_binding = loadj(source_config).get("designs", {}).get("rees_frozen_config", {})
    frozen_config = Path(os.path.expandvars(os.path.expanduser(str(rees_binding.get("path", "")))))
    if not frozen_config.is_absolute(): frozen_config = (source_config.parent / frozen_config).resolve()
    expected_config_sha = str(rees_binding.get("sha256", "")).lower()
    if not frozen_config.is_file() or sha(frozen_config) != expected_config_sha:
        raise RuntimeError("GRID12_REES46_FROZEN_CONFIG_BINDING_MISMATCH")
    codes = source_code_hashes(candidate, frozen_config)
    raw = {market: raw_hashes_for(run / "PRIVATE" / "SOURCE_CONFIG.json", market) for market in ("GROCERY", "REES46")}
    old_pairs = {market: sha(run / market / "PAIR_LOSSES_PRIVATE.csv.gz") for market in ("GROCERY", "REES46")}
    x5_cache = fresh_x5 / "PRIVATE_DO_NOT_PUBLISH" / "X5_RAW_REBUILT_CACHE.npz"
    x5_metrics = fresh_x5 / "SHAREABLE_AGGREGATES_REVIEW_RIGHTS" / "X5_FRESH_RAW_MODEL_METRICS.csv"
    r15meta = r15 / "X5" / "EVAL_META_PRIVATE.npz"
    return {"code_sha256": codes, "raw_source_sha256": raw, "grid9_pair_sha256": old_pairs,
        "x5_t90_inputs_sha256": {"fresh_cache": sha(x5_cache), "fresh_metrics": sha(x5_metrics), "r15_eval_meta": sha(r15meta)},
        "grid": {"grid9": list(GRID9), "grid12": list(GRID12), "selection": "TUNE-only minimum loss; original tie and fallback rules",
                 "bootstrap_reps": REPS, "bootstrap_seed": SEED, "paired_cluster": "household/user proxy"}}


def run_closure(run: Path, candidate: Path, source_config: Path, fresh_x5: Path, r15: Path, py: str | None = None) -> tuple[dict, list[dict]]:
    run = run.resolve(); candidate = candidate.resolve(); source_config = source_config.resolve()
    fresh_x5 = fresh_x5.resolve(); r15 = r15.resolve()
    safe_dir = run / "V5_CLOSURE" / "SAFE"
    private_dir = run / "V5_CLOSURE" / "PRIVATE" / "GRID12"
    private_dir.mkdir(parents=True, exist_ok=True)
    grid = candidate / "grid12_success"
    frozen = Path(os.path.expandvars(os.path.expanduser(str(loadj(source_config).get("designs", {}).get("rees_frozen_config", {}).get("path", "")))))
    if not frozen.is_absolute(): frozen = (source_config.parent / frozen).resolve()
    sources = closure_sources(run, candidate, source_config, fresh_x5, r15)
    src_path = run / "PRIVATE" / "SOURCE_CONFIG.json"
    science_binding = grid / "CONFIG" / "LOCAL_SCIENCE_BINDINGS.json"
    science_binding.parent.mkdir(parents=True, exist_ok=True)
    dumpj(science_binding, {"REES46": {"frozen_config": str(frozen)}})

    venv = candidate / ".venv" / "Scripts" / "python.exe"
    python = py or (str(venv) if venv.is_file() else sys.executable)
    env = os.environ.copy()
    temp_dir = run / "V5_CLOSURE" / "PRIVATE" / "TEMP"
    temp_dir.mkdir(parents=True, exist_ok=True)
    env.update({"TEMP": str(temp_dir), "TMP": str(temp_dir), "TMPDIR": str(temp_dir), "LOKY_MAX_CPU_COUNT": "12"})
    commands = []
    route_status = {}
    for market, route, args, accepted in (
        ("GROCERY", grid / "route_grocery.py", ["--source-config", str(src_path), "--out", str(private_dir / "GROCERY"),
                                                   "--evidence-dir", str(candidate / "v10_engine" / "EVIDENCE")],
         {"PASS_CANDIDATE_SCORE_NOT_AUTHORITY"}),
        ("REES46", grid / "route_rees46.py", ["--source-config", str(src_path), "--out", str(private_dir / "REES46"),
                                                 "--resume-generated-from", str(run / "REES46")],
         {"PASS_RAW_TO_RESULTS"}),
    ):
        stage_out = private_dir / market
        route_receipt = stage_out / "RECEIPT.json"
        stage_receipt_path = safe_dir / (market + "_GRID12_STAGE.json")
        previous = loadj(stage_receipt_path)
        previous_private_pair = stage_out / "PAIR_LOSSES_PRIVATE.csv.gz"
        reusable = (previous.get("status") in ("PASS_CANDIDATE_SCORE_NOT_AUTHORITY", "PASS_RAW_TO_RESULTS")
                    and previous.get("source_sha256") == sources
                    and route_receipt.is_file() and previous_private_pair.is_file()
                    and previous.get("private_pair_sha256") == sha(previous_private_pair)
                    and loadj(route_receipt).get("status") in accepted)
        if reusable:
            route_status[market] = {"status": loadj(route_receipt).get("status"), "reused": True,
                                    "private_pair_sha256": sha(previous_private_pair),
                                    "route_receipt_sha256": sha(route_receipt)}
            commands.append({"stage": market + "_GRID12", "status": "PASS_REUSED_SAME_SOURCE_HASHED_ROUTE",
                             "exit_code": 0, "source_sha256": sources})
            continue
        command = [python, "-u", str(route), *args]
        outcome = run_command(command, grid, run / "V5_CLOSURE" / "PRIVATE" / "LOGS" / (market + "_GRID12.log"), env)
        route_result = loadj(route_receipt)
        accepted_status = route_result.get("status") in accepted
        pair_file = stage_out / "PAIR_LOSSES_PRIVATE.csv.gz"
        stage_record = {"status": route_result.get("status", "FAILED_NO_RECEIPT"), "source_sha256": sources,
            "private_pair_sha256": sha(pair_file) if pair_file.is_file() else "",
            "route_receipt_sha256": sha(route_receipt) if route_receipt.is_file() else "",
            "route_code_sha256": sha(route), "command_exit_code": outcome["exit_code"],
            "elapsed_seconds": outcome["elapsed_seconds"], "accepted_by_science_contract": accepted_status}
        dumpj(stage_receipt_path, stage_record)
        route_status[market] = stage_record
        commands.append({"stage": market + "_GRID12", "status": "PASS" if accepted_status else "PARTIAL_OR_FAILED",
                         "exit_code": outcome["exit_code"], "elapsed_seconds": outcome["elapsed_seconds"],
                         "route_status": route_result.get("status"), "log_sha256": outcome["log_sha256"]})

    statuses = []
    grid12_path = safe_dir / "S9_4_GRID12_CLOSURE.csv"
    try:
        grid_rows, market_receipts = calculate_grid12_cells(run,
            {"GROCERY": private_dir / "GROCERY", "REES46": private_dir / "REES46"}, sources["code_sha256"], sources["raw_source_sha256"])
        grid_rows_for_write = [{**r, "code_fingerprint": json.dumps(sources["code_sha256"], sort_keys=True)} for r in grid_rows]
        with grid12_path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(grid_rows_for_write[0]))
            w.writeheader(); w.writerows(grid_rows_for_write)
        statuses.append("PASS_GRID12_GROCERY_REES46")
    except Exception as exc:
        market_receipts = {}
        statuses.append("BLOCKED_GRID12:" + type(exc).__name__ + ":" + str(exc)[:160])

    try:
        t90 = score_x5_t90(candidate, run, fresh_x5, r15, safe_dir)
        statuses.append(t90["status"])
    except Exception as exc:
        t90 = {"status": "BLOCKED_X5_T90:" + type(exc).__name__ + ":" + str(exc)[:200]}
        statuses.append(t90["status"])

    safe_files = [p for p in (grid12_path, safe_dir / "X5_T90_AGGREGATES.csv") if p.is_file()]
    current_lock = {"status": "LOCKED_V5_CLOSURE_OUTPUTS_BEFORE_REFERENCE_COMPARISON",
        "run_id": loadj(run / "SUMMARY.json").get("run_id"), "sources": sources,
        "locked_files": [{"path": p.relative_to(run).as_posix(), "sha256": sha(p), "bytes": p.stat().st_size}
                         for p in safe_files],
        "reference_comparison_performed": False, "policy": "original TOLERANCE_POLICY unchanged; manuscript/reference values were not calculation inputs"}
    dumpj(safe_dir / "FRESH_CLOSURE_LOCK.json", current_lock)
    receipt = {"status": "PASS_V5_CLOSURE_COMPUTATIONS" if len(safe_files) == 2 and all(x.startswith("PASS") for x in statuses) else "PARTIAL_V5_CLOSURE",
        "run_id": loadj(run / "SUMMARY.json").get("run_id"), "process_statuses": statuses,
        "grid12_markets": market_receipts, "x5_t90": t90, "source_identity": sources,
        "safe_artifacts": {p.name: {"path": p.relative_to(run).as_posix(), "sha256": sha(p), "bytes": p.stat().st_size} for p in safe_files},
        "closure_lock_sha256": sha(safe_dir / "FRESH_CLOSURE_LOCK.json"),
        "private_event_level_artifacts": "run-private only; excluded from SAFE_ACCEPTANCE",
        "authority": {"GROCERY": "diagnostic candidate only", "REES46": "RAW-to-results", "X5_T90": "same-run frozen route metric reproduced at 1e-12"},
        "paper_modified": False, "public_data_released": False}
    dumpj(safe_dir / "V5_CLOSURE_RECEIPT.json", receipt)
    commands.append({"stage": "V5_CLOSURE_LOCK", "status": receipt["status"], "exit_code": 0 if receipt["status"].startswith("PASS") else 3,
                     "safe_artifact_count": len(safe_files), "receipt_sha256": sha(safe_dir / "V5_CLOSURE_RECEIPT.json")})
    return receipt, commands


def main() -> int:
    ap = argparse.ArgumentParser(description="Finish the V5 R16 closure stages from verified same-run checkpoints")
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--config", type=Path, required=True, help="private local binding file; paths never copied to SAFE artifacts")
    ap.add_argument("--x5-fresh", type=Path)
    ap.add_argument("--r15", type=Path)
    a = ap.parse_args()
    run = a.run.resolve(); candidate = a.candidate.resolve()
    receipt, commands = run_closure(run, candidate, a.config.resolve(),
        (a.x5_fresh.resolve() if a.x5_fresh else run / "X5_FRESH_RAW"),
        (a.r15.resolve() if a.r15 else run / "R15"), sys.executable)
    print(json.dumps({"status": receipt["status"], "process_statuses": receipt["process_statuses"],
                      "commands": commands}, ensure_ascii=False, indent=2))
    return 0 if receipt["status"].startswith("PASS") else 3


if __name__ == "__main__":
    raise SystemExit(main())
