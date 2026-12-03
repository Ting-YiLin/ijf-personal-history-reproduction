from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd


TASK = Path(os.environ.get("R16_STAGE2_TASK_ROOT", Path.cwd()))
AUTHORITY_WORK_ROOT = Path(os.environ["R16_AUTHORITY_WORK_ROOT"])
RUN = Path(os.environ["R16_FORMAL_RUN_ROOT"])
OUT = Path(os.environ["R16_EVIDENCE_OUTPUT"])
REPS = 10_000
BASE_SEED = 2026111002
BANDS = ("0-2", "3-9", "10+")
SELECTORS = {
    "X5": {"method": "R16_PROVIDER_RAW_PLUS_FROZEN_PREOUTCOME_DESIGN", "model": "B1_CURRENT", "cluster_col": "task_id", "expected_stable_events": 534574, "expected_stable_clusters": 85},
    "REES46": {"method": "V9_REES46_RAW", "model": "B1_CURRENT_D28", "cluster_col": "task_id", "expected_stable_events": 50893, "expected_stable_clusters": 302},
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def seed_for(market: str) -> int:
    suffix = int.from_bytes(hashlib.sha256(f"R16_S6_2_CURRENT_MINUS_OLDER_V1|{market}".encode()).digest()[:4], "big")
    return BASE_SEED + suffix


def band_ix(depth: np.ndarray) -> np.ndarray:
    if np.any(depth < 0):
        raise ValueError("negative RAW depth")
    return np.select([depth <= 2, depth <= 9], [0, 1], default=2).astype(np.int8)


def q_ci(values: np.ndarray) -> tuple[float, float]:
    ordered = np.sort(values)
    lo, hi = np.quantile(ordered, [0.025, 0.975])
    return float(lo), float(hi)


def run_market(market: str) -> dict:
    selector = SELECTORS[market]
    source = RUN / market / "PAIR_LOSSES_PRIVATE.csv.gz"
    meta_path = RUN / "R15" / market / "EVAL_META_PRIVATE.npz"
    with np.load(meta_path, allow_pickle=False) as z:
        meta = {k: z[k] for k in z.files}
    mkeys = meta["key"].astype(np.int64, copy=False)
    order = np.argsort(mkeys, kind="stable")
    sorted_keys = mkeys[order]
    if len(np.unique(sorted_keys)) != len(sorted_keys):
        raise ValueError(f"{market}: duplicate EVAL_META event key")

    cluster_col = selector["cluster_col"]
    usecols = ["market", "method_id", "model_id", "event_key", "cluster_id", cluster_col,
               "history_depth", "y", "b1_nll_current", "b1_nll_lagged"]
    dtype = {"market": "category", "method_id": "category", "model_id": "category",
             "event_key": "int64", "cluster_id": "uint64", cluster_col: "string",
             "history_depth": "int16", "y": "int8", "b1_nll_current": "float64", "b1_nll_lagged": "float64"}
    stats: dict[str, np.ndarray] = {}
    stable_stats: dict[str, np.ndarray] = {}
    all_keys: list[np.ndarray] = []
    counts = np.zeros(3, dtype=np.int64)
    stable_counts = np.zeros(3, dtype=np.int64)
    total = 0
    row_cursor = 0
    category_map: dict[str, str] = {}
    reverse_category_map: dict[str, str] = {}
    identity_checks = {"key": 0, "depth": 0, "label": 0, "task_cluster": 0, "household_cluster": 0, "support_mask": 0}
    for chunk in pd.read_csv(source, compression="gzip", usecols=usecols, dtype=dtype,
                             chunksize=200_000, encoding="utf-8-sig"):
        selected = chunk.loc[(chunk["market"].astype(str) == market) &
                             (chunk["method_id"].astype(str) == selector["method"]) &
                             (chunk["model_id"].astype(str) == selector["model"])].copy()
        if selected.empty:
            continue
        if selected["event_key"].isna().any() or selected[cluster_col].isna().any() or selected["cluster_id"].isna().any():
            raise ValueError(f"{market}: missing event or cluster key")
        keys = selected["event_key"].to_numpy(dtype=np.int64)
        positions = np.searchsorted(sorted_keys, keys)
        direct_key_identity = (not (positions >= len(sorted_keys)).any() and np.array_equal(sorted_keys[positions], keys))
        if direct_key_identity:
            mi = order[positions]
        elif market == "REES46":
            # This route assigns a local 0..N-1 pair key, while EVAL_META retains the
            # original pre-filtered ordinal keys. Accept positional alignment only
            # after verifying exact row count/order and all available identity fields.
            stop = row_cursor + len(keys)
            if stop > len(meta["key"]) or not np.array_equal(keys, np.arange(row_cursor, stop, dtype=np.int64)):
                raise ValueError("REES46 local pair keys are not a complete ordered 0..N-1 sequence")
            mi = np.arange(row_cursor, stop, dtype=np.int64)
        else:
            raise ValueError(f"{market}: event key not aligned to EVAL_META")
        identity_checks["key"] += len(keys)
        depth = selected["history_depth"].to_numpy(dtype=np.int16)
        y = selected["y"].to_numpy(dtype=np.int8)
        delta = selected["b1_nll_current"].to_numpy(dtype=np.float64) - selected["b1_nll_lagged"].to_numpy(dtype=np.float64)
        if not np.isfinite(delta).all():
            raise ValueError(f"{market}: nonfinite paired NLL difference")
        md = meta["depth"][mi].astype(np.int16)
        my = meta["y"][mi].astype(np.int8)
        mt = meta["task"][mi]
        mh = meta["hh"][mi]
        support = meta["common_support"][mi].astype(bool)
        task = selected[cluster_col].astype("string").to_numpy(dtype=str)
        household = selected["cluster_id"].to_numpy(dtype=np.uint64)
        # Metadata encodes task identifiers numerically. Compare canonical decimal strings.
        task_meta = np.asarray([str(int(x)) for x in mt], dtype=str)
        if market == "REES46":
            for a, b in zip(task, task_meta):
                if (a in category_map and category_map[a] != b) or (b in reverse_category_map and reverse_category_map[b] != a):
                    raise ValueError("REES46 task/category identity is not a one-to-one mapping")
                category_map[a] = b; reverse_category_map[b] = a
        elif not np.array_equal(task, task_meta):
            raise ValueError(f"{market}: task/category identity mismatch")
        if not np.array_equal(household, mh.astype(np.uint64, copy=False)):
            raise ValueError(f"{market}: household identity mismatch")
        if not np.array_equal(depth, md):
            raise ValueError(f"{market}: RAW depth mismatch")
        if not np.array_equal(y, my):
            raise ValueError(f"{market}: observed-label mismatch")
        identity_checks["depth"] += len(keys)
        identity_checks["label"] += len(keys)
        identity_checks["task_cluster"] += len(keys)
        identity_checks["household_cluster"] += len(keys)
        identity_checks["support_mask"] += len(keys)
        bi = band_ix(depth)
        all_keys.append(keys)
        total += len(keys)
        for c, b, d in zip(task, bi, delta):
            a = stats.setdefault(c, np.zeros((3, 2), dtype=np.float64))
            a[int(b), 0] += float(d); a[int(b), 1] += 1.0
        for c, b, d, keep in zip(task, bi, delta, support):
            if keep:
                a = stable_stats.setdefault(c, np.zeros(2, dtype=np.float64))
                a[0] += float(d); a[1] += 1.0
        counts += np.bincount(bi, minlength=3)
        stable_counts += np.bincount(bi[support], minlength=3)
        row_cursor += len(keys)

    keys = np.concatenate(all_keys)
    if len(keys) != total or len(np.unique(keys)) != total:
        raise ValueError(f"{market}: duplicate/missing selected event key")
    if total != len(meta["key"]):
        raise ValueError(f"{market}: selected rows do not cover exact formal HIST population")
    # Reconcile the complete event support count directly from metadata; chunk-level count is stable_counts.
    stable_n = int(meta["common_support"].sum())
    stable_cluster_n = len(stable_stats)
    expected_n = selector["expected_stable_events"]
    expected_c = selector["expected_stable_clusters"]
    if stable_n != expected_n or stable_cluster_n != expected_c:
        raise ValueError(f"{market}: stable-support population or cluster count mismatch")
    if int(stable_counts.sum()) != stable_n:
        raise ValueError(f"{market}: stable-support row count mismatch")

    cluster_ids = sorted(stats)
    matrix = np.stack([stats[x] for x in cluster_ids], axis=0)
    ncluster = len(cluster_ids)
    seed = seed_for(market)
    rng = np.random.default_rng(seed)
    draw_ix = rng.integers(0, ncluster, size=(REPS, ncluster), dtype=np.int32)
    depth_rows = []
    draws_by_band = []
    for b, label in enumerate(BANDS):
        n = int(matrix[:, b, 1].sum())
        point = float(matrix[:, b, 0].sum() / n)
        dsum = matrix[draw_ix, b, 0].sum(axis=1)
        dcount = matrix[draw_ix, b, 1].sum(axis=1)
        valid = dcount > 0
        draws = dsum[valid] / dcount[valid]
        draws_by_band.append((draws, valid))
        lo, hi = q_ci(draws)
        depth_rows.append({"market": market, "depth_band": label, "events": n, "clusters": ncluster,
                           "estimate": point, "ci95_low": lo, "ci95_high": hi,
                           "bootstrap_reps": REPS, "valid_draws": int(valid.sum()), "invalid_draws": int(REPS-valid.sum()),
                           "seed": seed, "formula": "event-weighted mean of b1_nll_current - b1_nll_lagged; same cluster draw matrix across depth bands"})
    # Low-minus-high is paired at the cluster-draw level, never a subtraction of marginal interval endpoints.
    point_low_high = depth_rows[0]["estimate"] - depth_rows[2]["estimate"]
    # Recompute both band draws from the same original index matrix to preserve pairing.
    low_sum = matrix[draw_ix, 0, 0].sum(axis=1); low_count = matrix[draw_ix, 0, 1].sum(axis=1)
    high_sum = matrix[draw_ix, 2, 0].sum(axis=1); high_count = matrix[draw_ix, 2, 1].sum(axis=1)
    paired_valid = (low_count > 0) & (high_count > 0)
    if int(paired_valid.sum()) == 0:
        raise ValueError(f"{market}: no valid paired low-minus-high bootstrap draws")
    low_high_draw = low_sum[paired_valid] / low_count[paired_valid] - high_sum[paired_valid] / high_count[paired_valid]
    low_high_ci = q_ci(low_high_draw)

    stable_ids = sorted(stable_stats)
    smat = np.stack([stable_stats[x] for x in stable_ids], axis=0)
    stable_events = int(smat[:, 1].sum())
    stable_est = float(smat[:, 0].sum() / stable_events)
    srng = np.random.default_rng(seed)
    sdraw_ix = srng.integers(0, len(stable_ids), size=(REPS, len(stable_ids)), dtype=np.int32)
    ssum = smat[sdraw_ix, 0].sum(axis=1)
    scount = smat[sdraw_ix, 1].sum(axis=1)
    svalid = scount > 0
    stable_ci = q_ci(ssum[svalid] / scount[svalid])

    return {
        "market": market,
        "status": "PASS_DERIVED_AND_IDENTITY_CHECKED",
        "source_sha256": sha(source), "eval_meta_sha256": sha(meta_path),
        "method_id": selector["method"], "model_id": selector["model"], "cluster_unit": "task/category cluster",
        "events": total, "clusters": ncluster, "event_identity_checks": identity_checks,
        "event_key_alignment": "direct EVAL_META key join" if market == "X5" else "local 0..N-1 pair-key sequence joined by exact source row order; eventwise household/depth/label equality and one-to-one task-category mapping",
        "task_category_identity_mapping_count": len(category_map) if market == "REES46" else ncluster,
        "identity_checks_pass": all(v == total for v in identity_checks.values()),
        "stable_support": {"definition": "R15 EVAL_META common_support=true; all six products have positive support in both market windows at event time",
                           "events": stable_n, "clusters": stable_cluster_n, "depth_band_events": stable_counts.astype(int).tolist(),
                           "expected_event_count": expected_n, "expected_cluster_count": expected_c,
                           "estimate": stable_est, "ci95_low": stable_ci[0], "ci95_high": stable_ci[1],
                           "bootstrap_reps": REPS, "valid_draws": int(svalid.sum()), "invalid_draws": int(REPS-svalid.sum()),
                           "seed": seed, "method": "event-weighted cluster bootstrap in stable-support subset; fixed S6.2 market seed"},
        "depth_bands": depth_rows,
        "low_minus_high": {"formula": "estimate(depth 0-2) - estimate(depth 10+); paired common cluster resamples",
                           "estimate": point_low_high, "ci95_low": low_high_ci[0], "ci95_high": low_high_ci[1],
                           "bootstrap_reps": REPS, "valid_draws": int(paired_valid.sum()), "invalid_draws": int(REPS-paired_valid.sum()), "seed": seed},
    }


def main() -> None:
    tick = time.perf_counter()
    results = [run_market(m) for m in ("X5", "REES46")]
    payload = {"schema": "R16_FINAL_EVIDENCE_B3_V1", "run_id": RUN.name,
               "scope": "postprocessing of locked same-run paired losses; no model fit or RAW rerun",
               "bootstrap_reps": REPS, "markets": results,
               "overall_status": "PASS" if all(x["status"] == "PASS_DERIVED_AND_IDENTITY_CHECKED" and x["identity_checks_pass"] for x in results) else "REVIEW"}
    payload["wall_seconds"] = round(time.perf_counter() - tick, 3)
    out_json = OUT / "B3_S62_SUPPLEMENT.json"
    out_csv = OUT / "B3_S62_SUPPLEMENT.csv"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    rows = []
    for market in results:
        for r in market["depth_bands"]:
            rows.append({"market": market["market"], "section": "depth_band", **r})
        rows.append({"market": market["market"], "section": "low_minus_high", **market["low_minus_high"]})
        rows.append({"market": market["market"], "section": "stable_support", **market["stable_support"]})
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(json.dumps({"status": payload["overall_status"], "markets": [{"market": x["market"], "status": x["status"],
          "events": x["events"], "clusters": x["clusters"], "stable_events": x["stable_support"]["events"],
          "stable_clusters": x["stable_support"]["clusters"], "identity_checks_pass": x["identity_checks_pass"],
          "low_minus_high": x["low_minus_high"]} for x in results]}, indent=2))


if __name__ == "__main__":
    main()
