from __future__ import annotations
import csv
import hashlib
import os
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BASE = Path(os.environ.get("R16_STAGE2_TASK_ROOT", Path.cwd()))
WORK = Path(os.environ["R16_AUTHORITY_WORK_ROOT"])
RUN = Path(os.environ["R16_FORMAL_RUN_ROOT"])
OUT = Path(os.environ["R16_EVIDENCE_OUTPUT"])
CANDIDATE = Path(os.environ.get("R16_CANDIDATE_ROOT", WORK / "CANDIDATE"))


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def dump_json(path: Path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def ci95(values):
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    if not len(a):
        return None, 0
    return [float(x) for x in np.quantile(a, [0.025, 0.975])], int(len(a))


def recency_prior_times(cache: dict[str, np.ndarray]) -> np.ndarray:
    """Last strictly earlier task+household event; equal timestamps score before batch update."""
    t = cache["t"].astype(np.int64, copy=False)
    hh = cache["hh"].astype(np.uint64, copy=False)
    task = cache["task"].astype(np.int16, copy=False)
    order = np.lexsort((t, hh, task))
    ts, hs, gs = t[order], hh[order], task[order]
    same_group = (hs[1:] == hs[:-1]) & (gs[1:] == gs[:-1])
    starts = np.r_[0, np.flatnonzero((~same_group) | (ts[1:] != ts[:-1])) + 1]
    prev_at_start = np.full(len(starts), -1, dtype=np.int64)
    if len(starts) > 1:
        before = starts[1:] - 1
        same = same_group[before]
        prev_at_start[1:][same] = ts[before[same]]
    lengths = np.diff(np.r_[starts, len(t)])
    prev_sorted = np.repeat(prev_at_start, lengths)
    prev_cache_index = np.empty(len(t), dtype=np.int64)
    prev_cache_index[order] = prev_sorted
    return prev_cache_index


def run_b1():
    started = time.perf_counter()
    fx = RUN / "R15" / "X5" / "FEATURES_PRIVATE.npz"
    mp = RUN / "R15" / "X5" / "EVAL_META_PRIVATE.npz"
    mapped_path = RUN / "R15" / "X5" / "mapped.npz"
    prob9_path = RUN / "R15" / "X5" / "EVAL_PROBS_PRIVATE" / "B1_R9_T30.npz"
    prob12_path = RUN / "R15" / "X5" / "EVAL_PROBS_PRIVATE" / "B1_R12_T30.npz"
    report_path = RUN / "R15" / "X5" / "REPORT.json"
    receipt_path = RUN / "R15" / "X5" / "FEATURES_RECEIPT.json"
    for p in (fx, mp, mapped_path, prob9_path, prob12_path, report_path, receipt_path):
        if not p.is_file():
            raise FileNotFoundError(p.name)

    with np.load(fx, allow_pickle=False) as z:
        f = {k: np.asarray(z[k]) for k in ("key", "hh", "task", "week", "timeblock", "y", "t", "day", "tx", "RAW", "T30", "eval")}
    with np.load(mp, allow_pickle=False) as z:
        m = {k: np.asarray(z[k]) for k in ("key", "hh", "task", "depth", "y", "timeblock", "common_support", "t", "tx")}
    with np.load(mapped_path, allow_pickle=False) as z:
        c = {k: np.asarray(z[k]) for k in ("t", "day", "week", "hh", "task", "y", "tx")}
    eval_mask = f["eval"].astype(bool, copy=False)
    ids = np.flatnonzero(eval_mask)
    keys = f["key"][ids].astype(np.int64, copy=False)
    if len(ids) != 1_189_643 or len(np.unique(keys)) != len(keys):
        raise ValueError("X5 formal evaluation key count/uniqueness mismatch")
    if not all(np.array_equal(m[k], f[k][eval_mask]) for k in ("key", "hh", "task", "y", "timeblock", "t", "tx")):
        raise ValueError("X5 EVAL_META alignment mismatch")
    if not np.allclose(m["depth"], f["RAW"][eval_mask].sum(1), rtol=0, atol=1e-12):
        raise ValueError("X5 EVAL_META depth mismatch")
    if int(keys.min()) < 0 or int(keys.max()) >= len(c["t"]):
        raise ValueError("X5 feature key outside mapped cache")
    for k in ("t", "day", "week", "hh", "task", "y", "tx"):
        if not np.array_equal(c[k][keys], f[k][eval_mask]):
            raise ValueError(f"X5 mapped-cache key identity mismatch: {k}")
    feature_receipt = json.loads(receipt_path.read_text(encoding="utf-8-sig"))
    cache_sha = sha(mapped_path)
    declared_cache_sha = feature_receipt.get("cache_sha256")
    if declared_cache_sha and declared_cache_sha != cache_sha:
        raise ValueError("X5 mapped cache receipt hash mismatch")

    report = json.loads(report_path.read_text(encoding="utf-8-sig"))
    probs = {}
    for label, path in (("R9", prob9_path), ("R12", prob12_path)):
        with np.load(path, allow_pickle=False) as z:
            p = np.asarray(z["p"], dtype=np.float64)
            nll = np.asarray(z["nll"], dtype=np.float64)
        y = m["y"].astype(np.int64, copy=False)
        if p.shape != (len(y), 6) or nll.shape != (len(y),):
            raise ValueError(f"{label} probability shape mismatch")
        if not np.isfinite(p).all() or not np.isfinite(nll).all() or (p < 0).any():
            raise ValueError(f"{label} nonfinite/negative score")
        if not np.allclose(p.sum(1), 1.0, rtol=0, atol=1e-12):
            raise ValueError(f"{label} probabilities not normalized")
        replay_nll = -np.log(p[np.arange(len(y)), y])
        max_nll_error = float(np.max(np.abs(replay_nll - nll)))
        report_nll = float(report["metrics"][f"B1_{label}_T30"]["nll"])
        if max_nll_error != 0.0 or abs(float(nll.mean()) - report_nll) > 1e-12:
            raise ValueError(f"{label} loss/REPORT verification failed")
        probs[label] = {"nll": nll, "path": path, "mean_nll": float(nll.mean()), "max_replay_error": max_nll_error}

    prior = recency_prior_times(c)
    prior_at_eval = prior[keys]
    t = f["t"][eval_mask].astype(np.int64, copy=False)
    gap = t - prior_at_eval
    if np.any((prior_at_eval >= t) & (prior_at_eval >= 0)):
        raise ValueError("same-time or future history leaked into recency")
    depth = f["RAW"][eval_mask].sum(1)
    mass30 = f["T30"][eval_mask].sum(1)
    if not np.isfinite(mass30).all() or (mass30 < 0).any():
        raise ValueError("invalid T30 mass")
    day_us = 86_400_000_000
    has_history = prior_at_eval >= 0
    recent30 = has_history & (gap >= 0) & (gap <= 30 * day_us)
    if not np.array_equal(has_history, depth > 0):
        raise ValueError("last-purchase history does not agree with RAW depth")
    focus = recent30 & (mass30 > 0) & (mass30 < 2)
    other = ~focus
    if not focus.any() or not other.any() or int(focus.sum() + other.sum()) != len(ids):
        raise ValueError("empty or incomplete B1 focus partition")
    delta = probs["R12"]["nll"] - probs["R9"]["nll"]
    hh = m["hh"].astype(np.uint64, copy=False)
    task = m["task"]
    keys_meta = m["key"]

    groups = {}
    for name, mask in (("focus", focus), ("other", other)):
        vals = delta[mask]
        groups[name] = {
            "events": int(mask.sum()),
            "households": int(len(np.unique(hh[mask]))),
            "tasks": int(len(np.unique(task[mask]))),
            "mean_nll_r12_minus_r9": float(vals.mean()),
            "event_key_sha256": hashlib.sha256(np.ascontiguousarray(keys_meta[mask]).tobytes()).hexdigest(),
        }
    total_from_groups = (groups["focus"]["events"] * groups["focus"]["mean_nll_r12_minus_r9"] +
                         groups["other"]["events"] * groups["other"]["mean_nll_r12_minus_r9"]) / len(delta)
    full_mean = float(delta.mean())
    if abs(total_from_groups - full_mean) > 1e-15:
        raise ValueError("B1 focus/other weighted reconciliation failed")

    unique_hh, inverse = np.unique(hh, return_inverse=True)
    cluster_arrays = {}
    for name, mask in (("focus", focus), ("other", other)):
        cluster_arrays[name] = (
            np.bincount(inverse[mask], weights=delta[mask], minlength=len(unique_hh)),
            np.bincount(inverse[mask], minlength=len(unique_hh)).astype(np.int64),
        )
    point_diff = groups["focus"]["mean_nll_r12_minus_r9"] - groups["other"]["mean_nll_r12_minus_r9"]
    seed, reps = 2026111002, 2000
    rng = np.random.default_rng(seed)
    boot_focus = np.full(reps, np.nan)
    boot_other = np.full(reps, np.nan)
    boot_diff = np.full(reps, np.nan)
    # Same household draw multiplicities enter both groups; chunking bounds RAM.
    for start in range(0, reps, 4):
        stop = min(reps, start + 4)
        draws = rng.integers(0, len(unique_hh), size=(stop - start, len(unique_hh)), dtype=np.int32)
        for j, row in enumerate(draws, start):
            mult = np.bincount(row, minlength=len(unique_hh))
            fs, fc = cluster_arrays["focus"]
            os, oc = cluster_arrays["other"]
            nf, no = int(mult @ fc), int(mult @ oc)
            if nf and no:
                mf, mo = float(mult @ fs) / nf, float(mult @ os) / no
                boot_focus[j], boot_other[j], boot_diff[j] = mf, mo, mf - mo
    ci_f, valid_f = ci95(boot_focus)
    ci_o, valid_o = ci95(boot_other)
    ci_d, valid_d = ci95(boot_diff)
    result = {
        "schema": "R16_B1_X5_LOW_MASS_EVIDENCE_1",
        "run_id": RUN.name,
        "status": "PASS_DERIVED_WITH_EVENT_AND_SCORE_CHECKS",
        "estimand": "event-weighted NLL(R12_T30)-NLL(R9_T30), focus minus complement",
        "definition": {
            "relevant_history": "at least one prior purchase mapped to the same X5 task group and household",
            "last_purchase_within_days": 30,
            "timestamp_unit": "microseconds since Gregorian ordinal epoch; inclusive <= 30*86400*1e6",
            "same_timestamp_rule": "score all events with equal task+timestamp before updating history; prior timestamp is strictly earlier",
            "low_mass": "0 < sum(T30 six-option decayed personal counts) < 2",
            "focus_mask": "has prior relevant purchase, exact timestamp gap <=30 days, and 0<S30<2",
            "other_mask": "formal evaluation complement of focus",
        },
        "population": {
            "formal_events": int(len(ids)),
            "households": int(len(unique_hh)),
            "tasks": int(len(np.unique(task))),
            "evaluation_weeks": sorted(int(x) for x in np.unique(m["timeblock"])),
            "focus_other_partition_events": int(groups["focus"]["events"] + groups["other"]["events"]),
            "group_weighted_mean_reconciliation": {"direct_full_mean": full_mean, "from_groups": float(total_from_groups),
                "absolute_error": abs(total_from_groups - full_mean)},
        },
        "groups": groups,
        "focus_minus_other": {
            "estimate": float(point_diff), "ci95": ci_d, "valid_draws": valid_d,
            "invalid_draws": int(reps - valid_d),
        },
        "cluster_bootstrap": {
            "cluster": "household", "reps": reps, "seed": seed, "draw_rule": "uniform household resampling with replacement; same draw multiplicities applied to both groups",
            "focus_ci95": ci_f, "focus_valid_draws": valid_f, "other_ci95": ci_o,
            "other_valid_draws": valid_o, "difference_ci95": ci_d,
            "difference_valid_draws": valid_d, "difference_invalid_draws": int(reps - valid_d),
        },
        "checks": {
            "feature_eval_meta_key_hh_task_week_y_tx_aligned": True,
            "feature_key_indexes_h3_mapped_cache_identity": True,
            "R9_R12_probability_and_NLL_rows_aligned": True,
            "arm_nll_recomputed_from_probability_vectors_exact": True,
            "arm_means_match_same_run_REPORT_at_1e-12": True,
            "recency_history_matches_RAW_depth": True,
        },
        "source_sha256": {
            "features_private_npz": sha(fx), "eval_meta_private_npz": sha(mp),
            "h3_mapped_cache": cache_sha, "feature_receipt": sha(receipt_path),
            "b1_r9_t30_probability_npz": sha(prob9_path), "b1_r12_t30_probability_npz": sha(prob12_path),
            "x5_report": sha(report_path),
        },
        "event_identity_receipt": {
            "formal_event_key_sha256": hashlib.sha256(np.ascontiguousarray(keys_meta).tobytes()).hexdigest(),
            "feature_to_eval_meta_identity": "PASS",
            "feature_key_to_h3_mapped_cache_identity": "PASS",
            "last_prior_timestamp_vector_sha256": hashlib.sha256(np.ascontiguousarray(prior_at_eval).tobytes()).hexdigest(),
            "focus_event_key_sha256": groups["focus"]["event_key_sha256"],
            "other_event_key_sha256": groups["other"]["event_key_sha256"],
        },
        "wall_seconds": round(time.perf_counter() - started, 3),
    }
    dump_json(OUT / "B1_X5_LOW_MASS.json", result)
    rows = [{"group": g, **v} for g, v in groups.items()]
    rows.append({"group": "focus_minus_other", "events": len(ids), "households": len(unique_hh),
                 "tasks": len(np.unique(task)), "mean_nll_r12_minus_r9": point_diff,
                 "ci95_low": ci_d[0] if ci_d else None, "ci95_high": ci_d[1] if ci_d else None,
                 "valid_draws": valid_d, "invalid_draws": reps - valid_d})
    with (OUT / "B1_X5_LOW_MASS.csv").open("w", encoding="utf-8-sig", newline="") as fcsv:
        w = csv.DictWriter(fcsv, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader(); w.writerows(rows)
    return result



if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    result = run_b1()
    print(json.dumps({"status": result["status"], "focus": result["groups"]["focus"],
                      "other": result["groups"]["other"], "contrast": result["focus_minus_other"]}, ensure_ascii=True))
