from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_engine(path: Path):
    spec = importlib.util.spec_from_file_location("fresh_x5_baseline_engine", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("X5_ENGINE_LOAD_FAILED")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    ap = argparse.ArgumentParser(description="Score X5 H0 and fixed F50 from the fresh RAW-derived cache")
    ap.add_argument("--fresh-x5", required=True, type=Path)
    ap.add_argument("--r15-market", required=True, type=Path)
    ap.add_argument("--engine", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    fresh, r15, engine_path, out = (x.resolve() for x in (a.fresh_x5, a.r15_market, a.engine, a.out))
    lock = json.loads((fresh / "SHAREABLE_AGGREGATES_REVIEW_RIGHTS" / "FRESH_RESULT_LOCK_BEFORE_HISTORICAL_COMPARE.json").read_text(encoding="utf-8-sig"))
    cache_path = fresh / "PRIVATE_DO_NOT_PUBLISH" / "X5_RAW_REBUILT_CACHE.npz"
    if not cache_path.is_file() or sha(cache_path) != lock.get("fresh_cache_sha256"):
        raise RuntimeError("X5_NEW_RAW_CACHE_MISSING_OR_HASH_MISMATCH")
    if lock.get("source_policy") != "PROVIDER_RAW_PLUS_FROZEN_PREOUTCOME_DESIGN" or lock.get("mapping_regenerated") is not False:
        raise RuntimeError("X5_SOURCE_POLICY_NOT_RAW_PLUS_APPROVED_DESIGN")
    model = load_engine(engine_path)
    cache = model.load_cache(cache_path)
    with np.load(r15 / "EVAL_META_PRIVATE.npz", allow_pickle=False) as z:
        meta = {k: np.asarray(z[k]) for k in ("hh", "task", "depth", "y", "timeblock")}
    n = int(len(meta["y"]))
    if n != 1_189_643:
        raise RuntimeError("X5_BASELINE_EVAL_COUNT")
    m0_path = r15 / "EVAL_PROBS_PRIVATE" / "M0_D28.npz"
    with np.load(m0_path, allow_pickle=False) as z:
        r15_m0 = np.asarray(z["p"], dtype=np.float64)
        r15_m0_nll = np.asarray(z["nll"], dtype=np.float64)
    if r15_m0.shape != (n, 6) or r15_m0_nll.shape != (n,):
        raise RuntimeError("X5_BASELINE_R15_M0_SHAPE")

    columns = {k: [] for k in ("hh", "task", "week", "day", "y", "depth", "h0_nll", "f50_nll",
                               "h0_brier", "f50_brier", "h0_confidence", "f50_confidence",
                               "h0_correct", "f50_correct", "m0_nll_fresh_engine")}
    target = np.eye(6, dtype=np.float64)
    slices = model.task_slices(cache["task"], len(cache["task_hash"]))
    for ti, (lo, hi) in enumerate(slices):
        state = model.TaskState(6)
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
                m0 = model.normalize_counts(np.asarray(f["cur"], dtype=np.float64))
                raw = np.asarray(f["raw"], dtype=np.float64)
                p0 = (raw + 1.0) / (float(f["k"]) + 6.0)
                h0 = p0 if int(f["k"]) > 0 else m0
                f50 = .5 * p0 + .5 * m0 if int(f["k"]) > 0 else m0
                event_ix = len(columns["y"])
                if not np.allclose(m0, r15_m0[event_ix], atol=1e-12, rtol=0):
                    raise RuntimeError("X5_BASELINE_M0_PROBABILITY_MISMATCH")
                fresh_m0_nll = -math.log(max(float(m0[y]), model.EPS))
                if not np.isclose(fresh_m0_nll, r15_m0_nll[event_ix], atol=1e-12, rtol=0):
                    raise RuntimeError("X5_BASELINE_M0_NLL_MISMATCH")
                columns["hh"].append(h); columns["task"].append(ti); columns["week"].append(week)
                columns["day"].append(day); columns["y"].append(y); columns["depth"].append(int(f["k"]))
                columns["m0_nll_fresh_engine"].append(fresh_m0_nll)
                for name, p in (("h0", h0), ("f50", f50)):
                    columns[name + "_nll"].append(-math.log(max(float(p[y]), model.EPS)))
                    columns[name + "_brier"].append(float(np.square(p - target[y]).sum()))
                    columns[name + "_confidence"].append(float(p.max()))
                    columns[name + "_correct"].append(int(np.argmax(p) == y))
            state.update_batch(batch)
            i = j
        if (ti + 1) % 25 == 0:
            print(f"X5 H0/F50 fresh score tasks={ti+1}/200", flush=True)
    arrays = {k: np.asarray(v) for k, v in columns.items()}
    if any(len(v) != n for v in arrays.values()):
        raise RuntimeError("X5_BASELINE_OUTPUT_SHAPE")
    # Align against the independently built same-run R15 event identity before accepting any score.
    for dest, source in (("hh", "hh"), ("task", "task"), ("y", "y"), ("timeblock", "week"), ("depth", "depth")):
        if not np.array_equal(arrays[source], meta[dest]):
            raise RuntimeError("X5_BASELINE_EVENT_ALIGNMENT:" + source + ":" + dest)
    npz_path = out.with_suffix(".npz")
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **arrays, r15_m0_nll=r15_m0_nll)
    metrics = {}
    for name in ("h0", "f50"):
        metrics[name] = {k: float(arrays[name + "_" + k].mean()) for k in ("nll", "brier", "confidence", "correct")}
    digest = sha(npz_path)
    receipt = {"status": "PASS_X5_H0_F50_FRESH_RAW", "events": n, "households": int(np.unique(arrays["hh"]).size),
               "tasks": int(np.unique(arrays["task"]).size), "metrics": metrics,
               "source_policy": "same-run provider RAW rebuild and approved pre-outcome design; historical outcomes not read",
               "event_identity_alignment": "PASS_R15_HH_TASK_WEEK_Y_DEPTH", "r15_m0_score_alignment": "PASS_ROW_BY_ROW_PROBABILITY_AND_NLL_ATOL_1E-12",
               "fresh_raw_cache_sha256": sha(cache_path), "engine_sha256": sha(engine_path),
               "output_sha256": digest, "output_bytes": npz_path.stat().st_size,
               "private_event_arrays": True}
    receipt["r15_m0_nll_mean"] = float(r15_m0_nll.mean())
    out.with_suffix(".receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "events": n, "metrics": metrics, "output_sha256": digest}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
