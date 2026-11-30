from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_engine(path: Path):
    spec = importlib.util.spec_from_file_location("v9_rees46_windows_frozen", str(path))
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run(run_dir: Path, engine_path: Path, out_dir: Path, reps: int, seed: int) -> dict:
    rees_dir = run_dir / "REES46"
    generated = rees_dir / "GENERATED_THIS_RUN"
    cache = generated / "purchase_events.bin"
    mapping_path = generated / "mapping.json"
    report_path = rees_dir / "recomputed_science_report.json"
    if not all(p.is_file() for p in (cache, mapping_path, report_path, engine_path)):
        raise RuntimeError("REES46_FRESH_CACHE_OR_ENGINE_MISSING")
    report = json.loads(report_path.read_text(encoding="utf-8-sig"))
    lambda_map = {str(k): float(v) for k, v in report["result"]["lambda_map"].items()}
    expected = report["result"]["metrics"]
    engine = load_engine(engine_path)
    blocks = engine.load_binding(mapping_path)
    pairs, categories = engine.mapping_union(blocks)
    block_by_day = {}
    for bi, block in enumerate(blocks):
        day = date.fromisoformat(block["start"])
        end = date.fromisoformat(block["end"])
        while day <= end:
            block_by_day[day.toordinal()] = bi
            day += timedelta(days=1)

    names = ["m0_cum", "m0_current", "m0_lagged", "b1_cum", "b1_current", "b1_lagged",
             "gain_cum", "gain_current", "gain_lagged", "i_current_cum", "i_current_lagged"]
    values = []
    households = []
    count = 0
    pstates = {}
    ustates = {}
    user_cat_last = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    pair_path = out_dir / "REES46_WINDOW_PAIR_PRIVATE.csv.gz"
    fields = ["event_key", "cluster_id", "task_id", "block_id", "depth", "y", *names[:9]]
    with cache.open("rb", buffering=16 * 1024 * 1024) as source, \
            gzip.open(pair_path, "wt", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        pending = []
        current_t = None

        def flush(batch):
            nonlocal count
            if not batch:
                return
            t, day = batch[0][0], batch[0][1]
            bi = block_by_day.get(day)
            block = blocks[bi] if bi is not None else None
            if block is not None and block["scope"] == "FORMAL":
                for _, _, uid, cid, pid in batch:
                    alternatives = block["alt"].get(cid)
                    if alternatives is None or pid not in alternatives:
                        continue
                    choice = [(cid, product) for product in block["mapping"][cid]]
                    y = int(alternatives[pid])
                    feat = engine.market_and_personal_features(choice, uid, t, day, pstates, ustates, user_cat_last)
                    lam = float(lambda_map[engine.coarse_bin(feat["k"])])
                    m0 = [float(-np.log(max(float(feat[key][y]), engine.EPS))) for key in ("cum", "cur", "lag")]
                    b1 = [engine.b1_prob(feat["raw"], feat[key], lam) for key in ("cum", "cur", "lag")]
                    b1loss = [float(-np.log(max(float(prob[y]), engine.EPS))) for prob in b1]
                    gain = [m0[i] - b1loss[i] for i in range(3)]
                    interaction = [gain[1] - gain[0], gain[1] - gain[2]]
                    cluster = engine.stable_u64(str(uid).encode(), person=b"MRSPUSR1")
                    row_values = [*m0, *b1loss, *gain, *interaction]
                    values.append(row_values)
                    households.append(cluster)
                    depth = int(feat["k"])
                    writer.writerow({
                        "event_key": count, "cluster_id": cluster,
                        "task_id": hashlib.sha256(str(cid).encode()).hexdigest()[:24],
                        "block_id": block["id"], "depth": depth, "y": y,
                        **{names[i]: row_values[i] for i in range(9)},
                    })
                    count += 1
            # Match frozen scorer state update after every equal-timestamp scoring batch.
            for _, _, uid, cid, pid in batch:
                if cid in categories:
                    user_cat_last[(uid, cid)] = t
                key = (cid, pid)
                if key not in pairs:
                    continue
                ps = pstates.get(key)
                if ps is None:
                    ps = engine.ProductState()
                    pstates[key] = ps
                ps.update(uid, t, day)
                user_key = (uid, cid, pid)
                us = ustates.get(user_key)
                if us is None:
                    us = engine.UserProdState()
                    ustates[user_key] = us
                us.update(day)

        while True:
            record = source.read(engine.REC_STRUCT.size)
            if not record:
                break
            if len(record) != engine.REC_STRUCT.size:
                raise RuntimeError("REES46_WINDOW_CACHE_TRUNCATED")
            t, day, uid, cid, pid = engine.REC_STRUCT.unpack(record)
            if current_t is None:
                current_t = t
            if t != current_t:
                flush(pending)
                pending = []
                current_t = t
            if cid in categories or (cid, pid) in pairs:
                pending.append((t, day, uid, cid, pid))
        flush(pending)

    array = np.asarray(values, dtype=np.float64)
    hh = np.asarray(households, dtype=np.uint64)
    if count != int(report["result"]["formal_events"]):
        raise RuntimeError(f"REES46_WINDOW_EVENT_COUNT_MISMATCH:{count}")
    expected_b1 = [float(expected["B1_CUM_NLL"]), float(expected["B1_CURRENT_D28_NLL"]),
                   float(expected["B1_LAGGED_D28_NLL"])]
    observed_b1 = array[:, 3:6].mean(axis=0)
    if not np.allclose(observed_b1, expected_b1, rtol=0, atol=1e-12):
        raise RuntimeError(f"REES46_WINDOW_FROZEN_SCORE_MISMATCH:{observed_b1.tolist()}:{expected_b1}")

    boot = engine.cluster_bootstrap_multi(array, hh, reps=reps, seed=seed)
    rows = []
    for i, name in enumerate(names):
        rows.append({"metric": name, "fresh_mean": float(array[:, i].mean()),
                     "ci_low": float(np.quantile(boot[:, i], .025)),
                     "ci_high": float(np.quantile(boot[:, i], .975)),
                     "events": count, "household_clusters": int(np.unique(hh).size),
                     "bootstrap_reps": reps, "bootstrap_seed": seed})
    summary_path = out_dir / "REES46_WINDOW_SUMMARY.csv"
    with summary_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    receipt = {
        "status": "PASS_FRESH_CACHE_WINDOW_REPLAY",
        "market": "REES46",
        "source_cache_sha256": sha256(cache),
        "source_mapping_sha256": sha256(mapping_path),
        "frozen_engine_sha256": sha256(engine_path),
        "lambda_map_from_fresh_run": lambda_map,
        "events": count,
        "household_clusters": int(np.unique(hh).size),
        "bootstrap": {"method": "paired household cluster percentile", "reps": reps, "seed": seed},
        "historical_results_used_as_input": False,
        "model_fit_performed": False,
        "outputs": {
            pair_path.name: sha256(pair_path),
            summary_path.name: sha256(summary_path),
        },
        "b1_window_means_verified_against_fresh_frozen_route": {
            "observed": observed_b1.tolist(), "expected": expected_b1,
            "absolute_tolerance": 1e-12,
        },
    }
    (out_dir / "REES46_WINDOW_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    receipt["receipt_sha256"] = sha256(out_dir / "REES46_WINDOW_RECEIPT.json")
    return receipt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--engine", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--reps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2026111002)
    a = p.parse_args()
    print(json.dumps(run(a.run_dir, a.engine, a.out_dir, a.reps, a.seed), indent=2))


if __name__ == "__main__":
    main()
