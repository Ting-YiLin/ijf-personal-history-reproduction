from __future__ import annotations

import csv
import gzip
import hashlib
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_engine(path: Path):
    spec = importlib.util.spec_from_file_location("v9_rees46_frozen_engine", str(path))
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run(engine_path: Path, purchase_cache: Path, mapping_path: Path, lambda_map: dict,
        out_path: Path, expected_metrics: dict, event_arrays: dict | None = None) -> dict:
    """Write event-paired M0/B1-current diagnostics from this run's fresh cache.

    All history, prediction and evaluation rules call the SHA-locked frozen engine's
    existing functions. This adapter only retains per-event summaries for the V9
    aggregate table and never reads a historical result file.
    """
    engine = load_engine(engine_path)
    blocks = engine.load_binding(mapping_path)
    pairs, categories = engine.mapping_union(blocks)
    block_by_day = {}
    for bi, block in enumerate(blocks):
        start = engine.dt.date.fromisoformat(block["start"])
        end = engine.dt.date.fromisoformat(block["end"])
        day = start
        while day <= end:
            block_by_day[day.toordinal()] = bi
            day += engine.dt.timedelta(days=1)

    fields = ["market", "method_id", "model_id", "event_key", "cluster_id", "task_id", "block_id",
              "history_depth", "depth_band", "y", "m0_nll", "b1_nll", "m0_nll_cum", "m0_nll_current", "m0_nll_lagged",
              "b1_nll_cum", "b1_nll_current", "b1_nll_lagged", "m0_brier", "b1_brier",
              "h0_nll", "f50_nll", "hgb_current_nll", "hgb_cum_nll",
              "h0_brier", "f50_brier", "m0_confidence", "m0_correct", "b1_confidence", "b1_correct",
              "h0_confidence", "h0_correct", "f50_confidence", "f50_correct"]
    pstates = {}
    ustates = {}
    user_cat_last = {}
    count = 0
    m0_sum = 0.0
    b1_sum = 0.0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with purchase_cache.open("rb", buffering=16 * 1024 * 1024) as source, \
            gzip.open(out_path, "wt", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        pending = []
        current_t = None

        def flush(batch):
            nonlocal count, m0_sum, b1_sum
            if not batch:
                return
            t, day = batch[0][0], batch[0][1]
            bi = block_by_day.get(day)
            block = blocks[bi] if bi is not None else None
            if block is not None:
                for _, _, uid, cid, pid in batch:
                    alternatives = block["alt"].get(cid)
                    if alternatives is None or pid not in alternatives or block["scope"] != "FORMAL":
                        continue
                    choice = [(cid, product) for product in block["mapping"][cid]]
                    y = int(alternatives[pid])
                    feat = engine.market_and_personal_features(choice, uid, t, day, pstates, ustates, user_cat_last)
                    band_key = engine.coarse_bin(feat["k"])
                    lam = float(lambda_map[band_key])
                    m0_by_window = {key: engine.normalize(feat[key]) for key in ("cum", "cur", "lag")}
                    b1_by_window = {key: engine.b1_prob(feat["raw"], feat[key], lam) for key in ("cum", "cur", "lag")}
                    m0 = m0_by_window["cur"]
                    b1 = b1_by_window["cur"]
                    depth = int(feat["k"])
                    raw = np.asarray(feat["raw"], dtype=np.float64)
                    p0 = (raw + 1.0) / (float(raw.sum()) + 6.0)
                    h0 = p0 if depth > 0 else m0
                    f50 = 0.5 * p0 + 0.5 * m0 if depth > 0 else m0
                    hgb_cur = hgb_cum = None
                    if event_arrays is not None:
                        if count >= len(event_arrays["nll_hgb_cur"]):
                            raise RuntimeError("REES46_HGB_EVENT_ARRAY_TOO_SHORT")
                        fresh_hh = int(event_arrays["hh"][count])
                        pair_hh = int(engine.stable_u64(str(uid).encode(), person=b"MRSPUSR1"))
                        fresh_b1 = float(event_arrays["nll_cur"][count])
                        if fresh_hh != pair_hh or abs(fresh_b1 - float(-np.log(max(float(b1[y]), engine.EPS)))) > 1e-12:
                            raise RuntimeError(f"REES46_HGB_EVENT_ALIGNMENT_DIVERGENCE:{count}")
                        hgb_cur = float(event_arrays["nll_hgb_cur"][count])
                        hgb_cum = float(event_arrays["nll_hgb_cum"][count])
                    depth_band = "0" if depth == 0 else ("1-2" if depth <= 2 else ("3-9" if depth <= 9 else "10+"))
                    m0_nll = float(-np.log(max(float(m0[y]), engine.EPS)))
                    b1_nll = float(-np.log(max(float(b1[y]), engine.EPS)))
                    m0_sum += m0_nll
                    b1_sum += b1_nll
                    writer.writerow({
                        "market": "REES46", "method_id": "V9_REES46_RAW", "model_id": "B1_CURRENT_D28",
                        "event_key": count,
                        "cluster_id": engine.stable_u64(str(uid).encode(), person=b"MRSPUSR1"),
                        "task_id": hashlib.sha256(str(cid).encode()).hexdigest()[:24],
                        "block_id": block["id"], "history_depth": depth, "depth_band": depth_band, "y": y,
                        "m0_nll": m0_nll, "b1_nll": b1_nll,
                        "m0_nll_cum": float(-np.log(max(float(m0_by_window["cum"][y]), engine.EPS))),
                        "m0_nll_current": m0_nll,
                        "m0_nll_lagged": float(-np.log(max(float(m0_by_window["lag"][y]), engine.EPS))),
                        "b1_nll_cum": float(-np.log(max(float(b1_by_window["cum"][y]), engine.EPS))),
                        "b1_nll_current": b1_nll,
                        "b1_nll_lagged": float(-np.log(max(float(b1_by_window["lag"][y]), engine.EPS))),
                        "h0_nll": float(-np.log(max(float(h0[y]), engine.EPS))),
                        "f50_nll": float(-np.log(max(float(f50[y]), engine.EPS))),
                        "hgb_current_nll": "" if hgb_cur is None else hgb_cur,
                        "hgb_cum_nll": "" if hgb_cum is None else hgb_cum,
                        "m0_brier": float(np.square(m0 - np.eye(6)[y]).sum()),
                        "b1_brier": float(np.square(b1 - np.eye(6)[y]).sum()),
                        "h0_brier": float(np.square(h0 - np.eye(6)[y]).sum()),
                        "f50_brier": float(np.square(f50 - np.eye(6)[y]).sum()),
                        "m0_confidence": float(m0.max()), "m0_correct": int(np.argmax(m0) == y),
                        "b1_confidence": float(b1.max()), "b1_correct": int(np.argmax(b1) == y),
                        "h0_confidence": float(h0.max()), "h0_correct": int(np.argmax(h0) == y),
                        "f50_confidence": float(f50.max()), "f50_correct": int(np.argmax(f50) == y),
                    })
                    count += 1
            # Match the frozen scorer's post-score state update over the same timestamp batch.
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
                raise RuntimeError("REES46_PAIR_CACHE_TRUNCATED")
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

    n = max(count, 1)
    observed_b1 = b1_sum / n
    expected_n = int(expected_metrics.get("formal_events", -1))
    expected_b1 = float(expected_metrics["metrics"]["B1_CURRENT_D28_NLL"])
    if count != expected_n or abs(observed_b1 - expected_b1) > 1e-12:
        raise RuntimeError("REES46_PAIR_EXTRACTION_DIVERGENCE")
    if event_arrays is not None and count != len(event_arrays["nll_hgb_cur"]):
        raise RuntimeError("REES46_HGB_EVENT_ARRAY_LENGTH_DIVERGENCE")
    return {"status": "PASS", "events": count, "m0_current_nll": m0_sum / n,
            "b1_current_nll": observed_b1,
            "hgb_event_array_alignment": "PASS" if event_arrays is not None else "NOT_SUPPLIED",
            "frozen_engine_sha256": hashlib.sha256(engine_path.read_bytes()).hexdigest()}
