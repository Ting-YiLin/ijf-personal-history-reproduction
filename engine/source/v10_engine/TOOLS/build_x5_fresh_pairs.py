#!/usr/bin/env python3
"""Build a private X5 event-pair table from this run's fresh outputs.

The HGB losses come from a same-run RAW refit. M0/B1 probabilities come from
the same run's R15 event cache. Event ordering is checked through household,
task, two-week block counts, and the fresh HGB aggregate metrics before any row
is written. The CSV is private and must never enter a return archive.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def nll_file(path: Path, n: int) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        p = np.asarray(z["p"], dtype=np.float64)
        nll = np.asarray(z["nll"], dtype=np.float64)
    if p.shape != (n, 6) or nll.shape != (n,) or not np.isfinite(p).all() or not np.isfinite(nll).all():
        raise RuntimeError("INVALID_MODEL_EVENT_ARRAY:" + path.name)
    if (p < 0).any() or not np.allclose(p.sum(1), 1.0, atol=1e-12, rtol=0):
        raise RuntimeError("INVALID_MODEL_PROBABILITY:" + path.name)
    return p, nll


def calibration(p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    conf = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(np.int8)
    brier = np.square(p).sum(axis=1) - 2.0 * p[np.arange(len(y)), y] + 1.0
    return conf, correct, brier, -np.log(np.maximum(p[np.arange(len(y)), y], 1e-15))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r15-market", required=True, type=Path)
    ap.add_argument("--x5-fresh", required=True, type=Path)
    ap.add_argument("--x5-baseline-array", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    r15 = a.r15_market.resolve()
    fresh = a.x5_fresh.resolve()
    baseline_path = a.x5_baseline_array.resolve()
    out = a.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    meta_path = r15 / "EVAL_META_PRIVATE.npz"
    private_npz = fresh / "PRIVATE_DO_NOT_PUBLISH" / "X5_EVENT_LOSSES_PRIVATE.npz"
    model_metrics = fresh / "SHAREABLE_AGGREGATES_REVIEW_RIGHTS" / "X5_FRESH_RAW_MODEL_METRICS.csv"
    baseline_receipt = baseline_path.with_suffix(".receipt.json")
    for p in (meta_path, private_npz, model_metrics, baseline_path, baseline_receipt):
        if not p.is_file():
            raise FileNotFoundError("REQUIRED_FRESH_X5_INPUT_MISSING:" + p.name)

    with np.load(meta_path, allow_pickle=False) as z:
        meta = {k: np.asarray(z[k]) for k in ("key", "hh", "task", "depth", "y", "timeblock")}
    with np.load(private_npz, allow_pickle=False) as z:
        raw = {k: np.asarray(z[k]) for k in ("hh", "task", "block", "nll_hgb_cur", "nll_hgb_cum",
                                              "nll_cum", "nll_cur", "nll_lag")}
    with np.load(baseline_path, allow_pickle=False) as z:
        baseline = {k: np.asarray(z[k]) for k in ("hh", "task", "week", "y", "depth", "h0_nll", "f50_nll",
                                                   "h0_brier", "f50_brier", "h0_confidence", "f50_confidence",
                                                   "h0_correct", "f50_correct")}
    baseline_summary = json.loads(baseline_receipt.read_text(encoding="utf-8-sig"))
    n = len(meta["y"])
    if n != 1_189_643 or any(len(v) != n for v in meta.values()) or any(len(v) != n for v in raw.values()) or any(len(v) != n for v in baseline.values()):
        raise RuntimeError("X5_FRESH_EVENT_COUNT_OR_SHAPE")
    if not np.array_equal(raw["hh"], meta["hh"]) or not np.array_equal(raw["task"], meta["task"]):
        raise RuntimeError("X5_FRESH_EVENT_CLUSTER_TASK_ALIGNMENT")
    if baseline_summary.get("status") != "PASS_X5_H0_F50_FRESH_RAW" or not np.array_equal(baseline["hh"], meta["hh"]) \
            or not np.array_equal(baseline["task"], meta["task"]) or not np.array_equal(baseline["week"], meta["timeblock"]) \
            or not np.array_equal(baseline["y"], meta["y"]) or not np.array_equal(baseline["depth"], meta["depth"]):
        raise RuntimeError("X5_FRESH_H0_F50_EVENT_IDENTITY_MISMATCH")

    # X5's HGB route records three two-week blocks; R15 stores weeks 11--16.
    expected_blocks = np.select([meta["timeblock"] <= 12, meta["timeblock"] <= 14], [0, 1], default=2)
    if not np.array_equal(raw["block"].astype(np.int8), expected_blocks.astype(np.int8)):
        raise RuntimeError("X5_FRESH_TWO_WEEK_BLOCK_ALIGNMENT")
    metric_rows = list(csv.DictReader(model_metrics.open(encoding="utf-8-sig", newline="")))
    for block_ix, name in enumerate(("A", "B", "C")):
        mask = raw["block"] == block_ix
        for model, col in (("HGB_CURRENT_D28", "nll_hgb_cur"),
                           ("HGB_CUM", "nll_hgb_cum")):
            row = next((r for r in metric_rows if r.get("scope") == "block" and r.get("block") == name
                        and r.get("model") == model and r.get("metric") == "mean_nll"), None)
            if row is None or not np.isclose(float(raw[col][mask].mean()), float(row["value"]), atol=1e-8, rtol=0):
                raise RuntimeError("X5_FRESH_HGB_BLOCK_ANCHOR:" + name + ":" + model)

    files = r15 / "EVAL_PROBS_PRIVATE"
    m0, m0_nll = nll_file(files / "M0_D28.npz", n)
    b1, b1_nll = nll_file(files / "B1_HIST_D28.npz", n)
    _, m0_cum = nll_file(files / "M0_CUM.npz", n)
    _, m0_old = nll_file(files / "M0_OLD.npz", n)
    # Window contrasts in the R16 tables use the frozen historical B1 arms.
    # The MATCH arms are a different counterfactual design and must not be
    # substituted into the event-paired decomposition.  The fresh X5 frozen
    # engine emits the same pre-outcome B1 HIST losses; prove event identity
    # against the same-run R15 arrays before using those values.
    hist_paths = {"cum": files / "B1_HIST_CUM.npz", "cur": files / "B1_HIST_D28.npz",
                  "lag": files / "B1_HIST_OLD.npz"}
    hist_nll = {name: nll_file(path, n)[1] for name, path in hist_paths.items()}
    if not np.array_equal(raw["hh"], meta["hh"]) or not np.array_equal(raw["task"], meta["task"]):
        raise RuntimeError("X5_FRESH_HIST_EVENT_IDENTITY_MISMATCH")
    for key, hist in (("nll_cum", hist_nll["cum"]), ("nll_cur", hist_nll["cur"]),
                      ("nll_lag", hist_nll["lag"])):
        if raw[key].shape != (n,) or not np.isfinite(raw[key]).all() or not np.allclose(raw[key], hist, atol=1e-12, rtol=0):
            raise RuntimeError("X5_FRESH_FROZEN_B1_HIST_ANCHOR:" + key)
    b1_cum, b1_lag = raw["nll_cum"], raw["nll_lag"]
    m0_conf, m0_correct, m0_brier, m0_calc = calibration(m0, meta["y"])
    b1_conf, b1_correct, b1_brier, b1_calc = calibration(b1, meta["y"])
    if not np.allclose(m0_nll, m0_calc, atol=1e-12, rtol=0) or not np.allclose(b1_nll, b1_calc, atol=1e-12, rtol=0):
        raise RuntimeError("X5_FRESH_SCORE_RECALC")

    band = np.select([meta["depth"] == 0, meta["depth"] <= 2, meta["depth"] <= 9],
                     ["0", "1-2", "3-9"], default="10+")
    columns = ["market", "method_id", "model_id", "event_key", "cluster_id", "task_id", "block_id",
               "history_depth", "depth_band", "y", "m0_nll", "b1_nll", "m0_nll_cum", "m0_nll_current",
               "m0_nll_lagged", "b1_nll_cum", "b1_nll_current", "b1_nll_lagged", "m0_brier", "b1_brier",
               "h0_nll", "f50_nll", "hgb_current_nll", "hgb_cum_nll", "h0_brier", "f50_brier",
               "m0_confidence", "m0_correct", "b1_confidence", "b1_correct", "h0_confidence", "h0_correct",
               "f50_confidence", "f50_correct"]
    with gzip.open(out, "wt", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for i in range(n):
            w.writerow({
                "market": "X5", "method_id": "R16_PROVIDER_RAW_PLUS_FROZEN_PREOUTCOME_DESIGN",
                "model_id": "B1_CURRENT", "event_key": int(meta["key"][i]), "cluster_id": int(meta["hh"][i]),
                "task_id": int(meta["task"][i]), "block_id": int(meta["timeblock"][i]),
                "history_depth": int(meta["depth"][i]), "depth_band": str(band[i]), "y": int(meta["y"][i]),
                "m0_nll": float(m0_nll[i]), "b1_nll": float(b1_nll[i]),
                "m0_nll_cum": float(m0_cum[i]), "m0_nll_current": float(m0_nll[i]),
                "m0_nll_lagged": float(m0_old[i]), "b1_nll_cum": float(b1_cum[i]),
                "b1_nll_current": float(b1_nll[i]), "b1_nll_lagged": float(b1_lag[i]),
                "m0_brier": float(m0_brier[i]), "b1_brier": float(b1_brier[i]),
                "h0_nll": float(baseline["h0_nll"][i]), "f50_nll": float(baseline["f50_nll"][i]),
                "hgb_current_nll": float(raw["nll_hgb_cur"][i]), "hgb_cum_nll": float(raw["nll_hgb_cum"][i]),
                "h0_brier": float(baseline["h0_brier"][i]), "f50_brier": float(baseline["f50_brier"][i]),
                "m0_confidence": float(m0_conf[i]), "m0_correct": int(m0_correct[i]),
                "b1_confidence": float(b1_conf[i]), "b1_correct": int(b1_correct[i]),
                "h0_confidence": float(baseline["h0_confidence"][i]), "h0_correct": int(baseline["h0_correct"][i]),
                "f50_confidence": float(baseline["f50_confidence"][i]), "f50_correct": int(baseline["f50_correct"][i]),
            })

    receipt = {
        "status": "PASS_FRESH_PRIVATE_PAIR_BUILD", "market": "X5", "events": n,
        "unique_event_keys": int(len(np.unique(meta["key"]))), "households": int(len(np.unique(meta["hh"]))),
        "tasks": int(len(np.unique(meta["task"]))), "event_cluster_task_alignment": "PASS",
        "two_week_block_counts": {name: int(np.sum(raw["block"] == i)) for i, name in enumerate(("A", "B", "C"))},
        "hgb_block_anchor_tolerance": 1e-8, "m0_b1_probabilities_recalculated": True,
        "source_sha256": {"r15_meta": sha(meta_path), "r15_model_outputs": sha(files / "B1_HIST_D28.npz"),
                           "r15_b1_hist_cum": sha(hist_paths["cum"]), "r15_b1_hist_old": sha(hist_paths["lag"]),
                           "pair_builder_code": sha(Path(__file__).resolve()),
                           "fresh_x5_event_losses": sha(private_npz), "fresh_x5_metrics": sha(model_metrics),
                           "fresh_x5_h0_f50_arrays": sha(baseline_path), "fresh_x5_h0_f50_receipt": sha(baseline_receipt)},
        "b1_window_arm_source": "same-run fresh frozen-engine nll_cum/nll_cur/nll_lag; 1e-12 aligned to R15 B1_HIST_CUM/D28/OLD",
        "output_sha256": sha(out), "output_bytes": out.stat().st_size,
        "privacy": "PRIVATE_EVENT_LEVEL_DATA_DO_NOT_INCLUDE_IN_RETURN_ARCHIVE",
    }
    receipt_path = out.with_suffix(".receipt.json")
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "events": n, "output_sha256": receipt["output_sha256"],
                      "bytes": receipt["output_bytes"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
