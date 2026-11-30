from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


REPS = 2000
SEED = 2026111002
WINDOW_NAMES = ["m0_cum_nll", "b1_cum_nll", "m0_current_nll", "b1_current_nll",
                "m0_lagged_nll", "b1_lagged_nll", "gain_cum", "gain_current", "gain_lagged",
                "i_current_cum", "i_current_lagged", "m0_current_minus_cum",
                "m0_current_minus_lagged", "b1_current_minus_cum", "b1_current_minus_lagged"]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def load_x5_engine(path: Path):
    spec = importlib.util.spec_from_file_location("v9_close_x5_frozen", str(path))
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader(); writer.writerows(rows)


def x5_windows(run_root: Path, engine_path: Path) -> tuple[list[dict], dict]:
    source = run_root / "X5" / "H2_ORIGINAL" / "GENERATED_THIS_RUN" / "X5_ORIGINAL_H2_LOSS_MATRIX.csv.gz"
    frame = pd.read_csv(source, compression="gzip", dtype={"cluster_id": "uint64"})
    if len(frame) != 1_189_643 or frame.cluster_id.nunique() != 299_525:
        raise RuntimeError("X5_WINDOW_SOURCE_POPULATION_MISMATCH")
    vectors = pd.DataFrame({
        "m0_cum_nll": frame.m0_cum_nll,
        "b1_cum_nll": frame.b1_cum_nll,
        "m0_current_nll": frame.m0_current_nll,
        "b1_current_nll": frame.b1_current_nll,
        "m0_lagged_nll": frame.m0_lagged_nll,
        "b1_lagged_nll": frame.b1_lagged_nll,
    })
    vectors["gain_cum"] = vectors.m0_cum_nll - vectors.b1_cum_nll
    vectors["gain_current"] = vectors.m0_current_nll - vectors.b1_current_nll
    vectors["gain_lagged"] = vectors.m0_lagged_nll - vectors.b1_lagged_nll
    vectors["i_current_cum"] = vectors.gain_current - vectors.gain_cum
    vectors["i_current_lagged"] = vectors.gain_current - vectors.gain_lagged
    vectors["m0_current_minus_cum"] = vectors.m0_current_nll - vectors.m0_cum_nll
    vectors["m0_current_minus_lagged"] = vectors.m0_current_nll - vectors.m0_lagged_nll
    vectors["b1_current_minus_cum"] = vectors.b1_current_nll - vectors.b1_cum_nll
    vectors["b1_current_minus_lagged"] = vectors.b1_current_nll - vectors.b1_lagged_nll
    engine = load_x5_engine(engine_path)
    boot = engine.cluster_bootstrap_multi(vectors[WINDOW_NAMES].to_numpy(float),
                                          frame.cluster_id.to_numpy(np.uint64), REPS, SEED)
    means = vectors[WINDOW_NAMES].mean(axis=0).to_numpy(float)
    rows = [{"market": "X5", "metric": name, "fresh_mean": float(means[i]),
             "ci_low": float(np.quantile(boot[:, i], .025)),
             "ci_high": float(np.quantile(boot[:, i], .975)), "events": len(frame),
             "household_clusters": int(frame.cluster_id.nunique()), "bootstrap_reps": REPS,
             "bootstrap_seed": SEED, "source_sha256": sha(source),
             "source_method": "V9_X5_ORIGINAL_H2", "classification": "ORIGINAL_H2_REPLAY"}
            for i, name in enumerate(WINDOW_NAMES)]
    return rows, {"source": source, "sha256": sha(source), "events": len(frame),
                  "household_clusters": int(frame.cluster_id.nunique())}


def top10_rows(run_root: Path) -> tuple[list[dict], list[dict]]:
    rows = []
    sources = []
    for market, rel in [
        ("X5", "H2_ORIGINAL/GENERATED_THIS_RUN/PAIR_LOSSES_PRIVATE.csv.gz"),
        ("REES46", "PAIR_LOSSES_PRIVATE.csv.gz"),
    ]:
        path = run_root / market / rel
        df = pd.read_csv(path, compression="gzip", usecols=["b1_confidence", "b1_correct"])
        n = len(df); k = max(1, min(n, int(round(.1 * n))))
        order = np.argsort(-df.b1_confidence.to_numpy(float), kind="mergesort")
        accuracy = float(df.b1_correct.to_numpy(float)[order[:k]].mean())
        rows.append({"market": market, "target_coverage": 0.1, "accepted_events": k,
                     "total_events": n, "actual_coverage": k / n,
                     "top10_accuracy": accuracy, "ranking": "descending confidence; stable mergesort; k=round(0.1*N)",
                     "source_sha256": sha(path), "method_id": "V9_FRESH_TOP10_CONFIDENCE"})
        sources.append({"market": market, "path": path, "sha256": sha(path)})
    return rows, sources


def run(run_root: Path, x5_engine: Path) -> dict:
    analysis = run_root / "ANALYSIS"
    rows, x5_source = x5_windows(run_root, x5_engine)
    rees_summary = analysis / "REES46_WINDOW_REPLAY" / "REES46_WINDOW_SUMMARY.csv"
    rees_receipt = analysis / "REES46_WINDOW_REPLAY" / "REES46_WINDOW_RECEIPT.json"
    if not rees_summary.is_file() or not rees_receipt.is_file():
        raise RuntimeError("REES46_FRESH_WINDOW_REPLAY_REQUIRED")
    rees_data = pd.read_csv(rees_summary)
    rees_receipt_obj = json.loads(rees_receipt.read_text(encoding="utf-8-sig"))
    for r in rees_data.to_dict("records"):
        rows.append({"market": "REES46", "metric": r["metric"], "fresh_mean": r["fresh_mean"],
                     "ci_low": r["ci_low"], "ci_high": r["ci_high"], "events": r["events"],
                     "household_clusters": r["household_clusters"], "bootstrap_reps": r["bootstrap_reps"],
                     "bootstrap_seed": r["bootstrap_seed"],
                     "source_sha256": rees_receipt_obj["outputs"]["REES46_WINDOW_PAIR_PRIVATE.csv.gz"],
                     "source_method": "V9_REES46_FRESH_CACHE_WINDOW_REPLAY",
                     "classification": "FRESH_CACHE_POST_SCORE_ANALYSIS"})
    rees_pair_path = analysis / "REES46_WINDOW_REPLAY" / "REES46_WINDOW_PAIR_PRIVATE.csv.gz"
    rees_pair = pd.read_csv(rees_pair_path, compression="gzip", dtype={"cluster_id": "uint64"})
    rees_vectors = pd.DataFrame({
        "m0_cum_nll": rees_pair.m0_cum,
        "b1_cum_nll": rees_pair.b1_cum,
        "m0_current_nll": rees_pair.m0_current,
        "b1_current_nll": rees_pair.b1_current,
        "m0_lagged_nll": rees_pair.m0_lagged,
        "b1_lagged_nll": rees_pair.b1_lagged,
    })
    rees_vectors["m0_current_minus_cum"] = rees_vectors.m0_current_nll - rees_vectors.m0_cum_nll
    rees_vectors["m0_current_minus_lagged"] = rees_vectors.m0_current_nll - rees_vectors.m0_lagged_nll
    rees_vectors["b1_current_minus_cum"] = rees_vectors.b1_current_nll - rees_vectors.b1_cum_nll
    rees_vectors["b1_current_minus_lagged"] = rees_vectors.b1_current_nll - rees_vectors.b1_lagged_nll
    cluster_ids, inverse = np.unique(rees_pair.cluster_id.to_numpy(np.uint64), return_inverse=True)
    cluster_counts = np.bincount(inverse, minlength=len(cluster_ids)).astype(float)
    rees_matrix = rees_vectors[["m0_current_minus_cum", "m0_current_minus_lagged",
                                "b1_current_minus_cum", "b1_current_minus_lagged"]].to_numpy(float)
    cluster_sums = np.column_stack([np.bincount(inverse, weights=rees_matrix[:, j], minlength=len(cluster_ids))
                                    for j in range(rees_matrix.shape[1])])
    rng = np.random.default_rng(SEED)
    rees_boot = np.empty((REPS, rees_matrix.shape[1]), dtype=float)
    for rep in range(REPS):
        ix = rng.integers(0, len(cluster_ids), size=len(cluster_ids))
        rees_boot[rep] = cluster_sums[ix].sum(axis=0) / cluster_counts[ix].sum()
    rees_mean = rees_matrix.mean(axis=0)
    for i, metric in enumerate(("m0_current_minus_cum", "m0_current_minus_lagged",
                                "b1_current_minus_cum", "b1_current_minus_lagged")):
        rows.append({"market": "REES46", "metric": metric, "fresh_mean": float(rees_mean[i]),
                     "ci_low": float(np.quantile(rees_boot[:, i], .025)),
                     "ci_high": float(np.quantile(rees_boot[:, i], .975)),
                     "events": len(rees_pair), "household_clusters": int(len(cluster_ids)),
                     "bootstrap_reps": REPS, "bootstrap_seed": SEED,
                     "source_sha256": sha(rees_pair_path),
                     "source_method": "V9_REES46_FRESH_CACHE_WINDOW_REPLAY",
                     "classification": "FRESH_CACHE_PAIRED_WINDOW_CONTRAST"})
    windows_path = analysis / "WINDOW_MODEL_COMPARISON.csv"
    write_csv(windows_path, rows)

    top10, top10_sources = top10_rows(run_root)
    top10_path = analysis / "FRESH_TOP10_ACCURACY.csv"
    write_csv(top10_path, top10)

    decomp = analysis / "COMPOSITION_DECOMPOSITION.csv"
    s9 = analysis / "S9_COMPOSITION_DECOMPOSITION_SOURCE.csv"
    shutil.copyfile(decomp, s9)
    depth = pd.read_csv(analysis / "TABLE2_DEPTH_STRATIFIED.csv")
    mix = {}
    for market in ("X5", "HM"):
        q = depth.loc[depth.market.eq(market)].set_index("depth_band").loc[["0", "1-2", "3-9", "10+"]]
        share = q.events.to_numpy(float) / q.events.sum()
        gain = q.m0_minus_b1_nll.to_numpy(float)
        mix[market] = (share, gain)
    sx, gx = mix["X5"]; sh, gh = mix["HM"]
    comp_terms = (sx - sh) * (gx + gh) / 2
    within_terms = (gx - gh) * (sx + sh) / 2
    observed_difference = float(np.sum(sx * gx) - np.sum(sh * gh))
    decomposition_rows = [{"component": "observed_X5_minus_HM_gain", "value": observed_difference,
                           "formula": "sum(X5_share*X5_band_gain)-sum(HM_share*HM_band_gain)"},
                          {"component": "X5_HM_COMP_EFFECT", "value": float(comp_terms.sum()),
                           "formula": "sum((X5_share-HM_share)*(X5_band_gain+HM_band_gain)/2)"},
                          {"component": "X5_HM_WITHIN_EFFECT", "value": float(within_terms.sum()),
                           "formula": "sum((X5_band_gain-HM_band_gain)*(X5_share+HM_share)/2)"}]
    for i, band in enumerate(("0", "1-2", "3-9", "10+")):
        decomposition_rows.append({"component": "band_contribution", "band": band,
                                   "composition_effect": float(comp_terms[i]),
                                   "within_effect": float(within_terms[i]),
                                   "formula": "symmetric Shapley decomposition by depth band"})
    decomp_x5_hm_path = analysis / "X5_HM_DEPTH_DECOMPOSITION_V9.csv"
    write_csv(decomp_x5_hm_path, decomposition_rows)
    report_path = run_root / "REES46" / "recomputed_science_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8-sig"))
    h4 = report["result"]["H4"]
    hgb_rows = [{"market": "REES46", "metric": "HGB_CURRENT_MINUS_CUM_NLL",
                 "fresh_mean": h4["hgb_current_minus_cum_nll"],
                 "ci_low": h4["bootstrap_ci"][0], "ci_high": h4["bootstrap_ci"][1],
                 "supported": h4["supported"], "events": report["result"]["formal_events"],
                 "source_sha256": sha(report_path), "classification": "FRESH_RAW_FROZEN_ENGINE"},
                {"market": "X5", "metric": "HGB_CURRENT_MINUS_CUM_NLL", "fresh_mean": "",
                 "ci_low": "", "ci_high": "", "supported": "NOT_RECOMPUTED",
                 "events": "", "source_sha256": "", "classification": "HGB_NOT_EMITTED_BY_X5_H2_ROUTE"}]
    hgb_path = analysis / "HGB_INFERENCE_SOURCE.csv"
    write_csv(hgb_path, hgb_rows)
    return {"status": "PASS", "window_rows": len(rows), "top10_rows": len(top10),
            "x5_window_source_sha256": x5_source["sha256"],
            "rees_window_receipt_sha256": sha(rees_receipt),
            "outputs": {p.name: sha(p) for p in (windows_path, top10_path, s9, decomp_x5_hm_path, hgb_path)},
            "recomputed_report_sha256": sha(report_path), "historical_results_used_as_input": False,
            "model_fit_performed": False}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", required=True, type=Path)
    p.add_argument("--x5-engine", required=True, type=Path)
    a = p.parse_args()
    receipt = run(a.run_root, a.x5_engine)
    (a.run_root / "ANALYSIS" / "V9_CLOSURE_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    receipt["receipt_sha256"] = sha(a.run_root / "ANALYSIS" / "V9_CLOSURE_RECEIPT.json")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
