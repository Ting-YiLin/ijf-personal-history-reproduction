from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd


MARKETS = ("GROCERY", "HM", "X5", "REES46")
BANDS = ("0", "1-2", "3-9", "10+")
SEED = 2026111002
REPS = 2000
PRIMARY_MODEL = {"GROCERY": "B1_PRIMARY", "HM": "B1_PRIMARY", "X5": "B1_CURRENT", "REES46": "B1_CURRENT_D28"}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def ece(confidence: np.ndarray, correct: np.ndarray) -> float:
    if len(confidence) == 0:
        return math.nan
    bins = np.minimum((confidence * 10).astype(int), 9)
    total = len(confidence)
    return float(sum(abs(float(confidence[bins == b].sum() - correct[bins == b].sum()))
                     for b in range(10)) / total)


def core_metrics(frame: pd.DataFrame, market: str, model: str, band: str) -> dict:
    q = frame if band == "ALL" else frame.loc[frame.depth_band.eq(band)]
    if q.empty:
        return {"market": market, "model_id": model, "depth_band": band, "events": 0,
                "groups": 0, "clusters": 0, "zero_history_share": None,
                "m0_nll": None, "b1_nll": None, "m0_minus_b1_nll": None,
                "m0_brier": None, "b1_brier": None, "m0_minus_b1_brier": None,
                "m0_ece": None, "b1_ece": None, "m0_accuracy": None, "b1_accuracy": None}
    m0n = float(q.m0_nll.mean()); b1n = float(q.b1_nll.mean())
    m0b = float(q.m0_brier.mean()); b1b = float(q.b1_brier.mean())
    return {"market": market, "model_id": model, "depth_band": band, "events": int(len(q)),
            "groups": int(q.task_id.nunique()), "clusters": int(q.cluster_id.nunique()),
            "zero_history_share": float(q.history_depth.eq(0).mean()),
            "m0_nll": m0n, "b1_nll": b1n, "m0_minus_b1_nll": m0n - b1n,
            "m0_brier": m0b, "b1_brier": b1b, "m0_minus_b1_brier": m0b - b1b,
            "m0_ece": ece(q.m0_confidence.to_numpy(float), q.m0_correct.to_numpy(float)),
            "b1_ece": ece(q.b1_confidence.to_numpy(float), q.b1_correct.to_numpy(float)),
            "m0_accuracy": float(q.m0_correct.mean()), "b1_accuracy": float(q.b1_correct.mean())}


def cluster_bootstrap(frame: pd.DataFrame, seed: int) -> np.ndarray:
    """2,000 paired household/user draws, event-weighted within each depth band."""
    bands = {name: i for i, name in enumerate(BANDS)}
    cluster_codes, uniques = pd.factorize(frame.cluster_id, sort=False)
    h = len(uniques)
    if h < 2:
        raise ValueError("V9_BOOTSTRAP_REQUIRES_AT_LEAST_TWO_CLUSTERS")
    band_code = frame.depth_band.map(bands).to_numpy(np.int8)
    delta = (frame.m0_nll.to_numpy(float) - frame.b1_nll.to_numpy(float))
    counts = np.zeros((h, len(BANDS)), dtype=np.float64)
    sums = np.zeros_like(counts)
    for j in range(len(BANDS)):
        mask = band_code == j
        counts[:, j] = np.bincount(cluster_codes[mask], minlength=h)
        sums[:, j] = np.bincount(cluster_codes[mask], weights=delta[mask], minlength=h)
    rng = np.random.default_rng(seed)
    draws = np.full((REPS, len(BANDS)), np.nan, dtype=np.float64)
    for rep in range(REPS):
        sampled = rng.integers(0, h, size=h)
        den = counts[sampled].sum(axis=0)
        num = sums[sampled].sum(axis=0)
        draws[rep] = np.divide(num, den, out=np.full(len(BANDS), np.nan), where=den > 0)
    return draws


def find_pair_artifact(run_root: Path, market: str) -> Path:
    candidates = {
        "GROCERY": [run_root / "GROCERY" / "PAIR_LOSSES_PRIVATE.csv.gz"],
        "HM": [run_root / "HM" / "PAIR_LOSSES_PRIVATE.csv.gz"],
        "X5": [run_root / "X5" / "H2_ORIGINAL" / "GENERATED_THIS_RUN" / "PAIR_LOSSES_PRIVATE.csv.gz"],
        "REES46": [run_root / "REES46" / "PAIR_LOSSES_PRIVATE.csv.gz"],
    }[market]
    return next((p for p in candidates if p.is_file()), candidates[0])


def add_model_rows(run_root: Path, out: Path) -> list[dict]:
    rows = []
    for market, path, source in [
        ("X5", run_root / "X5" / "H2_ORIGINAL" / "H2_RECEIPT.json", "X5_ORIGINAL_H2"),
        ("X5", run_root / "X5" / "H3_SENSITIVITY" / "ARM_METRICS.csv", "X5_POSTHOC_H3"),
        ("REES46", run_root / "REES46" / "metrics.json", "REES46_FROZEN_RAW_ENGINE"),
    ]:
        if not path.is_file():
            continue
        source_sha = sha(path)
        if path.name == "H2_RECEIPT.json":
            obj = json.loads(path.read_text(encoding="utf-8-sig"))
            for key, value in obj.get("replay", {}).get("means", {}).items():
                rows.append({"market": market, "model_id": key, "metric": "mean_nll", "value": value,
                             "evidence_tier": source, "source_sha256": source_sha})
        elif path.name == "ARM_METRICS.csv":
            data = pd.read_csv(path)
            for record in data.to_dict("records"):
                for key, value in record.items():
                    if key in {"setting", "model", "arm"}:
                        continue
                    if isinstance(value, (int, float, np.integer, np.floating)) and not pd.isna(value):
                        rows.append({"market": market, "model_id": str(record.get("setting", record.get("model", "H3_ARM"))),
                                     "metric": key, "value": float(value), "evidence_tier": source,
                                     "source_sha256": source_sha})
        else:
            obj = json.loads(path.read_text(encoding="utf-8-sig"))
            for key, value in obj.items():
                if isinstance(value, (int, float)):
                    rows.append({"market": market, "model_id": "REES46_PRIMARY", "metric": key,
                                 "value": value, "evidence_tier": source, "source_sha256": source_sha})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    out = run_root / "ANALYSIS"
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    loaded = {}
    sources = {}
    blockers = []
    for market in MARKETS:
        path = find_pair_artifact(run_root, market)
        if not path.is_file():
            blockers.append({"market": market, "status": "BLOCKED_PAIRED_EVENT_ARTIFACT_MISSING"})
            continue
        frame = pd.read_csv(path, compression="gzip", dtype={"cluster_id": "string", "task_id": "string",
                                                               "event_key": "string", "block_id": "string"})
        required = {"market", "model_id", "cluster_id", "task_id", "history_depth", "depth_band", "m0_nll",
                    "b1_nll", "m0_brier", "b1_brier", "m0_confidence", "m0_correct", "b1_confidence", "b1_correct"}
        if not required.issubset(frame.columns) or frame.empty:
            blockers.append({"market": market, "status": "FAILED_PAIRED_EVENT_SCHEMA_OR_EMPTY"})
            continue
        frame["history_depth"] = pd.to_numeric(frame.history_depth, errors="raise").astype(np.int64)
        for col in ("m0_nll", "b1_nll", "m0_brier", "b1_brier", "m0_confidence", "m0_correct", "b1_confidence", "b1_correct"):
            frame[col] = pd.to_numeric(frame[col], errors="raise")
        if set(frame.depth_band.unique()) - set(BANDS):
            blockers.append({"market": market, "status": "FAILED_UNKNOWN_DEPTH_BAND"})
            continue
        model = PRIMARY_MODEL[market]
        frame = frame.loc[frame.model_id.astype(str).eq(model)].copy()
        if frame.empty:
            blockers.append({"market": market, "status": "BLOCKED_PRIMARY_MODEL_NOT_PRESENT"})
            continue
        loaded[market] = frame
        sources[market] = {"artifact": path.name, "sha256": sha(path), "events": int(len(frame)),
                           "method_id": str(frame.method_id.iloc[0]), "model_id": model}

    metrics_rows = []
    depth_rows = []
    boot = {}
    for market, frame in loaded.items():
        model = PRIMARY_MODEL[market]
        metrics_rows.append(core_metrics(frame, market, model, "ALL"))
        for band in BANDS:
            depth_rows.append(core_metrics(frame, market, model, band))
        boot[market] = cluster_bootstrap(frame, SEED)

    model_rows = []
    if loaded:
        model_rows = add_model_rows(run_root, out)
        for row in metrics_rows:
            for metric in ("m0_nll", "b1_nll", "m0_minus_b1_nll", "m0_brier", "b1_brier", "m0_ece", "b1_ece"):
                model_rows.append({"market": row["market"], "model_id": row["model_id"], "metric": metric,
                                   "value": row.get(metric), "evidence_tier": "V10_RAW_RECOMPUTED_CANDIDATE",
                                   "source_sha256": sources[row["market"]]["sha256"]})

    common_weights = None
    standardized = []
    figure_rows = []
    decomposition = []
    if all(m in loaded for m in MARKETS):
        counts = np.asarray([[int((loaded[m].depth_band == band).sum()) for band in BANDS] for m in MARKETS], dtype=np.int64)
        shares = counts / counts.sum(axis=1, keepdims=True)
        common_weights = shares.mean(axis=0)
        for mi, market in enumerate(MARKETS):
            frame = loaded[market]
            point_gain = np.asarray([float((frame.loc[frame.depth_band.eq(b), "m0_nll"] - frame.loc[frame.depth_band.eq(b), "b1_nll"]).mean())
                                     if (frame.depth_band == b).any() else np.nan for b in BANDS])
            draws = boot[market]
            band_rows = []
            for bi, band in enumerate(BANDS):
                valid = draws[:, bi][np.isfinite(draws[:, bi])]
                lo, hi = (np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else [None, None])
                band_rows.append({"market": market, "band": band, "events": int(counts[mi, bi]),
                                  "share": float(shares[mi, bi]), "gain": float(point_gain[bi]),
                                  "ci_low": lo, "ci_high": hi, "bootstrap_reps_valid": int(len(valid)),
                                  "evidence_tier": "V10_RAW_RECOMPUTED_CANDIDATE"})
                figure_rows.append({"market": market, "band": band, "events": int(counts[mi, bi]),
                                    "share_pct": float(100 * shares[mi, bi]), "gain": float(point_gain[bi]),
                                    "ci_low": lo, "ci_high": hi, "source": "V10 fresh paired RAW event losses"})
            valid_std = draws @ common_weights
            lo, hi = np.quantile(valid_std[np.isfinite(valid_std)], [0.025, 0.975]).tolist()
            standardized.append({"market": market, "events": int(counts[mi].sum()),
                                 "standardized_gain": float(point_gain @ common_weights), "ci_low": float(lo),
                                 "ci_high": float(hi), "bootstrap_reps": REPS, "seed": SEED,
                                 "cluster_unit": "household/user", "target_weight_source": "mean of four fresh V10 market shares"})
            for rep in range(REPS):
                for bi, band in enumerate(BANDS):
                    figure_rows.append({"market": f"{market} bootstrap draw {rep+1}", "band": band,
                                        "events": "", "share_pct": "", "gain": float(draws[rep, bi]),
                                        "ci_low": "", "ci_high": "", "source": "V10 2,000 paired cluster draws"})
        for bi, band in enumerate(BANDS):
            figure_rows.append({"market": "Common target", "band": band, "events": "",
                                "share_pct": float(common_weights[bi] * 100), "gain": "", "ci_low": "",
                                "ci_high": "", "source": "mean of four fresh V10 market shares"})
        raw_overall = float(np.mean([sum(shares[mi, bi] * depth_rows[mi * 4 + bi]["m0_minus_b1_nll"]
                                         for bi in range(4)) for mi in range(4)]))
        std_overall = float(np.mean([row["standardized_gain"] for row in standardized]))
        decomposition.append({"component": "raw_equal-market_mean_gain", "value": raw_overall,
                              "formula": "mean_market(sum_band(market_depth_share * band_NLL_gain))"})
        decomposition.append({"component": "common-depth_standardized_equal-market_mean_gain", "value": std_overall,
                              "formula": "mean_market(sum_band(mean_four_market_depth_share * band_NLL_gain))"})
        decomposition.append({"component": "market_depth_composition_shift", "value": raw_overall - std_overall,
                              "formula": "raw_equal-market_mean_gain - common-depth_standardized_equal-market_mean_gain"})
        for m in MARKETS:
            mi = MARKETS.index(m)
            for bi, band in enumerate(BANDS):
                common_weights_row = {"market": m, "band": band, "events": int(counts[mi, bi]),
                                      "market_share": float(shares[mi, bi]), "common_weight": float(common_weights[bi]),
                                      "share_delta": float(shares[mi, bi] - common_weights[bi]),
                                      "band_gain": float(depth_rows[mi * 4 + bi]["m0_minus_b1_nll"])}
                decomposition.append({"component": "market_band_mix_detail", **common_weights_row})
    else:
        blockers.append({"market": "CROSS_MARKET", "status": "BLOCKED_NEEDS_ALL_FOUR_FRESH_EVENT_MATRICES"})

    if common_weights is not None:
        weights_rows = [{"band": band, "common_weight": float(common_weights[i]), "weight_method": "mean of four fresh V10 observed shares"}
                        for i, band in enumerate(BANDS)]
    else:
        weights_rows = []

    analysis_status = "PASS" if len(loaded) == 4 else ("PARTIAL" if loaded else "BLOCKED")
    write_csv(out / "TABLE1_MARKET_RESULTS.csv", metrics_rows)
    write_csv(out / "TABLE2_DEPTH_STRATIFIED.csv", depth_rows)
    write_csv(out / "FIG1_MODEL_COMPARISON_DATA.csv", model_rows)
    write_csv(out / "FIG2_STANDARDIZED_GAIN_DATA.csv", figure_rows)
    write_csv(out / "COMMON_DEPTH_WEIGHTS.csv", weights_rows)
    write_csv(out / "STANDARDIZED_GAINS.csv", standardized)
    write_csv(out / "COMPOSITION_DECOMPOSITION.csv", decomposition)
    write_csv(out / "DEPTH_GAIN_BOOTSTRAP_2000.csv", [
        {"market": market, "replicate": rep + 1, "band": band, "gain": float(boot[market][rep, bi]), "seed": SEED}
        for market in MARKETS if market in boot for rep in range(REPS) for bi, band in enumerate(BANDS)])
    write_csv(out / "S2_MARKET_MODEL_COMPARISON_SOURCE.csv", model_rows)
    write_csv(out / "S3_DEPTH_BAND_SOURCE.csv", depth_rows)
    write_csv(out / "S5_WINDOW_AND_HGB_SOURCE.csv", [row for row in model_rows
                                                      if row["market"] in {"X5", "REES46"}])
    write_csv(out / "S7_BOOTSTRAP_SOURCE.csv", standardized)
    status = {"status": analysis_status, "loaded_markets": list(loaded), "blockers": blockers,
              "sources": sources, "bootstrap_replicates": REPS, "bootstrap_seed": SEED,
              "interval": "paired event-weighted percentile 95% household/user cluster bootstrap",
              "private_event_artifacts_removed_after_aggregation": False,
              "paper_outputs": "DRAFT_NEW_NUMBERS_NOT_FOR_SUBMISSION",
              "unavailable_components": ["Fopt not recomputed", "X5/REES46 existing HGB evidence retained only where route emitted it"],
              "elapsed_seconds": round(time.time() - started, 3)}
    (out / "POSTPROCESS_STATUS.json").write_text(json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": analysis_status, "markets": len(loaded), "blockers": len(blockers),
                      "elapsed_seconds": status["elapsed_seconds"]}, sort_keys=True))
    return 0 if analysis_status == "PASS" else (3 if analysis_status == "PARTIAL" else 4)


if __name__ == "__main__":
    raise SystemExit(main())
