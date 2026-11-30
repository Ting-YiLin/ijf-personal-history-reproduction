from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

MARKETS = ("GROCERY", "HM", "X5", "REES46")
BANDS = ("0", "1-2", "3-9", "10+")
SEED = 2026111002
REPS = 2000
ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def read_csv_or_empty(path: Path) -> pd.DataFrame:
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def pair_path(run: Path, market: str) -> Path:
    return {
        "GROCERY": run / "GROCERY" / "PAIR_LOSSES_PRIVATE.csv.gz",
        "HM": run / "HM" / "PAIR_LOSSES_PRIVATE.csv.gz",
        "X5": run / "X5" / "PAIR_LOSSES_PRIVATE.csv.gz",
        "REES46": run / "REES46" / "PAIR_LOSSES_PRIVATE.csv.gz",
    }[market]


def ece(conf: np.ndarray, correct: np.ndarray) -> float | None:
    if len(conf) == 0:
        return None
    b = np.minimum((conf * 10).astype(int), 9)
    return float(sum(abs(float(conf[b == i].sum() - correct[b == i].sum())) for i in range(10)) / len(conf))


def model_metric(frame: pd.DataFrame, model: str, nll_col: str, brier_col: str | None,
                 conf_col: str | None, correct_col: str | None, artifact: str, source_sha: str) -> dict:
    out = {"market": str(frame.market.iloc[0]), "model_id": model, "events": int(len(frame)),
           "clusters": int(frame.cluster_id.nunique()), "tasks": int(frame.task_id.nunique()),
           "nll": float(pd.to_numeric(frame[nll_col], errors="raise").mean()),
           "source_artifact": artifact, "source_sha256": source_sha}
    out["brier"] = float(pd.to_numeric(frame[brier_col], errors="raise").mean()) if brier_col and brier_col in frame else None
    if conf_col and correct_col and conf_col in frame and correct_col in frame:
        conf = pd.to_numeric(frame[conf_col], errors="raise").to_numpy(float)
        correct = pd.to_numeric(frame[correct_col], errors="raise").to_numpy(float)
        out["accuracy"] = float(correct.mean())
        out["ece"] = ece(conf, correct)
    else:
        out["accuracy"] = None
        out["ece"] = None
    return out


def bootstrap_event_cluster(values: np.ndarray, cluster: np.ndarray, seed: int) -> np.ndarray:
    codes, uniques = pd.factorize(cluster, sort=False)
    h = len(uniques)
    counts = np.bincount(codes, minlength=h).astype(np.float64)
    sums = np.bincount(codes, weights=values, minlength=h).astype(np.float64)
    rng = np.random.default_rng(seed)
    result = np.empty(REPS, dtype=np.float64)
    for r in range(REPS):
        sample = rng.integers(0, h, size=h)
        result[r] = sums[sample].sum() / counts[sample].sum()
    return result


def score_all_models(frames: dict[str, pd.DataFrame], artifacts: dict[str, tuple[str, str]]) -> list[dict]:
    specs = {
        "M0": ("m0_nll", "m0_brier", "m0_confidence", "m0_correct"),
        "B1": ("b1_nll", "b1_brier", "b1_confidence", "b1_correct"),
        "H0": ("h0_nll", "h0_brier", "h0_confidence", "h0_correct"),
        "F50": ("f50_nll", "f50_brier", "f50_confidence", "f50_correct"),
    }
    rows = []
    for market, frame in frames.items():
        art, digest = artifacts[market]
        for model, cols in specs.items():
            if cols[0] in frame:
                rows.append(model_metric(frame, model, *cols, art, digest))
        if market == "X5":
            for model, col, brier in (("FOPT", "fopt_nll", "fopt_brier"),):
                if col in frame:
                    rows.append(model_metric(frame, model, col, brier, "fopt_confidence", "fopt_correct", art, digest))
            x5 = frame
            h2 = x5.loc[x5.hgb_current_nll.notna()] if "hgb_current_nll" in x5 else x5.iloc[0:0]
            if not h2.empty:
                rows.append(model_metric(h2, "HGB_CURRENT", "hgb_current_nll", None, None, None, art, digest))
                rows.append(model_metric(h2, "HGB_CUM", "hgb_cum_nll", None, None, None, art, digest))
        if market == "REES46" and "hgb_current_nll" in frame:
            hgb = frame.loc[pd.to_numeric(frame.hgb_current_nll, errors="coerce").notna()]
            if not hgb.empty:
                for model, col in (("HGB_CURRENT", "hgb_current_nll"), ("HGB_CUM", "hgb_cum_nll")):
                    rows.append(model_metric(hgb, model, col, None, None, None, art, digest))
    return rows


def compute_windows(frames: dict[str, pd.DataFrame], run: Path) -> list[dict]:
    rows = []
    for market in ("X5", "REES46"):
        frame = frames.get(market)
        if frame is None:
            continue
        cols = [f"m0_nll_{w}" for w in ("cum", "current", "lagged")] + [f"b1_nll_{w}" for w in ("cum", "current", "lagged")]
        if not set(cols).issubset(frame.columns):
            continue
        x = frame[cols].apply(pd.to_numeric, errors="raise")
        gains = {w: x[f"m0_nll_{w}"] - x[f"b1_nll_{w}"] for w in ("cum", "current", "lagged")}
        i_cum = (gains["current"] - gains["cum"]).to_numpy(float)
        i_lag = (gains["current"] - gains["lagged"]).to_numpy(float)
        boot_a = bootstrap_event_cluster(i_cum, frame.cluster_id.astype(str).to_numpy(), SEED)
        boot_b = bootstrap_event_cluster(i_lag, frame.cluster_id.astype(str).to_numpy(), SEED + 1)
        for window in ("cum", "current", "lagged"):
            rows.append({"market": market, "window": window,
                         "m0_nll": float(x[f"m0_nll_{window}"].mean()),
                         "b1_nll": float(x[f"b1_nll_{window}"].mean()),
                         "gain_m0_minus_b1": float(gains[window].mean()),
                         "current_minus_window_interaction": None if window == "current" else float((gains["current"]-gains[window]).mean()),
                         "ci_low": None if window == "current" else float(np.quantile(boot_a if window == "cum" else boot_b, .025)),
                         "ci_high": None if window == "current" else float(np.quantile(boot_a if window == "cum" else boot_b, .975)),
                         "bootstrap_reps": REPS, "seed": SEED if window == "cum" else SEED+1,
                         "cluster_unit": "household" if market == "X5" else "user",
                         "source": "same-run provider RAW paired event predictions"})
    return rows


def compute_s8(run: Path) -> tuple[list[dict], list[dict], list[dict]]:
    t2 = pd.read_csv(run / "ANALYSIS" / "TABLE2_DEPTH_STRATIFIED.csv")
    depth = {}
    for market in MARKETS:
        sub = t2.loc[t2.market.eq(market)].set_index("depth_band")
        n = np.asarray([float(sub.loc[b, "events"]) for b in BANDS])
        w = n / n.sum()
        g = np.asarray([float(sub.loc[b, "m0_minus_b1_nll"]) for b in BANDS])
        depth[market] = (w, g, n)
    matrix = []
    for curve_market in MARKETS:
        curve = depth[curve_market][1]
        for share_market in MARKETS:
            weights = depth[share_market][0]
            matrix.append({"gain_curve_market": curve_market, "share_market": share_market,
                           "mean_gain": float(weights @ curve),
                           "formula": "sum_d(share_share_market,d * gain_curve_market,d)"})
    pairs = []
    for a, b in (("GROCERY", "HM"), ("GROCERY", "X5"), ("GROCERY", "REES46"),
                 ("HM", "X5"), ("HM", "REES46"), ("X5", "REES46")):
        wa, ga, _ = depth[a]; wb, gb, _ = depth[b]
        total = float(wa @ ga - wb @ gb)
        comp = float(np.sum((wa-wb) * (ga+gb) / 2.0))
        within = float(np.sum(((wa+wb)/2.0) * (ga-gb)))
        pairs.append({"market_a": a, "market_b": b, "total_gain_difference": total,
                      "composition_effect": comp, "within_band_effect": within,
                      "closure_error": total-comp-within,
                      "formula": "sum((wa-wb)*(ga+gb)/2) + sum((wa+wb)/2*(ga-gb))"})
    # Independent deterministic permutations of the already generated within-market cluster draws.
    boot_source = pd.read_csv(run / "ANALYSIS" / "DEPTH_GAIN_BOOTSTRAP_2000.csv")
    boot_arrays = {}
    for market in MARKETS:
        sub = boot_source.loc[boot_source.market.eq(market)]
        arr = np.full((REPS, 4), np.nan)
        for i, band in enumerate(BANDS):
            z = sub.loc[sub.band.eq(band)].sort_values("replicate").gain.to_numpy(float)
            arr[:, i] = z
        if market != MARKETS[0]:
            perm = np.random.default_rng(SEED + MARKETS.index(market)).permutation(REPS)
            arr = arr[perm]
        boot_arrays[market] = arr
    for row in pairs:
        a, b = row["market_a"], row["market_b"]
        wa, _, _ = depth[a]; wb, _, _ = depth[b]
        da = boot_arrays[a]; db = boot_arrays[b]
        total = da @ wa - db @ wb
        comp = np.sum((wa-wb) * (da+db) / 2.0, axis=1)
        within = np.sum(((wa+wb)/2.0) * (da-db), axis=1)
        valid = np.isfinite(total) & np.isfinite(comp) & np.isfinite(within)
        n_valid = int(valid.sum())
        if n_valid == 0:
            raise ValueError(f"S8_NO_VALID_DRAWS:{a}:{b}")
        total, comp, within = total[valid], comp[valid], within[valid]
        row.update({"bootstrap_valid_draws": n_valid, "bootstrap_invalid_draws": REPS - n_valid})
        row.update({"total_ci_low": float(np.quantile(total, .025)), "total_ci_high": float(np.quantile(total, .975)),
                    "composition_ci_low": float(np.quantile(comp, .025)), "composition_ci_high": float(np.quantile(comp, .975)),
                    "within_band_ci_low": float(np.quantile(within, .025)), "within_band_ci_high": float(np.quantile(within, .975)),
                    "bootstrap_reps": REPS, "seed": SEED, "interval_note": "independent deterministic permutation of each market's paired user/household bootstrap draws; shares fixed"})
    lomo = []
    for held in MARKETS:
        others = [m for m in MARKETS if m != held]
        shares = depth[held][0]
        curve = np.mean([depth[m][1] for m in others], axis=0)
        prediction = float(shares @ curve)
        observed = float(shares @ depth[held][1])
        lomo.append({"held_out_market": held, "prediction": prediction, "observed_gain": observed,
                     "prediction_minus_observed": prediction-observed,
                     "formula": "held-out shares dot simple mean of other three within-band gain curves",
                     "D0_gain_is_zero": all(abs(float(depth[m][1][0])) < 1e-15 for m in MARKETS),
                     "interval": "not computed per frozen R11 S8 protocol; four markets do not support a transport test"})
    return matrix, pairs, lomo


def compute_h1_h5(frames: dict[str, pd.DataFrame]) -> tuple[list[dict], dict]:
    rows = []
    for market in ("X5", "REES46"):
        frame = frames.get(market)
        if frame is None or "b1_confidence" not in frame or "b1_correct" not in frame:
            continue
        confidence = pd.to_numeric(frame.b1_confidence, errors="raise").to_numpy(float)
        correct = pd.to_numeric(frame.b1_correct, errors="raise").to_numpy(float)
        k = max(1, int(round(.10 * len(frame))))
        # Event rows are already in frozen stable score order; mergesort preserves that order on confidence ties.
        order = np.argsort(-confidence, kind="mergesort")
        rows.append({"market": market, "events": len(frame), "full_accuracy": float(correct.mean()),
                     "top10_events": k, "top10_accuracy": float(correct[order[:k]].mean()),
                     "ranking": "descending frozen B1 max probability; stable mergesort for equal confidence"})
    x5 = frames.get("X5")
    h5 = {}
    if x5 is not None:
        x = x5.copy()
        x["week"] = pd.to_numeric(x.block_id, errors="raise").astype(int)
        x["nll"] = pd.to_numeric(x.b1_nll, errors="raise")
        x["two_week_block"] = np.select([x.week.between(11,12), x.week.between(13,14), x.week.between(15,16)], ["A","B","C"], default="OUT")
        task = x.loc[x.two_week_block.ne("OUT")].groupby(["task_id","two_week_block"],as_index=False).agg(events=("nll","size"),mean_nll=("nll","mean"))
        piv = task.pivot(index="task_id",columns="two_week_block",values="mean_nll")
        n_piv = task.pivot(index="task_id",columns="two_week_block",values="events")
        qualified = n_piv.reindex(columns=["A","B","C"]).ge(20).all(axis=1) & piv.reindex(columns=["A","B","C"]).notna().all(axis=1)
        piv = piv.loc[qualified, ["A","B","C"]]
        if len(piv) >= 3:
            pairs = [("A","B"),("A","C"),("B","C")]
            point = [float(spearmanr(piv[a].to_numpy(),piv[b].to_numpy()).statistic) for a,b in pairs]
            values = np.asarray(piv, dtype=np.float64)
            rng = np.random.default_rng(SEED)
            draw = np.empty(REPS)
            for rep in range(REPS):
                sample = values[rng.integers(0,len(values),size=len(values))]
                draw[rep] = np.mean([spearmanr(sample[:,i],sample[:,j]).statistic for i,j in ((0,1),(0,2),(1,2))])
            h5 = {"status":"FRESH_RECOMPUTED", "qualified_tasks":int(len(piv)),
                  "spearman_a_b":point[0],"spearman_a_c":point[1],"spearman_b_c":point[2],
                  "mean_three_pair_spearman":float(np.mean(point)),"ci_low":float(np.quantile(draw,.025)),
                  "ci_high":float(np.quantile(draw,.975)),"bootstrap_reps":REPS,"seed":SEED,
                  "qualification":"at least 20 scored events in each of weeks 11-12, 13-14, 15-16",
                  "source":"same-run X5 B1 paired RAW event NLL"}
        else:
            h5 = {"status":"BLOCKED_METHOD","qualified_tasks":int(len(piv)),"reason":"fewer than three qualified tasks for Spearman ranking"}
    return rows, h5


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True, type=Path)
    args = ap.parse_args()
    run = args.run_root.resolve()
    out = run / "ANALYSIS"
    out.mkdir(parents=True, exist_ok=True)
    matrix_path = ROOT / "EVIDENCE" / "V10_AFFECTED_180_CLAIM_RERUN_MATRIX.csv"
    if not matrix_path.is_file():
        raise FileNotFoundError("V10_AFFECTED_180_CLAIM_RERUN_MATRIX.csv missing")
    claim_matrix = pd.read_csv(matrix_path, dtype=str, keep_default_na=False)
    if len(claim_matrix) != 180 or claim_matrix.claim_id.nunique() != 180:
        raise ValueError("V10 claim matrix is not exactly 180 unique claims")

    frames: dict[str, pd.DataFrame] = {}
    artifact_sha: dict[str, tuple[str, str]] = {}
    missing_markets = []
    for market in MARKETS:
        path = pair_path(run, market)
        if not path.is_file():
            missing_markets.append(market)
            continue
        frame = pd.read_csv(path, compression="gzip", dtype={"cluster_id":"string","task_id":"string","event_key":"string","block_id":"string"})
        if frame.empty or frame.event_key.duplicated().any():
            raise ValueError(f"{market}_FRESH_PAIR_EVENTS_EMPTY_OR_DUPLICATED")
        frames[market] = frame
        artifact_sha[market] = (path.relative_to(run).as_posix(), sha(path))

    model_rows = score_all_models(frames, artifact_sha)
    write_rows(out / "TABLE1_ALL_MODELS.csv", model_rows)
    write_rows(out / "S2_FRESH_RAW_MODEL_COMPARISON_SOURCE.csv", model_rows)
    window_rows = compute_windows(frames, run)
    write_rows(out / "S6_WINDOW_INTERACTION_FRESH.csv", window_rows)
    s8_matrix, s8_pairs, lomo = compute_s8(run) if len(frames) == 4 else ([], [], [])
    write_rows(out / "S8_COMPOSITION_MATRIX_FRESH.csv", s8_matrix)
    write_rows(out / "S8_PAIRWISE_DECOMPOSITION_FRESH.csv", s8_pairs)
    write_rows(out / "S8_LOMO_FRESH.csv", lomo)
    h1_rows, h5 = compute_h1_h5(frames)
    write_rows(out / "S10_H1_H5_FRESH.csv", h1_rows)
    (out / "H5_RESULT.json").write_text(json.dumps(h5,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

    model_map = {(r["market"],r["model_id"]):r for r in model_rows}
    depth_t = read_csv_or_empty(out / "TABLE2_DEPTH_STRATIFIED.csv")
    std_t = read_csv_or_empty(out / "STANDARDIZED_GAINS.csv")
    weights_t = read_csv_or_empty(out / "COMMON_DEPTH_WEIGHTS.csv")
    s8pair_map = {(r["market_a"],r["market_b"]):r for r in s8_pairs}
    lomo_map = {r["held_out_market"]:r for r in lomo}
    base_receipts = {m:load_json(run/m/"RECEIPT.json") for m in MARKETS}
    x5h2 = load_json(run/"X5"/"H2_ORIGINAL"/"H2_RECEIPT.json")
    x5replay = load_json(run/"X5"/"H2_ORIGINAL"/"GENERATED_THIS_RUN"/"REPLAY_RECEIPT.json")
    fopt = load_json(run/"X5"/"H2_ORIGINAL"/"GENERATED_THIS_RUN"/"FOPT_TUNE_RECEIPT.json")
    rees_metrics = load_json(run/"REES46"/"metrics.json")
    standard_map = {str(r.market):r for r in std_t.itertuples(index=False)} if not std_t.empty else {}
    depth_map = {}
    if not depth_t.empty:
        for row in depth_t.to_dict("records"):
            depth_map[(str(row["market"]),str(row["depth_band"]))]=row
    h3_path = run/"X5"/"H3_SENSITIVITY"/"ARM_METRICS.csv"
    h3_rows = pd.read_csv(h3_path).to_dict("records") if h3_path.is_file() else []
    h3map={str(r.get("setting",r.get("model",r.get("arm","")))):r for r in h3_rows}
    h3_v10_path=run/"ANALYSIS"/"V10_H3_PAIRED_CI.csv"
    h3_v10_rows=pd.read_csv(h3_v10_path).to_dict("records") if h3_v10_path.is_file() else []
    lambda_data={}
    hm_lambda=run/"HM"/"HM_LAMBDA_AUDIT.csv"
    if hm_lambda.is_file():
        d=pd.read_csv(hm_lambda);lambda_data["HM"]={"total":len(d),"fitted":int((~d.fresh_fallback_used.astype(bool)).sum()),
            "lower":int(((d.fresh_lambda_from_raw_tune==.5)&(~d.fresh_fallback_used.astype(bool))).sum()),"source":hm_lambda}
    rees_ld=rees_metrics
    lambda_data["REES46"]={"total":int(rees_ld.get("lambda_grid_cells",0)),"fitted":int(rees_ld.get("lambda_fitted_cells",0)),
                            "lower":int(rees_ld.get("lambda_at_lower_bound_cells",0)),"source":run/"REES46"/"metrics.json"}
    x5_flags=run/"X5"/"SHAREABLE_AGGREGATES_REVIEW_RIGHTS"/"X5_LAMBDA_FITTED_FALLBACK_ORIGIN.csv"
    if x5_flags.is_file():
        lambda_df=pd.read_csv(x5_flags)
        fitted=lambda_df.lambda_source.astype(str).eq("FITTED_TUNE")
        x5_lower=int(((pd.to_numeric(lambda_df.selected_lambda_new_candidate,errors="raise")==.5)&fitted).sum())
        lambda_data["X5"]={"total":int(len(lambda_df)),"fitted":int(fitted.sum()),
                            "fallback":int((~fitted).sum()),"lower":x5_lower,
                            "source":sha(x5_flags),"artifact":"X5/SHAREABLE_AGGREGATES_REVIEW_RIGHTS/X5_LAMBDA_FITTED_FALLBACK_ORIGIN.csv",
                            "source_policy":"fresh provider RAW plus frozen pre-outcome design"}

    values: dict[str, tuple[float|int|None,str,str,str]] = {}
    def put(cid: str, val, artifact: str, method: str, reason: str=""):
        if val is not None and (isinstance(val,float) and not math.isfinite(val)):
            return
        values[cid]=(val,artifact,method,reason)
    # Population and baseline metrics all use the same fresh event rows.
    for _, r in claim_matrix.iterrows():
        cid=r.claim_id; m=r.market; section=r.section; metric=r.metric
        if section=="POPULATION" and m in frames:
            f=frames[m]
            v={"eligible_events":len(f),"unique_consumer_clusters":f.cluster_id.nunique(),"task_or_category_groups":f.task_id.nunique()}.get(metric)
            if v is not None: put(cid,int(v),artifact_sha[m][0],"same-run provider RAW paired event rows")
        elif section in {"BASELINE","SECONDARY_SCORE"} and m in frames:
            keymap={"M0_NLL":("M0","nll"),"B1_NLL":("B1","nll"),"H0_NLL":("H0","nll"),"F50_NLL":("F50","nll"),
                    "M0_BRIER":("M0","brier"),"B1_BRIER":("B1","brier"),"M0_ECE":("M0","ece"),"B1_ECE":("B1","ece"),
                    "M0_MINUS_B1":("M0","nll"),"relative_gain_percent":("M0","nll")}
            if metric in keymap:
                mid,field=keymap[metric]; row=model_map.get((m,mid))
                if row:
                    v=float(row[field]) if row.get(field) is not None else None
                    if metric=="M0_MINUS_B1":
                        b=model_map.get((m,"B1")); v=v-float(b["nll"]) if b else None
                    if metric=="relative_gain_percent":
                        b=model_map.get((m,"B1")); v=100*(v-float(b["nll"]))/v if b and v else None
                    if v is not None: put(cid,v,row["source_artifact"],f"fresh {mid} event-level score aggregation")
        elif section=="STRATA" and m in frames:
            bmap={"band_0":"0","band_1":"1-2","band_2":"3-9","band_3":"10+"}
            band=next((v for k,v in bmap.items() if metric.startswith(k)),None)
            row=depth_map.get((m,band)) if band else None
            if row:
                v=row["events"] if metric.endswith("events") else row["m0_minus_b1_nll"]
                put(cid,float(v),"ANALYSIS/TABLE2_DEPTH_STRATIFIED.csv","fresh depth band event rows")
        elif section=="COMPOSITION" and (m in frames or m=="ALL"):
            if m=="ALL" and not weights_t.empty:
                band={"COMMON_WEIGHT_D0":"0","COMMON_WEIGHT_D1_2":"1-2","COMMON_WEIGHT_D3_9":"3-9","COMMON_WEIGHT_D10PLUS":"10+"}.get(metric)
                q=weights_t.loc[weights_t.band.eq(band)]
                if len(q): put(cid,float(q.iloc[0].common_weight),"ANALYSIS/COMMON_DEPTH_WEIGHTS.csv","mean of four fresh market depth shares")
            elif m in frames:
                sr=standard_map.get(m)
                bands=[depth_map.get((m,b)) for b in BANDS]
                if metric=="zero_depth_count" and bands[0]: put(cid,int(bands[0]["events"]),"ANALYSIS/TABLE2_DEPTH_STRATIFIED.csv","fresh depth band count")
                elif metric=="positive_history_mean_gain" and all(bands):
                    n=sum(float(x["events"]) for x in bands[1:]); v=sum(float(x["events"])*float(x["m0_minus_b1_nll"]) for x in bands[1:])/n if n else None
                    if v is not None: put(cid,v,"ANALYSIS/TABLE2_DEPTH_STRATIFIED.csv","event-weighted gain across fresh positive-history depth bands")
                elif sr and metric in {"standardized_gain","standardized_ci_low","standardized_ci_high"}:
                    field={"standardized_gain":"standardized_gain","standardized_ci_low":"ci_low","standardized_ci_high":"ci_high"}[metric]
                    put(cid,float(getattr(sr,field)),"ANALYSIS/STANDARDIZED_GAINS.csv","fresh common-depth weighted gain with paired cluster bootstrap")
        elif section=="WINDOW_B1" and m in frames:
            if m=="X5":
                f=frames[m]
                k={"B1_NLL_CUM":"b1_nll_cum","B1_NLL_CURRENT":"b1_nll_current","B1_NLL_LAGGED":"b1_nll_lagged"}.get(metric)
                if k and k in f:
                    put(cid,float(pd.to_numeric(f[k],errors="raise").mean()),artifact_sha[m][0],"fresh X5 RAW pair rows under approved frozen pre-outcome mapping")
                elif metric=="B1_DIFF_CURRENT_CUM" and {"b1_nll_current","b1_nll_cum"}.issubset(f.columns):
                    put(cid,float((pd.to_numeric(f.b1_nll_current,errors="raise")-pd.to_numeric(f.b1_nll_cum,errors="raise")).mean()),artifact_sha[m][0],"same-run event-paired current minus cumulative B1")
                elif metric=="B1_DIFF_CURRENT_LAGGED" and {"b1_nll_current","b1_nll_lagged"}.issubset(f.columns):
                    put(cid,float((pd.to_numeric(f.b1_nll_current,errors="raise")-pd.to_numeric(f.b1_nll_lagged,errors="raise")).mean()),artifact_sha[m][0],"same-run event-paired current minus lagged B1")
            if m=="REES46":
                k={"B1_NLL_CUM":"b1_nll_cum","B1_NLL_CURRENT":"b1_nll","B1_NLL_LAGGED":"b1_nll_lagged"}.get(metric)
                f=frames[m]
                if k and k in f:
                    v=float(pd.to_numeric(f[k],errors="raise").mean()); put(cid,v,artifact_sha[m][0],"fresh frozen REES46 RAW route, paired event scoring")
                elif metric=="B1_DIFF_CURRENT_CUM" and "b1_nll_cum" in f:
                    v=float(pd.to_numeric(f.b1_nll,errors="raise").mean()-pd.to_numeric(f.b1_nll_cum,errors="raise").mean());put(cid,v,artifact_sha[m][0],"same-run current minus cumulative B1")
                elif metric=="B1_DIFF_CURRENT_LAGGED" and "b1_nll_lagged" in f:
                    v=float(pd.to_numeric(f.b1_nll,errors="raise").mean()-pd.to_numeric(f.b1_nll_lagged,errors="raise").mean());put(cid,v,artifact_sha[m][0],"same-run current minus lagged B1")
        elif section=="WINDOW_INTERACTION" and m in frames:
            x=next((z for z in window_rows if z["market"]==m and z["window"]=="cum"),None)
            cur=next((z for z in window_rows if z["market"]==m and z["window"]=="current"),None)
            lag=next((z for z in window_rows if z["market"]==m and z["window"]=="lagged"),None)
            if x and cur and lag:
                v={"M0_NLL_CUM":x["m0_nll"],"M0_NLL_CURRENT":cur["m0_nll"],"M0_NLL_LAGGED":lag["m0_nll"],
                   "G_CUM":x["gain_m0_minus_b1"],"G_CURRENT":cur["gain_m0_minus_b1"],"G_LAGGED":lag["gain_m0_minus_b1"],
                   "I_CUR_CUM":x["current_minus_window_interaction"],"I_CUR_LAG":lag["current_minus_window_interaction"]}.get(metric)
                if v is not None: put(cid,v,"ANALYSIS/S6_WINDOW_INTERACTION_FRESH.csv","R11 S6.1 G=M0−B1; I_CURRENT,w=G_CURRENT−G_w")
        elif section=="COMPOSITION_DECOMP" and m=="ALL":
            if metric in {"X5_HM_DIFF","X5_HM_COMP_EFFECT","X5_HM_WITHIN_EFFECT"}:
                row=s8pair_map.get(("X5","HM")); orientation=1.0
                if row is None:
                    row=s8pair_map.get(("HM","X5")); orientation=-1.0
                field={"X5_HM_DIFF":"total_gain_difference","X5_HM_COMP_EFFECT":"composition_effect","X5_HM_WITHIN_EFFECT":"within_band_effect"}[metric]
                if row: put(cid,orientation*float(row[field]),"ANALYSIS/S8_PAIRWISE_DECOMPOSITION_FRESH.csv","R11 S8.2 symmetric two-term arithmetic; oriented as X5 minus HM")
            if metric in {"LOMO_X5_ERROR","LOMO_REES46_ERROR"}:
                market="X5" if metric=="LOMO_X5_ERROR" else "REES46"; row=lomo_map.get(market)
                if row: put(cid,float(row["prediction_minus_observed"]),"ANALYSIS/S8_LOMO_FRESH.csv","R11 S8.3 held-out shares dot mean of other three gain curves")
        elif section=="DECAY" and m=="X5":
            # Reported as a fresh R15 refit contrast, with the archived comparison value used only as verifier.
            r15_report=load_json(run/"R15"/"X5"/"REPORT.json")
            mapping={"T180_MINUS_T30_ORIGINAL":"C_B1_HIST_T180_MINUS_T30",
                     "T180_MINUS_T30_RETUNED":"C_B1_R9_T180_MINUS_T30",
                     "T180_MINUS_T30_MASS_PRESERVED":"C_B1_HIST_M180_MINUS_M30"}
            if metric in mapping:
                contrast=r15_report.get("contrasts",{}).get(mapping[metric])
                if contrast:
                    put(cid,float(contrast["mean"]),"R15/X5/REPORT.json",
                        "same-run fresh R15 X5 arm event-loss contrast; 2,000 household-cluster bootstrap draws; historical extension is verifier only")
        elif section=="HGB":
            if m=="REES46":
                k={"HGB_CURRENT_NLL":"hgb_current_nll","HGB_CUM_NLL":"hgb_cum_nll"}.get(metric)
                if k in rees_metrics: put(cid,float(rees_metrics[k]),"REES46/metrics.json","fresh locked HGB route on this-run RAW DEV and formal events")
            elif m=="X5":
                model="HGB_CURRENT" if metric=="HGB_CURRENT_NLL" else "HGB_CUM" if metric=="HGB_CUM_NLL" else ""
                row=model_map.get(("X5",model))
                if row: put(cid,float(row["nll"]),row["source_artifact"],"fresh X5 HGB fitted on this-run RAW DEV and evaluated on same-run formal events")
        elif section=="FIXED_MIX" and m=="X5":
            if metric=="alpha" and fopt: put(cid,float(fopt["alpha"]),"X5/H2_ORIGINAL/GENERATED_THIS_RUN/FOPT_TUNE_RECEIPT.json","R11 frozen Fopt fitter; weeks 9-10 fresh TUNE only")
            elif metric=="tune_NLL" and fopt: put(cid,float(fopt["tune_nll"]),"X5/H2_ORIGINAL/GENERATED_THIS_RUN/FOPT_TUNE_RECEIPT.json","R11 frozen Fopt fitter; weeks 9-10 fresh TUNE only")
            elif metric=="tune_N" and fopt: put(cid,int(fopt["tune_n"]),"X5/H2_ORIGINAL/GENERATED_THIS_RUN/FOPT_TUNE_RECEIPT.json","fresh weeks 9-10 TUNE event count")
            elif metric=="eval_NLL" and ("X5","FOPT") in model_map: put(cid,float(model_map[("X5","FOPT")]["nll"]),"ANALYSIS/TABLE1_ALL_MODELS.csv","same-run weeks 11-16 Fopt event NLL")
            elif metric=="Fopt_minus_B1" and ("X5","FOPT") in model_map and ("X5","B1") in model_map: put(cid,float(model_map[("X5","FOPT")]["nll"]-model_map[("X5","B1")]["nll"]),"ANALYSIS/TABLE1_ALL_MODELS.csv","same-run Fopt minus H2 B1 NLL")
        elif section=="LAMBDA_BOUNDARY":
            if m in lambda_data:
                d=lambda_data[m]
                source_art=d.get("artifact",{"HM":"HM/HM_LAMBDA_AUDIT.csv","REES46":"REES46/metrics.json","X5":"X5/H2_ORIGINAL/H2_RECEIPT.json"}.get(m,"SUMMARY.json"))
                if metric=="grid_cells_total" and d.get("total") is not None: put(cid,int(d["total"]),source_art,"fresh locked map/grid cell count")
                elif metric=="fitted_cells" and d.get("fitted") is not None: put(cid,int(d["fitted"]),source_art,"fresh tuning support/fitted cell count")
                elif metric=="at_lower_bound" and d.get("lower") is not None: put(cid,int(d["lower"]),source_art,"fresh selected/map lambda equals grid minimum 0.5")
            if m=="X5" and metric=="grid_cells_total" and "X5" in lambda_data: put(cid,lambda_data["X5"]["total"],lambda_data["X5"]["artifact"],"600 task-by-band cells in locked original map")
            elif m=="X5" and metric=="at_lower_bound" and "X5" in lambda_data: put(cid,lambda_data["X5"]["lower"],lambda_data["X5"]["artifact"],"locked lambda map value equals grid minimum 0.5")
        elif section=="H1_H5":
            if metric in {"X5_FULL_ACC","X5_TOP10_ACC","REES46_FULL_ACC","REES46_TOP10_ACC"}:
                market="X5" if metric.startswith("X5") else "REES46"
                row=next((x for x in h1_rows if x["market"]==market),None)
                key="full_accuracy" if "FULL" in metric else "top10_accuracy"
                if row: put(cid,float(row[key]),"ANALYSIS/S10_H1_H5_FRESH.csv","R11 S10.1 confidence-ranked event accuracy")
            elif metric=="H5_MEAN_SPEARMAN" and h5.get("mean_three_pair_spearman") is not None:
                put(cid,float(h5["mean_three_pair_spearman"]),"ANALYSIS/H5_RESULT.json","R11 S10.1 mean of A-B, A-C, B-C task-rank Spearman correlations")
            elif metric=="H5_TASKS_QUALIFIED" and h5.get("qualified_tasks") is not None:
                put(cid,int(h5["qualified_tasks"]),"ANALYSIS/H5_RESULT.json","R11 S10.1 >=20 events in each two-week block")

    # Explicitly excluded specialists and unresolved scientific sources.
    fresh_claims=[]; chain=[]
    for _, r in claim_matrix.iterrows():
        cid=r.claim_id; m=r.market; section=r.section; metric=r.metric
        base={"claim_id":cid,"market":m,"section":section,"metric":metric,"R11_location":r.R11_location,
              "R11_authority_id":r.R11_authority_id,"new_method_id":r.V10_class}
        if 129 <= int(cid[-4:]) <= 144 or (section=="FIXED_MIX" and m=="X5" and 145 <= int(cid[-4:]) <= 149):
            exclusion_reason=("V9 scope retains permanent exclusion of deleted GRU4Rec/TPAB; no restoration or retraining."
                              if 129 <= int(cid[-4:]) <= 144 else
                              "V3 contract excludes restoring the historical X5 fixed-mix Fopt; no fixed-mix tuning or result was run.")
            fresh_claims.append({**base,"fresh_status":"EXCLUDED_BY_SCOPE","fresh_value":"",
                                 "fresh_artifact":"","run_receipt_sha256":"","derivation_or_nonrun_reason":exclusion_reason})
            continue
        got=values.get(cid)
        if got:
            value,artifact,method,reason=got
            market_key=m if m in MARKETS else None
            receipt_path=(run/"ANALYSIS"/"V10_H3_PAIRED_CI_RECEIPT.json") if section=="DECAY" else ((run/market_key/"RECEIPT.json") if market_key else (
                run/"V10_RUN_RECEIPT_LOCKED.json" if (run/"V10_RUN_RECEIPT_LOCKED.json").is_file()
                else run/"SUMMARY.json"))
            recsha=sha(receipt_path) if receipt_path.is_file() else ""
            fresh_claims.append({**base,"fresh_status":"FRESH_RECOMPUTED","fresh_value":format(float(value),".17g"),
                                 "fresh_artifact":artifact,"run_receipt_sha256":recsha,"derivation_or_nonrun_reason":reason})
            artifact_path=run/artifact if not Path(artifact).is_absolute() else Path(artifact)
            digest=sha(artifact_path) if artifact_path.is_file() else ""
            chain.append({"claim_id":cid,"source_artifact":artifact,"source_sha256":digest,"calculation":method,
                          "verification":"second-round audit checks table math, claim coverage, output/source hashes","run_receipt_sha256":recsha})
        else:
            if section=="HGB" and m=="X5": reason="BLOCKED_SOURCE: targeted V10 source search found no authorized frozen X5 HGB model or prediction object; historical event-loss arrays are not an allowed input."
            elif section=="LAMBDA_BOUNDARY" and m=="X5" and metric=="fitted_cells": reason="BLOCKED_SOURCE: locked X5 lambda map stores selected values only; its fitted-versus-fallback provenance flags are absent. Current TUNE support is not a substitute for historical fit identity."
            elif cid in {"R11C0167"}: reason="BLOCKED_SOURCE: fitted/fallback flag is not available in the locked V10 X5 map."
            elif m in missing_markets: reason=f"BLOCKED_SOURCE: {m} pair-loss artifact was not produced in this run."
            elif section=="DECAY": reason="BLOCKED_SOURCE: requested H3 sensitivity arms are outside this fresh R15 refit run; no historical result substituted."
            else: reason="BLOCKED_METHOD: exact claim-level source/formula could not be linked to a fresh V10 artifact; no historic result substituted."
            status="BLOCKED_SOURCE" if reason.startswith("BLOCKED_SOURCE") else "BLOCKED_METHOD"
            fresh_claims.append({**base,"fresh_status":status,"fresh_value":"","fresh_artifact":"","run_receipt_sha256":"",
                                 "derivation_or_nonrun_reason":reason})
    claims_path=run/"CLAIMS"/"FRESH_CLAIMS_180.csv"
    write_rows(claims_path,fresh_claims)
    write_rows(run/"CLAIMS"/"SOURCE_TO_CLAIM_CHAIN.csv",chain)
    # Paper impact ledger contains no edits to R11/R12.
    by_claim={r["claim_id"]:r for r in fresh_claims}
    paper=[]
    for _, r in claim_matrix.iterrows():
        f=by_claim[r.claim_id]
        paper.append({"claim_id":r.claim_id,"market":r.market,"section":r.section,"metric":r.metric,
                      "manuscript_location":r.R11_location,"fresh_status":f["fresh_status"],"fresh_value":f["fresh_value"],
                      "required_action":"REVIEW_NEW_RESULT_BEFORE_ANY_R12_EDIT" if f["fresh_status"]=="FRESH_RECOMPUTED" else "KEEP_BLOCKED_OR_EXCLUDED; DO_NOT_CARRY_OLD_NUMBER_FORWARD",
                      "fresh_artifact":f["fresh_artifact"],"run_receipt_sha256":f["run_receipt_sha256"],
                      "reason":f["derivation_or_nonrun_reason"]})
    write_rows(run/"REPORT"/"PAPER_CHANGE_LEDGER.csv",paper)
    # fresh result lock is written before any historical comparator is run.
    locked_files=[]
    for path in sorted(run.rglob("*")):
        if not path.is_file() or path.name in {"FRESH_RESULTS_LOCK.json","HISTORICAL_COMPARISON.csv",
                                                  "SUMMARY.json","V10_FINAL_STATUS.json",
                                                  "V10_FRESH_ANALYSIS_STATUS.json",
                                                  "R15_FIT_EXECUTION_AUDIT.json"}:
            continue
        # Runner logs are still open while this child writes the result lock.
        # Their bytes can change after this process returns, so lock only result
        # artifacts; execution receipts retain the stage command and timing.
        if path.suffix.lower()==".log" or "TEMP" in path.parts or "__pycache__" in path.parts or path.suffix.lower()==".pyc":
            continue
        locked_files.append({"path":path.relative_to(run).as_posix(),"sha256":sha(path),"bytes":path.stat().st_size})
    lock={"status":"LOCKED_FRESH_V10_OUTPUTS_BEFORE_HISTORICAL_COMPARISON","run_id":load_json(run/"SUMMARY.json").get("run_id"),
          "claim_file_sha256":sha(claims_path),"locked_files":locked_files,
          "input_policy":"provider RAW and locked pre-outcome designs only; R11/V9 answer files excluded from computation",
          "historical_comparison_performed_by_this_script":False}
    (run/"FRESH_RESULTS_LOCK.json").write_text(json.dumps(lock,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    fresh_count=sum(r["fresh_status"]=="FRESH_RECOMPUTED" for r in fresh_claims)
    blocked_count=sum(str(r["fresh_status"]).startswith("BLOCKED") for r in fresh_claims)
    excluded_count=sum(r["fresh_status"]=="EXCLUDED_BY_SCOPE" for r in fresh_claims)
    status="PARTIAL" if blocked_count or missing_markets else "PASS"
    report={"status":status,"markets_with_pair_outputs":list(frames),"markets_missing_pair_outputs":missing_markets,
            "claims":{"fresh":fresh_count,"blocked":blocked_count,"excluded":excluded_count,"total":len(fresh_claims)},
            "fopt":fopt,"h5":h5,"lock_sha256":sha(run/"FRESH_RESULTS_LOCK.json"),
            "claim_sha256":sha(claims_path),"historical_comparison":"NOT_RUN_BY_FRESH_ANALYSIS; result lock created first",
             "science_identity":{"GROCERY":"V9 event rule; retained design is posthoc candidate","HM":"V9 exact-tie tune rule; diagnostic-only authority preserved","X5":"fresh RAW tuning/refit with mapping regenerated from products.csv under the recovered frozen rules; historical mapping JSON was not read","REES46":"frozen RAW route"}}
    (out/"V10_FRESH_ANALYSIS_STATUS.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return 0 if status=="PASS" else 3


if __name__=="__main__":
    raise SystemExit(main())
