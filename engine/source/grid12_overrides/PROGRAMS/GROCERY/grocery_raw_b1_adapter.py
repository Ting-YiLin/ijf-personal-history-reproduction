from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import os
import sys
from collections import Counter, defaultdict, deque
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from grocery_rdata_reader import read_objects


ROOT = Path(__file__).resolve().parents[2]
GRID = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 40.0]
BINS = ["0_2", "3_9", "10_plus"]
FOLDS = {
    "W3": ((28, 32), (33, 37)),
    "W4": ((33, 37), (38, 42)),
    "W5": ((38, 42), (43, 47)),
    "W6": ((43, 47), (48, 53)),
}
EXPECTED_DESIGN_SHA256 = "0dbad50666ad898e72ff6875b56091bda2b1d7d63fc0755aba7f0936391855d4"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def prior_probabilities(events: pd.DataFrame) -> pd.DataFrame:
    """RAW-only rolling 28-day, leave-household-out market prior."""
    out = np.zeros((len(events), 6), dtype=np.float64)
    ordered = events.sort_values(["task_id", "event_time", "event_id"], kind="mergesort")
    for _, task in ordered.groupby("task_id", sort=False):
        active = deque()
        totals = np.zeros(6, dtype=np.int64)
        by_household: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(6, dtype=np.int64))
        rows = list(task.itertuples(index=False))
        i = 0
        while i < len(rows):
            stamp = rows[i].event_time
            j = i + 1
            while j < len(rows) and rows[j].event_time == stamp:
                j += 1
            cutoff = stamp - timedelta(days=28)
            while active and active[0][0] < cutoff:
                _, household, choice = active.popleft()
                totals[choice] -= 1
                by_household[household][choice] -= 1
            for row in rows[i:j]:
                nonself = totals - by_household[str(row.household_id)]
                smoothed = np.maximum(nonself, 0).astype(np.float64) + 1.0
                out[int(row.row_position)] = smoothed / smoothed.sum()
            for row in rows[i:j]:
                household = str(row.household_id)
                choice = int(row.choice_idx)
                active.append((stamp, household, choice))
                totals[choice] += 1
                by_household[household][choice] += 1
            i = j
    result = events[["event_id", "row_position"]].copy()
    for j in range(6):
        result[f"market_p{j}"] = out[:, j]
    return result


def fast_time_batches(df: pd.DataFrame):
    """Same timestamp/event-id order as the recovered scorer, without a pandas group per timestamp."""
    ordered = df.sort_values(["_ts", "event_id"], kind="mergesort")
    batch = []
    stamp = None
    for row in ordered.itertuples(index=False):
        current = row.event_time
        if batch and current != stamp:
            yield batch
            batch = []
        stamp = current
        batch.append(row)
    if batch:
        yield batch


def update_batch_fast(state: dict, batch: list) -> None:
    # Identical post-batch increments to the recovered update_batch helper.
    for row in batch:
        key = (str(row.user_id), str(row.task_id))
        state.setdefault(key, Counter())[str(row.chosen_token)] += 1


def tune_block_fast(g: pd.DataFrame, legacy) -> dict:
    state: dict = {}
    scores = {name: {lam: [0.0, 0] for lam in GRID} for name in BINS}
    fit = g.loc[g.split_role.eq("FIT")]
    tune = g.loc[g.split_role.eq("TUNE")]
    for batch in fast_time_batches(fit):
        update_batch_fast(state, batch)
    for batch in fast_time_batches(tune):
        for row in batch:
            key = (str(row.user_id), str(row.task_id))
            counts = state.get(key, Counter())
            depth = int(sum(counts.values()))
            bin_name = legacy.maturity_bin(depth)
            y = int(row.choice_idx)
            for lam in GRID:
                p = legacy.prob_for(row, counts, lam)
                scores[bin_name][lam][0] += -math.log(max(float(p[y]), 1e-15))
                scores[bin_name][lam][1] += 1
        update_batch_fast(state, batch)
    chosen, detail = {}, {}
    for bin_name in BINS:
        values = [(scores[bin_name][lam][0] / scores[bin_name][lam][1], lam)
                  for lam in GRID if scores[bin_name][lam][1] > 0]
        if not values:
            raise ValueError(f"{g.block_id.iloc[0]} TUNE has no records in maturity bin {bin_name}")
        mean_nll, best = min(values, key=lambda item: (item[0], item[1]))
        chosen[bin_name] = float(best)
        detail[bin_name] = {"n_tune_events": int(scores[bin_name][best][1]),
                            "selected_lambda": float(best),
                            "selected_mean_tune_nll": float(mean_nll),
                            "mean_nll_by_lambda": {
                                str(lam): float(scores[bin_name][lam][0] / scores[bin_name][lam][1])
                                for lam in GRID if scores[bin_name][lam][1] > 0}}
    return {"lambda_by_maturity_bin": chosen, "tune_detail": detail}


def build_events(transactions_path: Path, reference_path: Path) -> tuple[pd.DataFrame, list[dict]]:
    if not reference_path.is_file() or sha(reference_path) != EXPECTED_DESIGN_SHA256:
        raise ValueError("GROCERY_RETAINED_DESIGN_SHA256_MISMATCH_OR_MISSING")
    objects = read_objects(transactions_path)
    if not objects:
        raise ValueError("GROCERY_TRANSACTIONS_RDS_EMPTY")
    raw = next(iter(objects.values()))
    required = {"household_id", "basket_id", "product_id", "week", "transaction_timestamp"}
    raw_columns = set(raw) if isinstance(raw, dict) else set(raw.columns)
    if not required.issubset(raw_columns):
        raise ValueError("GROCERY_RAW_EVENT_SCHEMA_MISMATCH")

    ref = pd.read_csv(reference_path, dtype=str, keep_default_na=False)
    expected_cols = [f"candidate_product_{i}" for i in range(6)]
    if "cluster_id" not in ref or not set(expected_cols).issubset(ref.columns) or len(ref) != 99:
        raise ValueError("GROCERY_RETAINED_DESIGN_SCHEMA_OR_COUNT_MISMATCH")
    mapping_rows = []
    candidate_rows = []
    for row_index, row in ref.reset_index(drop=True).iterrows():
        ids = [str(row[col]) for col in expected_cols]
        if any(not value for value in ids) or len(set(ids)) != 6:
            raise ValueError("GROCERY_RETAINED_DESIGN_INVALID_CANDIDATE_ROW")
        task = str(row["cluster_id"])
        for choice, product_id in enumerate(ids):
            mapping_rows.append((task, product_id, choice))
        candidate_rows.append({
            "design_row": row_index + 1,
            "group_token": hashlib.sha256(task.encode()).hexdigest()[:16],
            "retained_candidates": 6,
            "candidate_order_sha256": hashlib.sha256("\0".join(ids).encode()).hexdigest(),
            "raw_observed_candidate_count": 0,
            "design_role": "RETAINED_REFERENCE_ONLY_POSTHOC",
        })
    mapping = pd.DataFrame(mapping_rows, columns=["task_id", "product_id", "choice_idx"])
    if len(mapping) != 594 or mapping.product_id.duplicated().any():
        raise ValueError("GROCERY_RETAINED_DESIGN_NOT_594_UNIQUE_ITEMS")

    # Filter the provider table before copying columns: the retained design has
    # only 594 products, so this keeps the event-build working set small.
    raw_product = pd.Series(raw["product_id"], copy=False)
    product_strings = (raw_product if pd.api.types.is_string_dtype(raw_product.dtype)
                       else raw_product.astype(str))
    selected = product_strings.isin(set(mapping["product_id"]))
    positions = selected.to_numpy(dtype=bool, copy=False)
    tx = pd.DataFrame({
        col: pd.Series(raw[col], copy=False).iloc[positions].to_numpy(copy=False)
        for col in ("household_id", "basket_id", "week", "transaction_timestamp")
    })
    tx["product_id"] = product_strings.iloc[positions].to_numpy(copy=False)
    matched = tx.merge(mapping, on="product_id", how="inner", validate="many_to_one")
    observed = set(matched.product_id.astype(str))
    for record, row in zip(candidate_rows, ref.reset_index(drop=True).itertuples(index=False)):
        ids = [str(getattr(row, col)) for col in expected_cols]
        record["raw_observed_candidate_count"] = sum(item in observed for item in ids)

    grouped = matched.groupby(["household_id", "basket_id", "task_id"], sort=False, dropna=False)
    events = grouped.agg(
        distinct_candidate_items=("product_id", "nunique"),
        event_time=("transaction_timestamp", "min"),
        week=("week", "min"),
        choice_idx=("choice_idx", "first"),
        chosen_token=("product_id", "first"),
    ).reset_index()
    ambiguous_excluded = int(events.distinct_candidate_items.gt(1).sum())
    events = events.loc[events.distinct_candidate_items.eq(1)].copy()
    if len(events) == 0:
        raise ValueError("GROCERY_RAW_EVENT_BUILD_EMPTY")
    events["event_time"] = pd.to_datetime(events.event_time, errors="raise")
    events["week"] = pd.to_numeric(events.week, errors="raise").astype(int)
    events["choice_idx"] = pd.to_numeric(events.choice_idx, errors="raise").astype(int)
    events["household_id"] = events.household_id.astype(str)
    events["task_id"] = events.task_id.astype(str)
    events["chosen_token"] = events.chosen_token.astype(str)
    # A stable opaque key is needed only in memory by the recovered scorer.
    events["event_id"] = [hashlib.sha256((str(h) + "|" + str(b) + "|" + str(task) + "|" + str(t)).encode()).hexdigest()
                           for h, b, task, t in zip(events.household_id, events.basket_id,
                                                    events.task_id, events.event_time)]
    events["row_position"] = np.arange(len(events), dtype=np.int64)
    prior = prior_probabilities(events)
    events = events.merge(prior, on=["event_id", "row_position"], how="left", validate="one_to_one")
    if events[[f"market_p{i}" for i in range(6)]].isna().any().any():
        raise ValueError("GROCERY_RAW_MARKET_PRIOR_JOIN_FAILED")
    events.attrs["ambiguous_excluded"] = ambiguous_excluded
    return events, candidate_rows


def metric_rows(probability_rows: list[np.ndarray], labels: list[np.ndarray], market: str) -> list[dict]:
    result = []
    for block in list(FOLDS) + ["ALL"]:
        if block == "ALL":
            ps = np.concatenate(probability_rows) if probability_rows else np.empty((0, 6))
            ys = np.concatenate(labels) if labels else np.empty(0, dtype=np.int64)
        else:
            idx = list(FOLDS).index(block)
            ps = probability_rows[idx]
            ys = labels[idx]
        if len(ys) == 0:
            continue
        confidence = ps.max(axis=1)
        correct = (ps.argmax(axis=1) == ys).astype(np.float64)
        bins = np.minimum((confidence * 10).astype(int), 9)
        ece = sum(abs(float(confidence[bins == b].sum() - correct[bins == b].sum()))
                  for b in range(10)) / len(ys)
        result.append({
            "market": market,
            "block_id": block,
            "eval_events": int(len(ys)),
            "mean_nll": float(-np.log(np.maximum(ps[np.arange(len(ys)), ys], 1e-15)).mean()),
            "mean_brier": float(np.square(ps - np.eye(6)[ys]).sum(axis=1).mean()),
            "accuracy": float(correct.mean()),
            "top_label_ece": float(ece),
            "authority_tier": "POSTHOC_FROZEN_REPLAY_CANDIDATE_DIAGNOSTIC",
        })
    return result


def run(source_config: Path, out: Path, reference_path: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(source_config.read_text(encoding="utf-8-sig"))
    source_rows = {r["role"]: Path(os.path.expandvars(os.path.expanduser(r["path"])))
                   for r in cfg.get("markets", {}).get("GROCERY", [])}
    reference = Path(reference_path)
    scorer = ROOT / "PROGRAMS" / "GROCERY" / "replay_grocery_b1.py"
    spec = importlib.util.spec_from_file_location("grocery_legacy_scorer", scorer)
    legacy = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(legacy)

    events, candidate_rows = build_events(source_rows["transactions_provider_raw"], reference)
    pd.DataFrame(candidate_rows).to_csv(out / "GROCERY_99_CANDIDATE_ROW_MATCH.csv", index=False,
                                        encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    selections = []
    tune_grid_rows = []
    probability_rows, labels = [], []
    paired_rows = []
    fresh_eval_count_rows = []
    event_counts = {}
    for block, (tune_weeks, eval_weeks) in FOLDS.items():
        start_tune, end_tune = tune_weeks
        start_eval, end_eval = eval_weeks
        frame = events.loc[events.week.le(end_eval)].copy()
        frame["block_id"] = block
        frame["split_role"] = "FIT"
        frame.loc[frame.week.between(start_tune, end_tune), "split_role"] = "TUNE"
        frame.loc[frame.week.between(start_eval, end_eval), "split_role"] = "EVAL"
        frame["_ts"] = frame.event_time
        frame[[f"candidate_{i}" for i in range(6)]] = ""
        ref = pd.read_csv(reference, dtype=str, keep_default_na=False)
        cmap = {str(row["cluster_id"]): [str(row[f"candidate_product_{i}"]) for i in range(6)]
                for _, row in ref.iterrows()}
        eval_rows = frame.loc[frame.split_role.eq("EVAL")]
        counts_by_task = eval_rows.groupby("task_id", sort=False).size().to_dict()
        for task_id in sorted(cmap):
            fresh_eval_count_rows.append({
                "task_id": task_id,
                "block_id": block,
                "fresh_eval_events": int(counts_by_task.get(task_id, 0)),
            })
        for i in range(6):
            frame[f"candidate_{i}"] = frame.task_id.map(lambda x, i=i: cmap[str(x)][i])
        frame["market"] = "GROCERY"
        frame["user_id"] = frame.household_id
        tune_map = tune_block_fast(frame, legacy)
        selection = tune_map["lambda_by_maturity_bin"]
        for maturity in BINS:
            detail = tune_map["tune_detail"][maturity]
            selections.append({
                "block_id": block,
                "history_bin": maturity,
                "lambda_recomputed_from_raw_tune": float(selection[maturity]),
                "tune_events": int(tune_map["tune_detail"][maturity]["n_tune_events"]),
                "eval_outcomes_used_for_tuning": False,
            })
            for candidate_lambda, mean_nll in detail["mean_nll_by_lambda"].items():
                tune_grid_rows.append({
                    "block_id": block, "history_bin": maturity,
                    "lambda": float(candidate_lambda), "tune_events": int(detail["n_tune_events"]),
                    "mean_tune_nll": float(mean_nll),
                    "selected": float(candidate_lambda) == float(selection[maturity]),
                    "at_grid_lower_bound": float(candidate_lambda) == min(GRID),
                    "eval_outcomes_used_for_tuning": False,
                })
        state = {}
        p_rows, y_rows = [], []
        for batch in fast_time_batches(frame):
            for row in batch:
                if row.split_role != "EVAL":
                    continue
                counts = legacy.counts_for(state, row)
                depth = int(sum(counts.values()))
                maturity = legacy.maturity_bin(depth)
                p = legacy.prob_for(row, counts, float(selection[maturity]))
                if not np.isfinite(p).all() or (p < 0).any() or abs(float(p.sum()) - 1.0) > 1e-8:
                    raise ValueError("GROCERY_B1_INVALID_SCORE")
                p_rows.append(p)
                y_rows.append(int(row.choice_idx))
                m0 = np.asarray([getattr(row, f"market_p{i}") for i in range(6)], dtype=np.float64)
                y = int(row.choice_idx)
                own = np.asarray([counts.get(str(getattr(row, f"candidate_{i}")), 0) for i in range(6)], dtype=np.float64)
                p0 = (own + 1.0) / (depth + 6.0)
                h0 = p0 if depth > 0 else m0
                f50 = 0.5 * p0 + 0.5 * m0 if depth > 0 else m0
                target = np.arange(6) == y
                depth_band = "0" if depth == 0 else ("1-2" if depth <= 2 else ("3-9" if depth <= 9 else "10+"))
                paired_rows.append({
                    "market": "GROCERY", "method_id": "V9_GROCERY_NEW_EVENT_RULE", "model_id": "B1_PRIMARY",
                    "event_key": hashlib.sha256(str(row.event_id).encode()).hexdigest()[:24],
                    "cluster_id": hashlib.sha256(str(row.household_id).encode()).hexdigest()[:24],
                    "task_id": hashlib.sha256(str(row.task_id).encode()).hexdigest()[:24],
                    "block_id": block, "history_depth": depth, "depth_band": depth_band, "y": y,
                    "m0_nll": float(-np.log(max(float(m0[y]), 1e-15))),
                    "b1_nll": float(-np.log(max(float(p[y]), 1e-15))),
                    "h0_nll": float(-np.log(max(float(h0[y]), 1e-15))),
                    "f50_nll": float(-np.log(max(float(f50[y]), 1e-15))),
                    "m0_brier": float(np.square(m0 - np.eye(6)[y]).sum()),
                    "b1_brier": float(np.square(p - np.eye(6)[y]).sum()),
                    "h0_brier": float(np.square(h0 - target).sum()),
                    "f50_brier": float(np.square(f50 - target).sum()),
                    "m0_confidence": float(m0.max()), "m0_correct": int(np.argmax(m0) == y),
                    "b1_confidence": float(p.max()), "b1_correct": int(np.argmax(p) == y),
                    "h0_confidence": float(h0.max()), "h0_correct": int(np.argmax(h0) == y),
                    "f50_confidence": float(f50.max()), "f50_correct": int(np.argmax(f50) == y),
                })
            update_batch_fast(state, batch)
        pp = np.asarray(p_rows, dtype=np.float64)
        yy = np.asarray(y_rows, dtype=np.int64)
        event_counts[block] = int(len(yy))
        probability_rows.append(pp)
        labels.append(yy)
    if len(fresh_eval_count_rows) != 396:
        raise ValueError("GROCERY_FRESH_EVAL_COUNT_GRID_NOT_396")
    pd.DataFrame(fresh_eval_count_rows, columns=["task_id", "block_id", "fresh_eval_events"]).to_csv(
        out / "GROCERY_FRESH_EVAL_COUNTS_BY_TASK_BLOCK.csv", index=False,
        encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    pd.DataFrame(selections).to_csv(out / "GROCERY_TUNE_REPLAY.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(tune_grid_rows).to_csv(out / "GROCERY_TUNE_GRID_DIAGNOSTIC.csv", index=False, encoding="utf-8-sig")
    metrics = metric_rows(probability_rows, labels, "GROCERY")
    pd.DataFrame(metrics).to_csv(out / "METRICS.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(paired_rows).to_csv(out / "PAIR_LOSSES_PRIVATE.csv.gz", index=False,
                                     encoding="utf-8-sig", compression="gzip")
    expected_eval = int(sum(event_counts.values()))
    raw_rows = int(len(events))
    receipt = {
        "market": "GROCERY",
        "status": "PASS_CANDIDATE_SCORE_NOT_AUTHORITY",
        "authority_tier": "POSTHOC_FROZEN_REPLAY",
        "science_identity": "RETAINED_POSTHOC_99_GROUP_DESIGN; NOT_INDEPENDENT_CONFIRMATION",
        "source_policy": "PROVIDER_RAW_ONLY_PLUS_RETAINED_DESIGN_REFERENCE",
        "uses_historical_predictions_as_input": False,
        "uses_historical_event_rows_as_input": False,
        "provider_source_sha256": {role: sha(path) for role, path in source_rows.items()},
        "retained_design_sha256": sha(reference),
        "exact_recovered_scorer_sha256": sha(scorer),
        "raw_adapter_sha256": sha(Path(__file__).resolve()),
        "raw_candidate_groups": 99,
        "retained_design_groups_used": 99,
        "distinct_retained_candidate_items": 594,
        "candidate_items_observed_in_raw": int(events.chosen_token.nunique()),
        "raw_event_rows_built": raw_rows,
        "raw_events_ambiguous_excluded": int(events.attrs.get("ambiguous_excluded", 0)),
        "eval_events_by_block": event_counts,
        "eval_events_total": expected_eval,
        "fresh_eval_count_grid_cells": len(fresh_eval_count_rows),
        "fresh_eval_count_rule": "post-event-build EVAL event rows grouped by retained task_id x frozen block_id; aggregate counts only",
        "fresh_tune_lambda_cells": len(selections),
        "market_prior_reconstruction": "RAW candidate-event counts in prior 28 days, same timestamp scored before update, excluding focus household, +1 each candidate",
        "market_prior_definition_fully_lineage_verified": False,
        "formal_r11_result": False,
        "blocker": "Retained candidate design is posthoc and the original event/mapping builder was not recovered. Candidate metrics are diagnostic only; historical denominator and lambda comparisons are deferred until the fresh result lock.",
        "source_role_file_count": len(source_rows),
        "candidate_construction": "PASS_RAW_PLUS_RETAINED_POSTHOC_DESIGN_REFERENCE",
        "scoring": "PASS_CANDIDATE_SCORE_NOT_AUTHORITY",
    }
    write_json(out / "ROUTE_RESULT.json", receipt)
    return receipt


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.source_config, args.out, args.reference)
    print(json.dumps({k: result[k] for k in ("status", "raw_event_rows_built", "eval_events_total", "fresh_tune_lambda_cells")}, sort_keys=True))
    raise SystemExit(3 if result["status"].startswith("PASS_CANDIDATE") else 2)
