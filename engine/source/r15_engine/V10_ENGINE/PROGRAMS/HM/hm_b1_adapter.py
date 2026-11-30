from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import sys
from collections import Counter, defaultdict, deque
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
GRID = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 40.0]
BINS = ["0_2", "3_9", "10_plus"]
FOLDS = {
    "W3": ((28, 32), (33, 37)),
    "W4": ((33, 37), (38, 42)),
    "W5": ((38, 42), (43, 47)),
    "W6": ((43, 47), (48, 53)),
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def market_prior_by_event(events: pd.DataFrame, window_days: int | None) -> dict[tuple[str, str], np.ndarray]:
    """Build a leave-customer-out, +1 market prior from RAW events."""
    result: dict[tuple[str, str], np.ndarray] = {}
    for _, task in events.groupby("task_id", sort=False):
        ordered = task.sort_values(["event_time", "event_id"], kind="mergesort")
        active = deque()
        totals = np.zeros(6, dtype=np.int64)
        by_user: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(6, dtype=np.int64))
        rows = list(ordered.itertuples(index=False))
        i = 0
        while i < len(rows):
            stamp = rows[i].event_time
            j = i + 1
            while j < len(rows) and rows[j].event_time == stamp:
                j += 1
            if window_days is not None:
                cutoff = stamp - timedelta(days=window_days)
                while active and active[0][0] < cutoff:
                    _, user, choice = active.popleft()
                    totals[choice] -= 1
                    by_user[user][choice] -= 1
            for row in rows[i:j]:
                counts = np.maximum(totals - by_user[str(row.household_id)], 0).astype(np.float64) + 1.0
                result[(str(row.event_id), str(row.source_row_key))] = counts / counts.sum()
            for row in rows[i:j]:
                user = str(row.household_id)
                choice = int(row.choice_idx)
                active.append((stamp, user, choice))
                totals[choice] += 1
                by_user[user][choice] += 1
            i = j
    return result


def b0_by_event(events: pd.DataFrame) -> dict[tuple[str, str], np.ndarray]:
    return market_prior_by_event(events, 28)


def make_frame(group: pd.DataFrame, candidates: list[str], block: str,
               tune_weeks: tuple[int, int], eval_weeks: tuple[int, int]) -> pd.DataFrame:
    start_tune, end_tune = tune_weeks
    start_eval, end_eval = eval_weeks
    df = group.loc[group.week_index.le(end_eval)].copy()
    df["block_id"] = block
    df["split_role"] = "FIT"
    df.loc[df.week_index.between(start_tune, end_tune), "split_role"] = "TUNE"
    df.loc[df.week_index.between(start_eval, end_eval), "split_role"] = "EVAL"
    df["source_row_key"] = df.event_id.astype(str)
    df["task_id"] = df.product_group_id.astype(str)
    df["event_time"] = pd.to_datetime(df.event_time, utc=True, errors="raise")
    df["choice_idx"] = df.target_sku.astype(str).map({sku: idx for idx, sku in enumerate(candidates)})
    if df.choice_idx.isna().any():
        raise ValueError("HM_RAW_CHOICE_OUTSIDE_GROUP")
    df["choice_idx"] = df.choice_idx.astype(np.int8)
    df["chosen_token"] = df.target_sku.astype(str)
    df["user_id"] = df.household_id.astype(str)
    df["market"] = "HM"
    for idx, sku in enumerate(candidates):
        df[f"candidate_{idx}"] = str(sku)
    df["_ts"] = df.event_time
    df.sort_values(["event_time", "event_id"], kind="mergesort", inplace=True, ignore_index=True)
    return df


def maturity_bin(depth: int) -> str:
    if depth <= 2:
        return "0_2"
    if depth <= 9:
        return "3_9"
    return "10_plus"


def time_batches(df: pd.DataFrame):
    ordered = df.sort_values(["event_time", "event_id"], kind="mergesort")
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


def update_history(state: dict, batch: list) -> None:
    for row in batch:
        key = (str(row.task_id), str(row.user_id))
        counts = state.setdefault(key, {})
        token = str(row.chosen_token)
        counts[token] = counts.get(token, 0) + 1


def select_lambda(df: pd.DataFrame, b0_map: dict) -> tuple[dict, dict]:
    state: dict[tuple[str, str], dict[str, int]] = {}
    scores = {name: {lam: [0.0, 0] for lam in GRID} for name in BINS}
    fit = df.loc[df.split_role.eq("FIT")]
    tune = df.loc[df.split_role.eq("TUNE")]
    for batch in time_batches(fit):
        update_history(state, batch)
    for batch in time_batches(tune):
        for row in batch:
            key = (str(row.task_id), str(row.user_id))
            counts = state.get(key, {})
            depth = int(sum(counts.values()))
            bin_name = maturity_bin(depth)
            own = np.asarray([counts.get(str(getattr(row, f"candidate_{j}")), 0) for j in range(6)], dtype=np.float64)
            prior = b0_map[(str(row.event_id), str(row.source_row_key))]
            y = int(row.choice_idx)
            for lam in GRID:
                p = (own + lam * prior) / (float(own.sum()) + lam)
                scores[bin_name][lam][0] += -math.log(max(float(p[y]), 1e-15))
                scores[bin_name][lam][1] += 1
        update_history(state, batch)
    selected, details = {}, {}
    for bin_name in BINS:
        values = [(scores[bin_name][lam][0] / scores[bin_name][lam][1], lam)
                  for lam in GRID if scores[bin_name][lam][1] > 0]
        if values:
            mean_nll, value = min(values, key=lambda item: (item[0], item[1]))
            ordered_values = sorted(values, key=lambda item: (item[0], item[1]))
            tied_lambdas = [float(lam) for loss, lam in values if loss == mean_nll]
            selected[bin_name] = float(value)
            details[bin_name] = {"tune_events": int(scores[bin_name][value][1]),
                                 "selected_lambda": float(value), "fallback_used": False,
                                 "selected_mean_tune_nll": float(mean_nll),
                                 "second_best_lambda": float(ordered_values[1][1]) if len(ordered_values) > 1 else None,
                                 "second_best_mean_tune_nll": float(ordered_values[1][0]) if len(ordered_values) > 1 else None,
                                 "exact_best_tie_count": len(tied_lambdas),
                                 "exact_best_tie_lambdas": tied_lambdas,
                                 "tie_break_rule": "min(mean_tune_nll, lambda); lower lambda wins an exact loss tie",
                                 "candidate_losses": {
                                     str(lam): {
                                         "tune_events": int(scores[bin_name][lam][1]),
                                         "loss_sum": float(scores[bin_name][lam][0]),
                                         "mean_tune_nll": float(scores[bin_name][lam][0] / scores[bin_name][lam][1]),
                                     }
                                     for lam in GRID if scores[bin_name][lam][1] > 0
                                 }}
        else:
            selected[bin_name] = None
    present = [value for value in selected.values() if value is not None]
    fallback = float(np.median(present)) if present else 5.0
    for bin_name in BINS:
        if selected[bin_name] is None:
            selected[bin_name] = fallback
            details[bin_name] = {"tune_events": 0, "selected_lambda": fallback,
                                 "fallback_used": True,
                                 "fallback_rule": "median of present-bin selections, or 5.0 if no bin present",
                                 "second_best_lambda": None,
                                 "second_best_mean_tune_nll": None,
                                 "exact_best_tie_count": 0,
                                 "exact_best_tie_lambdas": [],
                                 "tie_break_rule": "min(mean_tune_nll, lambda); lower lambda wins an exact loss tie",
                                 "candidate_losses": {str(lam): {"tune_events": 0, "loss_sum": None,
                                                                  "mean_tune_nll": None} for lam in GRID}}
    return selected, details


def metrics_for(p: np.ndarray, y: np.ndarray) -> dict:
    if len(y) == 0:
        return {"eval_events": 0, "mean_nll": None, "mean_brier": None, "accuracy": None, "top_label_ece": None}
    confidence = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(np.float64)
    bucket = np.minimum((confidence * 10).astype(int), 9)
    ece = sum(abs(float(confidence[bucket == b].sum() - correct[bucket == b].sum())) for b in range(10)) / len(y)
    return {"eval_events": int(len(y)),
            "mean_nll": float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-15)).mean()),
            "mean_brier": float(np.square(p - np.eye(6)[y]).sum(axis=1).mean()),
            "accuracy": float(correct.mean()), "top_label_ece": float(ece)}


def run(pack: Path, evidence_dir: Path, out: Path) -> dict:
    local = pack / "LOCAL"
    groups_path = local / "groups.csv"
    shards = local / "EVENT_SHARDS"
    frozen_config = pack / "CFG" / "frozen_hm.json"
    scorer = ROOT / "PROGRAMS" / "HM" / "build_hm_b1_authority_impl.py"
    spec = importlib.util.spec_from_file_location("hm_raw_scorer", scorer)
    legacy = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(legacy)
    cfg = json.loads(frozen_config.read_text(encoding="utf-8"))
    if cfg.get("diagnostic_only") is not True:
        raise ValueError("HM_DIAGNOSTIC_IDENTITY_CHANGED")

    groups = pd.read_csv(groups_path, dtype=str, keep_default_na=False)
    expected_cols = ["product_group_id", "department", *[f"sku_{i}" for i in range(6)]]
    if list(groups.columns) != expected_cols or len(groups) != 225:
        raise ValueError("HM_BUILT_GROUPS_SCHEMA_OR_COUNT_MISMATCH")
    generated_group_ids = set(groups.product_group_id.astype(str))
    formal_groups = set()

    audit_rows = []
    lambda_grid_rows = []
    metric_data: dict[str, list] = {fold: [[], []] for fold in FOLDS}
    paired_rows = []
    group_tokens = {gid: f"G{i+1:03d}" for i, gid in enumerate(sorted(groups.product_group_id.astype(str)))}
    observed_by_block = {fold: 0 for fold in FOLDS}
    for group_row in groups.itertuples(index=False, name=None):
        gid, _, *candidate_values = group_row
        gid = str(gid)
        candidates = [str(x) for x in candidate_values]
        path = shards / f"{gid}.csv"
        raw_group = pd.read_csv(path, dtype=str, keep_default_na=False)
        required = {"event_id", "household_id", "event_time", "week_index", "product_group_id", "target_sku"}
        if not required.issubset(raw_group.columns):
            raise ValueError("HM_EVENT_SHARD_SCHEMA_MISMATCH")
        if len(raw_group) == 0:
            raw_group["week_index"] = pd.Series(dtype=int)
        else:
            raw_group["week_index"] = pd.to_numeric(raw_group.week_index, errors="raise").astype(int)
        raw_group["event_time"] = pd.to_datetime(raw_group.event_time, utc=True, errors="raise")
        raw_group["choice_idx"] = raw_group.target_sku.astype(str).map({sku: idx for idx, sku in enumerate(candidates)})
        if raw_group.choice_idx.isna().any():
            raise ValueError("HM_EVENT_TARGET_NOT_IN_CANDIDATES")
        if bool(raw_group.week_index.between(33, 53).any()):
            formal_groups.add(gid)
        raw_group["choice_idx"] = raw_group.choice_idx.astype(np.int8)
        raw_group["task_id"] = gid
        raw_group["source_row_key"] = raw_group.event_id.astype(str)
        raw_group["user_id"] = raw_group.household_id.astype(str)
        b0_map = b0_by_event(raw_group)
        tune_prior_map = market_prior_by_event(raw_group, None)
        for block, (tune_weeks, eval_weeks) in FOLDS.items():
            frame = make_frame(raw_group, candidates, block, tune_weeks, eval_weeks)
            selected, details = select_lambda(frame, tune_prior_map)
            for bin_name in BINS:
                value = float(selected[bin_name])
                detail = details[bin_name]
                audit_rows.append({
                    "group_token": group_tokens[gid],
                    "formal_r11_group": gid in formal_groups,
                    "block_id": block,
                    "history_bin": bin_name,
                    "fresh_raw_tune_events": int(details[bin_name]["tune_events"]),
                    "fresh_lambda_from_raw_tune": value,
                    "tuning_prior_variant": "V1_CUM_RAW_TUNE_ONLY",
                    "scoring_prior_variant": "B1_D28_FIXED_RAW",
                    "fresh_fallback_used": bool(details[bin_name]["fallback_used"]),
                    "eval_outcomes_used_for_tuning": False,
                })
                candidate_losses = detail["candidate_losses"]
                for lam in GRID:
                    loss = candidate_losses[str(lam)]
                    lambda_grid_rows.append({
                        "group_token": group_tokens[gid],
                        "block_id": block,
                        "history_bin": bin_name,
                        "formal_r11_group": gid in formal_groups,
                        "tuning_prior_variant": "V1_CUM_RAW_TUNE_ONLY",
                        "tuning_prior_definition": "all earlier RAW task events, leave-focus-household-out, +1 smoothing; no elapsed window",
                        "evaluation_prior_variant": "B1_D28_FIXED_RAW",
                        "event_time_order": "stable ascending event_time then event_id; all equal-time TUNE rows scored before batch update",
                        "candidate_lambda": float(lam),
                        "tune_events": int(loss["tune_events"]),
                        "tune_loss_sum": loss["loss_sum"],
                        "mean_tune_nll": loss["mean_tune_nll"],
                        "fresh_selected_lambda": value,
                        "fresh_best_mean_tune_nll": detail.get("selected_mean_tune_nll"),
                        "second_best_lambda": detail.get("second_best_lambda"),
                        "second_best_mean_tune_nll": detail.get("second_best_mean_tune_nll"),
                        "exact_best_tie_count": detail.get("exact_best_tie_count", 0),
                        "exact_best_tie_lambdas": "|".join(str(x) for x in detail.get("exact_best_tie_lambdas", [])),
                        "tie_break_rule": detail.get("tie_break_rule"),
                        "fresh_fallback_used": bool(detail["fallback_used"]),
                        "eval_outcomes_used_for_tuning": False,
                    })
            # The recovered exact scoring helper is used only for prediction;
            # its historical main() is intentionally never invoked.
            prediction_rows = legacy.score_rows(frame, block, {gid: {block: selected}}, b0_map)
            if gid in formal_groups and len(prediction_rows):
                p = np.asarray([[row[f"p{i}"] for i in range(6)] for row in prediction_rows], dtype=np.float64)
                y = np.asarray([int(row["y"]) for row in prediction_rows], dtype=np.int64)
                observed_by_block[block] += len(y)
                metric_data[block][0].append(p)
                metric_data[block][1].append(y)
                frame_users = {(str(row.event_id), str(row.source_row_key)): str(row.user_id)
                               for row in frame.itertuples(index=False)}
                for prediction in prediction_rows:
                    key = (str(prediction["event_id"]), str(prediction["source_row_key"]))
                    user_id = frame_users[key]
                    m0 = np.asarray(b0_map[key], dtype=np.float64)
                    b1 = np.asarray([prediction[f"p{i}"] for i in range(6)], dtype=np.float64)
                    target = int(prediction["y"])
                    depth = int(prediction["history_depth"])
                    own = np.asarray(prediction["personal_counts"], dtype=np.float64)
                    p0 = (own + 1.0) / (depth + 6.0)
                    h0 = p0 if depth > 0 else m0
                    f50 = 0.5 * p0 + 0.5 * m0 if depth > 0 else m0
                    one_hot = np.arange(6) == target
                    depth_band = "0" if depth == 0 else ("1-2" if depth <= 2 else ("3-9" if depth <= 9 else "10+"))
                    paired_rows.append({
                        "market": "HM", "method_id": "V9_HM_EXPLICIT_TIE_RULE", "model_id": "B1_PRIMARY",
                        "event_key": hashlib.sha256((key[0] + "|" + key[1]).encode()).hexdigest()[:24],
                        "cluster_id": hashlib.sha256(user_id.encode()).hexdigest()[:24],
                        "task_id": hashlib.sha256(gid.encode()).hexdigest()[:24],
                        "block_id": block, "history_depth": depth, "depth_band": depth_band, "y": target,
                        "m0_nll": float(-np.log(max(float(m0[target]), 1e-15))),
                        "b1_nll": float(-np.log(max(float(b1[target]), 1e-15))),
                        "h0_nll": float(-np.log(max(float(h0[target]), 1e-15))),
                        "f50_nll": float(-np.log(max(float(f50[target]), 1e-15))),
                        "m0_brier": float(np.square(m0 - np.eye(6)[target]).sum()),
                        "b1_brier": float(np.square(b1 - np.eye(6)[target]).sum()),
                        "h0_brier": float(np.square(h0 - one_hot).sum()),
                        "f50_brier": float(np.square(f50 - one_hot).sum()),
                        "m0_confidence": float(m0.max()), "m0_correct": int(np.argmax(m0) == target),
                        "b1_confidence": float(b1.max()), "b1_correct": int(np.argmax(b1) == target),
                        "h0_confidence": float(h0.max()), "h0_correct": int(np.argmax(h0) == target),
                        "f50_confidence": float(f50.max()), "f50_correct": int(np.argmax(f50) == target),
                    })
        # Release group-local raw identifiers before moving to the next group.
        del raw_group

    pd.DataFrame(audit_rows).to_csv(out / "HM_LAMBDA_AUDIT.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(lambda_grid_rows).to_csv(out / "HM_TUNE_LAMBDA_GRID_ALL.csv", index=False, encoding="utf-8-sig")
    if len(formal_groups) != 222:
        raise ValueError("HM_GENERATED_EVALUATION_GROUP_COUNT")
    pd.DataFrame([row for row in lambda_grid_rows if row["formal_r11_group"]]).to_csv(
        out / "HM_TUNE_LAMBDA_GRID_FORMAL_FRESH.csv", index=False, encoding="utf-8-sig")
    metric_rows_out = []
    for block in list(FOLDS) + ["ALL"]:
        if block == "ALL":
            p = np.concatenate([np.concatenate(metric_data[b][0], axis=0) for b in FOLDS])
            y = np.concatenate([np.concatenate(metric_data[b][1]) for b in FOLDS])
        else:
            p = np.concatenate(metric_data[block][0], axis=0) if metric_data[block][0] else np.empty((0, 6))
            y = np.concatenate(metric_data[block][1]) if metric_data[block][1] else np.empty(0, dtype=np.int64)
        row = {"market": "HM", "block_id": block, **metrics_for(p, y),
               "authority_tier": "HM_DEVELOPMENT_LIMITED_TRANSFER_CANDIDATE_DIAGNOSTIC"}
        metric_rows_out.append(row)
    pd.DataFrame(metric_rows_out).to_csv(out / "HM_METRICS.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(paired_rows).to_csv(out / "PAIR_LOSSES_PRIVATE.csv.gz", index=False,
                                     encoding="utf-8-sig", compression="gzip")
    receipt = {
        "market": "HM",
        "status": "PASS_CANDIDATE_SCORE_NOT_AUTHORITY",
        "authority_tier": "HM_DEVELOPMENT_LIMITED_TRANSFER_ONLY",
        "science_identity": "DIAGNOSTIC_ONLY_RETAINED; NOT_INDEPENDENT_CONFIRMATION",
        "provider_raw_only": True,
        "uses_historical_predictions_as_input": False,
        "uses_historical_event_rows_as_input": False,
        "fresh_raw_groups": int(len(groups)),
        "formal_r11_groups_scored": int(len(formal_groups)),
        "evaluation_group_selection": "generated raw event shards with any event in frozen evaluation weeks 33-53",
        "historic_crosswalk_inputs_used": False,
        "fresh_raw_event_manifest_sha256": json.loads((pack / "STATE" / "EVENT_BUILD_DONE.json").read_text(encoding="utf-8"))["events_manifest_sha256"],
        "raw_builder_sources_sha256": {
            name: sha(ROOT / "PROGRAMS" / "HM" / "HMPACK" / "PROGRAM" / name)
            for name in ("common.py", "prepare_frozen_groups.py", "prepare_event_shards.py")
        },
        "exact_recovered_scorer_sha256": sha(scorer),
        "adapter_sha256": sha(Path(__file__).resolve()),
        "formal_eval_events_by_block": observed_by_block,
        "eval_denominator_total": int(sum(observed_by_block.values())),
        "fresh_raw_tune_lambda_cells": len(audit_rows),
        "formal_lambda_cells": int(sum(bool(row["formal_r11_group"]) for row in audit_rows)),
        "nonformal_lambda_cells": int(sum(not bool(row["formal_r11_group"]) for row in audit_rows)),
        "eval_outcomes_used_for_lambda_selection": False,
        "market_prior_reconstruction": "RAW event counts in trailing 28 days, same date scored before update, excluding focus customer, +1 each candidate",
        "diagnostic_only_preserved": True,
        "formal_r11_result": False,
        "blocker": "The dataset configuration remains diagnostic_only=true; this route does not claim an independent authority result.",
    }
    write_json(out / "HM_ROUTE_RESULT.json", receipt)
    return receipt


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", required=True, type=Path)
    parser.add_argument("--evidence-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.pack, args.evidence_dir, args.out)
    print(json.dumps({k: result[k] for k in ("status", "formal_r11_groups_scored", "eval_denominator_total", "fresh_raw_tune_lambda_cells")}, sort_keys=True))
    raise SystemExit(3 if result["status"].startswith("PASS_CANDIDATE") else 2)
