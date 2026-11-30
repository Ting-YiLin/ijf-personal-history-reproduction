from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "PROGRAMS" / "GROCERY"))
sys.path.insert(0, str(ROOT / "PROGRAMS" / "HM"))
import grocery_raw_b1_adapter as adapter
import replay_grocery_b1 as grocery_legacy
import hm_b1_adapter

hm_spec = importlib.util.spec_from_file_location(
    "hm_legacy_scoring_reference", ROOT / "PROGRAMS" / "HM" / "build_hm_b1_authority_impl.py")
hm_legacy = importlib.util.module_from_spec(hm_spec)
assert hm_spec and hm_spec.loader
hm_spec.loader.exec_module(hm_legacy)


def source_rows() -> pd.DataFrame:
    rows = []
    candidates = [f"P{i}" for i in range(6)]
    stamp = pd.Timestamp("2020-01-01T00:00:00")
    seq = 0
    for user, depth in (("u0", 0), ("u1", 2), ("u2", 5), ("u3", 11)):
        for i in range(depth):
            rows.append({"event_time": stamp + pd.Timedelta(int(i), unit="D"), "split_role": "FIT",
                         "user_id": user, "task_id": "t0", "choice_idx": i % 6,
                         "chosen_token": candidates[i % 6], "event_id": f"e{seq:04d}"})
            seq += 1
    for user in ("u0", "u1", "u2", "u3"):
        rows.append({"event_time": stamp + pd.Timedelta(20, unit="D"), "split_role": "TUNE",
                     "user_id": user, "task_id": "t0", "choice_idx": 1,
                     "chosen_token": candidates[1], "event_id": f"e{seq:04d}"})
        seq += 1
    for user in ("u0", "u1", "u2", "u3"):
        rows.append({"event_time": stamp + pd.Timedelta(21, unit="D"), "split_role": "EVAL",
                     "user_id": user, "task_id": "t0", "choice_idx": 2,
                     "chosen_token": candidates[2], "event_id": f"e{seq:04d}"})
        seq += 1
    df = pd.DataFrame(rows)
    for j, candidate in enumerate(candidates):
        df[f"candidate_{j}"] = candidate
        df[f"market_p{j}"] = 1.0 / 6.0
    df["_ts"] = df.event_time
    df["block_id"] = "W3"
    df["source_row_key"] = df.event_id
    return df.sort_values(["event_time", "event_id"], kind="mergesort", ignore_index=True)


def main() -> None:
    df = source_rows()
    old = grocery_legacy.tune_block(df)
    new = adapter.tune_block_fast(df, grocery_legacy)
    if old != new:
        raise SystemExit("FAIL_TUNE_ADAPTER_DIFFERS_FROM_RECOVERED_SCORER")
    selected = old["lambda_by_maturity_bin"]
    b0 = {(str(row.event_id), str(row.source_row_key)): np.full(6, 1.0 / 6.0)
          for row in df.itertuples(index=False)}
    expected = []
    reference_state = {}
    for batch_df in grocery_legacy.batches(df):
        for row in batch_df.itertuples(index=False):
            if row.split_role != "EVAL":
                continue
            counts = grocery_legacy.counts_for(reference_state, row)
            depth = int(sum(counts.values()))
            maturity = grocery_legacy.maturity_bin(depth)
            p = grocery_legacy.prob_for(row, counts, float(selected[maturity]))
            expected.append({"event_id": str(row.event_id), **{f"p{i}": float(p[i]) for i in range(6)}})
        grocery_legacy.update_batch(reference_state, batch_df)
    state = {}
    actual = []
    for batch in adapter.fast_time_batches(df):
        for row in batch:
            if row.split_role != "EVAL":
                continue
            counts = grocery_legacy.counts_for(state, row)
            depth = int(sum(counts.values()))
            maturity = grocery_legacy.maturity_bin(depth)
            p = grocery_legacy.prob_for(row, counts, float(selected[maturity]))
            actual.append({"event_id": str(row.event_id), **{f"p{i}": float(p[i]) for i in range(6)}})
        adapter.update_batch_fast(state, batch)
    if len(expected) != len(actual):
        raise SystemExit("FAIL_EVAL_ADAPTER_ROW_COUNT")
    for left, right in zip(expected, actual):
        if left["event_id"] != right["event_id"] or not np.array_equal(
                np.asarray([left[f"p{i}"] for i in range(6)]),
                np.asarray([right[f"p{i}"] for i in range(6)])):
            raise SystemExit("FAIL_EVAL_ADAPTER_DIFFERS_FROM_RECOVERED_SCORER")

    hm_df = df.copy()
    hm_df["event_time"] = pd.to_datetime(hm_df.event_time, utc=True)
    hm_df["household_id"] = hm_df.user_id
    hm_b0 = {(str(row.event_id), str(row.source_row_key)): np.full(6, 1.0 / 6.0)
             for row in hm_df.itertuples(index=False)}
    hm_selected, _ = hm_b1_adapter.select_lambda(hm_df, hm_b0)
    changed = hm_df.copy()
    changed.loc[changed.split_role.eq("EVAL"), "choice_idx"] = 5
    if hm_b1_adapter.select_lambda(changed, hm_b0)[0] != hm_selected:
        raise SystemExit("FAIL_HM_EVAL_LABEL_CHANGED_TUNE_SELECTION")
    hm_rows = hm_legacy.score_rows(hm_df, "W3", {"t0": {"W3": hm_selected}}, hm_b0)
    hm_probs = np.asarray([[row[f"p{i}"] for i in range(6)] for row in hm_rows], dtype=np.float64)
    if len(hm_rows) != 4 or not np.isfinite(hm_probs).all() or np.max(np.abs(hm_probs.sum(axis=1) - 1.0)) > 1e-12:
        raise SystemExit("FAIL_HM_RECOVERED_SCORER_OUTPUT_VALIDATION")
    print("PASS_V6_ADAPTER_EQUIVALENCE", "grocery_tune_cells=3", "grocery_eval_rows=4",
          "hm_eval_label_invariance=true", "hm_eval_rows=4")


if __name__ == "__main__":
    main()
