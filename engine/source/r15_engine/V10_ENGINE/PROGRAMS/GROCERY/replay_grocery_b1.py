"""Frozen Tier-C Grocery B1 replay for the six-choice CURRENT_D28 ledger.

TUNE is a separate first pass. EVAL can only be scored after TUNE_SELECTION.json
has been written and the source hash matches this exact file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

GRID = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 40.0]
BINS = ["0_2", "3_9", "10_plus"]
BLOCKS = ["W3", "W4", "W5", "W6"]
EPS = 1e-15
EXPECTED_EVAL = 40474
REQUIRED = [
    "market", "event_id", "user_id", "event_time", "task_id", "block_id",
    "split_role", "choice_idx", "chosen_token",
    *[f"candidate_{j}" for j in range(6)],
    *[f"market_p{j}" for j in range(6)],
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def maturity_bin(depth: int) -> str:
    if depth <= 2:
        return "0_2"
    if depth <= 9:
        return "3_9"
    return "10_plus"


def load_ledger(path: Path) -> tuple[pd.DataFrame, str]:
    df = pd.read_csv(path, dtype={"event_id": str, "user_id": str, "task_id": str,
                                  "block_id": str, "split_role": str,
                                  "chosen_token": str})
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"canonical ledger missing columns: {missing}")
    df = df.loc[df.market.astype(str).str.upper().eq("GROCERY")].copy()
    if set(df.block_id.astype(str)) != set(BLOCKS):
        raise ValueError(f"unexpected Grocery blocks: {sorted(df.block_id.astype(str).unique())}")
    if not set(df.split_role.astype(str)).issubset({"FIT", "TUNE", "EVAL"}):
        raise ValueError("unexpected split role")
    if df.event_id.isna().any() or df.event_id.duplicated().any():
        raise ValueError("duplicate or missing canonical event_id")
    df["_ts"] = pd.to_datetime(df.event_time, errors="raise")
    if df["_ts"].isna().any():
        raise ValueError("missing event_time")
    y = pd.to_numeric(df.choice_idx, errors="raise").astype(int)
    if not y.between(0, 5).all():
        raise ValueError("choice_idx outside 0..5")
    df["choice_idx"] = y
    for j in range(6):
        df[f"candidate_{j}"] = df[f"candidate_{j}"].astype(str)
    df["chosen_token"] = df.chosen_token.astype(str)
    chosen_from_index = np.array([
        df.iloc[i][f"candidate_{int(df.iloc[i].choice_idx)}"] for i in range(len(df))
    ], dtype=str)
    if not np.array_equal(chosen_from_index, df.chosen_token.to_numpy(dtype=str)):
        raise ValueError("chosen_token does not match candidate_[choice_idx]")
    prior = df[[f"market_p{j}" for j in range(6)]].to_numpy(dtype=np.float64)
    if not np.isfinite(prior).all() or (prior < 0).any():
        raise ValueError("invalid frozen B0 market prior")
    if np.max(np.abs(prior.sum(axis=1) - 1.0)) > 1e-8:
        raise ValueError("frozen B0 market prior does not sum to one")
    for (block, task), g in df.groupby(["block_id", "task_id"], sort=False):
        if len(g[[f"candidate_{j}" for j in range(6)]].drop_duplicates()) != 1:
            raise ValueError(f"candidate mapping changes within {block}/{task}")
    for block in BLOCKS:
        g = df.loc[df.block_id.eq(block)]
        bounds = {}
        for role in ("FIT", "TUNE", "EVAL"):
            x = g.loc[g.split_role.eq(role), "_ts"]
            if x.empty:
                raise ValueError(f"{block} has no {role} records")
            bounds[role] = (x.min(), x.max())
        if not (bounds["FIT"][1] < bounds["TUNE"][0] and
                bounds["TUNE"][1] < bounds["EVAL"][0]):
            raise ValueError(f"{block} FIT/TUNE/EVAL chronology is not strictly separated")
    eval_df = df.loc[df.split_role.eq("EVAL")]
    if len(eval_df) != EXPECTED_EVAL or eval_df.event_id.duplicated().any():
        raise ValueError(f"frozen Grocery EVAL identity failed: n={len(eval_df)}")
    return df, sha256(path)


def state_key(row) -> tuple[str, str]:
    return str(row.user_id), str(row.task_id)


def batches(df: pd.DataFrame):
    for _, batch in df.groupby("_ts", sort=True):
        yield batch.sort_values("event_id", kind="mergesort")


def counts_for(state: dict, row) -> Counter:
    return state.get(state_key(row), Counter())


def prob_for(row, counts: Counter, lam: float) -> np.ndarray:
    n = np.asarray([counts.get(str(getattr(row, f"candidate_{j}")), 0) for j in range(6)],
                   dtype=np.float64)
    m = np.asarray([float(getattr(row, f"market_p{j}")) for j in range(6)], dtype=np.float64)
    return (n + lam * m) / (float(n.sum()) + lam)


def update_batch(state: dict, batch: pd.DataFrame) -> None:
    for row in batch.sort_values("event_id", kind="mergesort").itertuples(index=False):
        key = (str(row.user_id), str(row.task_id))
        state.setdefault(key, Counter())[str(row.chosen_token)] += 1


def tune_block(g: pd.DataFrame) -> dict:
    state: dict[tuple[str, str], Counter] = {}
    score = {b: {lam: [0.0, 0] for lam in GRID} for b in BINS}
    fit = g.loc[g.split_role.eq("FIT")].copy()
    for batch in batches(fit):
        update_batch(state, batch)
    tune = g.loc[g.split_role.eq("TUNE")].copy()
    for batch in batches(tune):
        for row in batch.itertuples(index=False):
            counts = counts_for(state, row)
            depth = int(sum(counts.values()))
            b = maturity_bin(depth)
            y = int(row.choice_idx)
            for lam in GRID:
                p = prob_for(row, counts, lam)
                score[b][lam][0] += -math.log(max(float(p[y]), EPS))
                score[b][lam][1] += 1
        update_batch(state, batch)
    chosen, detail = {}, {}
    for b in BINS:
        values = [(score[b][lam][0] / score[b][lam][1], lam)
                  for lam in GRID if score[b][lam][1] > 0]
        if not values:
            raise ValueError(f"{g.block_id.iloc[0]} TUNE has no records in maturity bin {b}")
        mean_nll, best = min(values, key=lambda x: (x[0], x[1]))
        chosen[b] = float(best)
        detail[b] = {
            "n_tune_events": int(score[b][best][1]),
            "selected_lambda": float(best),
            "selected_mean_tune_nll": float(mean_nll),
            "mean_nll_by_lambda": {
                str(lam): float(score[b][lam][0] / score[b][lam][1])
                for lam in GRID if score[b][lam][1] > 0
            },
        }
    return {"lambda_by_maturity_bin": chosen, "tune_detail": detail}


def tune_pass(ledger: Path, out: Path, workpack_zip: Path | None) -> None:
    df, ledger_hash = load_ledger(ledger)
    code_path = Path(__file__).resolve()
    code_hash = sha256(code_path)
    blocks = {}
    for block in BLOCKS:
        blocks[block] = tune_block(df.loc[df.block_id.eq(block)].copy())
        print("TUNE_FROZEN", block,
              json.dumps(blocks[block]["lambda_by_maturity_bin"], sort_keys=True), flush=True)
    obj = {
        "status": "PASS_TUNE_ONLY_LAMBDA_FREEZE",
        "authority_tier": "POSTHOC_FROZEN_REPLAY",
        "canonical_ledger": str(ledger.resolve()),
        "canonical_ledger_sha256": ledger_hash,
        "replay_source": str(code_path),
        "replay_source_sha256": code_hash,
        "workpack_zip": str(workpack_zip.resolve()) if workpack_zip else None,
        "workpack_zip_sha256": sha256(workpack_zip) if workpack_zip else None,
        "formula": "p_j=(N_hj+lambda*m_hj)/(S+lambda)",
        "market_prior": "frozen Grocery canonical market_p0..5 CURRENT_D28 leave-one-user-out +1-smoothed prior",
        "personal_history": "cumulative pre-event exact-item purchase counts within user x frozen task; FIT initializes TUNE; FIT+TUNE initialize EVAL; prior EVAL events update only after scoring; no look-ahead",
        "tuning_split": "per frozen walk-forward block, FIT history then designated TUNE rows only",
        "lambda_grid": GRID,
        "maturity_bins": {"0_2": "history depth 0-2", "3_9": "history depth 3-9", "10_plus": "history depth 10+"},
        "tie_rule": "minimum mean TUNE NLL; exact ties select smaller lambda",
        "fallback_rules": "No TUNE rows in a required maturity bin is a hard stop; no history gives the frozen market prior; no EVAL-based parameter selection.",
        "eval_outcomes_used_for_tuning": False,
        "blocks": blocks,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    print("GROCERY_B1_TUNE_FREEZE_PASS", out.resolve(), "source_sha256=" + code_hash)


def eval_pass(ledger: Path, tune_file: Path, out: Path, receipt: Path,
              workpack_zip: Path | None, protocol_dir: Path | None) -> None:
    df, ledger_hash = load_ledger(ledger)
    code_path = Path(__file__).resolve()
    code_hash = sha256(code_path)
    frozen = json.loads(tune_file.read_text(encoding="utf-8"))
    if frozen.get("status") != "PASS_TUNE_ONLY_LAMBDA_FREEZE":
        raise ValueError("TUNE freeze is not valid")
    if frozen.get("canonical_ledger_sha256") != ledger_hash:
        raise ValueError("TUNE freeze canonical ledger hash mismatch")
    if frozen.get("replay_source_sha256") != code_hash:
        raise ValueError("TUNE freeze scorer hash mismatch")
    if frozen.get("eval_outcomes_used_for_tuning") is not False:
        raise ValueError("TUNE freeze does not attest no EVAL-based tuning")
    p_by_id, meta_by_id = {}, {}
    for block in BLOCKS:
        g = df.loc[df.block_id.eq(block)].copy()
        lmap = frozen["blocks"][block]["lambda_by_maturity_bin"]
        if set(lmap) != set(BINS):
            raise ValueError(f"{block} frozen lambda bins mismatch")
        state: dict[tuple[str, str], Counter] = {}
        for batch in batches(g):
            for row in batch.itertuples(index=False):
                if str(row.split_role) != "EVAL":
                    continue
                counts = counts_for(state, row)
                depth = int(sum(counts.values()))
                b = maturity_bin(depth)
                lam = float(lmap[b])
                p = prob_for(row, counts, lam)
                if not np.isfinite(p).all() or (p < 0).any() or abs(float(p.sum()) - 1.0) > 1e-8:
                    raise ValueError(f"invalid B1 probabilities for {row.event_id}")
                p_by_id[str(row.event_id)] = p
                meta_by_id[str(row.event_id)] = (depth, b, lam, block, str(row.task_id), str(row.user_id))
            update_batch(state, batch)
        print("EVAL_SCORED", block,
              sum(1 for x in meta_by_id.values() if x[3] == block), flush=True)
    expected = df.loc[df.split_role.eq("EVAL"), "event_id"].astype(str).tolist()
    if len(expected) != EXPECTED_EVAL or set(expected) != set(p_by_id) or len(p_by_id) != EXPECTED_EVAL:
        raise ValueError("B1 event-key coverage does not match frozen Grocery EVAL")
    eval_df = df.loc[df.split_role.eq("EVAL")].copy()
    rows = []
    for row in eval_df.itertuples(index=False):
        eid = str(row.event_id)
        depth, b, lam, block, task, user = meta_by_id[eid]
        rows.append({"event_id": eid, **{f"p{j}": float(p_by_id[eid][j]) for j in range(6)},
                     "history_depth": int(depth), "maturity_bin": b, "lambda": float(lam),
                     "block_id": block, "task_id": task, "consumer_id": user})
    result = pd.DataFrame(rows).sort_values("event_id", kind="mergesort")
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False, compression="gzip", float_format="%.17g")
    check = pd.read_csv(out, compression="gzip")
    prob = check[[f"p{j}" for j in range(6)]].to_numpy(float)
    if len(check) != EXPECTED_EVAL or check.event_id.duplicated().any():
        raise ValueError("written B1 matrix has wrong row count or duplicate keys")
    if not np.isfinite(prob).all() or (prob < 0).any() or np.max(np.abs(prob.sum(1) - 1.0)) > 1e-8:
        raise ValueError("written B1 matrix failed probability validation")
    protocol_hashes = {}
    if protocol_dir:
        for name in ("00_START_HERE.md", "01_SCIENCE_LOCK.md", "02_GROCERY_B1_RECOVERY_PROTOCOL.md"):
            p = protocol_dir / name
            if p.is_file():
                protocol_hashes[name] = sha256(p)
    receipt_obj = {
        "authority_tier": "POSTHOC_FROZEN_REPLAY",
        "status": "PASS_POSTHOC_FROZEN_REPLAY_AUTHORITY",
        "event_denominator": EXPECTED_EVAL,
        "event_order_key": ["block_id", "event_time"],
        "same_timestamp_policy": "score all rows at a timestamp before any row updates history; post-score updates sorted by event_id",
        "formula": "p_j=(N_hj+lambda*m_hj)/(S+lambda)",
        "market_prior_identity": "WPK/WORK/LEDGERS/GROCERY_CANONICAL.csv.gz market_p0..5; frozen CURRENT_D28 leave-one-user-out +1-smoothed market prior",
        "personal_history_definition": "cumulative prior exact-item counts for the six frozen candidate SKUs within consumer x frozen task; each observed chosen SKU increments after timestamp scoring",
        "lambda_grid": GRID,
        "maturity_grouping": "pre-event history depth: 0-2, 3-9, 10+",
        "tuning_period_split": "per frozen W3-W6 block using FIT initialization and that block's TUNE rows only; EVAL labels never select parameters",
        "lambda_by_block": {b: frozen["blocks"][b]["lambda_by_maturity_bin"] for b in BLOCKS},
        "tune_selection_sha256": sha256(tune_file),
        "fallback_rules": frozen["fallback_rules"],
        "eval_outcomes_used_for_tuning": False,
        "source_files": [
            {"path": str(ledger.resolve()), "sha256": ledger_hash, "role": "frozen canonical ledger and B0 prior"},
            {"path": str(code_path), "sha256": code_hash, "role": "exact executed replay scorer"},
            {"path": str(tune_file.resolve()), "sha256": sha256(tune_file), "role": "TUNE-only lambda freeze"},
        ],
        "protocol_sha256": protocol_hashes,
        "workpack_zip": str(workpack_zip.resolve()) if workpack_zip else None,
        "workpack_zip_sha256": sha256(workpack_zip) if workpack_zip else None,
        "probability_file": str(out.resolve()),
        "probability_file_sha256": sha256(out),
        "probability_shape": [len(check), 6],
        "unique_event_keys": int(check.event_id.nunique()),
        "max_probability_sum_error": float(np.max(np.abs(prob.sum(1) - 1.0))),
    }
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps(receipt_obj, indent=2) + "\n", encoding="utf-8")
    print("GROCERY_B1_EVAL_AUTHORITY_PASS", out.resolve(),
          "sha256=" + receipt_obj["probability_file_sha256"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "eval"], required=True)
    ap.add_argument("--ledger", type=Path, required=True)
    ap.add_argument("--tune-file", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, default=Path("OUTPUT/GROCERY_B1_AUTHORITY/GROCERY_B1_AUTHORITY_RECEIPT.json"))
    ap.add_argument("--workpack-zip", type=Path)
    ap.add_argument("--protocol-dir", type=Path)
    a = ap.parse_args()
    if a.stage == "tune":
        tune_pass(a.ledger, a.tune_file, a.workpack_zip)
    else:
        eval_pass(a.ledger, a.tune_file, a.out, a.receipt, a.workpack_zip, a.protocol_dir)


if __name__ == "__main__":
    main()
