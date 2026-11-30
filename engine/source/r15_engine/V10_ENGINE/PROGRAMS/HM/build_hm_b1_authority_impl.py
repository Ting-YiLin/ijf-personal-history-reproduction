from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


BLOCK_COUNTS = {"W3": 68689, "W4": 76951, "W5": 63551, "W6": 83655}
P = [f"p{i}" for i in range(6)]
EPS = 1e-15


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def verify_receipt(root: Path, receipt: dict) -> dict:
    if receipt.get("status") != "PASS":
        raise SystemExit("B1_BUILDER_FAIL authority receipt not PASS")
    if receipt.get("b1_identity") != "B1_D28_FIXED":
        raise SystemExit("B1_BUILDER_FAIL authority identity")
    impl = Path(__file__).resolve()
    if receipt.get("implementation_sha256") != sha(impl):
        raise SystemExit("B1_BUILDER_FAIL implementation hash does not match receipt")
    bindings = receipt.get("source_bindings", {})
    for entry in bindings.get("files", []):
        p = Path(entry["path"])
        if not p.is_file() or sha(p) != entry["sha256"]:
            raise SystemExit("B1_BUILDER_FAIL authority source identity " + str(p))
    return receipt


def cache_for(root: Path, block: str, cache_root: Path, receipt: dict):
    d = cache_root / "HM" / block
    mp = d / "manifest.json"
    m = json.loads(mp.read_text(encoding="utf-8"))
    manifest_hashes = receipt["p3_cache_blocks"][block]
    if sha(mp) != manifest_hashes["manifest_sha256"]:
        raise SystemExit("B1_BUILDER_FAIL cache manifest identity " + block)
    for name, expected in manifest_hashes["arrays"].items():
        p = d / name
        if not p.is_file() or sha(p) != expected:
            raise SystemExit("B1_BUILDER_FAIL cache array identity " + block + "/" + name)
    split = np.load(d / "split.npy", mmap_mode="r", allow_pickle=False)
    market = np.load(d / "market_p.npy", mmap_mode="r", allow_pickle=False)
    if len(split) != int(m["rows"]) or market.shape != (len(split), 6):
        raise SystemExit("B1_BUILDER_FAIL cache shape " + block)
    eval_idx = np.flatnonzero(np.asarray(split) == 2)
    eval_meta_path = d / "eval_meta.csv.gz"
    if sha(eval_meta_path) != manifest_hashes["eval_meta_sha256"]:
        raise SystemExit("B1_BUILDER_FAIL cache eval metadata identity " + block)
    meta = pd.read_csv(eval_meta_path, compression="gzip", dtype=str)
    if len(meta) != len(eval_idx) or len(eval_idx) != BLOCK_COUNTS[block]:
        raise SystemExit("B1_BUILDER_FAIL cache eval metadata count " + block)
    meta["eval_ordinal"] = pd.to_numeric(meta["eval_ordinal"], errors="raise").astype(np.int64)
    if not np.array_equal(meta["eval_ordinal"].to_numpy(), np.arange(len(meta))):
        raise SystemExit("B1_BUILDER_FAIL cache eval ordinal " + block)
    pmap = {}
    for ordinal, eid, srk in zip(meta.eval_ordinal, meta.event_id, meta.source_row_key):
        pmap[(eid, srk)] = np.asarray(market[eval_idx[int(ordinal)]], dtype=np.float64)
    return pmap, split, market


def score_rows(df: pd.DataFrame, block: str, lambda_maps: dict, b0_by_key: dict) -> list[dict]:
    output = []
    history: dict[tuple[str, str], dict[str, int]] = {}
    # Same timestamp rows are scored before any member updates personal history.
    for task, task_df in df.groupby("task_id", sort=False):
        if task not in lambda_maps or block not in lambda_maps[task]:
            raise SystemExit("B1_BUILDER_FAIL missing historical lambda map " + str(task) + " " + block)
        task_rows = list(task_df.itertuples(index=False))
        i = 0
        while i < len(task_rows):
            t = task_rows[i].event_time
            j = i + 1
            while j < len(task_rows) and task_rows[j].event_time == t:
                j += 1
            batch = task_rows[i:j]
            for r in batch:
                key = (str(task), str(r.user_id))
                counts = history.get(key, {})
                k = int(sum(counts.values()))
                bin_key = "0_2" if k <= 2 else ("3_9" if k <= 9 else "10_plus")
                if r.split_role != "EVAL":
                    continue
                lam = float(lambda_maps[str(task)][block][bin_key])
                b0 = b0_by_key[(r.event_id, r.source_row_key)]
                own = np.asarray([counts.get(str(getattr(r, f"candidate_{z}")), 0) for z in range(6)], dtype=np.float64)
                scores = lam * b0 + own
                den = float(scores.sum())
                if not np.isfinite(scores).all() or den <= 0:
                    raise SystemExit("B1_BUILDER_FAIL invalid B1 score " + r.event_id)
                probs = scores / den
                y = int(r.choice_idx)
                if str(getattr(r, f"candidate_{y}")) != str(r.chosen_token):
                    raise SystemExit("B1_BUILDER_FAIL chosen token/candidate mismatch " + r.event_id)
                output.append({
                    "event_id": r.event_id, "source_row_key": r.source_row_key, "block_id": block,
                    "task_id": str(task), "y": y, "history_depth": k, "lambda_bin": bin_key,
                    "personal_counts": [int(value) for value in own],
                    **{f"p{z}": float(probs[z]) for z in range(6)},
                })
            for r in batch:
                key = (str(task), str(r.user_id))
                counts = history.setdefault(key, {})
                token = str(getattr(r, f"candidate_{int(r.choice_idx)}"))
                counts[token] = counts.get(token, 0) + 1
            i = j
    return output


def commit_block(root: Path, block: str, output: list[dict]) -> str:
    outdir = root / "RESULTS" / "B1"
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"HM_B1_{block}_predictions.csv.gz"
    tmp = out.with_name(out.name + ".tmp")
    pd.DataFrame(output).to_csv(tmp, index=False, compression="gzip", float_format="%.17g")
    os.replace(tmp, out)
    out_hash = sha(out)
    state_path = root / "STATE" / "B1_BLOCK_HASHES.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {"builder_sha256": sha(Path(__file__).resolve()), "blocks": {}}
    if state.get("builder_sha256") != sha(Path(__file__).resolve()):
        raise SystemExit("B1_BUILDER_FAIL state implementation identity")
    state.setdefault("blocks", {})[block] = {"rows": len(output), "sha256": out_hash}
    atomic_json(state_path, state)
    return out_hash


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--live-gru-root", required=True)
    ap.add_argument("--block", required=True, choices=list(BLOCK_COUNTS))
    a = ap.parse_args()
    root = Path(a.root).resolve()
    live = Path(a.live_gru_root).resolve()
    block = a.block
    if not live.is_dir():
        raise SystemExit("B1_BUILDER_FAIL live GRU root missing")

    receipt_path = root / "AUTHORITY" / "B1_AUTHORITY_RECEIPT.json"
    if not receipt_path.is_file():
        raise SystemExit("B1_BUILDER_FAIL authority receipt missing")
    receipt = verify_receipt(root, json.loads(receipt_path.read_text(encoding="utf-8")))

    map_path = root / "AUTHORITY" / "HM_B1_HISTORICAL_LAMBDA_MAP.json"
    if not map_path.is_file() or sha(map_path) != receipt["lambda_map_sha256"]:
        raise SystemExit("B1_BUILDER_FAIL lambda map identity")
    lambda_obj = json.loads(map_path.read_text(encoding="utf-8"))
    lambda_maps = lambda_obj["lambda_by_group_block"]
    ledger = Path(receipt["hm_canonical_ledger"]["path"])
    if not ledger.is_file() or sha(ledger) != receipt["hm_canonical_ledger"]["sha256"]:
        raise SystemExit("B1_BUILDER_FAIL canonical H&M ledger identity")
    cache_root = Path(receipt["p3_cache_root"])
    cache_probs, split, market_array = cache_for(root, block, cache_root, receipt)

    use = [
        "market", "event_id", "user_id", "event_time", "task_id", "block_id", "split_role", "choice_idx",
        *[f"candidate_{i}" for i in range(6)], "chosen_token", "source_row_key",
        *[f"market_p{i}" for i in range(6)],
    ]
    dtype = {
        "market": str, "event_id": str, "user_id": str, "task_id": str, "block_id": str,
        "split_role": str, "source_row_key": str, "chosen_token": str,
        **{f"candidate_{i}": str for i in range(6)},
    }
    parts = []
    for chunk in pd.read_csv(ledger, compression="gzip", usecols=use, dtype=dtype, chunksize=200_000):
        chunk = chunk.loc[(chunk.market == "HM") & (chunk.block_id == block)]
        if len(chunk):
            parts.append(chunk.copy())
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=use)
    if len(df) != int(receipt["p3_cache_blocks"][block]["rows"]):
        raise SystemExit("B1_BUILDER_FAIL canonical block row count " + block)
    df["event_time"] = pd.to_datetime(df.event_time, utc=True, errors="raise")
    df["choice_idx"] = pd.to_numeric(df.choice_idx, errors="raise").astype(np.int8)
    if ((df.choice_idx < 0) | (df.choice_idx > 5)).any():
        raise SystemExit("B1_BUILDER_FAIL choice index " + block)
    df.sort_values(["task_id", "event_time", "event_id"], kind="mergesort", inplace=True, ignore_index=True)

    # Cache vectors are verified against the canonical ledger before they enter B1.
    eval_df = df.loc[df.split_role == "EVAL"]
    if len(eval_df) != BLOCK_COUNTS[block] or len(cache_probs) != BLOCK_COUNTS[block]:
        raise SystemExit("B1_BUILDER_FAIL EVAL count " + block)
    ledger_prob = eval_df[[f"market_p{i}" for i in range(6)]].to_numpy(dtype=np.float64)
    cache_prob = np.vstack([cache_probs[(r.event_id, r.source_row_key)] for r in eval_df.itertuples(index=False)])
    if not np.array_equal(ledger_prob, cache_prob):
        if not np.allclose(ledger_prob, cache_prob, rtol=0.0, atol=1e-15):
            raise SystemExit("B1_BUILDER_FAIL B0 cache/ledger vector mismatch " + block)
    b0_by_key = {(r.event_id, r.source_row_key): cache_probs[(r.event_id, r.source_row_key)] for r in eval_df.itertuples(index=False)}

    output = score_rows(df, block, lambda_maps, b0_by_key)

    if len(output) != BLOCK_COUNTS[block]:
        raise SystemExit(f"B1_BUILDER_FAIL prediction count {block} {len(output)}/{BLOCK_COUNTS[block]}")
    pp = np.asarray([[r[f"p{z}"] for z in range(6)] for r in output], dtype=np.float64)
    if not np.isfinite(pp).all() or np.any(pp < 0) or np.max(np.abs(pp.sum(axis=1) - 1)) > 1e-12:
        raise SystemExit("B1_BUILDER_FAIL probability normalization " + block)

    out_hash = commit_block(root, block, output)
    print("B1_BLOCK_BUILD_PASS", block, "rows", len(output), "sha256", out_hash, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
