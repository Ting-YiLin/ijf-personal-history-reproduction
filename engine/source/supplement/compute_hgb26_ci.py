"""Replay HGB-26 paired household CI from saved same-run event losses (no refit)."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np

REPS = 2000
SEED = 2026100101  # frozen HGB configuration, not the V10 default

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    source = a.run_root / "X5_FRESH_RAW" / "PRIVATE_DO_NOT_PUBLISH" / "X5_EVENT_LOSSES_PRIVATE.npz"
    with np.load(source, allow_pickle=False) as z:
        required = {"hh", "nll_hgb_cur", "nll_hgb_cum"}
        if not required.issubset(z.files):
            raise RuntimeError("HGB26_SAVED_EVENT_LOSS_ARRAYS_MISSING")
        hh = z["hh"]
        current = z["nll_hgb_cur"]
        cumulative = z["nll_hgb_cum"]
        if not (len(hh) == len(current) == len(cumulative)):
            raise RuntimeError("HGB26_EVENT_ARRAY_LENGTH_MISMATCH")
        difference = current - cumulative
        unique, inverse = np.unique(hh, return_inverse=True)
        cluster_count = len(unique)
        sums = np.bincount(inverse, weights=difference, minlength=cluster_count).astype(np.float64)
        counts = np.bincount(inverse, minlength=cluster_count).astype(np.float64)
        rng = np.random.default_rng(SEED)
        draws = np.empty(REPS, dtype=np.float64)
        for i in range(REPS):
            idx = rng.integers(0, cluster_count, size=cluster_count)
            draws[i] = sums[idx].sum() / counts[idx].sum()
        lo, hi = np.quantile(draws, [0.025, 0.975]).tolist()
        result = {
            "status": "PASS_REPLAYED_SAME_RUN_EVENT_LOSSES",
            "contrast": "HGB-26 current minus cumulative NLL",
            "events": int(len(difference)), "households": int(cluster_count),
            "current_nll": float(current.mean()), "cumulative_nll": float(cumulative.mean()),
            "difference": float(difference.mean()), "ci95": [float(lo), float(hi)],
            "reps": REPS, "seed": SEED, "cluster": "household",
            "input_sha256": sha(source), "private_event_rows_or_ids_emitted": False,
            "model_fit_performed": False,
        }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "input_sha256"}, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
