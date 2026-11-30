from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "TOOLS"))
from tolerance import scalar, interval, signclass  # noqa: E402

TARGETS = ROOT / "references" / "r16_targets"
REFS = ROOT / "references" / "r16_authority"
MARKETS = ("GROCERY", "HM", "X5", "REES46")
NUM = re.compile(r"(?<![A-Za-z0-9])[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?%?(?![A-Za-z0-9])")
STATIC_HEADERS = {
    "environment", "market", "model", "model & setting", "model / arm", "arm", "x5 arm",
    "contrast", "comparison", "window", "depth", "prior $d$", "family", "definition",
    "interpretation", "role and findings tested", "evaluation blocks", "fit/tune window",
    "tuning prior and grid", "penalty setting", "block pair", "held-out market", "forecast",
    "environment", "model / setting", "market pair", "h&m tuning band", "panel", "metric definition",
}
MEASURE_WORDS = ("event", "cluster", "group", "nll", "brier", "ece", "gain", "share", "ci", "interval",
                 "estimate", "difference", "minus", "reduction", "error", "accuracy", "correlation",
                 "fitted", "fallback", "lambda", "positive blocks", "negative blocks", "valid draws", "reps",
                 "mean", "median", "predicted", "observed", "total cells", "omitted", "current cells",
                 "historical cells", "positive weeks", "relative", "at $\\lambda", "valid group draws")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def tokens(text: str) -> list[tuple[float, int, str]]:
    out = []
    normalized = str(text).replace("−", "-").replace("–", "-").replace("—", "-")
    for match in NUM.finditer(normalized):
        raw = match.group(0)
        body = raw.replace(",", "").rstrip("%")
        decimals = len(body.split(".", 1)[1]) if "." in body and "e" not in body.lower() else 0
        out.append((float(body), decimals, raw))
    return out


def is_measure(cell) -> bool:
    header = str(cell.header).strip().lower()
    if header in STATIC_HEADERS:
        return False
    block = str(cell.block_id)
    if block == "SUPPLEMENT:Table S8.1:P1" and header == "gain curve":
        return False
    if block == "SUPPLEMENT:Table S9.4:P1" and header in {"events", "b1, 9-point", "b1, 12-point", "12 minus 9", "paired 95% ci"}:
        return bool(tokens(cell.historical_display_text))
    if block == "SUPPLEMENT:Table S12.1:P1" and header in {"h&m", "x5", "h&m − x5"}:
        return bool(tokens(cell.historical_display_text))
    if block == "SUPPLEMENT:Table S11.3:P1" and header.replace(" ", "") in {"$d=0$", "d=0"}:
        return bool(tokens(cell.historical_display_text))
    return bool(tokens(cell.historical_display_text)) and any(word in header for word in MEASURE_WORDS)


def market_of(text: str) -> str | None:
    t = str(text).lower()
    if "grocery" in t: return "GROCERY"
    if re.search(r"(?<![a-z0-9])(?:h\s*&\s*m|h\s+and\s+m|hm)(?![a-z0-9])", t): return "HM"
    if "rees46" in t: return "REES46"
    if "x5" in t: return "X5"
    return None


def csv_index(path: Path, keys: tuple[str, ...]) -> dict:
    if not path.is_file(): return {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return {tuple(str(r.get(k, "")) for k in keys): r for r in rows}


def index_row(index: dict, market: str, *parts: str):
    for key, row in index.items():
        if not isinstance(key, tuple) or not key or key[0] != market: continue
        if all(str(part) in key for part in parts): return row
    return None


def full_reference(selector: str, header: str, fresh_arity: int = 1):
    """Resolve an exact same-key full-precision verifier value, when archived."""
    parts = selector.split("|")
    if len(parts) < 4: return None
    source, market, section, key = parts[:4]
    if source == "R15" and market == "CROSS_MARKET" and section == "cross_market" and len(parts) >= 5:
        data = load_json(REFS / "R15" / "CROSS_MARKET.json")
        obj = data.get(key, {}).get("hm_minus_x5", {}).get(parts[4], {})
        if "valid" in header.lower() and "draw" in header.lower():
            return obj.get("task", {}).get("valid_draws")
        if "household" in header.lower() or "hh ci" in header.lower(): return ci_value(obj, "hh")
        if "group" in header.lower(): return ci_value(obj, "task")
        return obj.get("estimate")
    if source != "R15" or market not in MARKETS: return None
    data = load_json(REFS / "R15" / (market + "_REPORT.json"))
    if section == "metrics":
        metric = data.get("metrics", {}).get(key)
        if isinstance(metric, dict):
            field = "nll" if "nll" in header.lower() or "evaluation nll" in header.lower() else None
            return metric.get(field) if field else None
    if section == "contrasts":
        obj = data.get("contrasts", {}).get(key)
        if not isinstance(obj, dict): return None
        value, _ = contrast_value(obj, header)
        if fresh_arity == 3 and isinstance(value, (tuple, list)) and obj.get("mean") is not None:
            return (obj["mean"], *value)
        if value is not None: return value
    return None


def numeric_kind(header: str) -> str:
    h = str(header).lower().replace("−", "-").replace("–", "-").replace("—", "-")
    if any(s in h for s in ("events", "clusters", "groups", "cells", "draws", "blocks", "reps", "omitted")):
        return "identity"
    if any(s in h for s in ("gain", "difference", "minus", "current - older", "estimate", "error", "correlation", "ci", "interval", "mean")):
        return "effect"
    return "level"


def grade_full_precision(reference, fresh, kind: str, header: str) -> tuple[str, float | None, str]:
    """Apply the V4 exact/relative/sign/CI rules to a selector with full precision."""
    ref_values = list(reference) if isinstance(reference, (tuple, list)) else [reference]
    fresh_values = list(fresh) if isinstance(fresh, (tuple, list)) else [fresh]
    if len(ref_values) != len(fresh_values): return "REVIEW_SHAPE", None, "official/fresh selector shape differs"
    diffs = []
    statuses = []
    for r, f in zip(ref_values, fresh_values):
        if not isinstance(r, (int, float)) or not isinstance(f, (int, float)):
            return "REVIEW_INVALID_NUMERIC", None, "official/fresh value is not scalar numeric"
        diffs.append(abs(float(f) - float(r)))
        statuses.append(scalar(r, f, kind))
    if "ci" in header.lower() and len(ref_values) in (2, 3):
        offset = 1 if len(ref_values) == 3 else 0
        if offset:
            point_status = scalar(ref_values[0], fresh_values[0], "effect")
            if point_status.startswith("REVIEW") or point_status.startswith("FAIL"):
                return point_status, max(diffs), "V4 point estimate plus same-estimand CI endpoint and inference-class check"
        ci_status = interval(ref_values[offset:], fresh_values[offset:], "effect", same_draws=True)
        return ci_status, max(diffs), "V4 same-estimand CI endpoint and inference-class check; locked clusters/draw count"
    if any(s.startswith("REVIEW") or s.startswith("FAIL") for s in statuses):
        return next(s for s in statuses if s.startswith("REVIEW") or s.startswith("FAIL")), max(diffs), "V4 exact identity or relative/sign tolerance"
    return "PASS_FULL_PRECISION", max(diffs), "V4 exact identity or relative/sign tolerance"


def artifact_record(run: Path, value, artifact: str, formula: str, selector: str = "", unit: str = "NLL") -> dict:
    p = run / artifact
    return {"fresh_value": value, "source_artifact": artifact,
            "source_sha256": sha(p) if p.is_file() else "", "formula": formula,
            "selector": selector, "unit": unit}


def v5_closure_cell(run: Path, artifact_name: str, cell_id: str):
    """Read a V5 closure aggregate only when its pre-comparison lock still matches."""
    rel = f"V5_CLOSURE/SAFE/{artifact_name}"
    artifact = run / rel
    lock_path = run / "V5_CLOSURE" / "SAFE" / "FRESH_CLOSURE_LOCK.json"
    lock = load_json(lock_path)
    locked = {str(x.get("path")): str(x.get("sha256")) for x in lock.get("locked_files", [])}
    if lock.get("status") != "LOCKED_V5_CLOSURE_OUTPUTS_BEFORE_REFERENCE_COMPARISON" \
            or not artifact.is_file() or locked.get(rel) != sha(artifact):
        return None
    with artifact.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if str(r.get("cell_id")) == cell_id and r.get("status") == "PASS"]
    if len(rows) != 1:
        return None
    try:
        value = json.loads(rows[0]["fresh_value"])
    except (json.JSONDecodeError, TypeError):
        try: value = float(rows[0]["fresh_value"])
        except (ValueError, TypeError): return None
    if isinstance(value, list): value = tuple(float(x) for x in value)
    elif isinstance(value, (int, float)): value = float(value)
    else: return None
    return artifact_record(run, value, rel, rows[0].get("formula", "V5 same-run closure aggregate"),
                           "V5|" + rows[0].get("market", "") + "|" + rows[0].get("metric", "") + "|" + cell_id,
                           "effect" if isinstance(value, tuple) or "minus" in rows[0].get("metric", "") else "NLL")


def ci_value(obj: dict, level: str):
    q = obj.get(level, {}) if isinstance(obj, dict) else {}
    if not isinstance(q, dict) or q.get("ci_low") is None or q.get("ci_high") is None: return None
    return (float(q["ci_low"]), float(q["ci_high"]))


def contrast_value(obj: dict, header: str):
    h = str(header).lower()
    if "household" in h or "user/household" in h or "hh ci" in h: return ci_value(obj, "hh"), "hh"
    if "group" in h or "product-group" in h or "product group" in h:
        if "common depth" in h or "common-depth" in h: return ci_value(obj.get("task", {}), "common_depth"), "task"
        return ci_value(obj, "task"), "task"
    if "valid" in h and "draw" in h: return obj.get("task", {}).get("valid_draws"), "task"
    if "negative blocks" in h or "positive blocks" in h:
        threshold = -1e-14 if "negative" in h else 1e-14
        return sum((float(x.get("mean", 0)) < threshold if threshold < 0 else float(x.get("mean", 0)) > threshold)
                   for x in obj.get("time_blocks", [])), "identity"
    if "event" in h: return obj.get("events"), "identity"
    if "positive-history" in h or "positive history" in h: return obj.get("positive_history_gain"), "effect"
    if "common-depth" in h or "common depth" in h: return obj.get("common_depth_gain"), "effect"
    if any(s in h for s in ("estimate", "difference", "gain", "nll", "observed", "predicted", "mean")):
        return obj.get("mean"), "effect"
    return None, ""


def row_sibling(cells_by_id: dict, cell, column: int):
    cid = str(cell.cell_id)
    base = cid.rsplit(":C", 1)[0]
    return cells_by_id.get(base + f":C{column}")


def row_text(cells_by_id: dict, cell) -> str:
    cid = str(cell.cell_id)
    base = cid.rsplit(":C", 1)[0]
    vals = [getattr(v, "historical_display_text", "") for k, v in cells_by_id.items() if k.startswith(base + ":C")]
    return " ".join(str(x) for x in vals)


def row_column_text(cells_by_id: dict, cell, column: int, carry: bool = False) -> str:
    """Return a same-row label, optionally carrying a vertically merged label down."""
    cid = str(cell.cell_id)
    block, row_part = cid.split(":R", 1)
    row_text_part, _ = row_part.split(":C", 1)
    try: row_number = int(row_text_part)
    except ValueError: row_number = 0
    while row_number > 0:
        sibling = cells_by_id.get(block + f":R{row_number}:C{column}")
        value = str(getattr(sibling, "historical_display_text", "")).strip() if sibling else ""
        if value: return value
        if not carry: break
        row_number -= 1
    return ""


def table4_arm(report: dict, row_label: str, historical_setting: str, field: str):
    label = (row_label + " " + historical_setting).lower()
    window = ""
    if "30d" in field.lower() or "t30" in field.lower(): window = "T30"
    if "180d" in field.lower() or "t180" in field.lower(): window = "T180"
    if "m30" in field.lower(): window = "M30"
    if "m180" in field.lower(): window = "M180"
    if "mass" in label and window == "T30": window = "M30"
    if "mass" in label and window == "T180": window = "M180"
    if not window: return None
    if "b1 fixed" in label or "fixed 9/12" in label: arm = "B1_HIST_" + window
    elif "b1 mass" in label or "mass-preserving" in label: arm = "B1_HIST_" + window
    elif "retuned" in label and "12" in label: arm = "B1_R12_" + window
    elif "retuned" in label or "retuned 9" in label: arm = "B1_R9_" + window
    else:
        family = "LOGIT" if "logit" in label else "HGB" if "hgb" in label else None
        reg = "WEAK" if "weak" in label else "STRONG"
        if not family: return None
        arm = f"{family}_D28_{window}_FULL_{reg}"
    metric = report.get("metrics", {}).get(arm)
    return (metric.get("nll"), arm) if metric and metric.get("nll") is not None else None


def generic_map(run: Path, r15: Path, cell, cells_by_id: dict, reports: dict, cross_market: dict, cross_coverage: list,
                analysis_tables: dict, row_context: dict) -> dict | None:
    block = str(cell.block_id)
    header = str(cell.header)
    row_label = str(cell.row_label)
    context = row_context.get((block, str(cell.row)))
    market = context or market_of(row_label) or market_of(row_text(cells_by_id, cell))

    # At D=0 the B1 gate is exactly the no-history baseline. Snap only verified
    # machine-roundoff bootstrap intervals to that identity; preserve raw draws.
    if block == "SUPPLEMENT:Table S3.2:P1" and "ci" in header.lower():
        band = row_column_text(cells_by_id, cell, 2).strip()
        draw_table = analysis_tables.get("DEPTH_BOOTSTRAP", pd.DataFrame())
        if band == "0" and market and not draw_table.empty:
            selected = draw_table[(draw_table["market"].astype(str) == market) &
                                  (draw_table["band"].astype(str) == "0")]["gain"].astype(float)
            if len(selected) == 2000 and np.isfinite(selected.to_numpy()).all() and float(selected.abs().max()) <= 1e-12:
                return artifact_record(run, (0.0, 0.0), "ANALYSIS/DEPTH_GAIN_BOOTSTRAP_2000.csv",
                                       f"D=0 gated backoff is the exact no-history identity; {len(selected)} same-run household draws are machine-roundoff only (max absolute draw {float(selected.abs().max()):.3g})",
                                       f"ANALYSIS|DEPTH_BOOTSTRAP|{market}|0|exact_identity", "effect")

    # S6.2 is rebuilt from the same-run paired B1 current/older event losses.
    if block == "SUPPLEMENT:Table S6.2:P1" and market in ("X5", "REES46"):
        band = row_column_text(cells_by_id, cell, 2).strip().replace("–", "-").replace("—", "-")
        band = "0-2" if band in ("0-2", "0 - 2") else "3-9" if band in ("3-9", "3 - 9") else "10+" if "10" in band else band
        record = analysis_tables.get("S6_2_REFRESH", {}).get((market, band))
        if record:
            artifact = "ANALYSIS/S6_2_CURRENT_MINUS_OLDER_FRESH.csv"
            field = ("events" if "events" in header.lower() else
                     "estimate" if "current" in header.lower() and "older" in header.lower() else
                     "ci_low" if "ci" in header.lower() else None)
            if record.get("status") != "PASS" or field is None:
                return {"fresh_value": None, "source_artifact": artifact,
                        "source_sha256": sha(run / artifact) if (run / artifact).is_file() else "",
                        "formula": record.get("reason", "S6.2 same-run paired B1 summary is unavailable"),
                        "selector": f"ANALYSIS|S6_2_REFRESH|{market}|{band}|{header}", "unit": ""}
            if field == "events": value = int(record["events"]); unit = "identity"
            elif field == "estimate": value = float(record["estimate"]); unit = "effect"
            else: value = (float(record["ci_low"]), float(record["ci_high"])); unit = "effect"
            result = artifact_record(run, value, artifact,
                                     record.get("formula", "fresh paired B1 current minus older NLL by RAW depth band"),
                                     f"ANALYSIS|S6_2_REFRESH|{market}|{band}|{field}", unit)
            if field == "ci_low":
                result["s62_mc_rank"] = {
                    "ci_low_band": (float(record["ci_low_mc_min"]), float(record["ci_low_mc_max"])),
                    "ci_high_band": (float(record["ci_high_mc_min"]), float(record["ci_high_mc_max"])),
                    "valid_draws": int(record["valid_draws"]),
                    "seed": int(record["seed"]),
                }
            return result

    # Main Table 1 population facts are direct same-run R15 feature receipts.
    if block == "MAIN:Table 1:P1" and market:
        population = reports.get(market, {}).get("features", {}).get("population", {})
        field = {"Eval events": "events", "User / HH clusters": "clusters", "Product groups": "tasks"}.get(header)
        if field and population.get(field) is not None:
            return artifact_record(run, int(population[field]), f"R15/{market}/REPORT.json",
                                   f"same-run frozen {field} population receipt", f"R15|{market}|identity|{field}", "identity")

    # Main Table 2: model-specific paired window changes with product-group intervals.
    if block == "MAIN:Table 2:P1":
        model_cell = row_sibling(cells_by_id, cell, 2)
        model_label = str(getattr(model_cell, "historical_display_text", "")).lower()
        model = "B1_MATCH" if "b1" in model_label else "LOGIT_GATED" if "logit" in model_label else "HGB_GATED" if "hgb" in model_label else None
        report = reports.get(market)
        if model and report:
            suffix = "D28_MINUS_CUM" if "cumulative" in header.lower() else "D28_MINUS_OLD" if "older" in header.lower() else None
            did = "GAIN_DID_CUM" if "did" in header.lower() and "cumulative" in header.lower() else "GAIN_DID_OLD" if "did" in header.lower() and "older" in header.lower() else None
            if did and model in ("LOGIT_GATED", "HGB_GATED"):
                did = did.replace("GAIN_DID_", "GAIN_DID_D28_MINUS_")
            key = "A_" + model + ("_" + (did or suffix) if (did or suffix) else "")
            obj = report.get("contrasts", {}).get(key)
            if obj:
                val, level = contrast_value(obj, "95% group CI" if "ci" in header.lower() else "estimate")
                if val is not None: return artifact_record(run, (obj.get("mean"), *val) if isinstance(val, tuple) else obj.get("mean"),
                    f"R15/{market}/REPORT.json", f"R15 contrast {key}; event-paired estimate and task-cluster CI", f"R15|{market}|contrasts|{key}", "NLL")

    # Main Table 3, Panel 1: market x model gains and standardised group intervals.
    if block == "MAIN:Table 3:P1":
        model_cell = row_sibling(cells_by_id, cell, 2)
        model_label = str(getattr(model_cell, "historical_display_text", "")).lower()
        family = "B1" if "b1" in model_label else "LOGIT" if "logit" in model_label else "HGB" if "hgb" in model_label else None
        report = reports.get(market)
        if family and report:
            key = {"B1": "B_B1_GATED", "LOGIT": "B_LOGIT_GATED", "HGB": "B_HGB_GATED"}[family]
            obj = report.get("contrasts", {}).get(key)
            if obj:
                h = header.lower()
                if "observed gain" in h: value = obj.get("mean"); selector = f"R15|{market}|contrasts|{key}"; formula = f"fresh contrast {key} mean"
                elif "positive-history" in h or "positive history" in h: value = obj.get("positive_history_gain"); selector = f"R15|{market}|contrasts|{key}"; formula = f"fresh positive-history event-weighted mean for {key}"
                elif "common-depth gain" in h: value = obj.get("common_depth_gain"); selector = f"R15|{market}|contrasts|{key}"; formula = f"fresh common-depth standardised gain for {key}"
                elif "group ci" in h:
                    value = ci_value(obj.get("task", {}), "common_depth"); selector = f"R15|{market}|contrasts|{key}"; formula = f"task-cluster CI of fresh common-depth {key}"
                else: value = None
                if value is not None: return artifact_record(run, value, f"R15/{market}/REPORT.json", formula, selector, "effect")
        if "d=0" in header.lower() or "share" in header.lower():
            source = next((row for key, row in analysis_tables.get("TABLE1_MARKET_RESULTS", {}).items()
                           if key[0] == (market or "") and str(key[1]).startswith("B1") and key[2] == "ALL"), None)
            if source:
                return artifact_record(run, float(source["zero_history_share"]) * 100,
                                       "ANALYSIS/TABLE1_MARKET_RESULTS.csv", "100 * same-run zero-history event count / market evaluation events",
                                       "ANALYSIS|TABLE1_MARKET_RESULTS|" + str(market), "%")

    # Main Table 3, Panel 2: cross-market observed and common-depth contrasts.
    if block == "MAIN:Table 3:P2":
        model = str(cell.row_label).lower()
        family = "B_B1_GATED" if "b1" in model else "B_LOGIT_GATED" if "logit" in model else "B_HGB_GATED" if "hgb" in model else None
        if family:
            typ = "original_four" if "standard" in header.lower() else "observed"
            fam = "B1" if "B1" in family else "LOGIT" if "LOGIT" in family else "HGB"
            source = next((x for x in cross_coverage if x.get("family") == fam and x.get("definition") == typ), {})
            if "hh ci" in header.lower():
                q = source.get("hh", {}).get("difference", {})
                value = (source.get("hm_minus_x5"), q.get("ci_low"), q.get("ci_high")) if q.get("ci_low") is not None else None
            elif "group ci" in header.lower():
                q = source.get("task", {}).get("difference", {}); value = (q.get("ci_low"), q.get("ci_high")) if q.get("ci_low") is not None else None
            else: value = source.get("hm_minus_x5")
            if value is not None:
                return artifact_record(run, value, "M6/SAFE/CROSS_COVERAGE.json",
                                       f"same-run cross-market {fam} {typ} HM−X5 paired cluster aggregate",
                                       f"M6|CROSS_COVERAGE|{fam}|{typ}|{header}", "effect")

    # The V4 S12.1 sensitivity ledger records cross-market reweighting and leave-one-group ranges.
    if block in ("SUPPLEMENT:Table S12.1:P1", "SUPPLEMENT:Table S12.1:P2"):
        definition_text = row_column_text(cells_by_id, cell, 1, carry=True).lower()
        model_text = row_column_text(cells_by_id, cell, 2).lower()
        fam = "B1" if "b1" in model_text else "LOGIT" if "logit" in model_text else "HGB" if "hgb" in model_text else None
        typ = ("merged_3plus" if "merged" in definition_text else
               "exclude_10plus_renormalized" if "exclude" in definition_text else "original_four")
        source = next((x for x in cross_coverage if x.get("family") == fam and x.get("definition") == typ), {}) if fam else {}
        h = header.lower()
        if block.endswith(":P1") and source:
            if h == "h&m": value = source.get("hm")
            elif h == "x5": value = source.get("x5")
            elif "h&m" in h and "x5" in h: value = source.get("hm_minus_x5")
            elif "household ci" in h:
                q = source.get("hh", {}).get("difference", {})
                value = (q.get("ci_low"), q.get("ci_high")) if q.get("ci_low") is not None else None
            elif "group ci" in h:
                q = source.get("task", {}).get("difference", {})
                value = (q.get("ci_low"), q.get("ci_high")) if q.get("ci_low") is not None else None
            elif "valid draws" in h:
                hh = source.get("hh", {}).get("difference", {}).get("valid_draws")
                task = source.get("task", {}).get("difference", {}).get("valid_draws")
                value = (hh, task) if hh is not None and task is not None else None
            else: value = None
            if value is not None:
                return artifact_record(run, value, "M6/SAFE/CROSS_COVERAGE.json",
                                       f"same-run cross-market {fam} {typ} sensitivity", f"M6|CROSS_COVERAGE|{fam}|{typ}|{header}", "effect")
        if block.endswith(":P2") and fam:
            band = "hm" if "h&m" in h else "x5" if "x5" in h else None
            q = source.get("omit_one_hm_group" if band == "hm" else "omit_one_x5_group", {}) if band else {}
            value = ((q.get("min"), q.get("max"), q.get("positive"), q.get("valid"))
                     if q and q.get("min") is not None else None)
            if value is not None:
                return artifact_record(run, value, "M6/SAFE/CROSS_COVERAGE.json",
                                       f"same-run {fam} {typ} omit-one-{band.upper()}-group range; positive and valid group counts",
                                       f"M6|CROSS_COVERAGE|{fam}|{typ}|omit_one_{band}_group", "effect/count")

    # Main Table 4 and S2.3: direct X5 arm NLLs and within-arm T180−T30 contrasts.
    if block in ("MAIN:Table 4:P1", "SUPPLEMENT:Table S2.3:P1"):
        if block == "MAIN:Table 4:P1":
            row_label_for_arm = str(cell.row_label)
            arm_label = str(row_sibling(cells_by_id, cell, 1).historical_display_text)
            model_setting = arm_label
        else:
            row_label_for_arm = str(cell.row_label)
            model_setting = row_label_for_arm
        report = reports.get("X5", {})
        h = header.lower()
        if "nll" in h:
            which = "RAW" if "raw" in h else "T30" if "30" in h else "T180" if "180" in h else ""
            if which:
                label = (row_label_for_arm + " " + model_setting).lower()
                if which == "RAW" and block == "MAIN:Table 4:P1":
                    if "b1 fixed" in label or "b1 mass" in label: arm = "B1_HIST_D28"
                    elif "b1" in label and "12" in label: arm = "B1_R12_RAW"
                    elif "b1" in label and "retuned" in label: arm = "B1_R9_RAW"
                    else:
                        fam = "LOGIT" if "logit" in label else "HGB" if "hgb" in label else ""
                        reg = "WEAK" if "weak" in label else "STRONG"
                        arm = f"{fam}_D28_RAW_FULL_{reg}" if fam else ""
                    metric = report.get("metrics", {}).get(arm, {})
                    if metric.get("nll") is not None:
                        return artifact_record(run, metric["nll"], "R15/X5/REPORT.json", f"fresh X5 metric {arm}.nll", f"R15|X5|metrics|{arm}", "level")
                pick = table4_arm(report, row_label_for_arm, model_setting, which)
                if pick:
                    value, arm = pick
                    return artifact_record(run, value, "R15/X5/REPORT.json", f"fresh X5 metric {arm}.nll", f"R15|X5|metrics|{arm}", "level")
        if block == "SUPPLEMENT:Table S2.3:P1" and "minus" in h:
            arm_label_lower = row_label_for_arm.lower()
            key = ("C_B1_HIST_T180_MINUS_T30" if "fixed" in arm_label_lower else
                   "C_B1_R9_T180_MINUS_T30" if "retuned 9" in arm_label_lower else
                   "C_B1_R12_T180_MINUS_T30" if "retuned 12" in arm_label_lower else
                   "C_B1_HIST_M180_MINUS_M30" if "mass-preserving" in arm_label_lower else None)
            obj = report.get("contrasts", {}).get(key) if key else None
            if obj:
                return artifact_record(run, obj.get("mean"), "R15/X5/REPORT.json", f"direct fresh contrast {key} mean",
                                       f"R15|X5|contrasts|{key}", "effect")
        if "180" in h and "30" in h and ("ci" in h or "minus" in h):
            lowered = (row_label_for_arm + " " + model_setting).lower()
            if "b1 fixed" in lowered: key = "C_B1_HIST_T180_MINUS_T30"
            elif "b1 mass" in lowered: key = "C_B1_HIST_M180_MINUS_M30"
            elif "b1" in lowered and "12" in lowered: key = "C_B1_R12_T180_MINUS_T30"
            elif "b1" in lowered and "retuned" in lowered: key = "C_B1_R9_T180_MINUS_T30"
            elif "logit" in lowered:
                key = "C_LOGIT_WEAK_T180_MINUS_T30" if "weak" in lowered else "C_LOGIT_STRONG_T180_MINUS_T30"
            elif "hgb" in lowered:
                key = "C_HGB_WEAK_T180_MINUS_T30" if "weak" in lowered else "C_HGB_STRONG_T180_MINUS_T30"
            else: key = ""
            obj = report.get("contrasts", {}).get(key)
            if obj:
                if "household" in h or "hh" in h: value = (obj["mean"], *ci_value(obj, "hh"))
                elif "group" in h: value = ci_value(obj, "task")
                else: value = obj.get("mean")
                return artifact_record(run, value, "R15/X5/REPORT.json", f"direct fresh contrast {key}; mean/cluster interval", f"R15|X5|contrasts|{key}", "effect")
        if "interaction did" in h:
            lowered = (row_label_for_arm + " " + model_setting).lower()
            if "b1 mass" in lowered: key = "C_B1_MASS_DID"
            elif "b1" in lowered and "12" in lowered and "retuned" in lowered: key = "C_B1_GRID_DID"
            elif "logit" in lowered and "mass" in lowered: key = "C_LOGIT_REG_DID_MASS_DID"
            elif "logit" in lowered: key = "C_LOGIT_REG_DID_T180_MINUS_T30"
            elif "hgb" in lowered and "mass" in lowered: key = "C_HGB_REG_DID_MASS_DID"
            elif "hgb" in lowered: key = "C_HGB_REG_DID_T180_MINUS_T30"
            else: key = ""
            obj = report.get("contrasts", {}).get(key)
            if obj:
                value = (obj.get("mean"), *ci_value(obj, "task"))
                return artifact_record(run, value, "R15/X5/REPORT.json", f"direct fresh interaction DID {key}; task-cluster CI",
                                       f"R15|X5|contrasts|{key}", "effect")

    # Supplementary X5 contrast table uses named estimands, not mass DID proxies.
    if block == "SUPPLEMENT:Table S2.1:P1" and market == "X5":
        row_name = row_label.lower()
        key = ("A_B1_HIST_D28_MINUS_CUM" if "current" in row_name and "cumulative" in row_name else
               "A_B1_HIST_D28_MINUS_OLD" if "current" in row_name and "older" in row_name else
               "C_B1_HIST_T180_MINUS_T30" if "fixed" in row_name else
               "C_B1_R9_T180_MINUS_T30" if "retuned" in row_name else
               "C_B1_HIST_M180_MINUS_M30" if "mass-preserving" in row_name else None)
        obj = reports.get("X5", {}).get("contrasts", {}).get(key) if key else None
        if obj:
            value = obj.get("mean") if "difference" in header.lower() else ci_value(obj, "hh")
            if value is not None:
                return artifact_record(run, value, "R15/X5/REPORT.json", f"direct fresh X5 contrast {key}",
                                       f"R15|X5|contrasts|{key}", "effect")

    # Explicit HM tuning values and contrast tables.
    if block == "SUPPLEMENT:Table S11.8:P1":
        row_name = str(row_sibling(cells_by_id, cell, 1).historical_display_text).lower()
        arm = "B1_HIST_D28" if "cumulative tuning, 9" in row_name else "B1_CUMTUNE12" if "cumulative tuning, 12" in row_name else "B1_D28TUNE9" if "current tuning, 9" in row_name else "B1_D28TUNE12" if "current tuning, 12" in row_name else None
        metric = reports.get("HM", {}).get("metrics", {}).get(arm, {}) if arm else {}
        if "nll" in header.lower() and metric.get("nll") is not None:
            return artifact_record(run, metric["nll"], "R15/HM/REPORT.json", f"fresh HM metric {arm}.nll", f"R15|HM|metrics|{arm}", "level")

    # Exact contrast keys are explicit in the R16 row labels for S11 tables.
    text_row = row_text(cells_by_id, cell)
    key = next((k for report in reports.values() for k in report.get("contrasts", {}) if k in text_row), None)
    if key and block != "SUPPLEMENT:Table S11.4:P1":
        market = "HM" if key.startswith("HM_") else "X5" if key.startswith("C_") or key.startswith("A_") else (market or "X5")
        obj = reports.get(market, {}).get("contrasts", {}).get(key)
        if obj:
            h = header.lower()
            if "estimate" in h or "difference" in h or "nll difference" in h: value = obj.get("mean")
            elif "household" in h or "hh ci" in h: value = ci_value(obj, "hh")
            elif "valid" in h and "draw" in h: value = obj.get("task", {}).get("valid_draws")
            elif "group" in h or "product-group" in h:
                value = (ci_value(obj.get("task", {}), "common_depth") if "common depth" in h
                         else ci_value(obj, "task"))
            elif "negative blocks" in h or "positive blocks" in h:
                want = "negative" if "negative" in h else "positive"
                value = sum((float(x["mean"]) < 0 if want == "negative" else float(x["mean"]) > 0) for x in obj.get("time_blocks", []))
            elif "event" in h: value = obj.get("events")
            else: value = None
            if value is not None:
                return artifact_record(run, value, f"R15/{market}/REPORT.json", f"fresh report contrast {key}; selector from R16 row key", f"R15|{market}|contrasts|{key}", "effect")

    # Generic per-market contrast rows and direct model metrics.
    report = reports.get(market, {})
    metric_label = str(row_label).lower()
    if report and block.startswith("SUPPLEMENT:"):
        key = next((k for k in ("B_B1_GATED", "B_LOGIT_GATED", "B_HGB_GATED", "B_LOGIT_NATIVE", "B_HGB_NATIVE",
                                "B_B1_GATED") if k.lower() in metric_label), None)
        if key:
            obj = report.get("contrasts", {}).get(key, {})
            h = header.lower()
            if "observed" in h or "gain" in h: value = obj.get("mean")
            elif "positive history" in h: value = obj.get("positive_history_gain")
            elif "common depth" in h: value = obj.get("common_depth_gain")
            elif "group ci" in h: value = ci_value(obj.get("task", {}), "common_depth")
            elif "household ci" in h: value = ci_value(obj, "hh")
            elif "group ci" in h: value = ci_value(obj, "task")
            else: value = None
            if value is not None:
                return artifact_record(run, value, f"R15/{market}/REPORT.json", f"fresh market contrast {key}", f"R15|{market}|contrasts|{key}", "effect")

    # Market-level conditional gain in S3.4 is distinct from the unconditional gain.
    if block == "SUPPLEMENT:Table S3.4:P1" and market:
        obj = report.get("contrasts", {}).get("B_B1_GATED", {})
        if "positive-history" in header.lower() or "positive history" in header.lower():
            value = obj.get("positive_history_gain")
            if value is not None:
                return artifact_record(run, value, f"R15/{market}/REPORT.json", "fresh positive-history event-weighted B1 gain",
                                       f"R15|{market}|contrasts|B_B1_GATED", "effect")

    # S7.1 depth-stratified gain uses same-run event cells and its frozen household bootstrap draws.
    if block == "SUPPLEMENT:Table S7.1:P1" and market:
        band = row_column_text(cells_by_id, cell, 2).replace("–", "-").replace("—", "-").strip()
        band = "10+" if "10" in band else "1-2" if "1" in band else "3-9" if "3" in band else band
        source = index_row(analysis_tables.get("TABLE2_DEPTH_STRATIFIED", {}), market, band)
        if source:
            h = header.lower()
            if "events" in h:
                value = int(source["events"]); artifact = "ANALYSIS/TABLE2_DEPTH_STRATIFIED.csv"
                formula = f"same-run evaluation-event count for {market} depth {band}"
            elif "mean gain" in h:
                value = float(source["m0_minus_b1_nll"]); artifact = "ANALYSIS/TABLE2_DEPTH_STRATIFIED.csv"
                formula = f"same-run M0 NLL minus B1 NLL for {market} depth {band}"
            elif "ci" in h:
                draws = analysis_tables.get("DEPTH_BOOTSTRAP", pd.DataFrame())
                selected = draws[(draws["market"].astype(str) == market) &
                                 (draws["band"].astype(str).str.replace("–", "-", regex=False) == band)]["gain"].astype(float)
                value = tuple(float(q) for q in selected.quantile([.025, .975], interpolation="linear")) if len(selected) else None
                artifact = "ANALYSIS/DEPTH_GAIN_BOOTSTRAP_2000.csv"
                formula = f"2.5th/97.5th percentiles of frozen 2,000 same-run household bootstrap gains for {market} depth {band}"
            else: value = None
            if value is not None:
                return artifact_record(run, value, artifact, formula,
                                       f"ANALYSIS|depth|{market}|{band}|{header}", "events" if "events" in h else "effect")

    # S7.2 reports the full-market B1 gain and its household cluster interval.
    if block == "SUPPLEMENT:Table S7.2:P1" and market:
        obj = reports.get(market, {}).get("contrasts", {}).get("B_B1_GATED", {})
        if "observed gain" in header.lower(): value = obj.get("mean")
        elif "ci" in header.lower(): value = ci_value(obj, "hh")
        else: value = None
        if value is not None:
            return artifact_record(run, value, f"R15/{market}/REPORT.json", "same-run B1 observed gain or household cluster interval",
                                   f"R15|{market}|contrasts|B_B1_GATED", "effect")

    # S8.1, S8.2, and S8.3 use the fresh composition, pairwise, and leave-one-market-out results.
    if block == "SUPPLEMENT:Table S8.1:P1":
        curve = market_of(row_label)
        share = market_of(header)
        source = analysis_tables.get("S8_MATRIX", {}).get((curve, share), {}) if curve and share else {}
        if source.get("mean_gain") is not None:
            return artifact_record(run, float(source["mean_gain"]), "ANALYSIS/S8_COMPOSITION_MATRIX_FRESH.csv",
                                   "sum over depth bands of fresh share-market event shares times gain-curve-market within-band gains",
                                   f"ANALYSIS|S8_MATRIX|{curve}|{share}", "effect")
    if block == "SUPPLEMENT:Table S8.2:P1":
        names = [(label, market_of(label)) for label in (row_label,)]
        pair = [m for m in MARKETS if m.lower() in row_label.lower() or (m == "HM" and "h&m" in row_label.lower())]
        if len(pair) == 2:
            source = analysis_tables.get("S8_PAIRWISE", {}).get((pair[0], pair[1]), {})
            h = header.lower()
            key = "total" if "total" in h else "composition" if "composition" in h else "within_band"
            value = None
            if source:
                value = (float(source[key + "_gain_difference"]) if key == "total" and key + "_gain_difference" in source else
                         float(source["total_gain_difference"]) if key == "total" else
                         float(source["composition_effect"]) if key == "composition" else float(source["within_band_effect"]))
                if "ci" in h:
                    value = (value, float(source[key + "_ci_low"]), float(source[key + "_ci_high"]))
            if value is not None:
                return artifact_record(run, value, "ANALYSIS/S8_PAIRWISE_DECOMPOSITION_FRESH.csv",
                                       "frozen symmetric Kitagawa decomposition; paired bootstrap interval from same-run draws" if "ci" in h else "frozen symmetric Kitagawa decomposition point estimate",
                                       f"ANALYSIS|S8_PAIRWISE|{pair[0]}|{pair[1]}|{key}", "effect")
    if block == "SUPPLEMENT:Table S8.3:P1" and market:
        source = analysis_tables.get("S8_LOMO", {}).get((market,), {})
        h = header.lower()
        key = ("prediction_minus_observed" if "prediction" in h and "observed" in h else
               "prediction" if "predicted" in h else "observed_gain" if "observed" in h else None)
        if "relative error" in h and source.get("observed_gain") not in (None, "0", 0):
            value = 100.0 * float(source["prediction_minus_observed"]) / float(source["observed_gain"]); unit = "%"
        else:
            value = float(source[key]) if key and source.get(key) not in (None, "") else None; unit = "effect"
        if value is not None:
            return artifact_record(run, value, "ANALYSIS/S8_LOMO_FRESH.csv",
                                   "fresh held-out-market shares dot the mean of other three within-band gain curves" if key == "prediction" else
                                   "fresh observed gain or prediction minus observed gain; relative error is 100 times error divided by observed gain",
                                   f"ANALYSIS|S8_LOMO|{market}|{header}", unit)

    # S11.8 panel 1 has four HM tuning-prior/grid evaluation arms.
    if block == "SUPPLEMENT:Table S11.8:P1":
        row_s = str(getattr(row_sibling(cells_by_id, cell, 1), "historical_display_text", "")).lower()
        arm = ("B1_HIST_D28" if "cumulative tuning, 9" in row_s else
               "B1_CUMTUNE12" if "cumulative tuning, 12" in row_s else
               "B1_D28TUNE9" if "current tuning, 9" in row_s else
               "B1_D28TUNE12" if "current tuning, 12" in row_s else None)
        metric = reports.get("HM", {}).get("metrics", {}).get(arm, {}) if arm else {}
        if metric.get("nll") is not None:
            return artifact_record(run, metric["nll"], "R15/HM/REPORT.json", f"fresh HM metric {arm}.nll",
                                   f"R15|HM|metrics|{arm}", "level")

    # X5 R15 arm metrics in Table S11.7A are direct scored NLLs.
    if block == "SUPPLEMENT:Table S11.7A:P1" and "nll" in header.lower():
        family_text = text_row.lower()
        family = "LOGIT" if "logit" in family_text else "HGB" if "hgb" in family_text else None
        form = "M30" if "m30" in header.lower() else "M180" if "m180" in header.lower() else "T30" if "t30" in header.lower() else "T180" if "t180" in header.lower() else "RAW"
        penalty = "WEAK" if "weak" in family_text else "STRONG"
        arm = f"{family}_D28_{form}_FULL_{penalty}" if family else None
        metric = reports.get("X5", {}).get("metrics", {}).get(arm, {}) if arm else {}
        if metric.get("nll") is not None:
            return artifact_record(run, metric["nll"], "R15/X5/REPORT.json", f"fresh X5 metric {arm}.nll",
                                   f"R15|X5|metrics|{arm}", "level")

    # S9.4 is a paired post-hoc 9-vs-12-point grid comparison on the same events.
    if block == "SUPPLEMENT:Table S9.4:P1" and market:
        report = reports.get(market, {})
        metrics = report.get("metrics", {})
        h = header.lower()
        if market in ("GROCERY", "REES46") and ("12-point" in h or "12 minus 9" in h or "12-minus-9" in h or ("paired" in h and "ci" in h)):
            closure = v5_closure_cell(run, "S9_4_GRID12_CLOSURE.csv", str(cell.cell_id))
            if closure is not None:
                return closure
        arm9, arm12 = (("B1_R9_RAW", "B1_R12_RAW") if market == "X5" else
                       ("B1_HIST_D28", "B1_CUMTUNE12") if market == "HM" else ("B1_HIST_D28", None))
        if "events" in h:
            value = report.get("features", {}).get("population", {}).get("events")
            if value is not None:
                return artifact_record(run, int(value), f"R15/{market}/REPORT.json", "same-run event denominator for the paired 9/12 grid comparison", f"R15|{market}|identity|events", "identity")
        elif "9-point" in h and arm9 in metrics:
            return artifact_record(run, float(metrics[arm9]["nll"]), f"R15/{market}/REPORT.json", f"same-run 9-point arm {arm9}.nll", f"R15|{market}|metrics|{arm9}", "level")
        elif "12-point" in h and arm12 and arm12 in metrics:
            return artifact_record(run, float(metrics[arm12]["nll"]), f"R15/{market}/REPORT.json", f"same-run 12-point arm {arm12}.nll", f"R15|{market}|metrics|{arm12}", "level")
        elif "12 minus 9" in h or "12-minus-9" in h:
            key = "HM_CUMTUNE_GRID_DID" if market == "HM" else "A_B1_GRID12_MINUS_GRID9_RAW" if market == "X5" else None
            obj = report.get("contrasts", {}).get(key, {}) if key else {}
            if obj.get("mean") is not None:
                return artifact_record(run, float(obj["mean"]), f"R15/{market}/REPORT.json", f"direct same-run paired 12-point minus 9-point contrast {key}", f"R15|{market}|contrasts|{key}", "effect")
        elif "paired" in h and "ci" in h:
            key = "HM_CUMTUNE_GRID_DID" if market == "HM" else "A_B1_GRID12_MINUS_GRID9_RAW" if market == "X5" else None
            obj = report.get("contrasts", {}).get(key, {}) if key else {}
            value = ci_value(obj, "hh") if obj else None
            if value is not None:
                return artifact_record(run, value, f"R15/{market}/REPORT.json", f"2,000 same-run paired household/user-proxy cluster bootstrap interval for {key}; seed 2026111002", f"R15|{market}|contrasts|{key}", "effect")

    # S11.3 full per-market contrast ledger, including the frozen no-history gate identity.
    if block == "SUPPLEMENT:Table S11.3:P1" and market:
        market = market_of(row_column_text(cells_by_id, cell, 1)) or market
        model = row_column_text(cells_by_id, cell, 2).strip().strip("*`")
        obj = reports.get(market, {}).get("contrasts", {}).get(model, {})
        h = header.lower()
        if "observed" in h: value = obj.get("mean")
        elif "positive history" in h: value = obj.get("positive_history_gain")
        elif "common depth" in h and "ci" not in h: value = obj.get("common_depth_gain")
        elif "common depth" in h and "ci" in h: value = ci_value(obj.get("task", {}), "common_depth")
        elif "d=0" in h and model.endswith("_GATED"):
            # At D=0 the frozen gated rule backs off exactly to the baseline.
            value = 0.0
        elif "d=0" in h:
            # Native models have no backoff identity; use their scored D=0 stratum.
            value = next((float(x["gain"]) for x in obj.get("depth_bands", [])
                          if str(x.get("band")) == "0" and x.get("gain") is not None), None)
        else: value = None
        if value is not None:
            if "d=0" in h and model.endswith("_GATED"):
                formula = "frozen gated backoff makes the D=0 contrast exactly zero"
                selector = f"R15|{market}|contrasts|{model}|depth_bands|0|gated_identity"
            elif "d=0" in h:
                formula = "same-run native-model event-weighted contrast in the D=0 depth band"
                selector = f"R15|{market}|contrasts|{model}|depth_bands|0|gain"
            elif "common depth" in h and "ci" in h:
                formula = f"same-run task-cluster 95% interval for {model} under common-depth standardization"
                selector = f"R15|{market}|contrasts|{model}|task|common_depth"
            else:
                formula = f"same-run fresh contrast {model}"
                selector = f"R15|{market}|contrasts|{model}"
            return artifact_record(run, value, f"R15/{market}/REPORT.json",
                                   formula, selector, "effect")

    # S11.4 is the H&M-minus-X5 cross-market contrast ledger, not a single-market score.
    if block == "SUPPLEMENT:Table S11.4:P1":
        family = row_column_text(cells_by_id, cell, 1).strip().strip("*`")
        contrast = row_column_text(cells_by_id, cell, 2).strip().lower().replace("-", "_")
        obj = cross_market.get(family, {}).get("hm_minus_x5", {}).get(contrast, {})
        h = header.lower()
        if "difference" in h: value = obj.get("estimate")
        elif "household ci" in h: value = ci_value(obj, "hh")
        elif "group ci" in h: value = ci_value(obj, "task")
        elif "valid" in h and "draw" in h: value = obj.get("task", {}).get("valid_draws")
        else: value = None
        if value is not None:
            return artifact_record(run, value, "R15/SAFE_RETURN/CROSS_MARKET.json",
                                   f"same-run H&M minus X5 {contrast} contrast for {family}; paired across markets",
                                   f"R15|CROSS_MARKET|cross_market|{family}|{contrast}",
                                   "identity" if "valid" in h else "effect")

    # S11.5 leave-one-market-out forecasts are recorded in the fresh R15 cross-market receipt.
    if block == "SUPPLEMENT:Table S11.5:P1" and market:
        market = market_of(row_column_text(cells_by_id, cell, 2)) or market
        family = str(cell.row_label).strip().strip("*`")
        record = next((x for x in cross_market.get(family, {}).get("lomo", []) if x.get("market") == market), None)
        if record is None and family == "B_B1_GATED":
            record = analysis_tables.get("S8_LOMO", {}).get((market,), {})
        if record:
            h = header.lower()
            key = ("prediction" if "predicted" in h else "prediction_minus_observed" if h == "error" and "prediction_minus_observed" in record
                   else "error" if h == "error" else "relative_error" if "relative" in h else None)
            value = record.get(key) if key else None
            if value is not None:
                if key == "relative_error": value = 100.0 * float(value); unit = "%"
                else: value = float(value); unit = "effect"
                return artifact_record(run, value, "R15/SAFE_RETURN/CROSS_MARKET.json",
                                       "fresh same-run leave-one-market-out prediction, error, or 100×relative error",
                                       f"R15|CROSS_MARKET|{family}|lomo|{market}|{key}", unit)

    # S11.9 direct NLL/Brier/ECE values for the frozen four-market arm matrix.
    if block == "SUPPLEMENT:Table S11.9:P1" and market:
        label = row_column_text(cells_by_id, cell, 2).lower().replace("`", "")
        model_key = None
        if "raw m0" in label: model_key = "M0_D28"
        elif "b1" in label: model_key = "B1_HIST_D28"
        elif "logit" in label:
            arm = "MARKET" if "m0" in label else "FULL" if "full" in label else "GATED"
            model_key = f"LOGIT_D28_RAW_{arm}_STRONG"
        elif "hgb" in label:
            arm = "MARKET" if "m0" in label else "FULL" if "full" in label else "GATED"
            model_key = f"HGB_D28_RAW_{arm}_STRONG"
        metric = reports.get(market, {}).get("metrics", {}).get(model_key, {}) if model_key else {}
        metric_field = "nll" if "nll" in header.lower() else "brier" if "brier" in header.lower() else "ece" if "ece" in header.lower() else None
        if metric_field and metric.get(metric_field) is not None:
            return artifact_record(run, float(metric[metric_field]), f"R15/{market}/REPORT.json",
                                   f"same-run frozen {model_key}.{metric_field} score", f"R15|{market}|metrics|{model_key}", metric_field)

    # S5.2 direct X5 B1 arm scores and fresh RAW HGB sensitivity metrics.
    if block == "SUPPLEMENT:Table S5.2:P1":
        label = row_column_text(cells_by_id, cell, 1).lower()
        if "b1" in label:
            if "t90" in label:
                closure = v5_closure_cell(run, "X5_T90_AGGREGATES.csv", str(cell.cell_id))
                if closure is not None:
                    return closure
            window = ("T30" if "t30" in label else "T90" if "t90" in label else "T180" if "t180" in label else
                      "CUM" if "cumulative" in label else "OLD" if "older" in label else "D28" if "current" in label else None)
            metric_field = "nll" if "nll" in header.lower() else "brier" if "brier" in header.lower() else None
            metric = reports.get("X5", {}).get("metrics", {}).get("B1_HIST_" + window, {}) if window else {}
            if metric_field and metric.get(metric_field) is not None:
                return artifact_record(run, float(metric[metric_field]), "R15/X5/REPORT.json",
                                       f"same-run X5 B1_HIST_{window}.{metric_field}; no fit was repeated",
                                       f"R15|X5|metrics|B1_HIST_{window}", metric_field)
        elif "hgb" in label:
            model = "HGB_CUM" if "cumulative" in label else "HGB_CURRENT_D28" if "current" in label else None
            metric = "mean_nll" if "nll" in header.lower() else "brier" if "brier" in header.lower() else None
            artifact = "X5_FRESH_RAW/SHAREABLE_AGGREGATES_REVIEW_RIGHTS/X5_FRESH_RAW_MODEL_METRICS.csv"
            source = run / artifact
            if model and metric and source.is_file():
                raw = pd.read_csv(source, dtype=str, keep_default_na=False)
                matches = raw[(raw.get("scope") == "overall") & (raw.get("block") == "ALL") &
                              (raw.get("model") == model) & (raw.get("metric") == metric)]
                if len(matches) == 1:
                    return artifact_record(run, float(matches.iloc[0]["value"]), artifact,
                                           f"same-run X5 fresh RAW overall metric {model}.{metric}; model score is unchanged from the listed six-class HGB arm",
                                           f"X5_FRESH_RAW|metrics|overall|{model}|{metric}", metric)

    # X5 tuning/mass sensitivity receipts.
    if block == "SUPPLEMENT:Table S12.2:P1":
        arm_text = row_column_text(cells_by_id, cell, 1).lower().replace("−", "-")
        arm = "B1_MINUS_LOGIT" if "b1" in arm_text and "logit" in arm_text else "B1_MINUS_HGB" if "b1" in arm_text and "hgb" in arm_text else "B1" if "b1" in arm_text else "LOGIT" if "logit" in arm_text else "HGB" if "hgb" in arm_text else None
        source = analysis_tables.get("X5_MASS", {}).get(arm, {}) if arm else {}
        h = header.lower()
        if "estimate" in h: value = source.get("estimate")
        elif "household ci" in h: value = ci_value(source, "hh")
        elif "group ci" in h: value = ci_value(source, "task")
        elif "positive weeks" in h:
            blocks = list(source.get("time_blocks", {}).values())
            value = (sum(float(x) > 0 for x in blocks), len(blocks)) if blocks else None
        else: value = None
        if value is not None:
            return artifact_record(run, value, "M6/SAFE/X5_MASS.json", f"same-run X5 mass-preserving contrast {arm}; frozen block/cluster aggregation",
                                   f"M6|X5_MASS|{arm}|{header}", "effect")

    if block == "SUPPLEMENT:Table S12.2:P2":
        arm_text = row_column_text(cells_by_id, cell, 1).lower().replace("−", "-")
        arm = "B1_MINUS_LOGIT" if "b1" in arm_text and "logit" in arm_text else "B1_MINUS_HGB" if "b1" in arm_text and "hgb" in arm_text else "B1" if "b1" in arm_text else "LOGIT" if "logit" in arm_text else "HGB" if "hgb" in arm_text else None
        dist = analysis_tables.get("X5_MASS", {}).get(arm, {}).get("group_distribution", {}) if arm else {}
        h = header.lower()
        if "groups" in h:
            value = (dist.get("positive"), dist.get("negative"), dist.get("zero")) if dist else None
        elif "omit-10 abs" in h: value = 100.0 * dist.get("largest_absolute_contribution_removal", {}).get("10", {}).get("abs_sum_share", 0)
        elif h.strip() == "omit 1 mean": value = dist.get("largest_absolute_contribution_removal", {}).get("1", {}).get("remaining_event_mean")
        elif h.strip() == "omit 5 mean": value = dist.get("largest_absolute_contribution_removal", {}).get("5", {}).get("remaining_event_mean")
        elif h.strip() == "omit 10 mean": value = dist.get("largest_absolute_contribution_removal", {}).get("10", {}).get("remaining_event_mean")
        else: value = None
        if value is not None:
            return artifact_record(run, value, "M6/SAFE/X5_MASS.json", f"same-run X5 product-group sign count or largest-absolute-contribution removal: {arm}",
                                   f"M6|X5_MASS|{arm}|group_distribution|{header}", "count/%" if "groups" in h or "share" in h else "effect")

    # HM cross-validation tuning ledger cells are exact identities from the fresh R15 audit.
    if block == "SUPPLEMENT:Table S12.3:P1":
        rows = analysis_tables.get("HM_LEDGER", {}).get("blocks", [])
        window_text = row_text(cells_by_id, cell).upper()
        window = next((w for w in ("W3", "W4", "W5", "W6") if w in window_text), None)
        header_map = {"current cells": "current_cells", "current fallback": "current_fallback", "eval events": "evaluation_events",
                      "fitted cells": "fitted_cells", "historical cells": "historical_cells", "historical fallback": "historical_fallback",
                      "omitted cells": "omitted_cells", "empty groups": "omitted_empty_groups"}
        key = header_map.get(header.lower())
        if key:
            value = sum(int(x.get(key, 0)) for x in rows) if "total" in window_text.lower() else next((int(x[key]) for x in rows if x.get("block") == window), None)
            if value is not None:
                return artifact_record(run, value, "M6/SAFE/HM_LEDGER.json", f"fresh HM ledger {window or 'four-window total'} {key}",
                                       f"M6|HM_LEDGER|{window or 'TOTAL'}|{key}", "identity")

    # S12.4 market-by-model group sign and concentration summaries.
    if block == "SUPPLEMENT:Table S12.4:P1" and market in ("HM", "X5"):
        model_text = row_column_text(cells_by_id, cell, 2).lower()
        family = "B1" if "b1" in model_text else "LOGIT" if "logit" in model_text else "HGB" if "hgb" in model_text else None
        store = "HM_GROUP_DISTRIBUTION" if market == "HM" else "X5_GROUP_DISTRIBUTION"
        source = analysis_tables.get(store, {}).get(family, {}) if family else {}
        h = header.lower(); removal = source.get("largest_absolute_contribution_removal", {})
        if "groups" in h: value = (source.get("groups"), source.get("positive"), source.get("negative"), source.get("zero"))
        elif "event-weighted mean" in h: value = source.get("event_weighted_mean")
        elif "median" in h: value = source.get("unweighted_group_quantiles", [None] * 4)[3]
        elif h.strip() == "omit 1 mean": value = removal.get("1", {}).get("remaining_event_mean")
        elif h.strip() == "omit 5 mean": value = removal.get("5", {}).get("remaining_event_mean")
        elif h.strip() == "omit 10 mean": value = removal.get("10", {}).get("remaining_event_mean")
        else: value = None
        if value is not None:
            return artifact_record(run, value, f"M6/SAFE/{store}.json", f"same-run {market} group distribution and contribution-removal summary for {family}",
                                   f"M6|{store}|{family}|{header}", "count/effect")

    # S9.1–S9.3 tuning occupancy and boundary counts come from same-run RAW TUNE receipts.
    if block in ("SUPPLEMENT:Table S9.1:P1", "SUPPLEMENT:Table S9.2:P1", "SUPPLEMENT:Table S9.3:P1"):
        if block.endswith("S9.3:P1"):
            market = "HM"
            band_text = row_label
            band = ("0-2" if "0" in band_text and "2" in band_text else
                    "3-9" if "3" in band_text and "9" in band_text else
                    "10+" if "10" in band_text else "__ALL__")
        elif block.endswith("S9.1:P1"):
            band = "__ALL__"
        else:
            band_text = row_column_text(cells_by_id, cell, 2).strip()
            band = ("0-2" if "0" in band_text and "2" in band_text else
                    "3-9" if "3" in band_text and "9" in band_text else
                    "10+" if "10" in band_text else "__ALL__")
        source = analysis_tables.get("LAMBDA_SUMMARY", {}).get((market or "", band), {})
        h = header.lower()
        if "total cells" in h: value = int(source["total_cells"]) if source else None
        elif "fitted cells" in h: value = int(source["fitted_cells"]) if source else None
        elif "fallback cells" in h: value = int(source["fallback_cells"]) if source else None
        elif "0.5" in h or "0.5" in h.replace("\\", ""):
            if not source: value = None
            elif block.endswith("S9.3:P1") or (block.endswith("S9.1:P1") and "share" in h):
                value = (int(source["lambda_0_5_cells"]), float(source["lambda_0_5_share_of_fitted_percent"]))
            elif "share" in h: value = float(source["lambda_0_5_share_of_fitted_percent"])
            else: value = int(source["lambda_0_5_cells"])
        elif "40" in h:
            if not source: value = None
            elif block.endswith("S9.3:P1") or (block.endswith("S9.1:P1") and "share" in h):
                value = (int(source["lambda_40_cells"]), float(source["lambda_40_share_of_fitted_percent"]))
            elif "share" in h: value = float(source["lambda_40_share_of_fitted_percent"])
            else: value = int(source["lambda_40_cells"])
        else: value = None
        if value is not None:
            return artifact_record(run, value, "ANALYSIS/R16_LAMBDA_AUDIT_SUMMARY_FRESH.csv",
                                   f"same-run {market} {band} fitted/fallback and selected-lambda counts from provider RAW TUNE outputs",
                                   f"ANALYSIS|LAMBDA_SUMMARY|{market}|{band}|{header}", "cells/share")

    return None


def compare_values(cell, result: dict, report_ref: dict | None):
    fresh = result["fresh_value"]
    if cell.block_id == "SUPPLEMENT:Table S6.2:P1" and fresh is None:
        return "BLOCKED_S6_2_SOURCE", None, None, str(result.get("formula", "same-run S6.2 source unavailable"))
    ref_text = str(cell.historical_display_text)
    ref_tokens = tokens(ref_text)
    fvalues = list(fresh) if isinstance(fresh, (tuple, list)) else [fresh]
    if len(ref_tokens) != len(fvalues):
        return "REVIEW_SHAPE", None, None, "reference/fresh value shape differs"
    header = str(cell.header).lower()
    kind = numeric_kind(header)
    kinds = [kind] * len(fvalues)
    if "omit 1" in header and "min, max" in header and "valid" in header and len(fvalues) == 4:
        kinds = ["effect", "effect", "identity", "identity"]
    elif "lambda" in header and len(fvalues) == 2:
        kinds = ["identity", "level"]
    elif "lambda" in header and len(fvalues) == 1:
        kinds = ["identity"]
    elif "groups (`+` / `−` / `0`)" in header and len(fvalues) == 3:
        kinds = ["identity"] * 3
    elif "valid draws" in header and len(fvalues) == 2:
        kinds = ["identity"] * 2
    elif "positive weeks" in header and len(fvalues) == 2:
        kinds = ["identity"] * 2
    if cell.block_id == "SUPPLEMENT:Table S6.2:P1" and "ci" in header and len(fvalues) == 2:
        ref_values = [x[0] for x in ref_tokens]
        halves = [(.5 * 10 ** (-d) if d <= 8 else 0.0) for _, d, _ in ref_tokens]
        mc = result.get("s62_mc_rank")
        if len(ref_values) != 2 or not mc:
            return "BLOCKED_MC_DIAGNOSTIC", None, None, "S6.2 historical CI Monte Carlo rank comparison could not be assembled"
        def in_rank_band(value, bounds, half):
            return float(bounds[0]) - half <= float(value) <= float(bounds[1]) + half
        mc_compatible = (in_rank_band(ref_values[0], mc["ci_low_band"], halves[0]) and
                         in_rank_band(ref_values[1], mc["ci_high_band"], halves[1]))
        ci_grade = interval(ref_values, [float(x) for x in fvalues], "effect",
                            half_rounding=tuple(halves), same_draws=False, mc_compatible=mc_compatible)
        diff = max(abs(float(f) - float(r)) for f, r in zip(fvalues, ref_values))
        return ci_grade, diff, f"Binomial percentile-rank band, {mc['valid_draws']} valid draws, fixed seed {mc['seed']}", \
            "S6.2 different historical RNG sequence: compare both endpoints to 0.5/99.5% Binomial rank ranges extended by one and display half-unit; preserve CI inference class"
    if "ci" in header and len(fvalues) in (2, 3):
        ref_values = [x[0] for x in ref_tokens]
        display_halves = [(.5 * 10 ** (-d) if d <= 8 else 0.0) for _, d, _ in ref_tokens]
        offset = 1 if len(fvalues) == 3 else 0
        point_grade = scalar(ref_values[0], fvalues[0], "effect", half_rounding=display_halves[0]) if offset else "PASS"
        ci_grade = interval(ref_values[offset:], fvalues[offset:], "effect",
                            half_rounding=tuple(display_halves[offset:]), same_draws=True)
        diff = max(abs(float(f) - float(r)) for f, r in zip(fvalues, ref_values))
        tol = max(display_halves, default=0.0)
        if point_grade.startswith("REVIEW") or point_grade.startswith("FAIL"):
            status = point_grade
        elif ci_grade.startswith("REVIEW") or ci_grade.startswith("FAIL"):
            status = ci_grade
        else:
            status = "PASS_DISPLAY_ROUNDING"
        return status, diff, tol, "V4 point-estimate tolerance plus same-inference-class 95% interval comparison"
    diffs = []
    grades = []
    for (r, dec, _), f, item_kind in zip(ref_tokens, fvalues, kinds):
        if not isinstance(f, (int, float)):
            return "BLOCKED_INVALID_FRESH", None, None, "fresh nonnumeric value"
        # A rendered-table-only reference supports a half-display-unit check.
        half = .5 * 10 ** (-dec) if dec <= 8 else 0.0
        grade = scalar(r, f, item_kind, half_rounding=half)
        diffs.append(float(f) - r); grades.append(grade)
    if any(x.startswith("REVIEW") or x.startswith("FAIL") for x in grades): status = next(x for x in grades if x.startswith("REVIEW") or x.startswith("FAIL"))
    else: status = "PASS_DISPLAY_ROUNDING" if any(x.startswith("PASS") for x in grades) else "REVIEW"
    return status, max(abs(x) for x in diffs), max((.5 * 10 ** (-d) for _, d, _ in ref_tokens), default=0), "R16 manuscript display interval; full precision selector retained where linked"


def build_lambda_summary(run: Path) -> dict:
    """Reduce same-run tuning files to a privacy-safe aggregate table for S9 audits."""
    import numpy as np

    rows = []

    def canonical_band(value: str) -> str:
        v = str(value).strip().lower().replace("–", "-").replace("_", "-")
        if "10" in v: return "10+"
        if "0" in v and "2" in v: return "0-2"
        if "3" in v and "9" in v: return "3-9"
        return v

    def add_group(market: str, band: str, source: pd.DataFrame, fitted_mask, lambda_values,
                  artifact: str, source_hash: str) -> None:
        fit = pd.Series(fitted_mask, index=source.index).astype(bool)
        lam = pd.to_numeric(pd.Series(lambda_values, index=source.index), errors="coerce")
        total = int(len(source)); fitted = int(fit.sum())
        low = int((fit & lam.eq(.5)).sum()); high = int((fit & lam.eq(40.)).sum())
        rows.append({"market": market, "depth_band": band, "total_cells": total, "fitted_cells": fitted,
                     "fallback_cells": total - fitted, "lambda_0_5_cells": low, "lambda_40_cells": high,
                     "lambda_0_5_share_of_fitted_percent": 100.0 * low / fitted if fitted else 0.0,
                     "lambda_40_share_of_fitted_percent": 100.0 * high / fitted if fitted else 0.0,
                     "source_artifact": artifact, "source_sha256": source_hash,
                     "source_rule": "count a selected tuning value only where the same-run TUNE support did not fall back"})

    # Grocery's route records one block × maturity-bin selection per cell.
    p = run / "GROCERY" / "GROCERY_TUNE_REPLAY.csv"
    if p.is_file():
        d = pd.read_csv(p)
        if {"history_bin", "tune_events", "lambda_recomputed_from_raw_tune"}.issubset(d.columns):
            d["_band"] = d["history_bin"].map(canonical_band)
            for band, g in d.groupby("_band", sort=False):
                add_group("GROCERY", band, g, pd.to_numeric(g["tune_events"], errors="coerce").fillna(0).gt(0),
                          g["lambda_recomputed_from_raw_tune"], "GROCERY/GROCERY_TUNE_REPLAY.csv", sha(p))

    # H&M emits group × fold × depth-bin fresh RAW TUNE choices.
    p = run / "HM" / "HM_LAMBDA_AUDIT.csv"
    if p.is_file():
        d = pd.read_csv(p)
        if {"history_bin", "fresh_fallback_used", "fresh_lambda_from_raw_tune"}.issubset(d.columns):
            d["_band"] = d["history_bin"].map(canonical_band)
            fitted = ~d["fresh_fallback_used"].astype(str).str.lower().isin(("true", "1", "yes"))
            for band, g in d.groupby("_band", sort=False):
                gfit = fitted.loc[g.index]
                add_group("HM", band, g, gfit, g["fresh_lambda_from_raw_tune"], "HM/HM_LAMBDA_AUDIT.csv", sha(p))

    # X5's route emits selected values plus an explicit fitted/fallback origin.
    p = run / "X5_FRESH_RAW" / "SHAREABLE_AGGREGATES_REVIEW_RIGHTS" / "X5_LAMBDA_FITTED_FALLBACK_ORIGIN.csv"
    if p.is_file():
        d = pd.read_csv(p)
        if {"depth_bin", "lambda_source", "selected_lambda_new_candidate"}.issubset(d.columns):
            d["_band"] = d["depth_bin"].map(canonical_band)
            fitted = d["lambda_source"].astype(str).str.upper().eq("FITTED_TUNE")
            for band, g in d.groupby("_band", sort=False):
                add_group("X5", band, g, fitted.loc[g.index], g["selected_lambda_new_candidate"],
                          "X5_FRESH_RAW/SHAREABLE_AGGREGATES_REVIEW_RIGHTS/X5_LAMBDA_FITTED_FALLBACK_ORIGIN.csv", sha(p))

    # REES46 exposes three pooled fitted cells and the number selected at the .5 grid boundary.
    p = run / "REES46" / "metrics.json"
    if p.is_file():
        d = load_json(p)
        total = int(d.get("lambda_grid_cells", 0)); fitted = int(d.get("lambda_fitted_cells", 0)); low = int(d.get("lambda_at_lower_bound_cells", 0))
        if total:
            rows.append({"market": "REES46", "depth_band": "__ALL__", "total_cells": total, "fitted_cells": fitted,
                         "fallback_cells": total - fitted, "lambda_0_5_cells": low, "lambda_40_cells": 0,
                         "lambda_0_5_share_of_fitted_percent": 100.0 * low / fitted if fitted else 0.0,
                         "lambda_40_share_of_fitted_percent": 0.0, "source_artifact": "REES46/metrics.json",
                         "source_sha256": sha(p), "source_rule": "all three fitted cells are at the .5 grid lower bound; no cell is selected at 40"})

    # Add all-cell summaries for the three routes with explicit per-cell lambda choices.
    for market in ("GROCERY", "HM", "X5"):
        group = [x for x in rows if x["market"] == market]
        if group:
            total = sum(x["total_cells"] for x in group); fitted = sum(x["fitted_cells"] for x in group)
            low = sum(x["lambda_0_5_cells"] for x in group); high = sum(x["lambda_40_cells"] for x in group)
            rows.append({"market": market, "depth_band": "__ALL__", "total_cells": total, "fitted_cells": fitted,
                         "fallback_cells": total - fitted, "lambda_0_5_cells": low, "lambda_40_cells": high,
                         "lambda_0_5_share_of_fitted_percent": 100.0 * low / fitted if fitted else 0.0,
                         "lambda_40_share_of_fitted_percent": 100.0 * high / fitted if fitted else 0.0,
                         "source_artifact": ";".join(sorted(set(x["source_artifact"] for x in group))),
                         "source_sha256": ";".join(sorted(set(x["source_sha256"] for x in group))),
                         "source_rule": "sum of the three same-run depth-bin aggregates"})

    if rows:
        out = run / "ANALYSIS" / "R16_LAMBDA_AUDIT_SUMMARY_FRESH.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).sort_values(["market", "depth_band"]).to_csv(out, index=False, encoding="utf-8-sig")
    return {(str(r["market"]), str(r["depth_band"])): r for r in rows}


def build_s62_summary(run: Path) -> dict:
    """Create S6.2 aggregates from same-run paired event losses, never archived answers."""
    reps = 10_000
    base_seed = 2026111002
    bands = ("0-2", "3-9", "10+")
    selectors = {
        "X5": ("R16_PROVIDER_RAW_PLUS_FROZEN_PREOUTCOME_DESIGN", "B1_CURRENT", "task_id"),
        "REES46": ("V9_REES46_RAW", "B1_CURRENT_D28", "task_id"),
    }
    out = run / "ANALYSIS" / "S6_2_CURRENT_MINUS_OLDER_FRESH.csv"
    # Reuse a completed bootstrap only when its schema, deterministic seed, paired-loss
    # source hash, method identity, and draw counts all still match this run.
    if out.is_file():
        try:
            cached = pd.read_csv(out, dtype=str, keep_default_na=False)
            expected_keys = {(market, band) for market in selectors for band in bands}
            cached_keys = set(zip(cached.get("market", []), cached.get("depth_band", [])))
            reusable = len(cached) == len(expected_keys) and cached_keys == expected_keys
            if reusable:
                for market, (method_id, model_id, cluster_col) in selectors.items():
                    artifact = f"{market}/PAIR_LOSSES_PRIVATE.csv.gz"
                    source = run / artifact
                    if not source.is_file():
                        reusable = False; break
                    expected_seed = base_seed + int.from_bytes(
                        hashlib.sha256(f"R16_S6_2_CURRENT_MINUS_OLDER_V1|{market}".encode("utf-8")).digest()[:4], "big")
                    group = cached[cached["market"].eq(market)]
                    cluster_description = "task clusters" if market == "X5" else "category clusters"
                    if not (group["status"].eq("PASS").all() and
                            group["source_artifact"].eq(artifact).all() and
                            group["source_sha256"].eq(sha(source)).all() and
                            pd.to_numeric(group["bootstrap_reps"], errors="coerce").eq(reps).all() and
                            pd.to_numeric(group["valid_draws"], errors="coerce").eq(reps).all() and
                            pd.to_numeric(group["invalid_draws"], errors="coerce").eq(0).all() and
                            pd.to_numeric(group["seed"], errors="coerce").eq(expected_seed).all() and
                            group["formula"].str.contains("event-weighted mean of B1").all() and
                            group["formula"].str.contains(cluster_description).all()):
                        reusable = False; break
            if reusable:
                return {(str(row["market"]), str(row["depth_band"])): row
                        for row in cached.to_dict(orient="records")}
        except Exception:
            pass
    rows = []
    for market, (method_id, model_id, cluster_col) in selectors.items():
        artifact = f"{market}/PAIR_LOSSES_PRIVATE.csv.gz"
        source = run / artifact
        formula = ("event-weighted mean of B1 b1_nll_current − b1_nll_lagged within RAW history-depth band; "
                   "10,000 paired cluster resamples with common draws across bands, fixed seed derived as "
                   "2026111002 + SHA256(R16_S6_2_CURRENT_MINUS_OLDER_V1|market)[0:32 bits]; "
                   "task clusters for X5 and category clusters for REES46")
        try:
            if not source.is_file():
                raise FileNotFoundError
            usecols = ["market", "method_id", "model_id", "event_key", cluster_col,
                       "history_depth", "b1_nll_current", "b1_nll_lagged"]
            dtypes = {"market": "category", "method_id": "category", "model_id": "category",
                      "event_key": "string", cluster_col: "string", "history_depth": "int16",
                      "b1_nll_current": "float64", "b1_nll_lagged": "float64"}
            cluster_stats: dict[str, np.ndarray] = {}
            event_key_parts = []
            total_rows = 0
            for chunk in pd.read_csv(source, compression="gzip", usecols=usecols, dtype=dtypes,
                                     chunksize=200_000, encoding="utf-8-sig"):
                selected = chunk.loc[(chunk["market"].astype(str) == market) &
                                     (chunk["method_id"].astype(str) == method_id) &
                                     (chunk["model_id"].astype(str) == model_id)].copy()
                if selected.empty:
                    continue
                if selected[cluster_col].isna().any() or selected[cluster_col].str.len().eq(0).any():
                    raise ValueError("MISSING_CLUSTER_ID")
                if selected[["history_depth", "b1_nll_current", "b1_nll_lagged"]].isna().any().any():
                    raise ValueError("MISSING_S6_2_MEASURE")
                depth = selected["history_depth"].to_numpy(dtype=np.int16)
                if (depth < 0).any():
                    raise ValueError("INVALID_RAW_DEPTH")
                delta = selected["b1_nll_current"].to_numpy(dtype=np.float64) - selected["b1_nll_lagged"].to_numpy(dtype=np.float64)
                if not np.isfinite(delta).all():
                    raise ValueError("NONFINITE_S6_2_MEASURE")
                band_index = np.select([depth <= 2, depth <= 9], [0, 1], default=2).astype(np.int8)
                selected["_band_index"] = band_index
                selected["_delta"] = delta
                event_key_parts.append(selected["event_key"].to_numpy(dtype=str))
                total_rows += len(selected)
                grouped = selected.groupby([cluster_col, "_band_index"], sort=False, observed=True)["_delta"].agg(["sum", "count"])
                for (cluster_id, band_ix), item in grouped.iterrows():
                    stats = cluster_stats.setdefault(str(cluster_id), np.zeros((3, 2), dtype=np.float64))
                    stats[int(band_ix), 0] += float(item["sum"])
                    stats[int(band_ix), 1] += int(item["count"])
            if not cluster_stats:
                raise ValueError("NO_MATCHING_MODEL_ROWS")
            event_keys = np.concatenate(event_key_parts)
            if len(event_keys) != total_rows or len(np.unique(event_keys)) != total_rows:
                raise ValueError("DUPLICATE_OR_MISSING_EVENT_KEYS")
            cluster_ids = sorted(cluster_stats)
            matrix = np.stack([cluster_stats[x] for x in cluster_ids], axis=0)
            n_clusters = len(cluster_ids)
            seed_name = f"R16_S6_2_CURRENT_MINUS_OLDER_V1|{market}"
            seed_offset = int.from_bytes(hashlib.sha256(seed_name.encode("utf-8")).digest()[:4], "big")
            seed = base_seed + seed_offset
            rng = np.random.default_rng(seed)
            draw_index = rng.integers(0, n_clusters, size=(reps, n_clusters), dtype=np.int32)
            market_rows = []
            for band_ix, band in enumerate(bands):
                count = int(matrix[:, band_ix, 1].sum())
                if count <= 0:
                    raise ValueError("EMPTY_DEPTH_BAND")
                point = float(matrix[:, band_ix, 0].sum() / count)
                sums = matrix[draw_index, band_ix, 0].sum(axis=1)
                counts = matrix[draw_index, band_ix, 1].sum(axis=1)
                valid = counts > 0
                draws = sums[valid] / counts[valid]
                if not len(draws):
                    raise ValueError("NO_VALID_BOOTSTRAP_DRAWS")
                ordered = np.sort(draws)
                ci_low, ci_high = (float(x) for x in np.quantile(ordered, [0.025, 0.975]))
                rank_ranges = []
                for q in (0.025, 0.975):
                    low_count = int(binom.ppf(0.005, len(ordered), q))
                    high_count = int(binom.ppf(0.995, len(ordered), q))
                    low_rank = max(1, low_count)  # one order-statistic outward, with 1-based ranks
                    high_rank = min(len(ordered), high_count + 2)
                    rank_ranges.append((float(ordered[low_rank - 1]), float(ordered[high_rank - 1])))
                market_rows.append({
                    "market": market, "depth_band": band, "events": count, "clusters": n_clusters,
                    "estimate": point, "ci_low": ci_low, "ci_high": ci_high,
                    "ci_low_mc_min": rank_ranges[0][0], "ci_low_mc_max": rank_ranges[0][1],
                    "ci_high_mc_min": rank_ranges[1][0], "ci_high_mc_max": rank_ranges[1][1],
                    "bootstrap_reps": reps, "valid_draws": int(len(ordered)), "invalid_draws": int(reps - len(ordered)),
                    "seed": seed, "source_artifact": artifact, "source_sha256": sha(source),
                    "formula": formula, "status": "PASS", "reason": "",
                })
            rows.extend(market_rows)
        except Exception as exc:
            safe_reason = "same-run paired losses absent or failed structural/event/cluster checks: " + type(exc).__name__
            for band in bands:
                rows.append({"market": market, "depth_band": band, "status": "BLOCKED_S6_2_SOURCE",
                             "reason": safe_reason, "source_artifact": artifact,
                             "source_sha256": sha(source) if source.is_file() else "", "formula": formula})
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    return {(str(row["market"]), str(row["depth_band"])): row for row in rows}


def build_v4_acceptance(run: Path, r15_run: Path, candidate_root: Path) -> dict:
    run = run.resolve(); r15_run = r15_run.resolve(); candidate_root = candidate_root.resolve()
    targets = candidate_root / "references" / "r16_targets"
    blocks = pd.read_csv(targets / "TABLE_BLOCK_INDEX.csv", dtype=str, keep_default_na=False)
    cells_df = pd.read_csv(targets / "TABLE_CELL_TARGETS.csv", dtype=str, keep_default_na=False)
    cells = list(cells_df.itertuples(index=False))
    cells_by_id = {str(c.cell_id): c for c in cells}
    reports = {m: load_json(r15_run / m / "REPORT.json") for m in MARKETS}
    cross_market = load_json(r15_run / "SAFE_RETURN" / "CROSS_MARKET.json")
    if not cross_market: cross_market = load_json(r15_run / "CROSS_MARKET.json")
    cross_coverage = load_json(run / "M6" / "SAFE" / "CROSS_COVERAGE.json")
    existing_map = {}
    try:
        from build_return_evidence import map_table_cells
        existing_map = map_table_cells(run, r15_run, cells_df)
    except Exception as exc:
        existing_map = {"__mapping_error__": {"note": type(exc).__name__ + ":" + str(exc)[:180]}}

    # Per-cell map plus validated source identity.
    cell_results = {}
    comparison_rows = []
    block_rows = []
    (run / "REPORT").mkdir(parents=True, exist_ok=True)
    table_dir = run / "TABLES" / "R16_BLOCKS"
    table_dir.mkdir(parents=True, exist_ok=True)
    grouped = defaultdict(list)
    last_market = {}
    row_context = {}
    row_cells = defaultdict(list)
    for c in cells:
        row_cells[(str(c.block_id), str(c.row))].append(c)
    def row_sort_key(item):
        block, row = item
        return (block, 0, int(row)) if row.isdigit() else (block, 1, row)
    for block, row in sorted(row_cells, key=row_sort_key):
        explicit = next((m for c in row_cells[(block, row)]
                         if (m := market_of(str(c.row_label) + " " + str(c.historical_display_text)))), None)
        if explicit: last_market[block] = explicit
        if block in last_market: row_context[(block, row)] = last_market[block]

    analysis_tables = {}
    for name, keys in (("TABLE1_MARKET_RESULTS", ("market", "model_id", "depth_band")),
                       ("TABLE1_ALL_MODELS", ("market", "model_id")),
                       ("TABLE2_DEPTH_STRATIFIED", ("market", "model_id", "depth_band"))):
        analysis_tables[name] = csv_index(run / "ANALYSIS" / (name + ".csv"), keys)
    for name, keys in (("S5_SOURCE", ("market", "model_id", "metric")),
                       ("S7_SOURCE", ("market",)),
                       ("S8_MATRIX", ("gain_curve_market", "share_market")),
                       ("S8_PAIRWISE", ("market_a", "market_b")),
                       ("S8_LOMO", ("held_out_market",))):
        fname = {"S5_SOURCE": "S5_WINDOW_AND_HGB_SOURCE.csv", "S7_SOURCE": "S7_BOOTSTRAP_SOURCE.csv",
                 "S8_MATRIX": "S8_COMPOSITION_MATRIX_FRESH.csv", "S8_PAIRWISE": "S8_PAIRWISE_DECOMPOSITION_FRESH.csv",
                 "S8_LOMO": "S8_LOMO_FRESH.csv"}[name]
        analysis_tables[name] = csv_index(run / "ANALYSIS" / fname, keys)
    analysis_tables["DEPTH_BOOTSTRAP"] = pd.read_csv(run / "ANALYSIS" / "DEPTH_GAIN_BOOTSTRAP_2000.csv") if (run / "ANALYSIS" / "DEPTH_GAIN_BOOTSTRAP_2000.csv").is_file() else pd.DataFrame()
    analysis_tables["HM_LEDGER"] = load_json(run / "M6" / "SAFE" / "HM_LEDGER.json")
    analysis_tables["HM_GROUP_DISTRIBUTION"] = load_json(run / "M6" / "SAFE" / "HM_GROUP_DISTRIBUTION.json")
    analysis_tables["X5_GROUP_DISTRIBUTION"] = load_json(run / "M6" / "SAFE" / "X5_GROUP_DISTRIBUTION.json")
    analysis_tables["X5_MASS"] = load_json(run / "M6" / "SAFE" / "X5_MASS.json")
    analysis_tables["LAMBDA_SUMMARY"] = build_lambda_summary(run)
    analysis_tables["S6_2_REFRESH"] = build_s62_summary(run)

    for c in cells:
        measured = is_measure(c)
        result = generic_map(run, r15_run, c, cells_by_id, reports, cross_market, cross_coverage, analysis_tables, row_context) if measured else None
        if measured and not result:
            result = existing_map.get(c.cell_id)
        if not measured:
            status = "PASS_STATIC_CONTEXT"
            value = str(c.historical_display_text)
            result = {"fresh_value": value, "fresh_display": value, "source_artifact": "R16 frozen design label",
                      "source_sha256": "", "formula": "verbatim fixed design or category label; not an empirical result", "selector": "", "unit": "label"}
            diff = tol = ""
            comparison_rows.append({"record_type": "TABLE_CELL", "item_id": c.cell_id, "block_id": c.block_id,
                                    "header": c.header, "reference_display": c.historical_display_text,
                                    "official_full_precision": "", "fresh_value": str(value), "difference": "", "tolerance": "",
                                    "status": status, "official_selector": "", "official_reference_source": "",
                                    "fresh_artifact": "R16 frozen design label", "fresh_source_sha256": "",
                                    "formula_or_reason": result["formula"], "comparison_rule": "fixed design/category context"})
        elif not result:
            status = "BLOCKED_UNMAPPED_FORMULA"
            value = ""
            result = {"fresh_value": "", "fresh_display": "", "source_artifact": "", "source_sha256": "",
                      "formula": "no validated same-run source selector/formula", "selector": "", "unit": ""}
            diff = tol = ""
            comparison_rows.append({"record_type": "TABLE_CELL", "item_id": c.cell_id, "block_id": c.block_id,
                                    "header": c.header, "reference_display": c.historical_display_text,
                                    "official_full_precision": "", "fresh_value": "", "difference": "", "tolerance": "",
                                    "status": status, "official_selector": "", "official_reference_source": "",
                                    "fresh_artifact": "", "fresh_source_sha256": "", "formula_or_reason": result["formula"],
                                    "comparison_rule": "exact same-run formula not available"})
        else:
            value = result["fresh_value"]
            artifact = str(result.get("source_artifact", ""))
            src = run / artifact if artifact else None
            source_ok = bool(src and src.is_file() and result.get("source_sha256") and sha(src) == result["source_sha256"])
            if artifact.startswith("R15/"):
                p = r15_run / artifact[len("R15/"):]
                source_ok = p.is_file() and result.get("source_sha256") == sha(p)
            if not source_ok:
                status = "BLOCKED_SOURCE_RECEIPT"
                value = ""
                diff = tol = ""
                result["formula"] = str(result.get("formula", "")) + "; source file/hash missing or changed"
                official_text = official_source = comparison_rule = ""
            else:
                arity = len(value) if isinstance(value, (tuple, list)) else 1
                official = full_reference(result.get("selector", ""), str(c.header), arity) if result.get("selector") else None
                if official is not None:
                    status, diff, comparison_rule = grade_full_precision(official, value, numeric_kind(str(c.header)), str(c.header))
                    tol = "V4 exact identity / 0.1% level / 1% effect / CI inference"
                    official_text = json.dumps(official, ensure_ascii=False) if isinstance(official, (tuple, list)) else str(official)
                    official_source = "references/r16_authority/R15/" + result["selector"].split("|")[1] + "_REPORT.json"
                else:
                    status, diff, tol, comparison_rule = compare_values(c, result, None)
                    if status == "PASS_DISPLAY_ROUNDING": status = "PASS_GRADED_NUMERIC"
                    official_text = ""
                    official_source = ""
            result["fresh_display"] = json.dumps(value, ensure_ascii=False) if isinstance(value, (tuple, list)) else str(value)
            comparison_rows.append({"record_type": "TABLE_CELL", "item_id": c.cell_id, "block_id": c.block_id,
                                    "header": c.header, "reference_display": c.historical_display_text,
                                    "official_full_precision": official_text, "fresh_value": result["fresh_display"],
                                    "difference": diff, "tolerance": tol, "status": status,
                                    "official_selector": result.get("selector", ""), "official_reference_source": official_source,
                                    "fresh_artifact": artifact, "fresh_source_sha256": result.get("source_sha256", ""),
                                    "formula_or_reason": result.get("formula", ""), "comparison_rule": comparison_rule})
        cell_results[c.cell_id] = {**result, "status": status, "difference": diff, "display_tolerance": tol}
        grouped[c.block_id].append((c, status, measured))

    # Emit all 43 generated cell-grid tables, retaining unresolved measurements as explicit blockers.
    for b in blocks.itertuples(index=False):
        rs = []
        for c, status, measured in grouped[b.block_id]:
            r = cell_results[c.cell_id]
            rs.append({"cell_id": c.cell_id, "row": c.row, "column": c.column, "header": c.header,
                       "row_label": c.row_label, "measurement_class": "EMPIRICAL" if measured else "STATIC_CONTEXT",
                       "fresh_value": r["fresh_display"], "reference_display": c.historical_display_text,
                       "status": status, "difference": r["difference"], "display_tolerance": r["display_tolerance"],
                       "source_artifact": r["source_artifact"], "source_sha256": r["source_sha256"],
                       "formula_or_reason": r["formula"], "selector": r.get("selector", ""), "unit": r.get("unit", "")})
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", b.caption_id) + ".csv"
        out = table_dir / safe_name
        with out.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]) if rs else ["cell_id", "status"]); w.writeheader(); w.writerows(rs)
        numeric = sum(1 for _, st, q in grouped[b.block_id] if q)
        mapped = sum(1 for _, st, q in grouped[b.block_id] if q and not st.startswith("BLOCKED"))
        review = sum(1 for _, st, q in grouped[b.block_id] if q and st.startswith("REVIEW"))
        blocked = numeric - mapped
        block_rows.append({"block_id": b.block_id, "document": b.document, "caption_id": b.caption_id,
                           "target_cells": len(grouped[b.block_id]), "empirical_numeric_cells": numeric,
                           "static_context_cells": len(grouped[b.block_id]) - numeric, "fresh_mapped_empirical_cells": mapped,
                           "review_cells": review, "blocked_empirical_cells": blocked,
                           "status": "PASS_COMPLETE_TRACE" if numeric and mapped == numeric and not review else "PARTIAL_TRACE"})

    # R16 claim registry: all empirical table cells plus every numeric prose line in the frozen R16 text.
    claim_rows = []
    for c in cells:
        if is_measure(c):
            x = cell_results[c.cell_id]
            claim_rows.append({"claim_id": c.cell_id, "source_document": "R16 table", "line_or_table": c.block_id,
                               "claim_text": c.historical_display_text, "metric": c.header, "reference_value": c.historical_display_text,
                               "fresh_value": x["fresh_display"], "selector": x.get("selector", ""),
                               "source_artifact": x["source_artifact"], "source_sha256": x["source_sha256"],
                               "formula_or_reason": x["formula"], "status": x["status"],
                               "legacy_r11_id": "", "historical_role": "R16 verifier only"})
    prose_count = 0
    for doc in ("R16_MAIN_FINAL_REFERENCE.md", "R16_SUPPLEMENT_FINAL_REFERENCE.md"):
        path = targets / doc
        if not path.is_file(): continue
        for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "|" in stripped or stripped.startswith("```"): continue
            found = tokens(stripped)
            if not found: continue
            prose_count += 1
            claim_rows.append({"claim_id": f"{doc}:L{line_no}", "source_document": doc, "line_or_table": str(line_no),
                               "claim_text": stripped, "metric": "numeric narrative", "reference_value": " | ".join(x[2] for x in found),
                               "fresh_value": "", "selector": "", "source_artifact": "", "source_sha256": "",
                               "formula_or_reason": "numeric prose claim awaits an exact R16 result selector; table-cell claims are tracked separately",
                               "status": "BLOCKED_NARRATIVE_SELECTOR", "legacy_r11_id": "", "historical_role": "R16 verifier only"})
            comparison_rows.append({"record_type": "NARRATIVE_CLAIM", "item_id": f"{doc}:L{line_no}", "block_id": doc,
                                    "header": "numeric narrative", "reference_display": " | ".join(x[2] for x in found),
                                    "official_full_precision": "", "fresh_value": "", "difference": "", "tolerance": "",
                                    "status": "BLOCKED_NARRATIVE_SELECTOR", "official_selector": "",
                                    "official_reference_source": "", "fresh_artifact": "", "fresh_source_sha256": "",
                                    "formula_or_reason": "no exact fresh result selector for numeric prose claim",
                                    "comparison_rule": "requires an explicit R16 claim-to-result mapping"})

    claims_dir = run / "CLAIMS"; claims_dir.mkdir(parents=True, exist_ok=True)
    with (claims_dir / "CLAIM_REGISTRY_R16.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(claim_rows[0]) if claim_rows else ["claim_id"]); w.writeheader(); w.writerows(claim_rows)
    for name in ("CLAIM_TRACE.csv", "RESULT_COMPARISON.csv"):
        previous = run / name
        legacy = run / ("LEGACY_R11_" + name)
        if previous.is_file() and not legacy.exists(): shutil.move(str(previous), str(legacy))
    with (run / "RESULT_COMPARISON.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(comparison_rows[0]) if comparison_rows else ["record_type", "item_id"])
        w.writeheader(); w.writerows(comparison_rows)
    trace_rows = []
    for c in cells:
        x = cell_results[c.cell_id]
        trace_rows.append({"record_type": "TABLE_CELL", "trace_id": c.cell_id, "market": row_context.get((str(c.block_id), str(c.row)), market_of(c.row_label) or "ALL"),
                           "section": c.block_id, "metric": c.header, "fresh_status": x["status"],
                           "fresh_value": x["fresh_display"], "source_artifact": x["source_artifact"],
                           "source_sha256": x["source_sha256"], "formula_or_reason": x["formula"],
                           "official_selector": x.get("selector", ""), "historical_reference_role": "R16 verifier only"})
    for x in claim_rows:
        if x["source_document"] == "R16 table": continue
        trace_rows.append({"record_type": "NARRATIVE_CLAIM", "trace_id": x["claim_id"], "market": "ALL",
                           "section": x["source_document"], "metric": "numeric narrative", "fresh_status": x["status"],
                           "fresh_value": x["fresh_value"], "source_artifact": x["source_artifact"],
                           "source_sha256": x["source_sha256"], "formula_or_reason": x["formula_or_reason"],
                           "official_selector": x["selector"], "historical_reference_role": "R16 verifier only"})
    with (run / "CLAIM_TRACE.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trace_rows[0]) if trace_rows else ["record_type", "trace_id"])
        w.writeheader(); w.writerows(trace_rows)
    with (run / "REPORT" / "TABLE_BLOCK_STATUS_V4.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(block_rows[0]) if block_rows else ["block_id"]); w.writeheader(); w.writerows(block_rows)
    with (run / "REPORT" / "TABLE_CELL_TRACE_V4.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cell_id", "block_id", "measurement_class", "fresh_value", "status", "source_artifact", "source_sha256", "formula_or_reason", "selector"]); w.writeheader()
        for c in cells:
            x = cell_results[c.cell_id]
            w.writerow({"cell_id": c.cell_id, "block_id": c.block_id, "measurement_class": "EMPIRICAL" if is_measure(c) else "STATIC_CONTEXT",
                        "fresh_value": x["fresh_display"], "status": x["status"], "source_artifact": x["source_artifact"],
                        "source_sha256": x["source_sha256"], "formula_or_reason": x["formula"], "selector": x.get("selector", "")})

    unresolved = sum(x["status"].startswith("BLOCKED") for x in claim_rows if x["source_document"] == "R16 table")
    review = sum(x["status"].startswith("REVIEW") for x in claim_rows if x["source_document"] == "R16 table")
    empirical = sum(1 for c in cells if is_measure(c))
    mapped = empirical - unresolved
    figure = load_json(run / "FIGURES" / "FIGURE_RECEIPT.json")
    figure3 = next((x for x in figure.get("figures", []) if x.get("figure") == "Figure 3"), {})
    table_status = "PASS_43_BLOCKS" if len(block_rows) == 43 else "BLOCKED_BLOCK_COUNT"
    hm_report = reports.get("HM", {})
    hm_ref = load_json(REFS / "R15" / "HM_REPORT.json")
    hm_rows = []
    for key in ("HM_CUMTUNE_GRID_DID", "HM_D28TUNE9_MINUS_HIST", "HM_D28TUNE_GRID_DID", "HM_PRIOR_BY_GRID_DID"):
        fresh_obj = hm_report.get("contrasts", {}).get(key, {})
        ref_obj = hm_ref.get("contrasts", {}).get(key, {})
        if not fresh_obj or not ref_obj: continue
        point_status, point_diff, _ = grade_full_precision(ref_obj.get("mean"), fresh_obj.get("mean"), "effect", "Estimate")
        fresh_task, ref_task = ci_value(fresh_obj, "task"), ci_value(ref_obj, "task")
        ci_status = interval(ref_task, fresh_task, "effect", same_draws=True) if fresh_task and ref_task else "REVIEW_MISSING_CI"
        hm_rows.append({"contrast_id": key, "reference_mean": ref_obj.get("mean"), "fresh_mean": fresh_obj.get("mean"),
                        "difference": float(fresh_obj["mean"]) - float(ref_obj["mean"]), "point_status": point_status,
                        "reference_task_ci": ref_task, "fresh_task_ci": fresh_task, "task_ci_status": ci_status,
                        "reference_hh_ci": ci_value(ref_obj, "hh"), "fresh_hh_ci": ci_value(fresh_obj, "hh"),
                        "inference_changed": bool(ref_task and fresh_task and signclass(*ref_task) != signclass(*fresh_task)),
                        "method_identity": "same report estimand, matched event population and frozen bootstrap design"})
    hm_review = {"status": "REVIEW_MATERIAL_HM_PRIOR_BY_GRID_INFERENCE" if any(x["inference_changed"] for x in hm_rows) else "PASS_NO_CI_CLASS_CHANGE",
                 "event_population_identity": hm_report.get("features", {}).get("population", {}),
                 "contrasts": hm_rows, "tuning_audit": hm_report.get("b1_tuning_audit", {}),
                 "interpretation": "Same-run RAW tuning is retained. Historical per-cell tune losses are not archived, so exact historical lambda-choice reconstruction is not possible; the old result/mapping and research design were not altered."}
    (run / "HM_NUMERICAL_REVIEW.json").write_text(json.dumps(hm_review, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    audit_rows = []
    for block, arms in hm_review["tuning_audit"].items():
        for arm, detail in arms.items():
            if not isinstance(detail, dict): continue
            audit_rows.append({"block": block, "arm": arm, "cells": detail.get("cells"), "fitted_cells": detail.get("fitted_cells"),
                               "fallback_cells": detail.get("fallback_cells"), "exact_best_tie_cells": detail.get("exact_best_tie_cells"),
                               "gap_min": detail.get("best_to_second_gap_min"), "gap_median": detail.get("best_to_second_gap_median"),
                               "gap_max": detail.get("best_to_second_gap_max"), "gap_le_1e-12": detail.get("best_to_second_gap_within_1e-12_cells"),
                               "gap_le_1e-8": detail.get("best_to_second_gap_within_1e-8_cells"),
                               "tie_break_rule": detail.get("tie_break_rule"),
                               "selection_counts": json.dumps(detail.get("selection_cell_counts", detail.get("selection_counts", {})), sort_keys=True)})
    if audit_rows:
        with (run / "HM_TUNING_AUDIT_V4.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(audit_rows[0])); w.writeheader(); w.writerows(audit_rows)
    status = "PASS_R16_V4" if table_status.startswith("PASS") and unresolved == 0 and review == 0 and figure3.get("panel_b_direct_contrasts") == 10 and prose_count == 0 and not hm_review["status"].startswith("REVIEW") else "PARTIAL_R16_V4_REVIEW"
    receipt = {"status": status, "policy_id": "R16_V4_AUTHOR_APPROVED_20261125", "policy_sha256": sha(candidate_root / "TOLERANCE_POLICY.json"),
               "run_id": load_json(run / "SUMMARY.json").get("run_id"), "table_blocks": len(block_rows),
               "table_target_cells": len(cells), "empirical_numeric_cells": empirical, "mapped_empirical_cells": mapped,
               "blocked_empirical_cells": unresolved, "review_empirical_cells": review,
               "static_context_cells": len(cells) - empirical, "numeric_prose_lines": prose_count,
               "figure3b_direct_contrasts": figure3.get("panel_b_direct_contrasts", 0),
               "figure_receipt_status": figure.get("status"), "legacy_r11_180_claims_not_used_as_r16_denominator": True,
               "source_policy": "R16 frozen manuscript/results are verification-only; fresh values are sourced from same-run outputs",
               "hm_numerical_review_status": hm_review["status"],
               "remaining_status": f"{unresolved} empirical table cells are blocked; {review} require V4 tolerance review; {prose_count} numeric prose lines lack exact selectors.",
               "table_block_status_sha256": sha(run / "REPORT" / "TABLE_BLOCK_STATUS_V4.csv"),
               "table_cell_trace_sha256": sha(run / "REPORT" / "TABLE_CELL_TRACE_V4.csv"),
               "claim_registry_sha256": sha(claims_dir / "CLAIM_REGISTRY_R16.csv")}
    (run / "R16_FINAL_ACCEPTANCE.json").write_text(json.dumps(receipt, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    blocker_lines = [
        f"R16 V4 trace: {len(block_rows)} blocks; {len(cells)} target cells; {empirical} empirical cells; {mapped} mapped; {unresolved} blocked; {review} tolerance reviews.",
        f"Numeric prose selectors: {prose_count} lines remain explicitly blocked where the frozen text has no exact same-run selector.",
        f"HM numerical review: {hm_review['status']}; see HM_NUMERICAL_REVIEW.json. Historical per-cell tuning losses are unavailable for exact old lambda-map reconstruction.",
        "Frozen manuscript files were used only as verifier targets; no manuscript file was changed.",
        "Formal-market authority labels and provenance restrictions remain in force; tolerance does not waive known identity, provenance, or design blockers."
    ]
    (run / "REMAINING_BLOCKERS.md").write_text("# R16 V4 remaining review items\n\n" + "\n".join("- " + x for x in blocker_lines) + "\n", encoding="utf-8")
    changelog = run / "ENGINEERING_CHANGELOG.md"
    previous = changelog.read_text(encoding="utf-8-sig") if changelog.is_file() else "# Engineering changelog\n"
    previous += "\n## V4 final acceptance\n- Applied the V4 exact identity, level/effect, near-zero, and CI inference rules.\n- Generated R16 cell tables, claim registry, HM tuning diagnostics, and direct Figure 3b contrasts from this run.\n- Preserved unmapped formulas and prose selectors as explicit review items.\n"
    changelog.write_text(previous, encoding="utf-8")
    return receipt


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--r15", required=True, type=Path)
    ap.add_argument("--candidate", type=Path, default=ROOT)
    args = ap.parse_args()
    print(json.dumps(build_v4_acceptance(args.run, args.r15, args.candidate), ensure_ascii=False, indent=2))

