from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import pandas as pd


NUM = re.compile(r"(?<![A-Za-z0-9])[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?%?(?![A-Za-z0-9])")
EMPIRICAL_CUES = re.compile(r"\b(nll|brier|ece|accuracy|events?|clusters?|users?|households?|estimate|gain|effect|improv(?:e|es|ed|ement)|worsen(?:s|ed|ing)?|declin(?:e|es|ed)|increase(?:s|d)?|reduc(?:e|es|ed|tion)|difference|outperform(?:s|ed)?|better|lower|higher|confidence interval|ci|significant|positive|negative|share|median|mean)\b", re.I)
DESIGN_CUES = re.compile(r"\b(half[- ]life|decay|lambda|grid|seed|tune|evaluation|training|train|test|pre[- ]specified|fixed|window|week|weeks|day|days|month|months|cumulative|lagged|current|time[- ]block|bootstrap|candidate|class order|six[- ]class)\b|λ|\\lambda|2\^", re.I)
EMPIRICAL_PERCENT_CONTEXT = re.compile(r"\b(forecast loss|nll|brier|gain|effect|loss|declin|improv|lower|higher|versus|\bvs\.?\b|share|lack|difference|reduc|increase|outperform|preference|accuracy)\b", re.I)
DESIGN_UNIT_CONTEXT = re.compile(r"\b(product[- ]group|fourth[- ]level|sku|product catalog|catalog ordering|mapped purchase line|tuning grid|lambda grid|confidence level)\b", re.I)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["record_type", "status"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def numeric_tokens(text: str) -> list[tuple[str, float, int, int, int]]:
    out = []
    normalized = str(text).replace("−", "-").replace("–", "-").replace("—", "-")
    for m in NUM.finditer(normalized):
        raw = m.group(0); body = raw.replace(",", "").rstrip("%")
        decimals = len(body.split(".", 1)[1]) if "." in body and "e" not in body.lower() else 0
        out.append((raw, float(body), decimals, m.start(), m.end()))
    return out


def parse_json_value(raw: str):
    text = str(raw or "").strip()
    if text.startswith("["):
        try: return [float(x) for x in json.loads(text)]
        except Exception: return None
    if text == "": return None
    vals = numeric_tokens(text)
    return vals[0][1] if len(vals) == 1 else None


def estimand_key(row: dict) -> str:
    item = row.get("item_id", "")
    selector = row.get("official_selector", "")
    if selector:
        return selector
    if "SUPPLEMENT:Table S6.1" in item: return "X5_CURRENT_MINUS_OLDER_INTERACTION"
    if "SUPPLEMENT:Table S6.2" in item: return "X5_CURRENT_MINUS_OLDER_BY_DEPTH"
    if "SUPPLEMENT:Table S9.1" in item or "SUPPLEMENT:Table S9.2" in item: return "HM_LAMBDA_BOUNDARY_COUNTS_AND_MASS"
    if "SUPPLEMENT:Table S9.4:P1:R1" in item: return "GROCERY_B1_GRID12_MINUS_GRID9"
    if "SUPPLEMENT:Table S9.4:P1:R2" in item or "SUPPLEMENT:Table S11.8:P2:R1" in item: return "HM_CUMTUNE_GRID_DID"
    if "SUPPLEMENT:Table S9.4:P1:R3" in item: return "REES46_B1_GRID12_MINUS_GRID9"
    if "SUPPLEMENT:Table S9.4:P1:R4" in item: return "X5_A_B1_GRID12_MINUS_GRID9_RAW"
    if "Table 4:P1:R4:C6" in item or "S11.7:P1:R5:C4" in item: return "X5_C_B1_R12_T180_MINUS_T30_GROUP_CI"
    if "SUPPLEMENT:Table S11.8:P2:R4" in item: return "HM_PRIOR_BY_GRID_DID"
    return item


def root_cause(row: dict, result: dict | None) -> tuple[str, str, str]:
    item = row.get("item_id", "")
    action = row.get("v5_action", "")
    current = (result or {}).get("status", "BLOCKED_NO_CURRENT_RESULT")
    if action == "FIX_OMIT_SELECTOR":
        return ("Corrected the full M6 selector to exact omit-1/5/10 header names. The same-run M6 aggregate check covered 33 cells including the 11 corrected selectors; the corrected current values are now compared under the unchanged policy.",
                "M6 header substring selection previously conflated Omit 1 and Omit 10; use exact full header key.",
                "PASS" if current.startswith("PASS") else "EXPLAINED_REVIEW")
    if action == "COMPUTE_MISSING_ARM":
        if "S5.2" in item:
            return ("Used the same-run fresh X5 frozen-engine B1_CURRENT_D28_T90_FIXED aggregate. The existing run receipt locks 1,189,643 provider-RAW evaluation events, a regenerated X5 map SHA matching history, the fixed 9-point tune map, six-class order, and the engine's exact 90-day decay and normalization code. No interpolation or T90 retune was used.",
                    "Previously unmapped T90 cells; actual same-run T90 arm existed in the locked model-metrics output.",
                    "PASS" if current.startswith("PASS") else "EXPLAINED_REVIEW")
        return ("Ran the missing 12-point B1 route from provider RAW with the original TUNE-only selection, existing nine-point grid retained, exact event-key/cluster/task/block/depth/outcome 1:1 alignment, and the fixed 2,000-draw seed 2026111002 paired cluster interval. Grocery remains diagnostic candidate; REES46 is RAW-to-results.",
                "Previously unmapped Grocery/REES46 grid12 arms; the V5 route and same-event paired comparison now produce a source-locked aggregate.",
                "PASS" if current.startswith("PASS") else "EXPLAINED_REVIEW")
    if "SUPPLEMENT:Table S6.1" in item or "SUPPLEMENT:Table S6.2" in item:
        if "R3:C5" in item:
            return ("The original X5 pair builder read B1_MATCH_OLD instead of the frozen historical B1_HIST_OLD arm. V5 now uses the same-run frozen-engine current/cumulative/older losses and requires each to align to R15 B1_HIST arrays within 1e-12. The 10+ point estimate and negative-CI class are retained; the 10,000-draw endpoint difference remains outside the approved Monte Carlo rank envelope.",
                    "Wrong matched-variant arm in the old pair builder; fixed source arm removes the point-estimate discrepancy, while the CI endpoint review remains.",
                    "PASS" if current.startswith("PASS") else "EXPLAINED_REVIEW")
        return ("The original X5 pair builder read B1_MATCH_CUM/OLD, not the frozen historical B1_HIST arms. V5 rebuilt the private pair file from same-run frozen-engine losses and checked the current/cumulative/older arrays against R15 B1_HIST arrays at 1e-12. Corrected S6.1 and 3-9 point/CI values now meet the approved policy.",
                "Wrong B1 matched-variant source arms in the prior event-pair builder; corrected in the V5 candidate and refreshed downstream analyses.",
                "PASS" if current.startswith("PASS") else "EXPLAINED_REVIEW")
    if "SUPPLEMENT:Table S9.1" in item or "SUPPLEMENT:Table S9.2" in item:
        return ("The same-run H&M tuning audit reports 565/1,034 fitted cells versus the historical 568/1,034, with the 0-2 band at 451 versus 454 and 53.7545% versus 54.1%. H&M CUMTUNE12 remains cumulative-prior tuning with D28 evaluation; D28TUNE9/12 are unchanged. Historical per-cell tuning losses are unavailable, so no historical map was fed back into the run.",
                "Three-cell lambda-boundary / fitted-count discrepancy is directly measured; missing historical per-cell tuning losses prevent exact reconstruction.",
                "EXPLAINED_REVIEW")
    if "SUPPLEMENT:Table S9.4:P1:R2" in item or "SUPPLEMENT:Table S11.8:P2:R1" in item:
        return ("The fresh contrast uses cumulative prior tuning and D28 evaluation under the unchanged 9/12 grids and tie/fallback rules. Historical per-cell tune losses are not available; the point and both household/group intervals differ beyond the frozen tolerance but remain positive.",
                "H&M CUMTUNE grid contrast; same estimand across its duplicate table cells, but historical tuning-cell identity cannot be replayed without archived per-cell losses.",
                "EXPLAINED_REVIEW")
    if "SUPPLEMENT:Table S11.8:P2:R4" in item:
        return ("The same-run H&M prior-by-grid estimate is -0.000294905943 with product-group CI [-0.000726560076,-0.000049758282], versus historical -0.000246164042 and [-0.000686595943,+0.000019251102]. The point difference exceeds the unchanged effect tolerance and the CI changes from crossing zero to wholly negative.",
                "Inference class changed for HM_PRIOR_BY_GRID_DID; preserve both results for author adjudication.",
                "REVIEW_SCIENCE")
    if "SUPPLEMENT:Table S9.4:P1:R4" in item:
        return ("The same-run X5 R_RAW 9/12-point B1 contrast uses the locked fresh R15 arms and paired event-level product-group bootstrap. The fresh effect is -0.000558180728 versus the displayed -0.000567 and its CI endpoints also exceed the small-effect tolerance; both intervals remain negative. Historical event-level tune/score arrays are unavailable for further reconciliation.",
                "Small-effect X5 grid contrast remains beyond the approved 1% effect tolerance despite a stable negative inference class.",
                "REVIEW_SCIENCE")
    if "Table 4:P1:R4:C6" in item or "S11.7:P1:R5:C4" in item:
        return ("These two cells repeat the same X5 R12 T180-minus-T30 product-group interval. Fresh and historical intervals are both wholly positive; maximum endpoint difference is about 1.30e-5 and exceeds the locked CI endpoint rule.",
                "Duplicate reporting of one estimand; small bootstrap interval endpoint difference with unchanged positive inference class.",
                "EXPLAINED_REVIEW")
    if current.startswith("PASS"):
        return ("The same-run source selector and formula are present and pass the frozen V4 tolerance/inference rules.",
                "No unresolved numeric difference after same-run selector and source verification.", "PASS")
    return ("The same-run artifact and selector are retained. The observed value remains outside the approved tolerance; no research design or tolerance was changed.",
            "Difference is measurable from a same-run source but does not have enough evidence for an automatic pass.",
            "REVIEW_SCIENCE" if "INFERENCE" in current or "SIGN" in current else "EXPLAINED_REVIEW")


def build_difference_adjudication(run: Path, candidate: Path) -> dict:
    queue_path = candidate / "references" / "r16_targets" / "V5_CELL_CLOSURE_QUEUE.csv"
    comparison_path = run / "RESULT_COMPARISON.csv"
    queue = list(csv.DictReader(queue_path.open(encoding="utf-8-sig", newline="")))
    comparisons = list(csv.DictReader(comparison_path.open(encoding="utf-8-sig", newline="")))
    by_id = {str(r.get("item_id")): r for r in comparisons if r.get("record_type") == "TABLE_CELL"}
    rows = []
    for item in queue:
        result = by_id.get(item["item_id"])
        current_status = result.get("status", "BLOCKED_NO_CURRENT_RESULT") if result else "BLOCKED_NO_CURRENT_RESULT"
        explanation, cause, default_decision = root_cause(item, result)
        if result is None or current_status.startswith("BLOCKED"):
            decision = "BLOCKED"
        elif current_status.startswith("PASS"):
            decision = "PASS"
        elif "REVIEW_CI_INFERENCE" in current_status:
            decision = "REVIEW_SCIENCE"
        elif item.get("v5_action") == "COMPUTE_MISSING_ARM" and current_status.startswith("REVIEW"):
            decision = "EXPLAINED_REVIEW"
        else:
            decision = default_decision if default_decision in {"EXPLAINED_REVIEW", "REVIEW_SCIENCE"} else "EXPLAINED_REVIEW"
        reference_text = str((result or {}).get("official_full_precision") or item.get("official_full_precision") or item.get("reference_display", ""))
        fresh_text = str((result or {}).get("fresh_value", ""))
        ref_vals = [x[1] for x in numeric_tokens(reference_text)]
        fresh_vals = parse_json_value(fresh_text)
        if isinstance(fresh_vals, list): fresh_nums = fresh_vals
        elif isinstance(fresh_vals, (int, float)): fresh_nums = [float(fresh_vals)]
        else: fresh_nums = [x[1] for x in numeric_tokens(fresh_text)]
        diffs = [abs(float(f) - float(r)) for r, f in zip(ref_vals, fresh_nums)] if len(ref_vals) == len(fresh_nums) else []
        absolute = max(diffs) if diffs else (float((result or {}).get("difference")) if (result or {}).get("difference") not in (None, "") else None)
        reference_anchor = max((abs(x) for x in ref_vals), default=None)
        relative = absolute / reference_anchor if absolute is not None and reference_anchor not in (None, 0) else None
        if len(ref_vals) >= 2 and len(fresh_nums) == len(ref_vals):
            ref_class = "crosses_zero" if min(ref_vals) <= 0 <= max(ref_vals) else "positive" if min(ref_vals) > 0 else "negative"
            fresh_class = "crosses_zero" if min(fresh_nums) <= 0 <= max(fresh_nums) else "positive" if min(fresh_nums) > 0 else "negative"
        elif len(ref_vals) == len(fresh_nums) == 1:
            ref_class = "positive" if ref_vals[0] > 0 else "negative" if ref_vals[0] < 0 else "zero"
            fresh_class = "positive" if fresh_nums[0] > 0 else "negative" if fresh_nums[0] < 0 else "zero"
        else:
            ref_class = fresh_class = "not_comparable"
        source_artifact = (result or {}).get("fresh_artifact", "")
        digest = (result or {}).get("fresh_source_sha256", "")
        source_file = run / source_artifact if source_artifact and not source_artifact.startswith("R15/") else \
                      run / "R15" / source_artifact[4:] if source_artifact.startswith("R15/") else None
        verified = bool(source_file and source_file.is_file() and digest and sha(source_file) == digest)
        rows.append({"item_id": item["item_id"], "category": item.get("v5_action", ""), "block_id": item.get("block_id", ""),
            "header": item.get("header", ""), "reference_display": item.get("reference_display", ""),
            "official_full_precision": (result or {}).get("official_full_precision", item.get("official_full_precision", "")),
            "fresh_value": fresh_text, "absolute_difference_max": absolute, "relative_difference_to_max_reference": relative,
            "reference_inference_class": ref_class, "fresh_inference_class": fresh_class,
            "inference_class_changed": ref_class not in ("not_comparable", fresh_class) and fresh_class != ref_class,
            "approved_tolerance": (result or {}).get("tolerance", item.get("tolerance", "")),
            "current_acceptance_status": current_status, "adjudication": decision,
            "source_selector": (result or {}).get("official_selector", item.get("official_selector", "")),
            "fresh_artifact": source_artifact, "source_sha256": digest, "source_sha_verified": verified,
            "estimand_key": estimand_key(item), "root_cause": cause, "evidence_and_effect": explanation,
            "recommendation": "Accept under unchanged policy" if decision == "PASS" else
                              "Author scientific review; preserve both values" if decision == "REVIEW_SCIENCE" else
                              "Retain documented review; no paper edit or tolerance change" if decision == "EXPLAINED_REVIEW" else
                              "Obtain missing authorized source or keep blocked"})
    out = run / "V5_CLOSURE" / "SAFE" / "DIFFERENCE_ADJUDICATION.csv"
    write_rows(out, rows)
    counts = {}
    for row in rows: counts[row["adjudication"]] = counts.get(row["adjudication"], 0) + 1
    if len(rows) != 38:
        raise RuntimeError("V5_DIFFERENCE_ADJUDICATION_DENOMINATOR:" + str(len(rows)))
    action_counts = {key: sum(r.get("category") == key for r in rows) for key in
                     ("FIX_OMIT_SELECTOR", "DIAGNOSE_WITH_UNCHANGED_POLICY", "COMPUTE_MISSING_ARM")}
    return {"status": "PASS_38_CELL_ADJUDICATION_COMPLETE" if counts.get("BLOCKED", 0) == 0 else "PARTIAL_38_CELL_ADJUDICATION",
            "cells": len(rows), "category_counts": action_counts, "decision_counts": counts,
            "independent_estimand_count": len({r["estimand_key"] for r in rows}),
            "sha256": sha(out), "path": out.relative_to(run).as_posix()}


def classify_atom(token: str, context: str) -> tuple[str, str]:
    body = token.replace(",", "").rstrip("%")
    try: value = float(body)
    except ValueError: value = None
    if value is not None and 1900 <= value <= 2035 and re.search(r"\([^)]{0,80}\b(?:19|20)\d{2}\b[^)]*\)|\b(?:19|20)\d{2}\b\s*[,)]", context):
        return "STATIC_CITATION_YEAR", "Bibliographic year token; not an empirical R16 outcome."
    if re.search(r"\b(table|figure|section|appendix|supplement)\s+[s]?[\d.]+", context, re.I):
        return "STATIC_SECTION_OR_ARTIFACT_REFERENCE", "Number is part of an internal table/figure/section citation."
    if token.endswith("%") and re.search(r"\b(?:95|90|99)%\s*(?:ci|confidence interval|confidence)\b|\b(?:ci|confidence interval|confidence)\s*(?:at\s*)?(?:95|90|99)%", context, re.I):
        return "STATIC_DESIGN_FORMULA_OR_TIME", "Percentage specifies a confidence level, not an estimated effect."
    if token.endswith("%") and EMPIRICAL_PERCENT_CONTEXT.search(context):
        return "EMPIRICAL_NUMERIC_ATOM", "Percentage is stated as an observed result or effect; it requires a same-run result selector."
    if DESIGN_UNIT_CONTEXT.search(context) and not EMPIRICAL_CUES.search(context):
        return "STATIC_DESIGN_FORMULA_OR_TIME", "Number specifies a fixed catalog, grouping, or unit design."
    if DESIGN_CUES.search(context) and not EMPIRICAL_CUES.search(context):
        return "STATIC_DESIGN_FORMULA_OR_TIME", "Number appears in a design/formula/time-window statement; linked to the same-run design/code source where available."
    if re.search(r"\b(equation|formula|half[- ]life|seed|lambda|grid|pre[- ]specified|time window|90[- ]day|28[- ]day)\b|λ|\\lambda|2\^", context, re.I):
        return "STATIC_DESIGN_FORMULA_OR_TIME", "Number appears in a fixed design, formula, or time-window statement."
    return "EMPIRICAL_NUMERIC_ATOM", "Numerical result or quantity requires an exact same-run selector; matching a number alone is insufficient."


def static_source(candidate: Path, doc: str, line_no: int, token: str, context: str, atom_class: str, doc_sha: str) -> dict:
    if atom_class in ("STATIC_CITATION_YEAR", "STATIC_SECTION_OR_ARTIFACT_REFERENCE"):
        return {"status": "PASS_STATIC_SOURCE_FORM", "source_artifact": "references/r16_targets/" + doc,
                "source_sha256": doc_sha, "selector": f"{doc}|L{line_no}|{atom_class}",
                "unit": "citation/design/reference", "formula": "exact source-line citation or internal manuscript reference; not an empirical result"}
    files = (candidate / "v10_engine" / "PROGRAMS" / "X5_H2" / "x5_science_engine_frozen.py",
             candidate / "r15_engine" / "models.py", candidate / "r15_engine" / "run_market.py",
             candidate / "TOLERANCE_POLICY.json", candidate / "v10_engine" / "TOOLS" / "v10_fresh_analysis.py")
    lower = context.lower()
    preferred = []
    if any(x in lower for x in ("half-life", "half life", "decay", "t90", "t30", "t180")):
        preferred = [files[0]]
    elif any(x in lower for x in ("grid", "lambda", "λ", "tune")):
        preferred = [files[1], files[2], files[4]]
    elif "seed" in lower or "bootstrap" in lower or "cluster" in lower:
        preferred = [files[2], files[4]]
    elif "tolerance" in lower or "0.1%" in context or "1%" in context:
        preferred = [files[3]]
    else:
        preferred = list(files)
    raw = token.replace(",", "")
    for path in preferred:
        if not path.is_file(): continue
        try: content = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError: continue
        numeric_key = raw.rstrip("%")
        if numeric_key in content or (numeric_key.startswith("0") and numeric_key[1:] in content):
            rel = path.relative_to(candidate).as_posix()
            return {"status": "PASS_STATIC_SOURCE_FORM", "source_artifact": rel, "source_sha256": sha(path),
                    "selector": f"{rel}|contains_fixed_design_token|{numeric_key}",
                    "unit": "design/formula/time", "formula": "fixed design/formula token found in candidate source; manuscript line hash retained separately"}
    return {"status": "REVIEW_STATIC_SOURCE", "source_artifact": "references/r16_targets/" + doc,
            "source_sha256": doc_sha, "selector": f"{doc}|L{line_no}|static_source_unresolved",
            "unit": "design/formula/time", "formula": "classified as non-empirical design wording, but no direct candidate source token was found"}


def market_for_text(text: str) -> str | None:
    t = text.lower()
    if "grocery" in t: return "GROCERY"
    if re.search(r"(?<![a-z0-9])(?:h\s*&\s*m|h\s+and\s+m|hm)(?![a-z0-9])", t): return "HM"
    if "rees46" in t: return "REES46"
    if "x5" in t: return "X5"
    return None


def normalize_numeric_token(raw: str) -> tuple[float, int]:
    body = raw.replace(",", "").rstrip("%")
    return float(body), (len(body.split(".", 1)[1]) if "." in body and "e" not in body.lower() else 0)


def map_empirical_atom(value: float, decimals: int, line_text: str, target_rows: list[dict], trace_map: dict, run: Path) -> dict | None:
    market = market_for_text(line_text)
    lower = line_text.lower()
    table_refs = set(x.lower().replace(" ", "") for x in re.findall(r"\b(?:table|figure)\s+s?\d+(?:\.\d+)?", lower))
    candidates = []
    for cell in target_rows:
        cell_market = market_for_text(str(cell.get("row_label", ""))) or "ALL"
        if market and cell_market not in (market, "ALL"):
            continue
        refs = [x for x in numeric_tokens(cell.get("historical_display_text", ""))]
        if not any(abs(v - value) <= 0.5 * (10 ** -decimals) + 1e-12 for _, v, d, _, _ in refs):
            continue
        tr = trace_map.get(cell.get("cell_id"), {})
        if not tr or str(tr.get("fresh_status", "")).startswith("BLOCKED") or str(tr.get("fresh_status", "")).startswith("STATIC"):
            continue
        cell_block = str(cell.get("block_id", "")).lower().replace(" ", "")
        if table_refs and not any(ref in cell_block for ref in table_refs):
            continue
        if "nll" in lower and "nll" not in str(cell.get("header", "")).lower(): continue
        if "brier" in lower and "brier" not in str(cell.get("header", "")).lower(): continue
        if "brier" not in lower and "nll" not in lower:
            metric_words = [w for w in ("ci", "gain", "lambda", "events", "accuracy", "correlation", "share", "estimate") if w in lower]
            if metric_words and not any(w in str(cell.get("header", "")).lower() for w in metric_words):
                continue
        artifact = str(tr.get("source_artifact", "")); digest = str(tr.get("source_sha256", ""))
        path = run / artifact if artifact and not artifact.startswith("R15/") else \
               run / "R15" / artifact[4:] if artifact.startswith("R15/") else None
        if not path or not path.is_file() or not digest or sha(path) != digest:
            continue
        candidates.append((cell, tr))
    if len(candidates) != 1:
        return None
    cell, tr = candidates[0]
    return {"cell_id": cell.get("cell_id"), "fresh_status": tr.get("fresh_status"),
            "source_artifact": tr.get("source_artifact"), "source_sha256": tr.get("source_sha256"),
            "selector": tr.get("official_selector", ""), "formula": tr.get("formula_or_reason", ""),
            "unit": cell.get("header", "")}


def build_narrative_trace(run: Path, candidate: Path) -> dict:
    target = candidate / "references" / "r16_targets"
    target_rows = list(csv.DictReader((target / "TABLE_CELL_TARGETS.csv").open(encoding="utf-8-sig", newline="")))
    trace_rows = list(csv.DictReader((run / "REPORT" / "TABLE_CELL_TRACE_V4.csv").open(encoding="utf-8-sig", newline="")))
    trace_map = {r["cell_id"]: r for r in trace_rows}
    line_rows = []; atom_rows = []
    docs = ("R16_MAIN_FINAL_REFERENCE.md", "R16_SUPPLEMENT_FINAL_REFERENCE.md")
    for doc in docs:
        source = target / doc; doc_sha = sha(source); section = ""
        for line_no, line in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#"):
                section = stripped.lstrip("# ").strip()
                continue
            if not stripped or "|" in stripped or stripped.startswith("```"):
                continue
            atoms = numeric_tokens(stripped)
            if not atoms:
                continue
            line_id = f"{doc}:L{line_no}"
            atom_types = []
            for i, (raw, value, decimals, start, end) in enumerate(atoms, 1):
                context = stripped[max(0, start - 64):min(len(stripped), end + 64)]
                kind, reason = classify_atom(raw, context)
                empirical = kind == "EMPIRICAL_NUMERIC_ATOM"
                linked = map_empirical_atom(value, decimals, stripped, target_rows, trace_map, run) if empirical else None
                if empirical:
                    atom_status = "REVIEW_NARRATIVE_SELECTOR"
                    if linked:
                        source_status = str(linked["fresh_status"])
                        atom_status = "PASS_EMPIRICAL_ATOM_SELECTOR" if source_status.startswith("PASS") else "REVIEW_EMPIRICAL_SOURCE_STATUS"
                    source = linked or {}
                else:
                    source = static_source(candidate, doc, line_no, raw, context, kind, doc_sha)
                    atom_status = source["status"]
                atom_types.append(kind)
                atom_rows.append({"line_id": line_id, "atom_id": f"{line_id}#A{i}", "source_document": doc,
                    "source_line": line_no, "section": section, "source_line_sha256": hashlib.sha256(stripped.encode("utf-8")).hexdigest(),
                    "atom_index": i, "token": raw, "numeric_value": value, "display_decimals": decimals,
                    "context": context, "atom_class": kind, "status": atom_status,
                    "source_artifact": source.get("source_artifact", ""), "source_sha256": source.get("source_sha256", ""),
                    "selector": source.get("selector", ""), "unit": source.get("unit", ""),
                    "formula_or_reason": source.get("formula", reason),
                    "historical_reference_role": "verifier_only"})
            unique_types = set(atom_types)
            classification = ("MIXED_ATOMIC_CLAIMS" if len(unique_types) > 1 else
                              "EMPIRICAL_CLAIMS" if "EMPIRICAL_NUMERIC_ATOM" in unique_types else
                              "FIXED_DESIGN_FORMULA_TIME_OR_CITATION")
            line_atoms = [r for r in atom_rows if r["line_id"] == line_id]
            line_status = ("PASS_ALL_ATOMS_LINKED" if line_atoms and all(r["status"].startswith("PASS") for r in line_atoms)
                           else "REVIEW_AT_LEAST_ONE_UNLINKED_OR_REVIEW_ATOM")
            line_rows.append({"line_id": line_id, "source_document": doc, "source_line": line_no,
                "section": section, "source_line_sha256": hashlib.sha256(stripped.encode("utf-8")).hexdigest(),
                "document_sha256": doc_sha, "claim_text": stripped, "numeric_atom_count": len(atoms),
                "classification": classification, "atom_classes": json.dumps(atom_types, ensure_ascii=False),
                "status": line_status,
                "verified_empirical_atoms": sum(r["status"] == "PASS_EMPIRICAL_ATOM_SELECTOR" for r in line_atoms),
                "review_empirical_atoms": sum(r["status"] in ("REVIEW_NARRATIVE_SELECTOR", "REVIEW_EMPIRICAL_SOURCE_STATUS") for r in line_atoms),
                "source_selectors": json.dumps([r["selector"] for r in line_atoms if r["selector"]], ensure_ascii=False)})
    if len(line_rows) != 212:
        raise RuntimeError("V5_NARRATIVE_LINE_DENOMINATOR:" + str(len(line_rows)))
    base = run / "V5_CLOSURE" / "SAFE"
    write_rows(base / "NARRATIVE_CLAIM_TRACE.csv", line_rows)
    write_rows(base / "NARRATIVE_ATOM_TRACE.csv", atom_rows)
    counts = {}
    for row in line_rows: counts[row["classification"]] = counts.get(row["classification"], 0) + 1
    atom_counts = {}
    for row in atom_rows: atom_counts[row["status"]] = atom_counts.get(row["status"], 0) + 1
    atom_reviews = sum(r["status"] in ("REVIEW_NARRATIVE_SELECTOR", "REVIEW_EMPIRICAL_SOURCE_STATUS") for r in atom_rows)
    static_reviews = sum(r["status"] == "REVIEW_STATIC_SOURCE" for r in atom_rows)
    return {"status": "PASS_TRACE_212_LINES_WITH_ATOM_DENOMINATOR" if len(line_rows) == 212 and atom_reviews == 0 and static_reviews == 0 else "PARTIAL_TRACE_212_LINES_WITH_ATOM_REVIEWS",
        "lines": len(line_rows), "atoms": len(atom_rows), "line_classification_counts": counts,
        "atom_status_counts": atom_counts, "unlinked_empirical_atoms": atom_reviews,
        "unresolved_static_source_atoms": static_reviews,
        "line_file_sha256": sha(base / "NARRATIVE_CLAIM_TRACE.csv"),
        "atom_file_sha256": sha(base / "NARRATIVE_ATOM_TRACE.csv")}


def build_v5_audit(run: Path, candidate: Path) -> dict:
    run = run.resolve(); candidate = candidate.resolve()
    difference = build_difference_adjudication(run, candidate)
    narrative = build_narrative_trace(run, candidate)
    out_dir = run / "V5_CLOSURE" / "SAFE"
    artifact_names = ("DIFFERENCE_ADJUDICATION.csv", "NARRATIVE_CLAIM_TRACE.csv", "NARRATIVE_ATOM_TRACE.csv")
    files = {name: {"path": "V5_CLOSURE/SAFE/" + name, "sha256": sha(out_dir / name), "bytes": (out_dir / name).stat().st_size}
             for name in artifact_names}
    decisions = difference.get("decision_counts", {})
    review_atoms = narrative.get("atom_status_counts", {}).get("REVIEW_NARRATIVE_SELECTOR", 0) + narrative.get("atom_status_counts", {}).get("REVIEW_EMPIRICAL_SOURCE_STATUS", 0)
    unresolved_static = narrative.get("unresolved_static_source_atoms", 0)
    receipt = {"status": "PARTIAL_V5_FINAL_AUDIT" if difference["status"].startswith("PARTIAL") or decisions.get("REVIEW_SCIENCE", 0) or decisions.get("EXPLAINED_REVIEW", 0) or review_atoms or unresolved_static else "PASS_V5_FINAL_AUDIT",
        "difference_adjudication": difference, "narrative_trace": narrative,
        "narrative_unresolved_atoms": {"empirical_selector_review": review_atoms, "static_source_review": unresolved_static},
        "tolerance_policy_sha256": sha(candidate / "TOLERANCE_POLICY.json"),
        "source_comparison_sha256": sha(run / "RESULT_COMPARISON.csv"),
        "table_trace_sha256": sha(run / "REPORT" / "TABLE_CELL_TRACE_V4.csv"),
        "artifacts": files, "paper_modified": False, "tolerance_modified": False}
    path = out_dir / "V5_FINAL_AUDIT_RECEIPT.json"
    path.write_text(json.dumps(receipt, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    remaining = []
    rows = list(csv.DictReader((out_dir / "DIFFERENCE_ADJUDICATION.csv").open(encoding="utf-8-sig", newline="")))
    for row in rows:
        if row["adjudication"] in {"EXPLAINED_REVIEW", "REVIEW_SCIENCE", "BLOCKED"}:
            remaining.append(f"{row['item_id']}: {row['adjudication']} — {row['evidence_and_effect']}")
    n_atoms_review = narrative["atom_status_counts"].get("REVIEW_NARRATIVE_SELECTOR", 0) + narrative["atom_status_counts"].get("REVIEW_EMPIRICAL_SOURCE_STATUS", 0)
    blockers = ["# V5 remaining scientific and evidence reviews", "",
        f"- 38 targeted cells classified: {difference['decision_counts']}; no tolerance or paper edits were made.",
        f"- Narrative denominator remains 212 numeric prose lines with {narrative['atoms']} separate numeric atoms; {n_atoms_review} empirical atoms still require exact prose selector review and {unresolved_static} fixed-design atoms lack a direct candidate-source token.",
        "- Grocery 12-point values remain diagnostic candidate results, not independent formal-market authority.",
        "- The X5 T90 source aggregate is from the same-run frozen engine output; per-event T90 probability vectors were not persisted, so normalization was verified against the exact frozen scorer code rather than an independently replayed vector file.",
        ""]
    blockers.extend(f"- {x}" for x in remaining)
    (run / "REMAINING_BLOCKERS.md").write_text("\n".join(blockers), encoding="utf-8")
    changelog = run / "ENGINEERING_CHANGELOG.md"
    changelog_text = changelog.read_text(encoding="utf-8") if changelog.is_file() else ""
    if "## V5 closure" not in changelog_text:
        with changelog.open("a", encoding="utf-8") as f:
            f.write("\n## V5 closure\n\n"
            "- Corrected X5 pair-loss construction to use same-run frozen B1_HIST cumulative/current/older losses, with event-level alignment checks against R15.\n"
            "- Added T90 aggregate verification from the locked same-run frozen X5 output, and actual Grocery/REES46 twelve-point RAW routes with event-paired bootstrap receipts.\n"
            "- Added 38-cell unchanged-policy adjudication and 212-line prose claim trace split into numeric atoms.\n"
            "- Reused the 74 fit checkpoint; no full refit, manuscript edit, tolerance change, or public data release occurred in this closure pass.\n")
    return receipt

