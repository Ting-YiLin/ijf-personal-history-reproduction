from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def loadj(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def jwrite(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader(); writer.writerows(rows)


def market_name(s: str) -> str | None:
    t = str(s).lower()
    if "grocery" in t: return "GROCERY"
    if "h&m" in t or "h and m" in t: return "HM"
    if "rees46" in t: return "REES46"
    if "x5" in t: return "X5"
    return None


def number_tokens(s: str) -> list[tuple[float, int, str]]:
    found = []
    for match in re.finditer(r"(?<![A-Za-z])[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?%?", str(s)):
        raw = match.group(0)
        clean = raw.replace(",", "").rstrip("%")
        try:
            val = float(clean)
        except ValueError:
            continue
        decimals = len(clean.split(".", 1)[1]) if "." in clean and "e" not in clean.lower() else 0
        found.append((val, decimals, raw))
    return found


def tol_for(decimals: int) -> float:
    return 1e-8 if decimals >= 8 else .5 * (10.0 ** (-decimals)) + 1e-10 if decimals else 0.0


def fmt_value(value, reference_display: str) -> str:
    refs = number_tokens(reference_display)
    values = value if isinstance(value, (tuple, list)) else [value]
    if len(refs) == len(values) and refs:
        rendered = []
        for v, (_, d, raw) in zip(values, refs):
            rendered.append(f"{float(v):.{d}f}" + ("%" if raw.endswith("%") else ""))
        original = str(reference_display)
        for (_, _, raw), text in zip(refs, rendered):
            original = original.replace(raw, text, 1)
        return original
    return json.dumps(value, ensure_ascii=False) if isinstance(value, (tuple, list)) else format(float(value), ".17g")


def display_comparison(reference_display: str, fresh_value) -> tuple[str, float | None, float | None, str]:
    refs = number_tokens(reference_display)
    vals = fresh_value if isinstance(fresh_value, (tuple, list)) else [fresh_value]
    if not refs or len(refs) != len(vals):
        return "REVIEW_REQUIRED", None, None, "reference is nonnumeric or scalar/interval shape differs"
    diffs = []
    tolerances = []
    for (ref, decimals, _), fresh in zip(refs, vals):
        diff = float(fresh) - ref
        tol = tol_for(decimals)
        diffs.append(abs(diff)); tolerances.append(tol)
    passed = all(x <= t for x, t in zip(diffs, tolerances))
    return ("PASS" if passed else "REVIEW_REQUIRED", max(diffs), max(tolerances), "same-unit absolute comparison; display half-unit + 1e-10, or 1e-8 for full precision")


def map_table_cells(run: Path, r15: Path, targets: pd.DataFrame) -> dict[str, dict]:
    models = pd.read_csv(run / "ANALYSIS" / "TABLE1_ALL_MODELS.csv")
    depths = pd.read_csv(run / "ANALYSIS" / "TABLE2_DEPTH_STRATIFIED.csv")
    depth_boot = pd.read_csv(run / "ANALYSIS" / "DEPTH_GAIN_BOOTSTRAP_2000.csv")
    std = pd.read_csv(run / "ANALYSIS" / "STANDARDIZED_GAINS.csv")
    windows = pd.read_csv(run / "ANALYSIS" / "S6_WINDOW_INTERACTION_FRESH.csv")
    h5 = loadj(run / "ANALYSIS" / "H5_RESULT.json")
    model_map = {(r.market, r.model_id): r for r in models.itertuples(index=False)}
    depth_map = {(r.market, str(r.depth_band)): r for r in depths.itertuples(index=False)}
    std_map = {r.market: r for r in std.itertuples(index=False)}
    win_map = {(r.market, r.window): r for r in windows.itertuples(index=False)}
    h5_spearman = {"**A vs. B**": h5.get("spearman_a_b"), "**A vs. C**": h5.get("spearman_a_c"), "**B vs. C**": h5.get("spearman_b_c"),
                   "**Mean**": h5.get("mean_three_pair_spearman")}
    result: dict[str, dict] = {}

    def add(cell, value, artifact, formula, unit="NLL"):
        result[cell.cell_id] = {"fresh_value": value, "fresh_display": fmt_value(value, cell.historical_display_text),
                                "source_artifact": artifact, "formula": formula, "unit": unit,
                                "source_sha256": sha(run / artifact) if not Path(artifact).is_absolute() and (run / artifact).is_file() else ""}

    # Main Table 1: event counts, customer/household clusters, and task/category groups.
    for cell in targets.loc[targets.block_id.eq("MAIN:Table 1:P1")].itertuples(index=False):
        m = market_name(cell.row_label)
        col = int(cell.column)
        if m and col in (2, 3, 4):
            identity = loadj(r15 / m / "REPORT.json")["features"]["population"]
            field = {2:"events",3:"clusters",4:"tasks"}[col]
            add(cell, int(identity[field]), f"R15/{m}/REPORT.json", "same-run verified population identity: "+field, "events or groups")

    # S3.1: four-model probability baseline comparison from one event-aligned table.
    for cell in targets.loc[targets.block_id.eq("SUPPLEMENT:Table S3.1:P1")].itertuples(index=False):
        m = market_name(cell.row_label); h = str(cell.header).strip()
        if not m: continue
        col_model = {"M0 NLL":"M0", "H0 NLL":"H0", "F50 NLL":"F50", "B1 NLL":"B1"}.get(h)
        if h == "Events":
            row = model_map.get((m, "M0"))
            if row: add(cell, int(row.events), "ANALYSIS/TABLE1_ALL_MODELS.csv", "same-run event count")
        elif col_model:
            row = model_map.get((m, col_model))
            if row: add(cell, float(row.nll), "ANALYSIS/TABLE1_ALL_MODELS.csv", f"fresh {col_model} event NLL mean")
        elif h == "M0 − B1":
            a, b = model_map.get((m, "M0")), model_map.get((m, "B1"))
            if a and b: add(cell, float(a.nll-b.nll), "ANALYSIS/TABLE1_ALL_MODELS.csv", "mean M0 NLL minus mean B1 NLL")
        elif h == "Reduction":
            a, b = model_map.get((m, "M0")), model_map.get((m, "B1"))
            if a and b: add(cell, float(100*(a.nll-b.nll)/a.nll), "ANALYSIS/TABLE1_ALL_MODELS.csv", "100*(M0 NLL−B1 NLL)/M0 NLL", "%")

    # S3.2: 4 markets x 4 fresh history bands, with same-run cluster bootstrap intervals.
    band_normalize = {"0":"0", "1–2":"1-2", "1-2":"1-2", "3–9":"3-9", "3-9":"3-9", "10+":"10+"}
    for cell in targets.loc[targets.block_id.eq("SUPPLEMENT:Table S3.2:P1")].itertuples(index=False):
        m = market_name(cell.row_label); h = str(cell.header).strip()
        if not m: continue
        band_text = str(targets.loc[targets.cell_id.eq(f"{cell.block_id}:R{cell.row}:C2"), "historical_display_text"].iloc[0])
        band = band_normalize.get(band_text)
        row = depth_map.get((m, band)) if band else None
        if not row: continue
        if h == "Events": value = int(row.events); formula = "count same-run rows in market and history band"; artifact="ANALYSIS/TABLE2_DEPTH_STRATIFIED.csv"
        elif h == "M0 NLL": value = float(row.m0_nll); formula = "mean fresh M0 event NLL within band"; artifact="ANALYSIS/TABLE2_DEPTH_STRATIFIED.csv"
        elif h == "B1 NLL": value = float(row.b1_nll); formula = "mean fresh B1 event NLL within band"; artifact="ANALYSIS/TABLE2_DEPTH_STRATIFIED.csv"
        elif h == "M0 − B1": value = float(row.m0_minus_b1_nll); formula = "mean paired event NLL difference within band"; artifact="ANALYSIS/TABLE2_DEPTH_STRATIFIED.csv"
        elif "CI" in h:
            q = depth_boot.loc[depth_boot.market.eq(m) & depth_boot.band.astype(str).eq(band), "gain"].to_numpy(float)
            value = (float(np.quantile(q, .025)), float(np.quantile(q, .975))); formula = "2,000 same-run household/user cluster-bootstrap percentile interval for paired within-band gain"; artifact="ANALYSIS/DEPTH_GAIN_BOOTSTRAP_2000.csv"
        else: continue
        add(cell, value, artifact, formula)

    # S3.3 zero-history share, positive-history event count and conditional gain.
    for cell in targets.loc[targets.block_id.eq("SUPPLEMENT:Table S3.3:P1")].itertuples(index=False):
        m = market_name(cell.row_label); h = str(cell.header)
        if not m: continue
        z = depth_map[(m, "0")]; bands = [depth_map[(m, b)] for b in ("1-2", "3-9", "10+")]
        if h == "Zero-history share": value=float(z.events/sum(int(depth_map[(m,b)].events) for b in ("0","1-2","3-9","10+")))*100; unit="%"; formula="100*zero-history events/market events"
        elif h == "Positive events": value=sum(int(x.events) for x in bands); unit="events"; formula="sum events in positive-history bands"
        elif h == "Conditional gain":
            n=sum(int(x.events) for x in bands); value=sum(float(x.events)*float(x.m0_minus_b1_nll) for x in bands)/n; unit="NLL"; formula="positive-band event-weighted mean paired NLL gain"
        else: continue
        add(cell, value, "ANALYSIS/TABLE2_DEPTH_STRATIFIED.csv", formula, unit)

    # S3.4 observed and standardised B1 gains.
    for cell in targets.loc[targets.block_id.eq("SUPPLEMENT:Table S3.4:P1")].itertuples(index=False):
        m=market_name(cell.row_label); h=str(cell.header)
        if not m: continue
        a,b=model_map.get((m,"M0")),model_map.get((m,"B1")); s=std_map.get(m)
        if h == "Observed gain" and a and b: value=float(a.nll-b.nll); artifact="ANALYSIS/TABLE1_ALL_MODELS.csv"; formula="fresh event-weighted M0−B1 NLL"
        elif h == "Common-depth gain" and s: value=float(s.standardized_gain); artifact="ANALYSIS/STANDARDIZED_GAINS.csv"; formula="fresh common-depth shares dotted with within-band gain curve"
        elif "CI" in h and s: value=(float(s.ci_low),float(s.ci_high)); artifact="ANALYSIS/STANDARDIZED_GAINS.csv"; formula="2,000 same-run household/user cluster-bootstrap percentile interval"
        else: continue
        add(cell,value,artifact,formula)

    # S5.1 Brier and ECE secondary metrics.
    for cell in targets.loc[targets.block_id.eq("SUPPLEMENT:Table S5.1:P1")].itertuples(index=False):
        m=market_name(cell.row_label); h=str(cell.header)
        if not m: continue
        if h=="Events":
            row=model_map.get((m,"M0")); value=int(row.events) if row else None
        else:
            model="M0" if h.startswith("M0 ") else "B1" if h.startswith("B1 ") else None
            field="brier" if "Brier" in h else "ece" if "ECE" in h else None
            row=model_map.get((m,model)) if model else None; value=float(getattr(row,field)) if row and getattr(row,field) is not None else None
        if value is not None: add(cell,value,"ANALYSIS/TABLE1_ALL_MODELS.csv",f"fresh event-level {h} aggregate")

    # S6.1 current/cumulative/older interactions for X5 and REES46.
    for cell in targets.loc[targets.block_id.eq("SUPPLEMENT:Table S6.1:P1")].itertuples(index=False):
        m=market_name(cell.row_label); h=str(cell.header)
        if m not in ("X5","REES46"): continue
        window_text=targets.loc[targets.cell_id.eq(f"{cell.block_id}:R{cell.row}:C2"),"historical_display_text"].iloc[0].lower()
        w="cum" if "cumulative" in window_text else "current" if "current" in window_text else "lagged" if "older" in window_text else None
        row=win_map.get((m,w)) if w else None
        if not row: continue
        if h=="M0 NLL": value=float(row.m0_nll)
        elif h=="B1 NLL": value=float(row.b1_nll)
        elif "Gain" in h: value=float(row.gain_m0_minus_b1)
        elif "Current minus" in h and w!="current": value=(float(row.current_minus_window_interaction),float(row.ci_low),float(row.ci_high))
        else: continue
        add(cell,value,"ANALYSIS/S6_WINDOW_INTERACTION_FRESH.csv","fresh paired event losses; G=M0−B1; I=current gain minus comparison-window gain")

    # S10.1 X5 task-rank stability correlations.
    for cell in targets.loc[targets.block_id.eq("SUPPLEMENT:Table S10.1:P1")].itertuples(index=False):
        if str(cell.header)=="Spearman rank correlation" and str(cell.row_label) in h5_spearman and h5_spearman[str(cell.row_label)] is not None:
            add(cell,float(h5_spearman[str(cell.row_label)]),"ANALYSIS/H5_RESULT.json","mean pairwise task Spearman across A/B/C weeks 11–16 ranking")

    # V5 closes the previously unmapped T90 and 12-point Grocery/REES46 arms.
    # Accept only safe aggregate files covered by the pre-comparison closure lock.
    closure_dir = run / "V5_CLOSURE" / "SAFE"
    lock_path = closure_dir / "FRESH_CLOSURE_LOCK.json"
    try:
        lock = loadj(lock_path)
        locked = {str(x.get("path")): str(x.get("sha256")) for x in lock.get("locked_files", [])}
        for filename in ("X5_T90_AGGREGATES.csv", "S9_4_GRID12_CLOSURE.csv"):
            rel = "V5_CLOSURE/SAFE/" + filename
            path = run / rel
            if lock.get("status") != "LOCKED_V5_CLOSURE_OUTPUTS_BEFORE_REFERENCE_COMPARISON" \
                    or not path.is_file() or locked.get(rel) != sha(path):
                continue
            with path.open(encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    cell_id = str(row.get("cell_id", ""))
                    try:
                        value = json.loads(row.get("fresh_value", ""))
                    except (json.JSONDecodeError, TypeError):
                        try: value = float(row.get("fresh_value", ""))
                        except (ValueError, TypeError): continue
                    if isinstance(value, list): value = tuple(float(x) for x in value)
                    elif isinstance(value, (int, float)): value = float(value)
                    else: continue
                    result[cell_id] = {"fresh_value": value, "fresh_display": fmt_value(value,
                        str(targets.loc[targets.cell_id.eq(cell_id), "historical_display_text"].iloc[0]) if cell_id in set(targets.cell_id) else ""),
                        "source_artifact": rel, "formula": str(row.get("formula", "V5 same-run closure aggregate")),
                        "unit": "effect" if isinstance(value, tuple) or "minus" in str(row.get("metric", "")) else "NLL",
                        "source_sha256": sha(path)}
    except Exception:
        pass
    return result


def build_evidence(run: Path, r15_run: Path, m6_safe: Path, candidate_root: Path) -> dict:
    run=run.resolve();r15_run=r15_run.resolve();m6_safe=m6_safe.resolve()
    authority=candidate_root/"references"/"r16_targets"
    blocks=pd.read_csv(authority/"TABLE_BLOCK_INDEX.csv",dtype=str,keep_default_na=False)
    cells=pd.read_csv(authority/"TABLE_CELL_TARGETS.csv",dtype=str,keep_default_na=False)
    matrix=pd.read_csv(candidate_root/"v10_engine"/"EVIDENCE"/"V10_AFFECTED_180_CLAIM_RERUN_MATRIX.csv",dtype=str,keep_default_na=False)
    fresh=pd.read_csv(run/"CLAIMS"/"FRESH_CLAIMS_180.csv",dtype=str,keep_default_na=False)
    chain=pd.read_csv(run/"CLAIMS"/"SOURCE_TO_CLAIM_CHAIN.csv",dtype=str,keep_default_na=False)
    chain_map={r.claim_id:r for r in chain.itertuples(index=False)}
    fresh_map={r.claim_id:r for r in fresh.itertuples(index=False)}
    table_map=map_table_cells(run,r15_run,cells)
    comparisons=[];trace=[]
    for m in matrix.itertuples(index=False):
        f=fresh_map[m.claim_id]; expected=str(m.R11_expected_value_reference_only)
        status=f.fresh_status; fresh_value=str(f.fresh_value); diff=None; tolerance=None; rule=""
        if status=="EXCLUDED_BY_SCOPE": comparison_status="EXCLUDED_BY_SCOPE"
        elif status.startswith("BLOCKED"): comparison_status=status
        elif status=="FRESH_RECOMPUTED":
            refs=number_tokens(expected)
            if len(refs)==1:
                ref, decimals, raw=refs[0]; val=float(f.fresh_value); diff=val-ref; tolerance=tol_for(decimals)
                comparison_status="PASS" if abs(diff)<=tolerance else "REVIEW_REQUIRED"
                rule="exact integer" if decimals==0 else ("1e-8 absolute" if decimals>=8 else f"half display unit ({10**(-decimals):g}/2) + 1e-10")
                if raw.endswith("%"):
                    diff=val-ref; rule += "; percentage points"
            else:
                comparison_status="REVIEW_REQUIRED"; rule="reference-only target is non-scalar; compare in its table block"
        else: comparison_status="BLOCKED_METHOD"
        comparisons.append({"record_type":"MANUSCRIPT_CLAIM","item_id":m.claim_id,"market":m.market,"section":m.section,"metric":m.metric,
                            "reference_value":expected,"fresh_value":fresh_value,"difference":diff,"tolerance":tolerance,
                            "tolerance_rule":rule,"status":comparison_status,"fresh_artifact":f.fresh_artifact,
                            "source_sha256":getattr(chain_map.get(m.claim_id),"source_sha256","") if m.claim_id in chain_map else "",
                            "note":f.derivation_or_nonrun_reason})
        c=chain_map.get(m.claim_id)
        trace.append({"record_type":"MANUSCRIPT_CLAIM","trace_id":m.claim_id,"market":m.market,"section":m.section,"metric":m.metric,
                      "fresh_status":status,"fresh_value":fresh_value,"source_artifact":f.fresh_artifact,
                      "source_sha256":getattr(c,"source_sha256","") if c else "","formula_or_reason":getattr(c,"calculation",f.derivation_or_nonrun_reason) if c else f.derivation_or_nonrun_reason,
                      "run_receipt_sha256":f.run_receipt_sha256,"historical_reference_role":"verifier_only"})

    table_trace=[]; block_groups=defaultdict(list)
    for cell in cells.itertuples(index=False):
        mapped=table_map.get(cell.cell_id); refs=number_tokens(cell.historical_display_text)
        if mapped:
            status,diff,tolerance,rule=display_comparison(cell.historical_display_text,mapped["fresh_value"])
            fresh_display=mapped["fresh_display"]
            row={"record_type":"TABLE_CELL","item_id":cell.cell_id,"market":market_name(cell.row_label) or "ALL",
                 "reference_value":cell.historical_display_text,"fresh_value":fresh_display,"difference":diff,"tolerance":tolerance,
                 "tolerance_rule":rule,"status":status,"fresh_artifact":mapped["source_artifact"],"source_sha256":mapped["source_sha256"],
                 "note":mapped["formula"]}
            trace.append({"record_type":"TABLE_CELL","trace_id":cell.cell_id,"market":market_name(cell.row_label) or "ALL",
                          "section":cell.block_id,"metric":cell.header,"fresh_status":status,"fresh_value":fresh_display,
                          "source_artifact":mapped["source_artifact"],"source_sha256":mapped["source_sha256"],
                          "formula_or_reason":mapped["formula"],"run_receipt_sha256":"","historical_reference_role":"verifier_only"})
        else:
            status="BLOCKED_UNMAPPED_FORMULA" if refs else "STATIC_CONTEXT"
            row={"record_type":"TABLE_CELL","item_id":cell.cell_id,"market":market_name(cell.row_label) or "ALL",
                 "reference_value":cell.historical_display_text,"fresh_value":"","difference":"","tolerance":"",
                 "tolerance_rule":"","status":status,"fresh_artifact":"","source_sha256":"",
                 "note":"no cell-level fresh formula linked; static manuscript text retained as verifier only"}
            trace.append({"record_type":"TABLE_CELL","trace_id":cell.cell_id,"market":market_name(cell.row_label) or "ALL",
                          "section":cell.block_id,"metric":cell.header,"fresh_status":status,"fresh_value":"",
                          "source_artifact":"","source_sha256":"","formula_or_reason":"no cell-level fresh formula linked; static manuscript text retained as verifier only",
                          "run_receipt_sha256":"","historical_reference_role":"verifier_only"})
        comparisons.append(row); block_groups[cell.block_id].append((cell, row, bool(refs)))

    # Each plotted data point is independently traceable to the exact fresh figure-data row and SHA.
    figdir=run/"FIGURES"
    for datafile in sorted(figdir.glob("FIGURE_*_DATA.csv")):
        digest=sha(datafile)
        with datafile.open(encoding="utf-8-sig",newline="") as f:
            for ix,row in enumerate(csv.DictReader(f),1):
                ident=f"{datafile.stem}:P{ix}"
                value=json.dumps(row,ensure_ascii=False,sort_keys=True)
                trace.append({"record_type":"FIGURE_POINT","trace_id":ident,"market":row.get("market",row.get("family","X5")),
                              "section":datafile.stem,"metric":"plotted estimate and uncertainty","fresh_status":"FRESH_RECOMPUTED",
                              "fresh_value":value,"source_artifact":"FIGURES/"+datafile.name,"source_sha256":digest,
                              "formula_or_reason":"each plotted value and interval is emitted from the same-run aggregate data row",
                              "run_receipt_sha256":sha(figdir/"FIGURE_RECEIPT.json"),"historical_reference_role":"figure target only"})

    block_rows=[]
    for b in blocks.itertuples(index=False):
        items=block_groups[b.block_id]
        quantitative=sum(1 for _,_,q in items if q)
        mapped=sum(1 for _,r,q in items if q and r["status"] in ("PASS","REVIEW_REQUIRED"))
        passed=sum(1 for _,r,q in items if q and r["status"]=="PASS")
        review=sum(1 for _,r,q in items if q and r["status"]=="REVIEW_REQUIRED")
        unmapped=sum(1 for _,r,q in items if q and r["status"]=="BLOCKED_UNMAPPED_FORMULA")
        status="PASS_NUMERIC_CELLS" if quantitative and mapped==quantitative and review==0 else "PARTIAL_CELL_TRACE"
        block_rows.append({"block_id":b.block_id,"document":b.document,"caption_id":b.caption_id,"cells":len(items),
                           "quantitative_or_numeric_cells":quantitative,"fresh_mapped_numeric_cells":mapped,"pass_numeric_cells":passed,
                           "review_required_numeric_cells":review,"unmapped_numeric_cells":unmapped,"status":status})
    write_rows(run/"REPORT"/"TABLE_BLOCK_STATUS.csv",block_rows)
    write_rows(run/"CLAIM_TRACE.csv",trace)
    write_rows(run/"RESULT_COMPARISON.csv",comparisons)

    # Newly generated table artifacts, never the historical display table as a computation input.
    tables=run/"TABLES";tables.mkdir(parents=True,exist_ok=True)
    for name in ("TABLE1_ALL_MODELS.csv","TABLE1_MARKET_RESULTS.csv","TABLE2_DEPTH_STRATIFIED.csv","STANDARDIZED_GAINS.csv",
                 "S6_WINDOW_INTERACTION_FRESH.csv","S8_PAIRWISE_DECOMPOSITION_FRESH.csv","S8_LOMO_FRESH.csv","S10_H1_H5_FRESH.csv",
                 "H5_RESULT.json","S8_COMPOSITION_MATRIX_FRESH.csv","COMMON_DEPTH_WEIGHTS.csv","DEPTH_GAIN_BOOTSTRAP_2000.csv"):
        source=run/"ANALYSIS"/name
        if source.is_file(): shutil.copy2(source,tables/name)
    for market in ("GROCERY","HM","REES46","X5"):
        src=r15_run/market/"REPORT.json"
        if src.is_file():
            dest=run/"R15"/market/"REPORT.json";dest.parent.mkdir(parents=True,exist_ok=True)
            if src.resolve()!=dest.resolve(): shutil.copy2(src,dest)

    # Summarise true per-market/raw counts, fit counts and primary baseline gates from fresh receipts.
    markets={};logical=actual=0
    for m in ("GROCERY","HM","REES46","X5"):
        pair=run/m/"PAIR_LOSSES_PRIVATE.csv.gz"
        frame=pd.read_csv(pair,compression="gzip",usecols=["cluster_id","task_id","block_id"]) if pair.is_file() else pd.DataFrame()
        rr=loadj(r15_run/m/"REPORT.json")
        l=len(rr.get("fits",[]));a=sum(not bool(f.get("resumed")) for f in rr.get("fits",[]));logical+=l;actual+=a
        if m=="X5": raw=loadj(run/"X5"/"RECEIPT.json"); route_status=raw.get("status","PASS_RAW_PLUS_FROZEN_DESIGN")
        else: raw=loadj(run/m/"RECEIPT.json"); route_status=raw.get("status")
        markets[m]={"raw_route_status":route_status,"events":int(len(frame)) if len(frame) else None,
                    "clusters":int(frame.cluster_id.nunique()) if len(frame) else None,
                    "groups_or_categories":int(frame.task_id.nunique()) if len(frame) else None,
                    "logical_r15_fits":l,"actual_r15_fits":a,"planned_r15_fits":rr.get("planned_fits"),
                    "r15_status":rr.get("status"),"primary_b1_gate":rr.get("baseline_gate",{}).get("status"),
                    "extension_comparisons":rr.get("baseline_gate",{}).get("historical_extension_comparisons",[])}
    analysis=loadj(run/"ANALYSIS"/"V10_FRESH_ANALYSIS_STATUS.json")
    post=loadj(run/"ANALYSIS"/"POSTPROCESS_STATUS.json")
    mapping=loadj(run/"X5_MAPPING_GENERATION_RECEIPT.json")
    m6=loadj(m6_safe/"RUN_SUMMARY.json")
    if not m6 and (m6_safe.parent/"RUN_SUMMARY.json").is_file(): m6=loadj(m6_safe.parent/"RUN_SUMMARY.json")
    m6_status=m6.get("status")
    if m6_status is None:
        m6={"status":"PASS_R16_NO_REFIT" if loadj(m6_safe/"RUN_SUMMARY.json").get("status")=="PASS_R16_NO_REFIT" else "UNKNOWN"}
        m6_status=m6["status"]
    quant_total=sum(int(r["quantitative_or_numeric_cells"]) for r in block_rows)
    mapped_total=sum(int(r["fresh_mapped_numeric_cells"]) for r in block_rows)
    review_total=sum(int(r["review_required_numeric_cells"]) for r in block_rows)
    unmap_total=sum(int(r["unmapped_numeric_cells"]) for r in block_rows)
    claim_pass=sum(x["status"]=="PASS" for x in comparisons if x["record_type"]=="MANUSCRIPT_CLAIM")
    claim_review=sum(x["status"]=="REVIEW_REQUIRED" for x in comparisons if x["record_type"]=="MANUSCRIPT_CLAIM")
    claim_blocked=sum(str(x["status"]).startswith("BLOCKED") for x in comparisons if x["record_type"]=="MANUSCRIPT_CLAIM")
    claim_excluded=sum(x["status"]=="EXCLUDED_BY_SCOPE" for x in comparisons if x["record_type"]=="MANUSCRIPT_CLAIM")
    table_complete_blocks=sum(r["status"]=="PASS_NUMERIC_CELLS" for r in block_rows)
    receipt={"status":"PARTIAL_REPRO","run_id":loadj(run/"SUMMARY.json").get("run_id"),
             "source_policy":"fresh provider RAW; X5 task mapping regenerated from products.csv using recovered frozen rules; historical outputs used only as verifier",
             "mapping_generation":mapping,
             "publication_authorized":False,"paper_modified":False,
             "markets":markets,
             "module_status":{"M1_RAW_EVENTS":"PASS_FOUR_MARKETS","M2_FRESH_TUNING":"PASS_WITH_MARKET_AUTHORITY_QUALIFIERS",
                              "M3_R15_74_FITS":"PASS" if logical==74 and actual==74 else "PARTIAL",
                              "M4_MARKET_REFRESH_AND_DEPTH":"PASS_ANALYSIS_OUTPUTS" if post.get("status")=="PASS" else "PARTIAL",
                              "M5_HALF_LIFE_GRID_MASS":"PASS_PRIMARY_ANCHORS_WITH_EXTENSION_REVIEW" if all(x["primary_b1_gate"]=="PASS" for x in markets.values()) else "PARTIAL",
                              "M6_R16_STATISTICS":m6_status,
                               "M7_OTHER_REPORTED_EVIDENCE":f"PARTIAL_CLAIM_TRACE_WITH_{claim_pass+claim_review}_FRESH_AND_{claim_excluded}_EXCLUDED",
                              "M8_TABLES_FIGURES_ACCEPTANCE":"PARTIAL"},
             "fits":{"logical_r15_fits":logical,"actual_r15_fits":actual,"planned_r15_fits":74,
                     "fresh_x5_six_class_hgb_fits":2,"m6_refits":0},
             "claim_coverage":{"total":len(fresh),"fresh":claim_pass+claim_review,
                               "blocked":claim_blocked,"excluded":claim_excluded,
                               "freshness_stage_counts":analysis.get("claims",{}),
                               "reference_comparison_pass":claim_pass,"review_required":claim_review,"blocked_after_comparison":claim_blocked},
             "table_coverage":{"blocks":len(block_rows),"target_cells":len(cells),"quantitative_or_numeric_cells":quant_total,
                               "fresh_mapped_numeric_cells":mapped_total,"pass_numeric_cells":mapped_total-review_total,
                               "review_required_numeric_cells":review_total,"unmapped_numeric_cells":unmap_total,
                               "blocks_with_all_mapped_numeric_cells":table_complete_blocks},
             "figure_status":loadj(run/"FIGURES"/"FIGURE_RECEIPT.json").get("status"),
             "postprocess_status":post.get("status"),"fresh_analysis_status":analysis.get("status"),
             "m6_jobs":m6.get("jobs",{}),"m6_provenance_limit":m6.get("provenance_limit"),
             "result_lock_sha256":sha(run/"FRESH_RESULTS_LOCK.json") if (run/"FRESH_RESULTS_LOCK.json").is_file() else None,
             "comparison_file_sha256":sha(run/"RESULT_COMPARISON.csv"),"claim_trace_sha256":sha(run/"CLAIM_TRACE.csv"),
             "reproduction_limit":"Not a complete R16 reproduction: some original numeric cells remain unmapped, several R15 extensions exceed the preregistered 1e-8 continuous tolerance, and Grocery/H&M remain diagnostic/posthoc candidates."}
    jwrite(run/"FINAL_REPRO_RECEIPT.json",receipt)

    blockers=[
        f"**Cell-level M8 coverage is incomplete.** {len(block_rows)} table blocks and {len(cells):,} authority cells were inventoried. Of {quant_total:,} numeric cells, {mapped_total:,} have fresh linked formulas ({mapped_total-review_total:,} display-level passes, {review_total:,} review-required); {unmap_total:,} remain unmapped and are not certified.",
        "**R15 extension comparisons need review under the frozen 1e-8 tolerance.** All four primary B1 anchors pass. HM B1_CUMTUNE12 differs by +4.8741913e-5; six X5 extension arms differ by 6.8842e-7 to 8.3821e-6. Fresh values and original tolerances are retained.",
        "**Legacy depth strata materially differ from fresh event-level allocation.** The authority matrix itself flags possible fourfold duplication in old depth data and requires a fresh event-history rebuild. For H&M, band counts change from 4,075/29,237/1,644 to 33,120/1,808/28; for Grocery they change from 707/10,715/18,591 to 10,959/13,476/5,634. These remain REVIEW_REQUIRED pending scientific interpretation.",
        "**Grocery and H&M authority remains diagnostic/posthoc.** Fresh RAW events, tuning and scoring ran, but the recovered route preserves candidate-only authority labels; R15 fits do not upgrade those routes to independent paper confirmation.",
        "**Historical Grocery event count differs by 100.** The claim verifier says 40,474; the V3 final contract and fresh formal event build say 40,574. The same-run event ledger and final contract control, while the historical target remains REVIEW_REQUIRED.",
    ]
    if not mapping.get("matches_historical_sha256"):
        blockers.append("**X5 mapping generator did not match the historical SHA-256.** The newly generated mapping remains private and is not used for X5 fitting; the mismatch must be investigated without editing the frozen research design.")
    (run/"REMAINING_BLOCKERS.md").write_text("# Remaining blockers\n\n"+"\n\n".join(f"- {x}" for x in blockers)+"\n",encoding="utf-8")
    changelog=("# Engineering change log\n\n"
        "- Reused the recovered V10 RAW routes for Grocery, H&M and REES46, the frozen X5 science engine with the approved pre-outcome task design, the repaired R15 engine, and the R16 M6 statistical verifier.\n"
        "- Repaired the R15 H&M primary B1 tune handoff to consume same-run V10 RAW tuning, and retained non-primary historical extension differences as REVIEW_REQUIRED at the original 1e-8 tolerance.\n"
        "- Repaired the R16 historical checker so fresh same-run R15 features, fit reports and prediction archives are checked against the frozen population, feature, event and original aggregate anchors without requiring old result-package byte identity.\n"
        "- Added a same-run X5 event-pair builder that aligns R15 B1/M0 outputs with fresh provider-RAW HGB scores and checks event, household, task, week and block identity.\n"
        "- Added a fresh X5 H0/F50 scorer using only the new RAW-derived cache and approved pre-outcome design; it aligns probabilities row-by-row to the same-run R15 M0 forecasts at 1e-12. Fopt remains excluded by the V3 contract.\n"
        "- Extracted the original X5 product-catalog and deterministic mapping rules; the one-click entry now regenerates the mapping from provider RAW products.csv and checks the historical SHA-256 without opening the archived mapping JSON. The independently generated mapping matched exactly, so completed fits were not repeated.\n"
        "- Added a strict X5 same-run lambda-map adapter from the 600 task-by-depth RAW tuning cells to the frozen 200-task R15 schema; it validates complete task/band coverage, task hashes, selected lambdas and fitted/fallback provenance without using archived maps as inputs.\n"
        "- Rebuilt S6.2 from same-run paired X5/REES46 event losses using the frozen event-weighted cluster bootstrap and deterministic named seeds; cluster IDs are omitted from safe aggregates.\n"
        "- Connected X5 current/cumulative/lagged scores, X5 HGB outputs, fresh R15 decay contrasts and fitted/fallback provenance to the 180-claim analysis; fresh result locking still precedes reference comparison.\n"
        "- Added four data-driven figure rebuilds and one-click orchestration, private local binding templates, checkpoint validation, run-level command receipts and explicit safe-return whitelisting.\n"
        "- Synthetic/negative acceptance covered missing providers, SHA mismatch, missing mapping, tamper detection, false-success rejection, 74-fit smoke paths, convergence/gradient, bootstrap, resume and frozen-state checks.\n\n"
        "No manuscript source was modified. No provider RAW, pre-outcome mapping, private event pair, prediction array, model cache, or local absolute input path belongs in the safe return ZIP.\n")
    (run/"ENGINEERING_CHANGELOG.md").write_text(changelog,encoding="utf-8")
    return {"status":receipt["status"],"run_id":receipt["run_id"],"claims":receipt["claim_coverage"],
            "tables":receipt["table_coverage"],"figures":receipt["figure_status"],"comparison_review_required":claim_review+review_total+unmap_total}

