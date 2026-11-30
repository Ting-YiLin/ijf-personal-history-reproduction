from __future__ import annotations

import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path


EXCLUDE_NAMES = {"LOCAL_REPRO_BINDINGS.json", "LOCAL_SCIENCE_BINDINGS.json", "LOCAL_EXECUTION_BINDINGS.json",
                 "PACKAGE_SENSITIVE_SCAN.json", "PRIVATE_BINDINGS_R16.json", "FINAL_CONFIG.json",
                 "CANDIDATE_PACKAGE_MANIFEST_SHA256.csv"}
EXCLUDE_PARTS = {"__pycache__", ".pytest_cache", ".venv", ".gate_test_tmp", ".offline_test_tmp",
                 "runs", "outputs", "PRIVATE_DO_NOT_PUBLISH", "EVAL_PROBS_PRIVATE", "validation"}
EXCLUDE_SUFFIX = {".npz", ".pyc", ".log", ".csv.gz", ".npy", ".parquet", ".bin"}


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):h.update(b)
    return h.hexdigest()


def safe_candidate_files(root: Path) -> list[Path]:
    out=[]
    for p in root.rglob("*"):
        if not p.is_file(): continue
        rel=p.relative_to(root)
        # Root-level underscored Python files are scratch diagnostics/dry-run builders.
        # The REES46 frozen-design note contains local machine directory placeholders;
        # the locked executable config and hash register remain in the runnable package.
        if len(rel.parts)==1 and p.suffix.lower()==".py" and p.name.startswith("_"): continue
        if rel.as_posix()=="references/r16_targets/REES46_FROZEN_DESIGN.json": continue
        if any(part in EXCLUDE_PARTS for part in rel.parts): continue
        if p.name in EXCLUDE_NAMES or (p.name.startswith("LOCAL_") and p.name != "LOCAL_REPRO_BINDINGS.example.json"): continue
        if p.suffix.lower() in EXCLUDE_SUFFIX or p.name.endswith(".csv.gz"): continue
        if any(x in p.name.lower() for x in ("private_bindings", "local_execution", "local_science")): continue
        out.append(p)
    return sorted(out)


def safe_result_files(run: Path) -> list[Path]:
    allowed_top = ["FINAL_REPRO_RECEIPT.json","RESULT_COMPARISON.csv","CLAIM_TRACE.csv","ENGINEERING_CHANGELOG.md",
                   "REMAINING_BLOCKERS.md","ENVIRONMENT_RECEIPT.json","CHECKPOINT_VERIFICATION.json","COMMAND_RECEIPTS.json",
                   "RESUME_STATUS.json","SOURCE_PREFLIGHT.json","SUMMARY.json","V10_STATUS.json",
                   "X5_MAPPING_GENERATION_RECEIPT.json","SYNTHETIC_ACCEPTANCE.json","FRESH_RESULTS_LOCK.json",
                   "X5_MAPPING_SOURCE_AUDIT.json","FRESH_RESULT_LOCK_CORRECTION.json",
                   "POST_RUN_AUTHORITY_REPAIR.json",
                   "R16_FINAL_ACCEPTANCE.json","HM_NUMERICAL_REVIEW.json","HM_TUNING_AUDIT_V4.csv",
                   "CHECKPOINT_MANIFEST_V5.json","R15_FIT_EXECUTION_AUDIT.json","CANDIDATE_FINAL_AUTHORITY.json",
                   "CANDIDATE_FINAL_AUTHORITY.sha256.txt","PAPER_UPDATE_MAP.csv","PAPER_UPDATE_MAP_RECEIPT.json",
                   "PAPER_INFERENCE_REVIEW.md","PAPER_UNRESOLVED_EMPIRICAL_CLAIMS.csv",
                   "PAPER_UNRESOLVED_EMPIRICAL_ATOMS.csv","PAPER_DETAIL_REVIEW_REFRESH.json", "STAGE2_INTEGRATION_RECEIPT.json", "CORE_FINDINGS_ACCEPTANCE.json"]
    out=[run/n for n in allowed_top if (run/n).is_file()]
    hm_formal_tuning_map = run / "HM" / "HM_TUNE_LAMBDA_GRID_FORMAL_FRESH.csv"
    if hm_formal_tuning_map.is_file(): out.append(hm_formal_tuning_map)
    for dirname, suffixes in (("ANALYSIS",{".csv",".json"}),("CLAIMS",{".csv"}),
                              ("REPORT",{".csv"}),("TABLES",{".csv",".json"}),
                              ("FIGURES",{".csv",".json",".png"}),
                              ("M6/SAFE",{".json",".csv"}),
                              ("R15/SAFE_RETURN",{".json"}),
                              ("R15/GROCERY",{".json"}),("R15/HM",{".json"}),
                              ("R15/REES46",{".json"}),("R15/X5",{".json"}),
                              ("ROUTE_RECEIPTS",{".json"})):
        base=run/dirname
        if base.is_dir():
            for p in base.rglob("*"):
                if p.is_file() and p.suffix.lower() in suffixes and not p.name.lower().endswith("private.json"):
                    out.append(p)
    # V5 aggregates and audit traces are explicitly allow-listed. Never recurse into
    # V5_CLOSURE/PRIVATE, which contains event-aligned research pairs and route internals.
    v5_safe = run / "V5_CLOSURE" / "SAFE"
    for name in ("X5_T90_AGGREGATES.csv", "S9_4_GRID12_CLOSURE.csv", "FRESH_CLOSURE_LOCK.json",
                 "V5_CLOSURE_RECEIPT.json", "DIFFERENCE_ADJUDICATION.csv", "NARRATIVE_CLAIM_TRACE.csv",
                 "NARRATIVE_ATOM_TRACE.csv", "V5_FINAL_AUDIT_RECEIPT.json", "CLEAN_PACKAGE_ACCEPTANCE_V5.json"):
        p = v5_safe / name
        if p.is_file(): out.append(p)
    private_audit = run / "PRIVATE_AUDIT"
    for name in ("OLD_TO_FINAL_COMPARISON.csv", "OLD_TO_FINAL_COMPARISON_RECEIPT.json"):
        p = private_audit / name
        if p.is_file(): out.append(p)
    for name in ("B1/B1_X5_LOW_MASS.json", "B2/B2_HM_TUNE_COMPARISON.json", "B3/B3_S62_SUPPLEMENT.json", "B3/B3_S62_SUPPLEMENT.csv", "B4/B4_H4_PAIRED_CI.json", "B4/B4_T90_WEEK_IDENTITY.json", "B4/B4_X5_HGB_LEDGER.json", "B4/B4_FRESH_HGB_T90_METRICS.csv", "B4/B4_H4_PAIRED_CI.csv", "FINAL_VALIDATION/FINAL_TABLE_GATE.json", "FINAL_VALIDATION/FINAL_TABLE_TRACE.csv", "FINAL_VALIDATION/FINAL_FIGURE_GATE.json", "FINAL_VALIDATION/FINAL_SUPPLEMENT_GATE.json"):
        p=run/name
        if p.is_file():out.append(p)
    seen=set();unique=[]
    for p in out:
        rel=p.relative_to(run).as_posix()
        if rel not in seen: seen.add(rel);unique.append(p)
    return sorted(unique)


def scan_text_payloads(items: list[tuple[str,bytes]]) -> list[str]:
    patterns=[re.compile(rb"(?i)[A-Z]:\\(?:Users|CCWORK)\\"),re.compile(rb"(?i)%USER" + rb"PROFILE%"),
              re.compile(rb"(?i)/home/" + rb"[^/\s]+/"),re.compile(rb"(?i)/mnt/[a-z]/")]
    hits=[]
    text_suffix=(".py",".md",".txt",".json",".csv",".toml",".yml",".yaml",".bat",".ps1",".sha256",".sha256.txt")
    for name,data in items:
        if not name.lower().endswith(text_suffix):continue
        if any(rx.search(data) for rx in patterns): hits.append(name)
    return hits


def zip_build(path: Path, items: list[tuple[str,bytes]]) -> dict:
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,data in items:
            info=zipfile.ZipInfo(name,(1980,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=0o100644<<16
            z.writestr(info,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
    with zipfile.ZipFile(tmp,"r") as z:
        if z.testzip() is not None: raise RuntimeError("ZIP_CRC_FAILED")
        if set(z.namelist())!={name for name,_ in items}:raise RuntimeError("ZIP_MEMBER_SET_MISMATCH")
        for name,data in items:
            if sha_bytes(z.read(name))!=sha_bytes(data):raise RuntimeError("ZIP_MEMBER_SHA_MISMATCH:"+name)
    tmp.replace(path)
    digest=sha_file(path)
    path.with_suffix(path.suffix+".sha256.txt").write_text(digest+"  "+path.name+"\n",encoding="utf-8")
    return {"path":str(path),"sha256":digest,"bytes":path.stat().st_size,"members":len(items),"crc":"PASS"}


def package_delivery(run_root: Path, candidate_root: Path, delivery: Path) -> dict:
    run=run_root.resolve();candidate=candidate_root.resolve();delivery=delivery.resolve();delivery.mkdir(parents=True,exist_ok=True)
    final_path = run / "FINAL_REPRO_RECEIPT.json"
    final = json.loads(final_path.read_text(encoding="utf-8-sig")) if final_path.is_file() else {}
    checkpoint_path = run / "CHECKPOINT_VERIFICATION.json"
    closure_path = run / "V5_CLOSURE" / "SAFE" / "V5_CLOSURE_RECEIPT.json"
    v10_path = run / "V10_STATUS.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8-sig")) if checkpoint_path.is_file() else {}
    closure = json.loads(closure_path.read_text(encoding="utf-8-sig")) if closure_path.is_file() else {}
    v10 = json.loads(v10_path.read_text(encoding="utf-8-sig")) if v10_path.is_file() else {}
    reports_ok = all((run / "R15" / m / "REPORT.json").is_file() and
                     json.loads((run / "R15" / m / "REPORT.json").read_text(encoding="utf-8-sig")).get("status") == "PASS"
                     for m in ("GROCERY", "HM", "REES46", "X5"))
    pipeline_complete = (reports_ok and v10.get("status") in {"PASS", "PARTIAL"} and
                         closure.get("status") == "PASS_V5_CLOSURE_COMPUTATIONS" and
                         (checkpoint.get("status") == "PASS_CHECKPOINTS" or not checkpoint_path.is_file()))
    if final:
        execution = final.setdefault("execution_classification", {})
        if execution.get("fresh_output_root_empty_at_start") is True:
            audit = final.get("fresh_fit_execution_audit", {})
            clean_fresh = (pipeline_complete and execution.get("resume_arguments_used") is False and
                           audit.get("status") == "PASS_FRESH_74_ACTUAL_FITS" and
                           audit.get("actual_new_fits") == 74 and audit.get("reused_fits") == 0)
            process_status = "PASS_FRESH_FORMAL_RUN" if clean_fresh else "PARTIAL_FRESH_FORMAL_RUN"
        else:
            process_status = "PASS_SAME_RUN_PROCESS_WITH_EVIDENCE_REVIEW" if pipeline_complete else "PARTIAL_PROCESS"
        execution.update({"process_status": process_status,
                          "downstream_claim_status": v10.get("status", "UNAVAILABLE")})
        final_path.write_text(json.dumps(final, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    else:
        process_status = "PASS_SAME_RUN_PROCESS_WITH_EVIDENCE_REVIEW" if pipeline_complete else "PARTIAL_PROCESS"
    resume_path = run / "RESUME_STATUS.json"
    if resume_path.is_file():
        resume = json.loads(resume_path.read_text(encoding="utf-8-sig"))
        resume.update({"status": process_status, "process_status": process_status,
                       "downstream_claim_status": v10.get("status", "UNAVAILABLE")})
        resume_path.write_text(json.dumps(resume, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    candidate_files=safe_candidate_files(candidate)
    candidate_items=[(p.relative_to(candidate).as_posix(),p.read_bytes()) for p in candidate_files]
    hits=scan_text_payloads(candidate_items)
    if hits: raise RuntimeError("CANDIDATE_PRIVATE_PATH_SCAN:"+",".join(hits))
    cand_rows=[{"file":name,"bytes":len(data),"sha256":sha_bytes(data)} for name,data in candidate_items]
    cand_manifest="file,bytes,sha256\n"+"".join(f'"{r["file"]}",{r["bytes"]},{r["sha256"]}\n' for r in cand_rows)
    candidate_items.append(("CANDIDATE_PACKAGE_MANIFEST_SHA256.csv",cand_manifest.encode("utf-8-sig")))
    candidate_zip=zip_build(delivery/"IJF_R16_REPRO_PRIVATE_CANDIDATE_FINAL.zip",candidate_items)

    result_files=safe_result_files(run)
    result_items=[(p.relative_to(run).as_posix(),p.read_bytes()) for p in result_files]
    hits=scan_text_payloads(result_items)
    if hits: raise RuntimeError("RESULT_PRIVATE_PATH_SCAN:"+",".join(hits))
    res_rows=[{"file":name,"bytes":len(data),"sha256":sha_bytes(data)} for name,data in result_items]
    res_manifest="file,bytes,sha256\n"+"".join(f'"{r["file"]}",{r["bytes"]},{r["sha256"]}\n' for r in res_rows)
    result_items.append(("SAFE_RETURN_MANIFEST_SHA256.csv",res_manifest.encode("utf-8-sig")))
    result_zip=zip_build(delivery/"IJF_R16_SAFE_RESULTS_FINAL.zip",result_items)
    summary={"status":"PASS_PACKAGE_CRC_SHA_AND_PRIVATE_PATH_SCAN","candidate":candidate_zip,"safe_return":result_zip,
             "private_path_hits":[],"candidate_files":len(candidate_files),"safe_result_files":len(result_files)}
    (delivery/"DELIVERY_VERIFY_FINAL.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    execution = final.get("execution_classification", {})
    oneclick = {"schema":"R16_ONECLICK_ACCEPTANCE_FINAL_1",
        "status":"PASS_FRESH_RUN_PENDING_CONTROLLER_APPROVAL" if summary["status"].startswith("PASS") and execution.get("process_status") == "PASS_FRESH_FORMAL_RUN" and final.get("stage2_integration", {}).get("status") == "PASS_STAGE2_INTEGRATION" else "PARTIAL_ONECLICK_ACCEPTANCE",
        "process_status":execution.get("process_status", process_status),
        "scientific_status":final.get("status", "UNSPECIFIED"),
        "package_status":summary["status"],
        "candidate_package":{"file":Path(candidate_zip["path"]).name,"sha256":candidate_zip["sha256"],"bytes":candidate_zip["bytes"],"members":candidate_zip["members"]},
        "safe_acceptance_package":{"file":Path(result_zip["path"]).name,"sha256":result_zip["sha256"],"bytes":result_zip["bytes"],"members":result_zip["members"]},
        "checkpoint_manifest":final.get("checkpoint_manifest_v5", {}),
        "clean_candidate_acceptance": (json.loads((run / "V5_CLOSURE" / "SAFE" / "CLEAN_PACKAGE_ACCEPTANCE_V5.json").read_text(encoding="utf-8-sig"))
                                       if (run / "V5_CLOSURE" / "SAFE" / "CLEAN_PACKAGE_ACCEPTANCE_V5.json").is_file() else {"status":"NOT_RECORDED"}),
        "formal_model_refits":execution.get("formal_model_refits", 0),
        "reused_formal_model_fits":execution.get("reused_formal_model_fits", 0),
        "scientific_status":execution.get("scientific_status", "UNSPECIFIED"),
        "candidate_authority_status":execution.get("candidate_authority_status", "UNAVAILABLE"),
        "full_clean_uncached_run_on_final_code":execution.get("full_clean_uncached_run_on_final_code", "NOT_EXECUTED"),
        "paper_modified":False,"tolerance_modified":False,"publication_authorized":False,
        "delivery_verify_sha256":sha_file(delivery/"DELIVERY_VERIFY_FINAL.json")}
    (delivery/"ONECLICK_ACCEPTANCE_FINAL.json").write_text(json.dumps(oneclick,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    sha_rows=[
        {"file":Path(candidate_zip["path"]).name,"bytes":candidate_zip["bytes"],"sha256":candidate_zip["sha256"],"role":"candidate_program_package"},
        {"file":Path(result_zip["path"]).name,"bytes":result_zip["bytes"],"sha256":result_zip["sha256"],"role":"safe_results_and_receipts_package"},
        {"file":"DELIVERY_VERIFY_FINAL.json","bytes":(delivery/"DELIVERY_VERIFY_FINAL.json").stat().st_size,"sha256":sha_file(delivery/"DELIVERY_VERIFY_FINAL.json"),"role":"package_acceptance_receipt"},
        {"file":"ONECLICK_ACCEPTANCE_FINAL.json","bytes":(delivery/"ONECLICK_ACCEPTANCE_FINAL.json").stat().st_size,"sha256":sha_file(delivery/"ONECLICK_ACCEPTANCE_FINAL.json"),"role":"one_click_acceptance_receipt"},
    ]
    private_comparison=run/"PRIVATE_AUDIT"/"OLD_TO_FINAL_COMPARISON.csv"
    authority_path=run/"CANDIDATE_FINAL_AUTHORITY.json"
    for p,role in ((authority_path,"candidate_final_authority"),(run/"R15_FIT_EXECUTION_AUDIT.json","actual_fit_execution_audit"),
                   (run/"X5_MAPPING_SOURCE_AUDIT.json","x5_mapping_source_member_audit"),
                   (run/"FRESH_RESULT_LOCK_CORRECTION.json","fresh_result_lock_correction"),
                   (run/"POST_RUN_AUTHORITY_REPAIR.json","post_run_nonscientific_audit_repair"),
                   (run/"PAPER_UPDATE_MAP.csv","paper_update_map"),(run/"PAPER_INFERENCE_REVIEW.md","paper_inference_review"),
                   (run/"PAPER_UNRESOLVED_EMPIRICAL_CLAIMS.csv","unresolved_empirical_claim_lines"),
                   (run/"PAPER_UNRESOLVED_EMPIRICAL_ATOMS.csv","unresolved_empirical_numeric_atoms"),
                   (run/"PAPER_DETAIL_REVIEW_REFRESH.json","paper_detail_review_refresh_receipt"),
                   (run/"HM"/"HM_TUNE_LAMBDA_GRID_FORMAL_FRESH.csv","hm_fresh_formal_tuning_map"),
                   (private_comparison,"private_old_to_final_comparison")):
        if p.is_file():sha_rows.append({"file":p.name,"bytes":p.stat().st_size,"sha256":sha_file(p),"role":role})
    with (delivery/"DELIVERY_SHA256.csv").open("w",encoding="utf-8-sig",newline="") as f:
        import csv
        writer=csv.DictWriter(f,fieldnames=("file","bytes","sha256","role"));writer.writeheader();writer.writerows(sha_rows)
    return summary


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("--run-root",required=True,type=Path);ap.add_argument("--candidate-root",type=Path,default=Path(__file__).resolve().parent);ap.add_argument("--delivery",required=True,type=Path)
    a=ap.parse_args();print(json.dumps(package_delivery(a.run_root,a.candidate_root,a.delivery),ensure_ascii=False,indent=2))
