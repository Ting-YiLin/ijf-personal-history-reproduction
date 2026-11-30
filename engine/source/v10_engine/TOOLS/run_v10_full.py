from __future__ import annotations

import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    started=datetime.datetime.now(datetime.timezone.utc).isoformat()
    science=subprocess.run([sys.executable,"-u",str(ROOT/"run_all_four.py")],cwd=ROOT,check=False)
    run_dirs=[]
    runs=ROOT/"RUNS"
    if runs.is_dir():
        run_dirs=sorted((p for p in runs.iterdir() if p.is_dir() and (p/"SUMMARY.json").is_file()),
                        key=lambda p:(p/"SUMMARY.json").stat().st_mtime_ns)
    if not run_dirs:
        receipt={"status":"BLOCKED_NO_FRESH_RUN_DIRECTORY","run_all_exit_code":science.returncode,
                 "started_utc":started,"finished_utc":datetime.datetime.now(datetime.timezone.utc).isoformat()}
        (ROOT/"V10_RUNNER_RECEIPT.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
        print(json.dumps(receipt,indent=2))
        return 4 if science.returncode in (3,4) else 2
    run_root=run_dirs[-1]
    h3_command=[sys.executable,"-u",str(ROOT/"TOOLS"/"h3_v10_paired_ci.py"),
                "--h3-root",str(run_root/"X5"/"H3_SENSITIVITY"),
                "--output",str(run_root/"ANALYSIS"/"V10_H3_PAIRED_CI.csv"),
                "--receipt",str(run_root/"ANALYSIS"/"V10_H3_PAIRED_CI_RECEIPT.json")]
    h3=subprocess.run(h3_command,cwd=ROOT,check=False)
    analysis_cmd=[sys.executable,"-u",str(ROOT/"TOOLS"/"v10_fresh_analysis.py"),"--run-root",str(run_root)]
    analysis=subprocess.run(analysis_cmd,cwd=ROOT,check=False)
    analysis_receipt=run_root/"ANALYSIS"/"V10_FRESH_ANALYSIS_STATUS.json"
    fresh=json.loads(analysis_receipt.read_text(encoding="utf-8-sig")) if analysis_receipt.is_file() else {"status":"FAILED_MISSING_ANALYSIS_RECEIPT"}
    status="PASS" if science.returncode==0 and analysis.returncode==0 and fresh.get("status")=="PASS" else "PARTIAL"
    receipt={"status":status,"run_id":run_root.name,"run_root":"RUNS/"+run_root.name,
             "run_all_exit_code":science.returncode,"fresh_analysis_exit_code":analysis.returncode,
             "h3_v10_paired_ci_exit_code":h3.returncode,
             "fresh_analysis_status":fresh.get("status"),"fresh_claim_counts":fresh.get("claims"),
             "fresh_results_lock_sha256":fresh.get("lock_sha256"),
             "historical_comparison":"deferred until fresh claim/output lock is verified",
             "started_utc":started,"finished_utc":datetime.datetime.now(datetime.timezone.utc).isoformat()}
    output=run_root/"V10_FINAL_STATUS.json"
    output.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    receipt["final_status_sha256"]=sha(output)
    print(json.dumps(receipt,ensure_ascii=False,indent=2))
    if science.returncode==2 or h3.returncode==2 or analysis.returncode not in (0,3):
        return 2
    return 0 if status=="PASS" else 3


if __name__=="__main__":
    raise SystemExit(main())
