"""Compute the V10-locked paired household CIs from same-run X5 H3 event losses.

This aggregates only the fresh task NPZ outputs emitted by the frozen H3 route.
It does not fit or tune any model and never opens historical answer files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2026111002
REPS = 2000
ARMS = {
    "F_RAW": "loss_F_RAW", "F_T30": "loss_F_T30", "F_T180": "loss_F_T180",
    "R_RAW": "loss_R_RAW", "R_T30": "loss_R_T30", "R_T180": "loss_R_T180",
    "M_T30": "loss_M_T30", "M_T180": "loss_M_T180",
}
CONTRASTS = (("F_T180_MINUS_T30", "F_T180", "F_T30"),
             ("R_T180_MINUS_T30", "R_T180", "R_T30"),
             ("M_T180_MINUS_T30", "M_T180", "M_T30"))


def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""):h.update(block)
    return h.hexdigest()


def paired_cluster_ci(values: np.ndarray, cluster: np.ndarray, seed: int=SEED, reps: int=REPS):
    values=np.asarray(values,dtype=np.float64);cluster=np.asarray(cluster)
    codes,unique=pd.factorize(cluster,sort=False)
    counts=np.bincount(codes,minlength=len(unique)).astype(np.float64)
    sums=np.bincount(codes,weights=values,minlength=len(unique)).astype(np.float64)
    rng=np.random.default_rng(seed);draws=np.empty(reps,dtype=np.float64);n=len(unique)
    for i in range(reps):
        sample=rng.integers(0,n,size=n)
        draws[i]=sums[sample].sum()/counts[sample].sum()
    lo,hi=np.quantile(draws,[0.025,0.975]).tolist()
    return float(values.mean()),float(lo),float(hi),draws


def main() -> int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h3-root",required=True,type=Path)
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--receipt",required=True,type=Path)
    a=ap.parse_args();root=a.h3_root.resolve()
    receipt_path=root/"RECEIPT.json";arm_path=root/"ARM_METRICS.csv"
    if not receipt_path.is_file() or not arm_path.is_file():
        print(json.dumps({"status":"BLOCKED_H3_SOURCE_MISSING"}));return 4
    source_receipt=json.loads(receipt_path.read_text(encoding="utf-8-sig"))
    if source_receipt.get("status")!="PASS_RAW_SENSITIVITY_REPLAY" or source_receipt.get("uses_historical_event_cache_as_input") is not False:
        print(json.dumps({"status":"BLOCKED_H3_SOURCE_NOT_FRESH_RAW_REPLAY"}));return 4
    task_files=sorted((root/"PRIVATE_TASK_OUTPUTS").glob("task_*.npz"),key=lambda p:int(p.stem.split("_")[-1]))
    if len(task_files)!=200:
        print(json.dumps({"status":"BLOCKED_H3_TASK_OUTPUTS_INCOMPLETE","task_files":len(task_files)}));return 4
    parts={k:[] for k in ("hh","task",*ARMS.values())}
    source_chain=[]
    for path in task_files:
        with np.load(path,allow_pickle=False) as z:
            required={"hh","task",*ARMS.values()}
            if not required.issubset(z.files):raise RuntimeError("H3_TASK_OUTPUT_REQUIRED_ARRAY_MISSING:"+path.name)
            n=len(z["hh"])
            if any(len(z[k])!=n for k in required):raise RuntimeError("H3_TASK_OUTPUT_ARRAY_LENGTH_MISMATCH:"+path.name)
            for k in parts:parts[k].append(np.asarray(z[k]))
        source_chain.append({"file":path.name,"sha256":sha(path),"bytes":path.stat().st_size})
    arr={k:np.concatenate(v) for k,v in parts.items()}
    arm_rows={r["setting"]:r for r in csv.DictReader(arm_path.open(encoding="utf-8-sig",newline=""))}
    means={name:float(arr[key].mean()) for name,key in ARMS.items()}
    for name,value in means.items():
        if name not in arm_rows or not np.isclose(value,float(arm_rows[name]["mean_nll"]),rtol=0,atol=1e-12):
            raise RuntimeError("H3_FRESH_EVENT_MEAN_DOES_NOT_MATCH_ARM_METRICS:"+name)
    events=len(arr["hh"]);households=len(np.unique(arr["hh"]));tasks=len(np.unique(arr["task"]))
    if events!=int(source_receipt.get("events",-1)) or households!=int(source_receipt.get("households",-1)) or tasks!=int(source_receipt.get("tasks",-1)):
        raise RuntimeError("H3_EVENT_HOUSEHOLD_TASK_COUNTS_DO_NOT_MATCH_FRESH_RECEIPT")
    rows=[]
    for name,left,right in CONTRASTS:
        diff=np.asarray(arr[ARMS[left]],dtype=np.float64)-np.asarray(arr[ARMS[right]],dtype=np.float64)
        point,lo,hi,_=paired_cluster_ci(diff,arr["hh"],SEED,REPS)
        rows.append({"contrast_id":name,"left":left,"right":right,"mean_difference_nll":point,
                     "ci_low":lo,"ci_high":hi,"events":events,"households":households,"tasks":tasks,
                     "bootstrap_reps":REPS,"seed":SEED,"cluster_unit":"household",
                     "paired_event_weighting":True,"science_classification":"POST_HOC_SENSITIVITY_ONLY"})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    chain_hash=hashlib.sha256()
    for item in source_chain:
        chain_hash.update(item["file"].encode("utf-8")+b"\0"+item["sha256"].encode("ascii")+b"\n")
    result={"status":"PASS_FRESH_H3_EVENT_LOSSES_V10_SEED",
            "events":events,"households":households,"tasks":tasks,
            "bootstrap_reps":REPS,"seed":SEED,"cluster_unit":"household",
            "source_event_outputs":"200 same-run PRIVATE_TASK_OUTPUTS/task_*.npz; event-level loss arrays only",
            "source_task_file_count":len(source_chain),"source_task_chain_sha256":chain_hash.hexdigest(),
            "source_arm_metrics_sha256":sha(arm_path),"source_h3_receipt_sha256":sha(receipt_path),
            "source_program_sha256":sha(Path(__file__).resolve()),
            "output_csv_sha256":sha(a.output),"historical_results_used_as_input":False,
            "model_fit_or_tuning_performed":False,"science_classification":"POST_HOC_SENSITIVITY_ONLY",
            "contrasts":rows}
    a.receipt.parent.mkdir(parents=True,exist_ok=True)
    a.receipt.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2));return 0


if __name__=="__main__":raise SystemExit(main())
