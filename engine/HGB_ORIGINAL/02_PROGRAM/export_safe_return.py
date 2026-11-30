#!/usr/bin/env python3
"""Export ONLY strict-allowlist aggregate receipts, never private or row-level assets."""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import zipfile

ALLOWED=('FRESH_RESULT_LOCK_BEFORE_COMPARE.json','FINAL_REFIT_ACCEPTANCE.json','STOP_REASON.json')

def export(run_dir:Path):
    safe=run_dir/'RETURN_SAFE_REVIEW'
    if not safe.is_dir():raise RuntimeError('NO_SHAREABLE_REVIEW_FOLDER')
    names=[x for x in ALLOWED if (safe/x).is_file()]
    if not names:raise RuntimeError('NO_RESULT_RECEIPT_YET')
    for x in names:
        data=json.loads((safe/x).read_text('utf-8'))
        if not isinstance(data,dict):raise RuntimeError('RECEIPT_NOT_OBJECT')
    # Never add RUN_STARTED, cached events, joblib weights, raw references, arbitrary files.
    target=run_dir/'IJF_X5_ORIGINAL_ONE_SHOT_RETURN_SAFE.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for x in names:z.write(safe/x,arcname='RESULT/'+x)
    with zipfile.ZipFile(target) as z:
        if z.testzip() is not None or sorted(z.namelist())!=sorted('RESULT/'+x for x in names):
            raise RuntimeError('RETURN_ARCHIVE_VERIFICATION_FAILED')
    digest=sha256(target.read_bytes()).hexdigest()
    target.with_suffix(target.suffix+'.sha256.txt').write_text(digest+'  '+target.name+'\n',encoding='utf-8')
    print(json.dumps({'status':'SAFE_RETURN_READY','filename':str(target),'files':names,
                      'sha256':digest,'size_bytes':target.stat().st_size},indent=2))
    return 0

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-dir',required=True,type=Path)
    a=p.parse_args()
    try:raise SystemExit(export(a.run_dir))
    except Exception as e:
        print('EXPORT_BLOCKED:',type(e).__name__,str(e),file=sys.stderr);raise SystemExit(4)
