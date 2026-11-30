from __future__ import annotations
import argparse, datetime, hashlib, importlib.util, json, sys, time
from pathlib import Path

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(16*1024*1024),b''): h.update(b)
 return h.hexdigest()
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,str(path)); mod=importlib.util.module_from_spec(spec); sys.modules[name]=mod; spec.loader.exec_module(mod); return mod
def main():
 ap=argparse.ArgumentParser(description='Rebuild the frozen X5 mapped-event cache from version-locked local inputs.')
 ap.add_argument('--engine',required=True);ap.add_argument('--raw-zip',required=True);ap.add_argument('--mapping',required=True);ap.add_argument('--out-cache',required=True);ap.add_argument('--receipt',required=True)
 a=ap.parse_args(); locks=json.loads((Path(__file__).resolve().parents[1]/'configs/SOURCE_SHA256_LOCKS.json').read_text())
 files={'X5_ORIGINAL_H2_ENGINE':Path(a.engine),'X5_RAW_SOURCE':Path(a.raw_zip),'X5_PREOUTCOME_MAPPING':Path(a.mapping)}
 actual={k:sha(v) for k,v in files.items()}
 expected={'X5_ORIGINAL_H2_ENGINE':locks['X5_ORIGINAL_H2_ENGINE'],'X5_RAW_SOURCE':locks['X5_RAW_SOURCE'],'X5_PREOUTCOME_MAPPING':locks['X5_PREOUTCOME_MAPPING']}
 if actual!=expected: raise SystemExit(f'SOURCE_HASH_MISMATCH expected={expected} actual={actual}')
 eng=load('x5_a_raw_engine',files['X5_ORIGINAL_H2_ENGINE']); mapping=json.loads(files['X5_PREOUTCOME_MAPPING'].read_text(encoding='utf-8'))
 out=Path(a.out_cache);t0=time.time();result=eng.build_x5_cache(files['X5_RAW_SOURCE'],mapping,datetime.date(2018,11,26).toordinal(),out,progress=print);outsha=sha(out)
 status='PASS' if outsha=='4f935c621e7890c2cafce95455f8f14484d67cf72731d7c9eb1751273e456e02' else 'BLOCKED_CACHE_HASH'
 receipt={'status':status,'run_level':'A_RAW','source_sha256':actual,'expected_cache_sha256':'4f935c621e7890c2cafce95455f8f14484d67cf72731d7c9eb1751273e456e02','actual_cache_sha256':outsha,'builder_result':result,'elapsed_seconds':time.time()-t0,'week1_monday':'2018-11-26'}
 Path(a.receipt).write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8');print(json.dumps(receipt,indent=2))
 if status!='PASS':raise SystemExit(2)
if __name__=='__main__':main()
