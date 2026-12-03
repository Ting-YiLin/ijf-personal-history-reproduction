#!/usr/bin/env python3
"""Cloud-only launcher. No provider download or credential handling on local host."""
import argparse,csv,hashlib,json,os,platform,shutil,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(d,indent=2,ensure_ascii=True)+'\n',encoding='utf-8')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def cloud_only():
 if platform.system()!='Linux' or not Path('/kaggle/working').is_dir() or not Path('/kaggle/input').is_dir():
  raise SystemExit('REFUSED_NON_KAGGLE_HOST: do not run downloads or science on the laptop')
def verify(repo):
 lock=read(HERE/'locks/DEPLOYMENT_LOCK.json');mf=HERE/'locks/DEPLOYED_REPOSITORY_MANIFEST.csv'
 if sha(mf)!=lock['manifest_sha256']:raise ValueError('MANIFEST_LOCK_MISMATCH')
 with mf.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
 if len(rows)!=231:raise ValueError('MANIFEST_COUNT')
 for r in rows:
  target=(repo/r['path']).resolve()
  if not target.is_relative_to(repo.resolve()) or not target.is_file() or target.stat().st_size!=int(r['bytes']) or sha(target)!=r['sha256']:
   raise ValueError('DEPLOYED_FILE_MISMATCH:'+r['path'])
 print(json.dumps({'status':'PASS_DEPLOYED_CONTENT','files':len(rows),'expected_commit':lock['commit']}),flush=True)
def probe():
 disks={}
 for p in ('/kaggle/working','/tmp','/kaggle/input'):
  t,u,f=shutil.disk_usage(p);disks[p]={'total_bytes':t,'free_bytes':f}
 mem={}
 for line in Path('/proc/meminfo').read_text().splitlines():
  if line.startswith(('MemTotal:','MemAvailable:')):mem[line.split(':')[0]]=line.split(':')[1].strip()
 print(json.dumps({'status':'PROBE','cpu_count':os.cpu_count(),'memory':mem,'disk':disks,'python':sys.version.split()[0]}),flush=True)
def bind(repo,assets,out):
 cfg=read(repo/'engine/source/LOCAL_REPRO_BINDINGS.example.json');paths=read(assets);receipt=[]
 for m,items in cfg['markets'].items():
  for item in items:
   key=m+'/'+item['role'];p=Path(paths[key]).resolve()
   if not p.is_file() or sha(p)!=item['sha256']:raise ValueError('RAW_LOCK_MISMATCH:'+key)
   item['path']=str(p);receipt.append({'role':key,'sha256':item['sha256'],'bytes':p.stat().st_size})
 for name,item in cfg['designs'].items():
  key='designs/'+name
  p=Path(paths[key]).resolve() if key in paths else (repo/'engine/source'/item['path']).resolve()
  if not p.is_file() or sha(p)!=item['sha256']:raise ValueError('DESIGN_LOCK_MISMATCH:'+key)
  item['path']=str(p);receipt.append({'role':key,'sha256':item['sha256'],'bytes':p.stat().st_size})
 if len(receipt)!=15:raise ValueError('SOURCE_ROLE_COUNT')
 cfg['workers']=1;cfg['threads']=min(4,os.cpu_count() or 1);dump(out,cfg)
 print(json.dumps({'status':'PASS_15_SOURCE_LOCKS','roles':receipt}),flush=True)
def call(argv,cwd):
 env=os.environ.copy();env.update(PYTHONUTF8='1',PYTHONIOENCODING='utf-8',MPLBACKEND='Agg',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
 # Inherit Kaggle log stream; no subprocess pipes that can deadlock.
 return subprocess.run([str(x) for x in argv],cwd=cwd,env=env,check=False).returncode
def run(a):
 # Preserve the venv's bin/python path. Resolving its symlink can select the
 # shared base interpreter and hide all packages installed in the venv.
 source=a.repo.resolve()/'engine/source';py=Path(a.python);cfg=a.config.resolve()
 if not py.is_file():raise ValueError('LOCKED_PYTHON_MISSING')
 for name,cmd in [('environment',[py,'-B','verify_environment.py']),('synthetic',[py,'-u','run_reproduce.py','--selftest']),('preflight',[py,'-u','run_reproduce.py','--config',cfg,'--preflight-only'])]:
  if a.resume_from and name=='synthetic':continue
  if (rc:=call(cmd,source)):raise SystemExit(f'{name.upper()}_FAILED:{rc}')
 if a.preflight_only:return
 cmd=[py,'-u','run_reproduce.py','--config',cfg]
 if a.resume_from:cmd+=['--resume-from',a.resume_from.resolve()]
 else:cmd+=['--out',a.out.resolve()]
 raise SystemExit(call(cmd,source))
def main():
 cloud_only();p=argparse.ArgumentParser();s=p.add_subparsers(dest='mode',required=True)
 s.add_parser('probe');v=s.add_parser('verify');v.add_argument('--repo',type=Path,required=True)
 b=s.add_parser('bind');b.add_argument('--repo',type=Path,required=True);b.add_argument('--assets',type=Path,required=True);b.add_argument('--config',type=Path,required=True)
 r=s.add_parser('run');r.add_argument('--repo',type=Path,required=True);r.add_argument('--python',required=True);r.add_argument('--config',type=Path,required=True);g=r.add_mutually_exclusive_group(required=True);g.add_argument('--out',type=Path);g.add_argument('--resume-from',type=Path);r.add_argument('--preflight-only',action='store_true')
 a=p.parse_args()
 if a.mode=='probe':probe()
 elif a.mode=='verify':verify(a.repo)
 elif a.mode=='bind':bind(a.repo,a.assets,a.config)
 else:run(a)
if __name__=='__main__':main()
