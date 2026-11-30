"""Run independent markets with bounded native threads, safe partial return."""
from infra import *
import argparse,subprocess,time,concurrent.futures,zipfile,shutil,platform

def memory_gib():
 try:
  import psutil
  return psutil.virtual_memory().available/2**30
 except ImportError:
  if os.name=='nt':
   import ctypes
   class M(ctypes.Structure):_fields_=[('dwLength',ctypes.c_ulong),('dwMemoryLoad',ctypes.c_ulong),*[(k,ctypes.c_ulonglong) for k in ('ullTotalPhys','ullAvailPhys','ullTotalPageFile','ullAvailPageFile','ullTotalVirtual','ullAvailVirtual','ullAvailExtendedVirtual')]]
   m=M();m.dwLength=ctypes.sizeof(m);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m));return m.ullAvailPhys/2**30
  return os.sysconf('SC_AVPHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')/2**30

def run_market(m,b,out,threads,python):
 work=out/m;work.mkdir(parents=True,exist_ok=True);env=os.environ.copy()
 for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):env[k]=str(threads)
 env['PYTHONUNBUFFERED']='1';tmp=work/'TEMP';tmp.mkdir(exist_ok=True);env.update(TEMP=str(tmp),TMP=str(tmp),TMPDIR=str(tmp))
 # Isolate stale reports: the prior result is not the current run's receipt.
 for f in ('REPORT.json','PROGRESS.json'):
  if (work/f).exists():os.replace(work/f,work/(f+'.previous'))
 started=time.monotonic();print('START',m,'threads=',threads,flush=True)
 with (work/'RUN_PRIVATE.log').open('w',encoding='utf-8') as log:
  rc=subprocess.run([python,'-u',str(ROOT/'run_market.py'),'--market',m,'--bindings',str(b),'--out',str(work),'--threads',str(threads)],env=env,stdout=log,stderr=subprocess.STDOUT).returncode
 print('END',m,'rc=',rc,'seconds=',round(time.monotonic()-started,1),flush=True)
 return {'market':m,'exit_code':rc,'seconds':round(time.monotonic()-started,2),'threads':threads}

def safe_return(out,execution,markets):
 reports={};drawsets={};summary=[];safe=out/'SAFE_RETURN';safe.mkdir(exist_ok=True)
 for m in markets:
  f=out/m/'REPORT.json';p=out/m/'PROGRESS.json'
  if f.is_file():r=read(f)
  elif p.is_file():r=read(p);r['status']='INTERRUPTED_PARTIAL'
  else:r={'market':m,'status':'BLOCKED_RUNTIME_OR_PROCESS_EXIT','fits':[],'planned_fits':{'X5':30,'REES46':12,'GROCERY':16,'HM':16}[m]}
  reports[m]=r;dump(safe/(m+'_REPORT.json'),r)
  summary.append({'market':m,'status':r['status'],'planned_fits':r.get('planned_fits'),'completed_fits':len(r.get('fits',[])),'baseline_gate':r.get('baseline_gate'),'failures':r.get('failures',[])})
  boot=out/m/'BOOTSTRAP_AGG_PRIVATE.npz'
  if f.is_file() and r.get('contrasts') and boot.exists():
   z=loadnp(boot)
   for k in z:
    g,name,typ=k.split('__')
    if typ=='bands':drawsets[(m,g,name)]=(z[g+'__'+name+'__overall'],z[k],z[g+'__'+name+'__positive'])
 try:
  from stats import cross_market
  cross_market(safe/'CROSS_MARKET.json',reports,drawsets)
 except ImportError:
  dump(safe/'CROSS_MARKET.json',{'status':'BLOCKED_COORDINATOR_DEPENDENCY'})
 status='PASS_ALL_74' if set(markets)==set(MARKETS) and all(r['status']=='PASS' for r in reports.values()) and sum(len(r.get('fits',[])) for r in reports.values())==74 else 'PARTIAL_OR_SUBSET'
 dump(safe/'RUN_SUMMARY.json',{'status':status,'planned_full_matrix':74,'completed_fits':sum(len(r.get('fits',[])) for r in reports.values()),'market_summary':summary,'execution':execution,'scientific_status':'PRIVATE_POST_HOC_CROSS_MODEL_DIAGNOSTIC','seed':SEED,'bootstrap_reps':2000,'package_manifest_sha256':sha(ROOT/'SHA256_MANIFEST.csv'),'not_publication_authorization':True})
 # Explicit whitelist, not recursive packing of private output.
 files=[safe/(m+'_REPORT.json') for m in markets]+[safe/'CROSS_MARKET.json',safe/'RUN_SUMMARY.json']
 with (safe/'FILE_INDEX_SHA256.csv').open('w',encoding='utf-8',newline='') as f:
  w=csv.writer(f);w.writerow(['file','bytes','sha256']);w.writerows((p.name,p.stat().st_size,sha(p)) for p in files)
 files.append(safe/'FILE_INDEX_SHA256.csv');zpath=out/'IJF_R15_CROSS_MODEL_SAFE_RETURN.zip';tmp=zpath.with_suffix('.tmp')
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for p in files:z.write(p,p.name)
 with zipfile.ZipFile(tmp) as z:
  if z.testzip() is not None or set(z.namelist())!={p.name for p in files}:raise RuntimeError('SAFE_ZIP_CRC')
  for p in files:
   if hashlib.sha256(z.read(p.name)).hexdigest()!=sha(p):raise RuntimeError('SAFE_ZIP_HASH')
 os.replace(tmp,zpath);zpath.with_suffix('.zip.sha256.txt').write_text(sha(zpath)+'  '+zpath.name+'\n',encoding='utf-8');print('RETURN',zpath,'SHA256',sha(zpath),'STATUS',status,flush=True)
 return 0 if status=='PASS_ALL_74' else 3

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--bindings',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--markets',nargs='+',choices=MARKETS,default=list(MARKETS));ap.add_argument('--workers',type=int,default=2);ap.add_argument('--threads',type=int,default=0);a=ap.parse_args();verify_package();b=a.bindings.resolve();cfg=read(b);out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
 cpus=os.cpu_count() or 4;ram=memory_gib();workers=min(max(a.workers,1),3,len(a.markets),max(1,cpus//2));workers=min(workers,2 if ram<24 else 3);workers=1 if ram<7 else workers
 # X5 exclusive by default on <=24 GiB free RAM; native parallelism still active.
 th=max(1,min(a.threads or cpus//workers,cpus//workers,12));solo=max(1,min(a.threads or cpus,cpus,12));print('RESOURCE_POLICY',{'logical_cpu':cpus,'available_GiB':round(ram,2),'workers':workers,'threads_per_market':th,'x5_exclusive_threads':solo},flush=True)
 if len(set(a.markets))!=len(a.markets):raise RuntimeError('DUPLICATE_MARKET')
 execution=[];light=[m for m in a.markets if m!='X5'];python=sys.executable
 # Runtime may be an explicitly bound, already validated Python executable for Grocery.
 def executable(m):return str(path(cfg['grocery_python'])) if m=='GROCERY' and cfg.get('grocery_python') else python
 def execute(ms,workers,threads):
  with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
   futures={pool.submit(run_market,m,b,out,threads,executable(m)):m for m in ms}
   for fut in concurrent.futures.as_completed(futures):
    try:execution.append(fut.result())
    except Exception as exc:execution.append({'market':futures[fut],'exit_code':-1,'error_type':type(exc).__name__})
 if light:execute(light,workers,th)
 if 'X5' in a.markets:execute(['X5'],1,solo)
 return safe_return(out,execution,a.markets)
if __name__=='__main__':raise SystemExit(main())
