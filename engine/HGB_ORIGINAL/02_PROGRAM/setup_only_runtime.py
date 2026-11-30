#!/usr/bin/env python3
"""OPTIONAL: download SHA-pinned original wheels, install into isolated venv only.
Does NOT import or execute the original final_controller or bootstrap_runtime.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
LOCK=ROOT/'01_FROZEN_SOURCE/CONTROL/RUNTIME_WHEELS.json'
LOCK_SHA='00a7180025a9a8e3713ffe0e57a43e46cbc6bf86adbc02942b700b847be593b2'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def install_runtime(target:Path):
    if sys.version_info[:2]!=(3,13):raise RuntimeError('PYTHON_313_REQUIRED')
    if sha(LOCK)!=LOCK_SHA:raise RuntimeError('ORIGINAL_WHEEL_LOCK_TAMPERED')
    manifest=json.loads(LOCK.read_text('utf-8'))
    if not manifest.get('packages') or manifest.get('python_tag')!='cp313':
        raise RuntimeError('ORIGINAL_WHEEL_LIST_INVALID')
    wheel_dir=target.parent/(target.name+'_WHEELS_HASH_VERIFIED')
    wheel_dir.mkdir(parents=True,exist_ok=True)
    paths=[]
    for x in manifest['packages']:
        name=x['filename'];url=x['url'];wanted=x['sha256']
        if Path(name).name!=name or not url.startswith('https://files.pythonhosted.org/'):
            raise RuntimeError('UNTRUSTED_ORIGINAL_WHEEL_SOURCE')
        final=wheel_dir/name
        if not final.exists() or sha(final)!=wanted:
            part=wheel_dir/(name+'.partial')
            part.unlink(missing_ok=True)
            print('FETCH_SHA_LOCKED_WHEEL',x['name'],x['version'],flush=True)
            req=urllib.request.Request(url,headers={'User-Agent':'IJF-Locked-Oct2026-Runtime/1.0'})
            with urllib.request.urlopen(req,timeout=120) as resp, part.open('wb') as f:
                while True:
                    chunk=resp.read(8*1024*1024)
                    if not chunk:break
                    f.write(chunk)
            if sha(part)!=wanted:
                part.unlink(missing_ok=True)
                raise RuntimeError('WHEEL_SHA256_MISMATCH_'+x['name'])
            os.replace(part,final)
        paths.append(final)
    if not target.exists():
        subprocess.run([sys.executable,'-m','venv',str(target)],check=True)
    py=target/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    if not py.exists():raise RuntimeError('ISOLATED_VENV_PYTHON_MISSING')
    subprocess.run([str(py),'-m','pip','install','--no-index','--no-deps',
                    '--disable-pip-version-check',*[str(x) for x in paths]],check=True)
    check=subprocess.run([str(py),'-c',
          'import numpy,scipy,sklearn,joblib,threadpoolctl,psutil;'
          'print(numpy.__version__,scipy.__version__,sklearn.__version__,joblib.__version__,threadpoolctl.__version__,psutil.__version__)'],
          capture_output=True,text=True)
    if check.returncode!=0 or check.stdout.strip().split() != ['2.5.3','1.18.1','1.9.1','1.6.0','3.7.0','7.2.2']:
        raise RuntimeError('ISOLATED_RUNTIME_VERSION_PROBE_FAILED: '+check.stderr[-300:])
    print('PASS_ISOLATED_ORIGINAL_DECLARED_RUNTIME_ONLY',str(py))
    return 0

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--venv',required=True,type=Path)
    a=p.parse_args()
    try:raise SystemExit(install_runtime(a.venv))
    except Exception as exc:
        print('BLOCKED_RUNTIME_SETUP:',type(exc).__name__,str(exc),file=sys.stderr)
        raise SystemExit(4)
