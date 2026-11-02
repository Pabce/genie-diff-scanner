"""Launch the explicit-fixture NN operators in a minimal guarded -I process."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(path,data):
    tmp=Path(str(path)+'.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)
parser=argparse.ArgumentParser();parser.add_argument('--pure',required=True);parser.add_argument('--output',required=True);args=parser.parse_args()
pure=Path(args.pure).resolve();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
stop=threading.Event()
def pulse():
    while not stop.wait(20):print('NN full-support guarded -I operators waiting/running; full-Jac checkpoint configured',flush=True)
threading.Thread(target=pulse,daemon=True).start()
try:
    fixture=json.loads((pure/'inputs.json').read_text());identity=json.loads((pure/'identity.json').read_text())
    assert all(sha(p)==h for p,h in identity['sources'].items())
    comp=json.loads((pure/'comparison.json').read_text());assert comp['passed'] and comp['componentwise_refinement_pair']
    import numpy as np
    order=comp['orders'][-1];datafile=pure/('rule-'+'-'.join(map(str,order))+'.npz');data=np.load(datafile)
    assert sha(datafile)==json.loads(datafile.with_suffix('.json').read_text())['sha256']
    inputs=dict(**fixture,vector=data['vector'].tolist(),scales=data['scales'].tolist(),value=float(data['value']),jacobian=data['jacobian'].tolist(),order=order)
    save(out/'inputs.json',inputs)
    for name in ('home','cwd','cache'): (out/name).mkdir(exist_ok=True)
    worker=ROOT/'scripts/strange_kaon_integrals_isolated_worker.py'
    receipt=dict(sources={**identity['sources'],str(Path(__file__)):sha(__file__),str(worker):sha(worker)},input_sha256=sha(out/'inputs.json'),pure_rule_sha256=sha(datafile))
    if (out/'identity.json').exists():assert json.loads((out/'identity.json').read_text())==receipt
    else:save(out/'identity.json',receipt)
    if (out/'result.json').exists():
        r=json.loads((out/'result.json').read_text());assert r['passed'] and r['input_sha256']==receipt['input_sha256'] and r['operators_sha256']==sha(out/'operators.npz')
        assert all(sha(p)==h for p,h in receipt['sources'].items());print('Verified guarded NN operators checkpoint',flush=True)
    else:
        env=dict(PATH='/usr/bin:/bin',HOME=str(out/'home'),XDG_CACHE_HOME=str(out/'cache'),JAX_PLATFORMS='cpu',JAX_ENABLE_X64='true',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        command=[str(ROOT/'.venv/bin/python'),'-I',str(worker),str(out)]
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);start=time.monotonic()
            with (out/'stdout.log').open('w') as stream:r=subprocess.run(command,cwd=out/'cwd',env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=180)
            r.check_returncode();assert json.loads((out/'result.json').read_text())['passed']
            assert all(sha(p)==h for p,h in receipt['sources'].items())
            save(out/'run.json',dict(passed=True,command=command,seconds=time.monotonic()-start,environment=env,result_sha256=sha(out/'result.json')))
        time.sleep(2)
    print('Guarded full-support NN operators complete',flush=True)
finally:stop.set()
