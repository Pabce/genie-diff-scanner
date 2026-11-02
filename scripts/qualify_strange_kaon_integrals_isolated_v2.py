"""Import immutable v1 operators, prove ordinary direct value and true resume."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import subprocess
import threading
import time

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'audit/resume-tranche-2026-11-01/strange-kaon-integrals'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(path,data):
    tmp=Path(str(path)+'.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)
stop=threading.Event();state='preflight'
def pulse():
    while not stop.wait(20):print('NN guarded ordinary direct and source-bound resume:',state,flush=True)
threading.Thread(target=pulse,daemon=True).start()
try:
    prior=BASE/'isolated-v1';out=BASE/'isolated-v3';out.mkdir(exist_ok=True)
    old=json.loads((prior/'result.json').read_text());identity=json.loads((prior/'identity.json').read_text())
    assert old['passed'] and sha(prior/'operators.npz')==old['operators_sha256']
    assert all(sha(p)==h for p,h in identity['sources'].items()) and all(sha(p)==h for p,h in old['sources'].items())
    worker=ROOT/'scripts/strange_kaon_integrals_isolated_worker_v2.py'
    (out/'inputs.json').write_bytes((prior/'inputs.json').read_bytes())
    bridge=dict(operator_artifact=str(prior/'operators.npz'),operator_sha256=sha(prior/'operators.npz'),
        operator_result=str(prior/'result.json'),operator_result_sha256=sha(prior/'result.json'),
        operator_inputs=str(prior/'inputs.json'),input_sha256=sha(prior/'inputs.json'),
        physics_sources=old['sources'],worker_sha256=sha(worker),
        purpose='Reuse immutable completed v1 operators at exact input/core-source identity; add ordinary direct value and real checkpoint resume; no JIT/native replay')
    if (out/'bridge.json').exists():assert json.loads((out/'bridge.json').read_text())==bridge
    else:save(out/'bridge.json',bridge)
    for name in ('home','cwd','cache'):(out/name).mkdir(exist_ok=True)
    env=dict(PATH='/usr/bin:/bin',HOME=str(out/'home'),XDG_CACHE_HOME=str(out/'cache'),JAX_PLATFORMS='cpu',JAX_ENABLE_X64='true',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    commands=[]
    for mode in ('--checkpoint-only','direct','--resume-only'):
        state='waiting/running '+mode
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            command=[str(ROOT/'.venv/bin/python'),'-I',str(worker),str(out)]+([] if mode=='direct' else [mode]);commands.append(command)
            with (out/(mode.strip('-')+'.log')).open('a') as stream:
                r=subprocess.run(command,cwd=out/'cwd',env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=180)
            r.check_returncode()
        time.sleep(2)
    direct=json.loads((out/'direct-result.json').read_text());resume=json.loads((out/'resume-result.json').read_text())
    assert direct['passed'] and direct['operator_evaluations']==0
    assert resume['passed'] and resume['ordinary_direct_evaluations']==resume['operator_evaluations']==0
    save(out/'result.json',dict(passed=True,ordinary_direct_value_error=direct['ordinary_direct_value_error'],
        native_or_completed_JIT_operator_replays=0,resume_computation_evaluations=0,
        commands=commands,sources={str(p):sha(p) for p in (Path(__file__),worker)},
        bridge_sha256=sha(out/'bridge.json'),direct_result_sha256=sha(out/'direct-result.json'),
        resume_result_sha256=sha(out/'resume-result.json'),
        stage_receipts={str(p):sha(p) for p in out.glob('stage-*.json')}))
    print('Ordinary direct and actual checkpoint resume checks complete; no completed operator replay',flush=True)
finally:stop.set()
