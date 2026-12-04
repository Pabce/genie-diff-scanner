"""Launch guarded fresh-HOME -I stages and demonstrate real zero-evaluation resume."""
from pathlib import Path
import argparse,fcntl,hashlib,json,os,subprocess,threading,time
ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
 t=Path(str(p)+'.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');t.replace(p)
def main():
 p=argparse.ArgumentParser();p.add_argument('--pure',required=True);p.add_argument('--output',required=True);a=p.parse_args();pure=Path(a.pure).resolve();out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
 stop=threading.Event();state={'unit':'preflight'}
 def pulse():
  while not stop.wait(20):print('NP/PP guarded stages',state['unit'],'; completed stages source-bound and resumable',flush=True)
 threading.Thread(target=pulse,daemon=True).start()
 try:
  import numpy as np
  fixture=json.loads((pure/'inputs.json').read_text());identity=json.loads((pure/'identity.json').read_text());assert all(sha(p)==h for p,h in identity['sources'].items());comp=json.loads((pure/'comparison.json').read_text());assert comp['passed']
  order=comp['orders'][-1];datafile=pure/('rule-'+'-'.join(map(str,order))+'.npz');assert sha(datafile)==json.loads(datafile.with_suffix('.json').read_text())['sha256'];data=np.load(datafile)
  inputs=dict(**fixture,vector=data['vector'].tolist(),scales=data['scales'].tolist(),value=float(data['value']),jacobian=data['jacobian'].tolist(),order=order)
  if (out/'inputs.json').exists():assert json.loads((out/'inputs.json').read_text())==inputs
  else:save(out/'inputs.json',inputs)
  for name in ('home','cwd','cache'):(out/name).mkdir(exist_ok=True)
  worker=ROOT/'scripts/strange_kaon_reaction_integrals_isolated_worker.py'
  receipt=dict(worker_sha256=sha(worker),input_sha256=sha(out/'inputs.json'),physics_sources={**identity['sources'],**{str(p):sha(p) for p in [ROOT/'src/genie_diff_scanner/__init__.py',ROOT/'src/genie_diff_scanner/models/__init__.py',*sorted((ROOT/'src/genie_diff_scanner/core').glob('*.py'))]}},pure_rule_sha256=sha(datafile),launcher_sha256=sha(__file__))
  if (out/'identity.json').exists():assert json.loads((out/'identity.json').read_text())==receipt
  else:save(out/'identity.json',receipt)
  env=dict(PATH='/usr/bin:/bin',HOME=str(out/'home'),XDG_CACHE_HOME=str(out/'cache'),JAX_PLATFORMS='cpu',JAX_ENABLE_X64='true',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
  for mode in ('ordinary-direct','jit','full-jacobian','jvp','full-vjp','resume'):
   state['unit']='waiting/running '+mode
   with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX);start=time.monotonic();command=[str(ROOT/'.venv/bin/python'),'-I',str(worker),str(out)]+(['--resume-only'] if mode=='resume' else ['--stage',mode])
    with (out/(mode+'.log')).open('a') as stream:r=subprocess.run(command,cwd=out/'cwd',env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=360)
    r.check_returncode();save(out/(mode+'-run.json'),dict(command=command,seconds=time.monotonic()-start,environment=env))
   time.sleep(2)
  result=json.loads((out/'resume-result.json').read_text());assert result['passed'] and result['model_operator_evaluations']==0
  print('Guarded operators and zero-evaluation resume complete',flush=True)
 except Exception:
  import traceback
  save(out/'failure.json',dict(state=state,traceback=traceback.format_exc()));raise
 finally:stop.set()
if __name__=='__main__':main()
