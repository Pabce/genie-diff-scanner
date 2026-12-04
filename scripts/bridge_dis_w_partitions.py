#!/usr/bin/env python3
"""Bridge unchanged default geometry after adding live W partition surfaces."""
import argparse,fcntl,gzip,json,subprocess,threading,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from genie_diff_scanner.assets.grv98 import load,prepare
from genie_diff_scanner.models import dis_integrals as di
from genie_diff_scanner.core import Target,Current
from genie_diff_scanner.inventory.native import atomic_json
from validate_dis_general import ROOT,GENIE,parameters,options
from direct_native_campaign import sha

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True,type=Path);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
 base=ROOT/'audit/full-port-execution-2026-10-31/dis-general/integrals-pilot-v2';previous=json.loads((base/'summary.json').read_text())
 source=ROOT/'src/genie_diff_scanner/models/dis_integrals.py';current=sha(source)
 old=subprocess.check_output(['git','show','537e327a:src/genie_diff_scanner/models/dis_integrals.py'])
 import hashlib
 assert hashlib.sha256(old).hexdigest()==previous['sources']['src/genie_diff_scanner/models/dis_integrals.py']
 (out/'previous_dis_integrals.py').write_bytes(old)
 grid=prepare(load(GENIE/'data/evgen/pdfs/GRV98lo_patched.LHgrid'));checks=[]
 for model in ('CHARM','QPM'):
  receipts=[(p,json.loads(p.read_text())) for p in (base/'cache').glob('*.json')]
  candidates=[(p,r) for p,r in receipts if r['request']['model']==model and len(r['request']['rows'])==1]
  assert len(candidates)==1;cpath,record=candidates[0]
  assert sha(cpath.with_suffix('.json.gz'))==record['output_sha256']
  raw=json.loads(gzip.decompress(cpath.with_suffix('.json.gz').read_bytes()));p=parameters(raw[0],model)
  opts=dict(target=Target(1000060120,12,6),hit_pdg=2212,probe_pdg=14,current=Current.CC,mass=.938272081,lepton_mass=raw[1]['lepton_mass'],**options(raw[0],model))
  fn=lambda par:di.integral(grid,par,20.,family=model,q_order=6,x_order=6,log_panels=3,q2_bounds=(.85,1.15),x_bounds=(.03,.2),**opts)
  print('Computing unchanged direct integral value/all-XML-gradient bridge '+model,flush=True)
  value,grad=jax.jit(jax.value_and_grad(fn))(p)
  golden=next(r for r in previous['profiles'] if r['profile'].startswith(model))['rules'][-1]
  np.testing.assert_array_equal(value,golden['value'])
  for c in p:
   for k in p[c]:np.testing.assert_array_equal(grad[c][k],golden['gradient'][c][k])
  checks.append(dict(model=model,value=float(value),columns=sum(len(v) for v in p.values()),bit_exact=True));atomic_json(out/'progress.json',checks)
 with (out/'tests.log').open('w') as stream:result=subprocess.run([str(ROOT/'.venv/bin/python'),'-m','pytest','-q','tests/test_dis_integrals.py','tests/test_dis_native_total.py','tests/test_dis_w_partitions.py'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
 print((out/'tests.log').read_text(),flush=True);result.check_returncode();assert sha(source)==current
 atomic_json(out/'summary.json',dict(passed=True,checks=checks,previous_source_sha256=hashlib.sha256(old).hexdigest(),source_sha256=current,tests_log_sha256=sha(out/'tests.log'),scope='Existing two direct CC bins/default geometry unchanged exactly; new W-partition geometry checked by independent analytic measures; KNO composition remains separate'))

if __name__=='__main__':
 stop=threading.Event()
 def pulse():
  while not stop.wait(15):print('DIS default-profile source bridge waiting/running; cached golden evidence preserved',flush=True)
 threading.Thread(target=pulse,daemon=True).start()
 try:
  with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
   print('DIS default-profile source bridge waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main()
 finally:stop.set()
