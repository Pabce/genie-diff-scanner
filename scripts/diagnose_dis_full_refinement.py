#!/usr/bin/env python3
"""Separate outer, inner and panel refinement without new native executions."""
import fcntl,gzip,json,threading,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from genie_diff_scanner.assets.grv98 import load,prepare
from genie_diff_scanner.core import Current,Target
from genie_diff_scanner.models import dis_native_total_integrals as di
from genie_diff_scanner.inventory.native import atomic_json
from validate_dis_general import ROOT,GENIE,parameters,options
from direct_native_campaign import sha,digest

def main():
 source=ROOT/'audit/full-port-execution-2026-10-31/dis-general/full-CC-xml-pilot-v3';out=ROOT/'audit/full-port-execution-2026-10-31/dis-general/full-CC-refinement-diagnostic-v1';out.mkdir(exist_ok=True)
 candidates=[]
 for f in (source/'cache').glob('*.json'):
  r=json.loads(f.read_text())
  if len(r['request']['rows'])==1:candidates.append(f)
 assert len(candidates)==1
 receipt=candidates[0];r=json.loads(receipt.read_text());payload=receipt.with_suffix('.json.gz');assert sha(payload)==r['output_sha256'];raw=json.loads(gzip.decompress(payload.read_bytes()))
 p=parameters(raw[0],'QPM');opts=dict(target=Target(1000060120,12,6),hit_pdg=2212,probe_pdg=14,current=Current.CC,mass=.938272081,nucleon_mass=.938272081,lepton_mass=raw[1]['lepton_mass'],**options(raw[0],'QPM'));opts['phase_space']=opts['phase_space']._replace(em_q2_min=raw[1]['em_q2_min'])
 grid=prepare(load(GENIE/'data/evgen/pdfs/GRV98lo_patched.LHgrid'))
 paths=[Path(__file__)]+[ROOT/'src/genie_diff_scanner/models'/n for n in ('dis_native_total_integrals.py','dis_native_total.py','dis_integrals.py','dis_general.py','charm_dis.py','dis_structure.py','inelastic_phase_space.py')]
 identity=dict(sources={str(f.relative_to(ROOT)):sha(f) for f in paths},source_receipt=sha(receipt),parameters=p,options=repr(opts));ih=digest(identity)
 ip=out/'identity.json'
 if ip.exists():assert json.loads(ip.read_text())==identity
 atomic_json(ip,identity);results=[]
 for qo,xo,panels in ((8,8,12),(16,8,12),(8,16,12),(16,16,12),(24,24,24),(32,32,24),(48,32,48)):
  checkpoint=out/f'rule-{qo}-{xo}-{panels}.json'
  if checkpoint.exists():
   record=json.loads(checkpoint.read_text());assert record['identity']==ih;results.append(record);continue
  print(f'Pure full DIS diagnostic q{qo}/x{xo}/panels{panels}',flush=True);start=time.monotonic()
  fn=lambda par:di.integral(grid,par,10.,q_order=qo,x_order=xo,log_panels=panels,**opts)
  value,gradient=jax.jit(jax.value_and_grad(fn))(p);value=float(value);gradient=jax.tree_util.tree_map(float,gradient)
  assert np.isfinite(value) and all(np.isfinite(v) for c in gradient.values() for v in c.values())
  record=dict(identity=ih,q_order=qo,x_order=xo,log_panels=panels,value=value,gradient=gradient,seconds=time.monotonic()-start)
  atomic_json(checkpoint,record);results.append(record);print(f'Completed {value:.15g} in {record["seconds"]:.1f}s',flush=True)
 assert identity['sources']=={str(f.relative_to(ROOT)):sha(f) for f in paths}
 a,b=results[-2:];dv=abs(a['value']-b['value'])/abs(b['value']);dg=max(abs(a['gradient'][c][k]-b['gradient'][c][k])*max(abs(v),.1)/abs(b['value']) for c in p for k,v in p[c].items())
 atomic_json(out/'summary.json',dict(diagnostic_complete=True,qualified=False,refinement_value=dv,refinement_gradient=dg,rules=results))
 print(f'Final diagnostic refinement value={dv}, gradient={dg}; no qualification claim',flush=True)

if __name__=='__main__':
 stop=threading.Event()
 def pulse():
  while not stop.wait(15):print('DIS refinement diagnosis waiting/running; completed rules saved',flush=True)
 threading.Thread(target=pulse,daemon=True).start()
 try:
  with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
   print('DIS refinement diagnosis waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main()
 finally:stop.set()
