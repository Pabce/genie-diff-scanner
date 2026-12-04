#!/usr/bin/env python3
"""Observe native Bardin's truncated Li2 numerical profile before porting it."""
import argparse,fcntl,threading,time,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
stop=threading.Event()
def pulse():
 while not stop.wait(20):print('Bardin numerical diagnostic waiting/running; native batches checkpointed',flush=True)
threading.Thread(target=pulse,daemon=True).start()
try:
 with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
  print('Bardin diagnostic waiting for slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
  import numpy as np
  from scipy.special import spence
  from scipy.integrate import quad
  from direct_native_campaign import DirectCampaign,sha
  from genie_diff_scanner.inventory.native import atomic_json
  ap=argparse.ArgumentParser();ap.add_argument('--output',required=True,type=Path);args=ap.parse_args();out=args.output.resolve()
  genie=Path('/Users/pbarham/opt/genie-dev');audit=json.loads((ROOT/'audit/full-port-execution-2026-10-31/bardin/source-v1/findings.json').read_text())
  sources=[Path(p) for p in audit['source_hashes']]+[ROOT/'reference/bardin.cxx',ROOT/'out/reference/bardin-build-command.json']
  native=DirectCampaign(out,ROOT/'out/reference/bardin',sources,genie=genie,native_profile='ordinary_Bardin_factory; exact_compiled_Li2_observer_and_direct_IMD_y')
  z=np.array([-1e8,-1e5,-1000.,-10.,-.1,0.,.001,.1,.5,.9,.99999,1.]);raw=native('AUX',[[float(v)] for v in z])
  exact=spence(1-.01*z)-spence(1-.99*z);independent=np.array([quad(lambda t:np.log1p(-v*t)/t,.01,.99,epsabs=1e-11,epsrel=1e-12)[0] for v in z])
  np.testing.assert_allclose(exact,independent,rtol=2e-12,atol=1e-12)
  value=np.array([r['value'] for r in raw[1:]])
  atomic_json(out/'Li2-comparison.json',dict(z=z.tolist(),native=value.tolist(),converged=exact.tolist(),scipy_quad=independent.tolist(),absolute_error=abs(value-exact).tolist(),scaled_error=(abs(value-exact)/np.maximum(abs(exact),1.)).tolist()))
  print('Observed native truncated-Li2 max scaled error',float(np.max(abs(value-exact)/np.maximum(abs(exact),1.))),flush=True)
  c=raw[0]['constants'];me,mm=c['electron_mass'],c['muon_mass'];rows=[]
  for e in (5.,10.,11.,12.,20.,100.,1e4):
   r=mm*mm/(2*me*e);re=me/(2*e)
   for frac in (.01,.5,.99):
    y=1e-5+frac*max(0.,1-r-re-1e-5)
    for target,assume in [(1000010010,0),(1000060120,0),(1000060120,1)]:rows.append([target,e,y,assume,0])
  density=native('DENSITY',rows)
  atomic_json(out/'density-native.json',dict(rows=rows,metadata=density[0],values=density[1:]))
  atomic_json(out/'summary.json',dict(native_diagnostics_complete=True,pure_qualified=False,Li2_max_scaled_error=float(np.max(abs(value-exact)/np.maximum(abs(exact),1.))),density_points=len(rows),source_sha256=sha(Path(__file__)),native_identity=native.identity_hash))
finally:stop.set()
