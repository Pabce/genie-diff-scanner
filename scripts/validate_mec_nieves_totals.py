#!/usr/bin/env python3
"""Native MECXSec total-domain diagnostic, separate from fixed-rule acceptance."""
import argparse,fcntl,json,time
from dataclasses import replace
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from validate_mec_nieves import ROOT,GENIE
from validate_mec_nieves_integrals import load_fixture
from direct_native_campaign import DirectCampaign,sha
from genie_diff_scanner.models import mec_nieves_integrals as integral
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
 with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
  while True:
   try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
   except BlockingIOError:print('Nieves total waiting for shared lock',flush=True);time.sleep(10)
  start=time.monotonic()
  identity=json.loads((ROOT/'audit/full-port-execution-2026-10-31/mec-general/nieves-v2/identity.json').read_text())
  sources=[Path(s) for s in identity['files'] if s.endswith(('.cxx','.h','.dat'))]
  sources += [ROOT/'reference/mec_nieves_total.cxx',ROOT/'out/reference/mec-nieves-total-build-command.json',GENIE/'src/Physics/Multinucleon/XSection/MECXSec.cxx',GENIE/'src/Framework/Interaction/KPhaseSpace.cxx']
  native=DirectCampaign(args.out,ROOT/'out/reference/mec_nieves_total',sources,genie=GENIE)
  fixtures=json.loads((ROOT/'audit/full-port-execution-2026-10-31/mec-general/nieves-v2/fixtures.json').read_text())['cases']
  rows=[[1000060120,14,'CC','inclusive',1.],[1000180400,14,'CC','inclusive',2.],[1000180400,-14,'NC','delta_pn',2.]]
  raw=native('NievesTotal',rows);meta=raw[0];qmax=float(meta['integrator_registry']['NSV-Q3Max']['value']);records=[]
  for row,ref in zip(rows,raw[1:]):
   fixture=next(f for f in fixtures if all(f['native'][key]==value for key,value in zip(('target','probe','current','channel'),row[:4])))
   _,profile,bundle,p=load_fixture(fixture,shifter=False);profile=replace(profile,signed_response=True);p['NSV-Q3Max']=jnp.asarray(qmax)
   vals=[]
   for order in (4,6):
    print(f'Nieves native-domain {row}: rule {order}',flush=True)
    rule=gauss_legendre(order);fn=jax.jit(lambda pp:integral.native_total(bundle,profile,pp,row[4],rule,threshold_energy=ref['threshold']).total)
    value=float(fn(p));vals.append(value);assert np.isfinite(value) and value>0
   record=dict(profile=row,signed_response=True,invalid_as_probability_if_any_point_negative=True,parameters={k:float(v) for k,v in p.items()},threshold=ref['threshold'],native=ref['value'],standalone=vals[-1],standalone_relative_refinement=abs(vals[0]/vals[1]-1),native_relative_difference=abs(ref['value']/vals[-1]-1),numerical_native=meta['integrator_registry'],qualified=False)
   records.append(record);atomic_json(args.out/'totals.json',records)
   print(f'Nieves total diagnostic: quadrature relative {record["standalone_relative_refinement"]:.3g}, native MC difference {record["native_relative_difference"]:.3g}',flush=True)
  paths=[Path(__file__),ROOT/'src/genie_diff_scanner/models/mec_nieves_integrals.py',ROOT/'src/genie_diff_scanner/models/mec_nieves.py',ROOT/'src/genie_diff_scanner/models/tensor_valencia.py']
  atomic_json(args.out/'summary.json',dict(diagnostic_complete=True,qualified=False,source_hashes={str(p.relative_to(ROOT)):sha(p) for p in paths},new_native=native.calls,reused_native=native.cached,seconds=time.monotonic()-start,limitation='Native MECXSec numerical MC comparison; fixed-rule native integral and XML FD acceptance remain required'))
if __name__=='__main__':main()
