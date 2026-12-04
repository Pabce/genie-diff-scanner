#!/usr/bin/env python3
"""Bounded ordinary-wrapper support chart proof; no microscopic density calls."""
from pathlib import Path
import argparse,json,threading,time
import numpy as np
from direct_native_campaign import DirectCampaign,sha
from validate_coherent_ar_dependencies import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev');BASE=ROOT/'audit/full-port-execution-2026-10-31/coherent-ar'
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
 paths=[Path(__file__).resolve(),ROOT/'src/genie_diff_scanner/models/coherent_ar_total_geometry.py',ROOT/'src/genie_diff_scanner/models/coherent_ar_wrapper.py',ROOT/'tests/test_coherent_ar_total_geometry.py',BASE/'total-geometry-tests-v3/result.json'];sources={str(p):sha(p) for p in paths};test=json.loads((BASE/'total-geometry-tests-v3/result.json').read_text());assert test['passed'] and test['returncode']==0
 for p,h in test['files'].items():assert sha(p)==h
 identity=dict(sources=sources,scope='Full ordinary-wrapper support chart geometry only; native phase-space and validity methods, no current/XSec/Integral calls',targets=[[12,6],[40,18]],energies=[.1,.3,1.,8.],probes=[12,-12,14,-14,16,-16],currents=[0,1],unit_nodes=[.2,.5,.8],transfer_nodes=[.15,.5,.85],q2_gate=3e-12)
 ip=out/'processing-identity.json'
 if ip.exists():assert json.loads(ip.read_text())==identity
 atomic_json(ip,identity);stop=threading.Event()
 def pulse():
  while not stop.wait(20):print('AR support-chart proof queued/running; metadata/native vectors and pure nodes checkpointed',flush=True)
 threading.Thread(target=pulse,daemon=True).start()
 try:
  build=ROOT/'out/reference/coherent-ar-total-geometry-build-command.json';nativepaths=[ROOT/'reference/coherent_ar_total_geometry.cxx',ROOT/'reference/catalogue_json.h',build]
  nativepaths += [GENIE/'src'/p for p in ('Framework/Interaction/KPhaseSpace.cxx','Framework/Utils/KineUtils.cxx','Framework/EventGen/XSecAlgorithmI.cxx','Physics/Coherent/XSection/AlvarezRusoCOHPiPXSec.cxx','Physics/Coherent/XSection/ARConstants.cxx','Physics/Coherent/XSection/ARConstants.h','Framework/Conventions/Constants.h','Framework/Conventions/Controls.h')]
  with Slot():
   import jax
   jax.config.update('jax_enable_x64',True)
   from genie_diff_scanner.models import coherent_ar_total_geometry as m,coherent_ar_wrapper as wrapper
   native=DirectCampaign(out,ROOT/'out/reference/coherent_ar_total_geometry',nativepaths,genie=GENIE,timeout=60,native_profile=identity['scope'])
  seed=[[a,z,cc,p,e,e*.5,.2] for a,z in identity['targets'] for cc in identity['currents'] for p in identity['probes'] for e in identity['energies']]
  path=out/'metadata.json'
  if path.exists():raw=json.loads(path.read_text())
  else:
   with Slot():raw=native('AlvarezRusoGeometry',seed);atomic_json(path,raw)
  path=out/'points.json'
  if path.exists():points=json.loads(path.read_text())
  else:
   with Slot():
    header=raw[0];wc=wrapper.Constants(**header['wrapper_constants']);points=[]
    for row,r in zip(seed,raw[1:]):
     a,z,cc,p,e,*_=row;options=dict(target_mass=r['target_mass'],lepton_mass=r['lepton_mass'],direct_lepton_mass=r['direct_lepton_mass'],direct_pion_mass=r['direct_pion_mass'],hbar=header['hbar'],current='CC' if cc else 'NC',constants=wc);bounds=m.energy_bounds(e,**options);produced=wc.pion_mass if cc else wc.neutral_pion_mass;threshold=r['lepton_mass']+produced+(r['lepton_mass']+produced)**2/(2*r['target_mass']);assert abs(threshold-r['threshold'])<3e-15*max(threshold,1.) and r['xmin']==wc.epsilon and r['xmax']==1-wc.epsilon
     if int(bounds.value_status)!=0:continue
     np.testing.assert_allclose([bounds.lower,bounds.upper],[max(e*(1-r['ymax']),header['hbar']*r['direct_lepton_mass']),min(e*(1-r['ymin']),e-header['hbar']*r['direct_pion_mass'])],rtol=2e-12,atol=2e-15)
     for u in identity['unit_nodes']:
      for v in identity['transfer_nodes']:
       value=m.unit_square(e,u,v,**options)
       if int(value.value_status)==1:continue
       assert int(value.value_status)==0 and int(value.gradient_status)==7 and np.isfinite(value.measure) and value.measure>0
       points.append(dict(row=[a,z,cc,p,e,float(value.lepton_energy),float(value.cosine)],q2=float(value.q2),measure=float(value.measure),unit=[u,v],seed=row))
    assert points and len(points)>100;atomic_json(path,points);print('AR support-chart pure nodes checkpointed',len(points),flush=True)
  path=out/'mapped-native.json'
  if path.exists():mapped=json.loads(path.read_text())
  else:
   with Slot():mapped=native('AlvarezRusoGeometry',[p['row'] for p in points]);atomic_json(path,mapped)
  errors=[]
  for p,r in zip(points,mapped[1:]):
   assert r['valid_process'] and r['valid_kinematics'];error=abs(p['q2']-r['q2'])/max(abs(r['q2']),1e-8);assert error<identity['q2_gate'];errors.append(error)
  assert len(mapped)==len(points)+1 and all(sha(p)==h for p,h in sources.items());atomic_json(out/'summary.json',dict(passed=True,metadata_rows=len(seed),mapped_points=len(points),max_q2_scaled=max(errors),sources=sources,native_new=native.calls,native_reused=native.cached,scope=identity['scope'],limitations='Interior chart values only; no current or integrated density, no native numerical total, no geometry derivative certificate beyond six analytic tests.'))
  print('AR support chart value proof passed',len(points),max(errors),flush=True)
 finally:stop.set()
if __name__=='__main__':main()
