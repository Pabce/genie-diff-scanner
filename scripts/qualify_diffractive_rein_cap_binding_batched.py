#!/usr/bin/env python3
"""Two-step fresh-native XML proof with independently bound DFR t-cap consumers."""
from pathlib import Path
import argparse,json,time
from direct_native_campaign import sha
from validate_diffractive_rein_reduced import campaign
from validate_diffractive_rein import inputs
from validate_coherent_rs import reuse_native
from validate_mec_empirical_reweight import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1]
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--pilot',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--reuse',type=Path);args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True);pilot=args.pilot.resolve();start=time.monotonic();report=json.loads((pilot/'summary.json').read_text());assert report['passed']
 paths=[Path(__file__),ROOT/'scripts/validate_diffractive_rein_reduced.py',ROOT/'src/genie_diff_scanner/models/diffractive_rein.py',ROOT/'src/genie_diff_scanner/models/diffractive_rein_integrals.py',ROOT/'src/genie_diff_scanner/models/inelastic_phase_space.py',ROOT/'reference/diffractive_rein_reduced.cxx',pilot/'summary.json']
 fine=[]
 for a,b in ((.3,.35),(.35,.3)):
  path=pilot/f'phase{a}-integrator{b}-order96.json';paths.append(path);fine.append(json.loads(path.read_text()))
 sources={str(p.relative_to(ROOT)):sha(p) for p in paths};ip=out/'sources.json'
 if ip.exists():assert json.loads(ip.read_text())==sources
 atomic_json(ip,sources)
 for r in report['refinements']:assert r['value_refinement']<2e-6 and r['gradient_refinement']<2e-5
 with Slot():
  import jax
  jax.config.update('jax_enable_x64',True)
  import jax.numpy as jnp
  from genie_diff_scanner.models import diffractive_rein_integrals as m
  native=campaign(out);reuse_native(native,pilot);reuse_native(native,args.reuse)
 checks=[];adaptive=[]
 for case,f in enumerate(fine):
  p=f['parameters'];_,table,c,pc=inputs(f['header']);opts=dict(mass=f['native']['mass'],lepton_mass=f['native']['lepton_mass'],current='CC',table=table,constants=c,phase_constants=pc,shared_tmax=False,t_order=96,p_order=96)
  fn=jax.jit(lambda pp:m.integral(pp,3.,**opts).value)
  for key in p:
   path=out/f"case{case}-coordinate-{key.replace('::','-')}.json"
   if path.exists():checks.extend(json.loads(path.read_text()));print('Resume independent caps',case,key,flush=True);continue
   records=[]
   with Slot():
    for frac in (2e-4,5e-5):
     step=frac*max(abs(p[key]),.1);pair=[]
     for sign in (-1,1):
      assert sources=={str(q.relative_to(ROOT)):sha(q) for q in paths};changed=dict(p);changed[key]+=sign*step
      overrides={'model::DFR-Ma':changed['DFR-Ma'],'model::DFR-Beta':changed['DFR-Beta'],'phase::DFR-t-max':changed['phase::DFR-t-max'],'integrator::DFR-t-max':changed['integrator::DFR-t-max']}
      raw=native('ReinDFR',[[14,1,3.,96,96,0.,4]],overrides);h,r=raw
      assert h['phase_registry']['DFR-t-max']['value']==changed['phase::DFR-t-max'] and h['integrator_registry']['DFR-t-max']['value']==changed['integrator::DFR-t-max']
      assert h['registry']['DFR-Ma']['value']==changed['DFR-Ma'] and h['registry']['DFR-Beta']['value']==changed['DFR-Beta']
      value=float(fn({k:jnp.asarray(v,dtype=jnp.float64) for k,v in changed.items()}));error=abs(value-r['value'])/abs(value);assert error<3e-11
      atomic_json(out/f"case{case}-fd-{key.replace('::','-')}-{frac}-{sign}.json",dict(parameters=changed,overrides=overrides,pure=value,native=r,relative_native_error=error));pair.append(r['value'])
     fd=(pair[1]-pair[0])/(2*step);ad=f['gradient'][key];error=abs(fd-ad)*max(abs(p[key]),.1)/abs(f['value']);rec=dict(case=case,key=key,fraction=frac,step=step,ad=ad,native_fd=fd,scaled_error=error);records.append(rec);atomic_json(out/f"case{case}-progress-{key.replace('::','-')}.json",records);print('Independent caps XML',rec,flush=True);assert error<2e-5
   atomic_json(path,records);checks.extend(records)
  result=[]
  for tol in (1e-5,1e-7):
   with Slot():
    overrides={'phase::DFR-t-max':p['phase::DFR-t-max'],'integrator::DFR-t-max':p['integrator::DFR-t-max']};r=native('ReinDFR',[[14,1,3.,tol,500000,0.,5]],overrides)[1]
    assert r['status']==0 and all(x['status']==0 and x['evaluations']<x['cap'] for x in r['panels']);result.append(r);atomic_json(out/f'case{case}-adaptive.json',result)
  relative=abs(result[-1]['value']-f['value'])/abs(f['value']);assert relative<2e-6;adaptive.append(dict(case=case,results=result,relative_error=relative))
 assert sources=={str(q.relative_to(ROOT)):sha(q) for q in paths};passed=len(checks)==16
 atomic_json(out/'summary.json',dict(passed=passed,scope='E3 numu CC free-H1 current-state totals; independently configured phase/integrator caps (.3,.35) and (.35,.3); all four continuous consumer coordinates',sources=sources,cases=fine,checks=checks,adaptive=adaptive,native_new=native.calls,native_reused=native.cached,seconds=time.monotonic()-start));assert passed
if __name__=='__main__':main()
