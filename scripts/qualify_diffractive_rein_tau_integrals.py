#!/usr/bin/env python3
"""Fresh adaptive-native two-step XML validation of the bounded tau DFR total."""
import argparse,json,time
from pathlib import Path
from direct_native_campaign import sha
from validate_diffractive_rein_crossings import campaign
from validate_diffractive_rein import inputs
from validate_coherent_rs import reuse_native
from validate_mec_empirical_reweight import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1]
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--pilot',type=Path,required=True);args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True);pilot=args.pilot.resolve();base=pilot.parent;start=time.monotonic()
 assert json.loads((pilot/'summary.json').read_text())['passed_value']
 fine=json.loads((base/'tau-support-panels-v3/order-64.json').read_text());assert fine['value_refinement']<2e-6 and fine['gradient_refinement']<2e-5
 paths=[Path(__file__),ROOT/'scripts/validate_diffractive_rein_crossings.py',ROOT/'reference/diffractive_rein_crossings.cxx',pilot/'summary.json',base/'tau-support-panels-v3/identity.json',base/'tau-support-panels-v3/order-48.json',base/'tau-support-panels-v3/order-64.json']
 paths += [ROOT/'src/genie_diff_scanner/models'/p for p in ('diffractive_rein.py','diffractive_rein_integrals.py','diffractive_rein_split_integrals.py','mec_map_roots.py','inelastic_phase_space.py')]
 old=json.loads((base/'tau-support-panels-v3/identity.json').read_text())
 for p in paths:
  if str(p.relative_to(ROOT)) in old:assert sha(p)==old[str(p.relative_to(ROOT))]
 sources={str(p.relative_to(ROOT)):sha(p) for p in paths};ip=out/'sources.json'
 if ip.exists():assert json.loads(ip.read_text())==sources
 atomic_json(ip,sources)
 with Slot():
  import jax
  jax.config.update('jax_enable_x64',True)
  import jax.numpy as jnp
  from genie_diff_scanner.models import diffractive_rein_split_integrals as model
  native=campaign(out);reuse_native(native,pilot)
  row=[16,1,5.,1e-10,2000000,0.,5];nominal=native('ReinDFR',[row]);p,table,c,pc=inputs(nominal[0]);p={k:float(v) for k,v in p.items()}
  opts=dict(mass=nominal[1]['mass'],lepton_mass=nominal[1]['lepton_mass'],current='CC',table=table,constants=c,phase_constants=pc,t_order=64,p_order=64)
  fn=jax.jit(lambda pp:(model.integral(pp,5.,**opts).value,model.reduced_nodes(pp,5.,**opts).roots_regular))
 checks=[]
 for key in p:
  path=out/('coordinate-'+key.replace('::','-')+'.json')
  if path.exists():checks.extend(json.loads(path.read_text()));print('Resume tau XML',key,flush=True);continue
  records=[]
  for fraction in (2e-4,5e-5):
   pair=[];step=fraction*max(abs(p[key]),.1)
   for sign in (-1,1):
    with Slot():
     assert sources=={str(q.relative_to(ROOT)):sha(q) for q in paths};changed=dict(p);changed[key]+=sign*step
     overrides={'model::DFR-Ma':changed['DFR-Ma'],'model::DFR-Beta':changed['DFR-Beta'],'phase::DFR-t-max':changed['phase::DFR-t-max'],'integrator::DFR-t-max':changed['phase::DFR-t-max']}
     print('Tau XML native',key,fraction,sign,flush=True);raw=native('ReinDFR',[row],overrides);header,r=raw
     assert header['registry']['DFR-Ma']['value']==changed['DFR-Ma'] and header['registry']['DFR-Beta']['value']==changed['DFR-Beta']
     assert header['phase_registry']['DFR-t-max']['value']==header['integrator_registry']['DFR-t-max']['value']==changed['phase::DFR-t-max']
     assert r['status']==0 and all(panel['status']==0 and panel['evaluations']<panel['cap'] for panel in r['panels'])
     value,regular=fn({k:jnp.asarray(v,dtype=jnp.float64) for k,v in changed.items()});value=float(value);regular=bool(regular);relative=abs(value-r['value'])/abs(value)
     assert regular and relative<2e-6
     record=dict(parameters=changed,overrides=overrides,pure=value,native=r,relative_native_error=relative,roots_regular=regular)
     atomic_json(out/f"fd-{key.replace('::','-')}-{fraction}-{sign}.json",record);pair.append(record)
   fd=(pair[1]['native']['value']-pair[0]['native']['value'])/(2*step);ad=fine['gradient'][key];scale=max(abs(p[key]),.1)/abs(fine['value']);error=abs(fd-ad)*scale
   # Report the native estimate separately; it is not a rigorous bound.
   uncertainty=(pair[0]['native']['error']+pair[1]['native']['error'])/(2*step)*scale
   rec=dict(key=key,fraction=fraction,step=step,ad=ad,native_fd=fd,scaled_error=error,scaled_native_estimated_error=uncertainty)
   records.append(rec);atomic_json(out/('progress-'+key.replace('::','-')+'.json'),records);print('Tau XML check',rec,flush=True)
   assert error<2e-5 and uncertainty<4e-6,'Retained failed native FD or error estimate'
  atomic_json(path,records);checks.extend(records)
 assert sources=={str(q.relative_to(ROOT)):sha(q) for q in paths}
 passed=len(checks)==6 and max(x['scaled_error'] for x in checks)<2e-5
 atomic_json(out/'summary.json',dict(passed=passed,scope='E5 nu_tau CC stationary free H1 current-state total; explicit shared phase/integrator tmax; support-crossing pure rule64 versus independent adaptive native profile; no default DFRXSec or general geometry derivative claim',sources=sources,parameters=p,value=fine['value'],gradient=fine['gradient'],rule=[64,64],refinement_rule=[48,48],value_refinement=fine['value_refinement'],gradient_refinement=fine['gradient_refinement'],checks=checks,native_new=native.calls,native_reused=native.cached,seconds=time.monotonic()-start))
 assert passed
if __name__=='__main__':main()
