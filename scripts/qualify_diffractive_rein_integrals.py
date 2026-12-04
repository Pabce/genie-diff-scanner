#!/usr/bin/env python3
"""Fresh-native two-step XML check of explicit shared-cap muon DFR totals."""
import argparse,json,time
from pathlib import Path
from direct_native_campaign import sha
from validate_diffractive_rein_reduced import campaign
from validate_diffractive_rein import inputs
from validate_coherent_rs import reuse_native
from validate_mec_empirical_reweight import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1]
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--pilot',required=True,type=Path);args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True);pilot=args.pilot.resolve();start=time.monotonic()
 paths=[Path(__file__),ROOT/'scripts/validate_diffractive_rein_reduced.py',ROOT/'src/genie_diff_scanner/models/diffractive_rein.py',ROOT/'src/genie_diff_scanner/models/diffractive_rein_integrals.py',ROOT/'src/genie_diff_scanner/models/inelastic_phase_space.py',ROOT/'src/genie_diff_scanner/core/contracts.py',ROOT/'reference/diffractive_rein_reduced.cxx',pilot/'summary.json',pilot/'order-64.json',pilot/'order-96.json']
 sources={str(p.relative_to(ROOT)):sha(p) for p in paths};identity=out/'source-identity.json'
 if identity.exists():assert json.loads(identity.read_text())==sources
 atomic_json(identity,sources);summary=json.loads((pilot/'summary.json').read_text());fine=json.loads((pilot/'order-96.json').read_text())[:2];coarse=json.loads((pilot/'order-64.json').read_text())[:2]
 gates=json.loads((ROOT/'audit/full-port-execution-2026-10-31/diffractive/integral-qualification-budgets.json').read_text());atomic_json(out/'budgets.json',gates)
 for a,b,r in zip(fine,coarse,summary['refinements']):
  assert r['value']<2e-6 and r['gradient']<2e-5
  assert a['parameters']==b['parameters']
 p=fine[0]['parameters'];assert fine[1]['parameters']==p;rows=[[14,int(r['current']=='CC'),r['energy'],96,96,0.,4] for r in fine]
 with Slot():
  import jax
  jax.config.update('jax_enable_x64',True)
  import jax.numpy as jnp
  from genie_diff_scanner.models import diffractive_rein_integrals as m
  native=campaign(out);reuse_native(native,pilot)
  raw=native('ReinDFR',rows);pp,table,c,pc=inputs(raw[0]);assert {k:float(v) for k,v in pp.items()}==p
  fns=[]
  for expected,r in zip(fine,raw[1:]):
   assert abs(r['value']-expected['pure'])<3e-11*abs(expected['pure'])
   opts=dict(mass=r['mass'],lepton_mass=r['lepton_mass'],current=expected['current'],table=table,constants=c,phase_constants=pc)
   fns.append(jax.jit(lambda params,e=expected['energy'],o=opts:m.integral(params,e,t_order=96,p_order=96,**o).value))
 checks=[]
 for key in p:
  path=out/('coordinate-'+key.replace('::','-')+'.json')
  if path.exists():checks.extend(json.loads(path.read_text()));print('Resume DFR total XML',key,flush=True);continue
  records=[]
  for frac in (2e-4,5e-5):
   with Slot():
    assert sources=={str(f.relative_to(ROOT)):sha(f) for f in paths};step=frac*max(abs(p[key]),.1);pair=[]
    for sign in (-1,1):
     changed=dict(p);changed[key]+=sign*step
     overrides={'model::DFR-Ma':changed['DFR-Ma'],'model::DFR-Beta':changed['DFR-Beta'],'phase::DFR-t-max':changed['phase::DFR-t-max'],'integrator::DFR-t-max':changed['phase::DFR-t-max']}
     result=native('ReinDFR',rows,overrides);header=result[0]
     assert header['registry']['DFR-Ma']['value']==changed['DFR-Ma'] and header['registry']['DFR-Beta']['value']==changed['DFR-Beta']
     assert header['phase_registry']['DFR-t-max']['value']==header['integrator_registry']['DFR-t-max']['value']==changed['phase::DFR-t-max']
     pure=[float(fn({k:jnp.asarray(v,dtype=jnp.float64) for k,v in changed.items()})) for fn in fns];nv=[r['value'] for r in result[1:]]
     assert all(abs(a-b)<3e-11*abs(a) for a,b in zip(pure,nv))
     label=f"fd-{key.replace('::','-')}-{frac}-{sign}.json";atomic_json(out/label,dict(parameters=changed,overrides=overrides,pure=pure,native=nv));pair.append(nv)
    for i,f in enumerate(fine):
     fd=(pair[1][i]-pair[0][i])/(2*step);ad=f['gradient'][key];error=abs(fd-ad)*max(abs(p[key]),.1)/abs(f['pure']);record=dict(key=key,fraction=frac,step=step,case=i,current=f['current'],energy=f['energy'],ad=ad,native_fd=fd,scaled_error=error);records.append(record);print('DFR total XML',key,frac,f['current'],'scaled',error,flush=True)
    atomic_json(out/('progress-'+key.replace('::','-')+'.json'),records)
  atomic_json(path,records);checks.extend(records)
 # Independent adaptive profile for each accepted current, at two tolerances.
 adaptive=[]
 for i,f in enumerate(fine):
  record=[]
  for tol in (1e-5,1e-7):
   with Slot():
    r=native('ReinDFR',[[14,int(f['current']=='CC'),f['energy'],tol,500000,0.,5]])[1];assert r['status']==0 and all(p['status']==0 and p['evaluations']<p['cap'] for p in r['panels']);record.append(r)
    atomic_json(out/f'adaptive-{i}.json',record)
  err=abs(record[-1]['value']-f['pure'])/abs(f['pure']);assert err<2e-6;adaptive.append(dict(current=f['current'],relative_error=err,results=record))
 assert sources=={str(f.relative_to(ROOT)):sha(f) for f in paths}
 passed=len(checks)==12 and max(r['scaled_error'] for r in checks)<2e-5
 atomic_json(out/'summary.json',dict(passed=passed,scope='Two muon E3 stationary free-H1 CC/NC current-state totals; explicit shared phase/integrator tmax binding; no tau or default history-dependent Integral claim',sources=sources,parameters=p,rule=[96,96],refinement_rule=[64,64],checks=checks,adaptive=adaptive,native_new=native.calls,native_reused=native.cached,seconds=time.monotonic()-start))
 assert passed,'Preserved two-step native FD failure; do not promote'
if __name__=='__main__':main()
