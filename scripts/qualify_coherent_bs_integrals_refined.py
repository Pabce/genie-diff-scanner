#!/usr/bin/env python3
"""Four live XML coordinates with larger-cap independent adaptive BS totals."""
from pathlib import Path
import argparse,json,time
from direct_native_campaign import sha
from validate_coherent_bs_integrals import campaign
from validate_coherent_bs import inputs
from validate_coherent_rs import reuse_native
from validate_mec_empirical_reweight import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1]

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--pilot',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--reuse',type=Path);args=ap.parse_args();pilot=args.pilot.resolve();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
 report=json.loads((pilot/'summary.json').read_text());assert report['passed'];cases=report['cases']
 files=[Path(__file__),ROOT/'scripts/validate_coherent_bs_integrals.py',ROOT/'scripts/validate_coherent_bs.py',ROOT/'src/genie_diff_scanner/models/coherent_bs.py',ROOT/'src/genie_diff_scanner/models/coherent_bs_integrals.py',ROOT/'src/genie_diff_scanner/models/coherent_rs.py',ROOT/'reference/coherent_bs_integrals.cxx',ROOT/'audit/full-port-execution-2026-10-31/coherent-bs/source/pion-inputs.json',pilot/'summary.json'];sources={str(p.relative_to(ROOT)):sha(p) for p in files}
 processing=dict(sources=sources,fractions=[2e-4,5e-5],value_gate=3e-10,fd_gate=2e-5,adaptive_tolerances=[1e-5,1e-7],adaptive_requested_cap=1600000,adaptive_relative_gate=2e-6)
 ip=out/'processing-identity.json'
 if ip.exists():assert json.loads(ip.read_text())==processing
 atomic_json(ip,processing);data=json.loads(files[-2].read_text())
 with Slot():
  import jax
  jax.config.update('jax_enable_x64',True)
  import jax.numpy as jnp
  import numpy as np
  from genie_diff_scanner.models import coherent_bs_integrals as m
  native=campaign(out);reuse_native(native,pilot);reuse_native(native,args.reuse)
 checks=[];adaptive=[];inactive=[]
 for rs in (False,True):
  group=[c['fine'] for c in cases if c['use_rs_pion_xsec']==rs];assert len(group)==2
  functions=[];rows=[]
  for case in group:
   p,c,fit,table=inputs(case['header'],data);p['integrator::COH-Q2-max']=jnp.asarray(case['parameters']['integrator::COH-Q2-max'],dtype=jnp.float64)
   opts=dict(mass_number=12,target_mass=case['native']['target_mass'],lepton_mass=case['native']['lepton_mass'],current=case['current'],use_rs_pion_xsec=rs,fit=fit,nucleus_table=table,constants=c,y_order=case['order'],q_order=case['order'])
   functions.append(jax.jit(lambda pp,opts=opts:m.integral(pp,3.,**opts).value));rows.append([1000060120,14,int(case['current']=='CC'),3.,case['order'],case['order'],2])
  nominal=np.asarray([c['value'] for c in group]);ad={key:np.asarray([c['gradient'][key] for c in group]) for key in m.PARAMETER_KEYS}
  for key in m.PARAMETER_KEYS:
   checkpoint=out/f'response-{int(rs)}-{key.replace("::","-")}.json'
   if checkpoint.exists():checks.extend(json.loads(checkpoint.read_text()));print('Resume BS total XML',rs,key,flush=True);continue
   records=[]
   with Slot():
    assert sources=={str(q.relative_to(ROOT)):sha(q) for q in files}
    for frac in processing['fractions']:
     step=frac*max(abs(float(p[key])),.1);pair=[]
     for sign in (-1,1):
      value=float(p[key])+sign*step;pp=dict(p);pp[key]=jnp.asarray(value,dtype=jnp.float64);overrides={'model::COH-UseRSPionXSec':int(rs),(key if key.startswith('integrator::') else 'model::'+key):value};raw=native('BergerSehgal',rows,overrides)
      registry='integrator_registry' if key.startswith('integrator::') else 'registry';name=key.split('::')[-1];assert raw[0][registry][name]['value']==value
      actual=np.asarray([float(fn(pp)) for fn in functions]);expected=np.asarray([r['value'] for r in raw[1:]]);np.testing.assert_allclose(actual,expected,rtol=processing['value_gate'],atol=1e-28);pair.append(expected)
      atomic_json(out/f'response-{int(rs)}-fd-{key.replace("::","-")}-{frac}-{sign}.json',dict(parameters={k:float(v) for k,v in pp.items()},overrides=overrides,pure=actual.tolist(),native=expected.tolist(),metadata=raw[1:]))
     fd=(pair[1]-pair[0])/(2*step);err=abs(fd-ad[key])*max(abs(float(p[key])),.1)/abs(nominal);record=dict(use_rs_pion_xsec=rs,key=key,fraction=frac,step=step,native_fd=fd.tolist(),ad=ad[key].tolist(),scaled_error=err.tolist());records.append(record);atomic_json(out/f'response-{int(rs)}-progress-{key.replace("::","-")}.json',records);print('BS total XML',rs,key,frac,'scaled',err.tolist(),flush=True);assert max(err)<processing['fd_gate']
   atomic_json(checkpoint,records);checks.extend(records)
  # These native reads belong to COHXSec but are inactive in its non-FM path.
  with Slot():
   for key,value in [('COH-Q2-min',.4),('COH-t-max',.8)]:
    raw=native('BergerSehgal',rows,{'model::COH-UseRSPionXSec':int(rs),'integrator::'+key:value});assert raw[0]['integrator_registry'][key]['value']==value
    values=np.asarray([r['value'] for r in raw[1:]]);np.testing.assert_allclose(values,nominal,rtol=3e-10,atol=1e-28);inactive.append(dict(use_rs_pion_xsec=rs,key=key,override=value,values=values.tolist()))
   atomic_json(out/'inactive-controls.json',inactive)
  for case in group:
   entries=[]
   for tol in processing['adaptive_tolerances']:
    with Slot():
     assert sources=={str(q.relative_to(ROOT)):sha(q) for q in files};print('BS independent adaptive',rs,case['current'],tol,flush=True)
     raw=native('BergerSehgal',[[1000060120,14,int(case['current']=='CC'),3.,tol,processing['adaptive_requested_cap'],3]],{'model::COH-UseRSPionXSec':int(rs)});r=raw[1];entries.append(r);atomic_json(out/f'response-{int(rs)}-{case["current"]}-adaptive.json',entries)
     assert r['status']==0 and all(pan['status']==0 and pan['evaluations']<pan['cap'] for pan in r['panels'])
   relative=abs(entries[-1]['value']-case['value'])/abs(case['value']);assert relative<processing['adaptive_relative_gate'];adaptive.append(dict(use_rs_pion_xsec=rs,current=case['current'],results=entries,relative_error=relative));atomic_json(out/'adaptive-progress.json',adaptive)
  jax.clear_caches()
 assert len(checks)==16 and len(adaptive)==4 and sources=={str(q.relative_to(ROOT)):sha(q) for q in files}
 atomic_json(out/'summary.json',dict(passed=True,scope='E3 numu C12 CC/NC non-FM BS totals, both pion responses, four continuous XML consumer coordinates at two fresh-native FD steps',processing=processing,checks=checks,cases=cases,adaptive=adaptive,inactive_controls=inactive,native_new=native.calls,native_reused=native.cached,seconds=time.monotonic()-start))
 print('BS bounded total all-XML qualification passed',flush=True)
if __name__=='__main__':main()
