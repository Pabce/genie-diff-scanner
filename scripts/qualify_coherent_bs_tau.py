#!/usr/bin/env python3
"""Positive CC-tau extension: both signs, two nuclei and both BS responses."""
from pathlib import Path
import argparse,json,time
from direct_native_campaign import sha
from validate_coherent_bs import campaign,inputs
from validate_mec_empirical_reweight import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1]

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
 paths=[Path(__file__),ROOT/'scripts/validate_coherent_bs.py',ROOT/'src/genie_diff_scanner/models/coherent_bs.py',ROOT/'src/genie_diff_scanner/models/coherent_rs.py',ROOT/'reference/coherent_bs.cxx',ROOT/'audit/full-port-execution-2026-10-31/coherent-bs/source/pion-inputs.json'];sources={str(p.relative_to(ROOT)):sha(p) for p in paths}
 rows=[[target,pdg,1,e,q,y,0] for target in (1000060120,1000180400) for pdg in (16,-16) for e,q,y in ((5.,.4,.1),(10.,1.,.2),(20.,2.,.3))]
 steps={'COH-Ma':[2e-4,5e-5],'COH-Ro':[1.25e-5,3.125e-6],'CabibboAngle':[2e-4,5e-5]};identity=dict(sources=sources,rows=rows,steps=steps,value_gate=3e-11,fd_gate=3e-6,scope='Positive CC-tau point/XML extension, C12/Ar40 and both signs, both pion-response settings; no additional totals')
 ip=out/'processing-identity.json'
 if ip.exists():assert json.loads(ip.read_text())==identity
 atomic_json(ip,identity);data=json.loads(paths[-1].read_text())
 with Slot():
  import jax
  jax.config.update('jax_enable_x64',True)
  import jax.numpy as jnp
  import numpy as np
  from genie_diff_scanner.models import coherent_bs as m
  native=campaign(out)
 checks=[];nominals=[]
 for rs in (False,True):
  with Slot():
   assert sources=={str(p.relative_to(ROOT)):sha(p) for p in paths};raw=native('BergerSehgal',rows,{'model::COH-UseRSPionXSec':int(rs)});p,c,fit,table=inputs(raw[0],data);functions=[]
   for target in (1000060120,1000180400):
    selected=[(r,n) for r,n in zip(rows,raw[1:]) if r[0]==target];e,q,y,mt,ml=[jnp.asarray(a,dtype=jnp.float64) for a in ([r[3] for r,n in selected],[r[4] for r,n in selected],[r[5] for r,n in selected],[n['target_mass'] for r,n in selected],[n['lepton_mass'] for r,n in selected])]
    functions.append(jax.jit(lambda pp,e=e,q=q,y=y,mt=mt,ml=ml,target=target:m.density(pp,e,q,y,mass_number=(target//10)%1000,target_mass=mt,lepton_mass=ml,current='CC',use_rs_pion_xsec=rs,fit=fit,nucleus_table=table,constants=c).value))
   def function(pp):return jnp.concatenate([fn(pp) for fn in functions])
   value=np.asarray(function(p));ad={k:np.asarray(v) for k,v in jax.jacfwd(function)(p).items()};expected=np.asarray([r['value'] for r in raw[1:]]);assert np.all(expected>0) and all(np.isfinite(v).all() for v in ad.values());np.testing.assert_allclose(value,expected,rtol=identity['value_gate'],atol=1e-30)
   nominal=dict(use_rs_pion_xsec=rs,parameters={k:float(v) for k,v in p.items()},pure=value.tolist(),native=expected.tolist(),jacobian={k:v.tolist() for k,v in ad.items()},header=raw[0],metadata=raw[1:],rows=rows,maximum_relative=float(max(abs(value-expected)/expected)));atomic_json(out/f'response-{int(rs)}-nominal.json',nominal);nominals.append(nominal);print('Positive CC-tau native point profile',rs,len(value),'passed',flush=True)
  for key in m.PARAMETER_KEYS:
   cp=out/f'response-{int(rs)}-{key}.json'
   if cp.exists():checks.extend(json.loads(cp.read_text()));print('Resume positive tau',rs,key,flush=True);continue
   records=[]
   with Slot():
    assert sources=={str(p.relative_to(ROOT)):sha(p) for p in paths}
    for fraction in steps[key]:
     h=fraction*max(abs(float(p[key])),.1);pair=[]
     for sign in (-1,1):
      changed=dict(p);changed[key]=jnp.asarray(float(p[key])+sign*h,dtype=jnp.float64);ref=native('BergerSehgal',rows,{'model::COH-UseRSPionXSec':int(rs),'model::'+key:float(changed[key])});assert ref[0]['registry'][key]['value']==float(changed[key]);actual=np.asarray(function(changed));expected=np.asarray([r['value'] for r in ref[1:]]);np.testing.assert_allclose(actual,expected,rtol=identity['value_gate'],atol=1e-30);pair.append(expected)
      atomic_json(out/f'response-{int(rs)}-fd-{key}-{fraction}-{sign}.json',dict(parameter=float(changed[key]),pure=actual.tolist(),native=expected.tolist()))
     fd=(pair[1]-pair[0])/(2*h);err=abs(fd-ad[key])*max(abs(float(p[key])),.1)/value;record=dict(use_rs_pion_xsec=rs,key=key,fraction=fraction,step=h,ad=ad[key].tolist(),native_fd=fd.tolist(),scaled_error=err.tolist(),maximum_scaled=float(max(err)));records.append(record);atomic_json(out/f'response-{int(rs)}-progress-{key}.json',records);print('Positive CC-tau XML',rs,key,fraction,float(max(err)),flush=True);assert max(err)<identity['fd_gate']
   atomic_json(cp,records);checks.extend(records)
  jax.clear_caches()
 assert len(checks)==12 and sources=={str(p.relative_to(ROOT)):sha(p) for p in paths}
 atomic_json(out/'summary.json',dict(passed=True,processing=identity,checks=checks,nominal_positive_points=24,nominal_maximum_relative=max(r['maximum_relative'] for r in nominals),maximum_scaled_fd=max(r['maximum_scaled'] for r in checks),native_new=native.calls,native_reused=native.cached,seconds=time.monotonic()-start))
 print('Positive CC-tau BS extension passed',flush=True)
if __name__=='__main__':main()
