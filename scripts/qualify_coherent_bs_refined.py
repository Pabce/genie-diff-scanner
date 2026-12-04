#!/usr/bin/env python3
"""Fresh-native two-step XML derivatives of the non-FM BS point density."""
from pathlib import Path
import argparse,json,time
from direct_native_campaign import sha
from validate_coherent_bs import campaign,inputs
from validate_coherent_rs import reuse_native
from validate_mec_empirical_reweight import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1]

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--pilot',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--reuse',type=Path);args=ap.parse_args();pilot=args.pilot.resolve();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
 assert json.loads((pilot/'summary.json').read_text())['passed']
 paths=[Path(__file__),ROOT/'scripts/validate_coherent_bs.py',ROOT/'src/genie_diff_scanner/models/coherent_bs.py',ROOT/'src/genie_diff_scanner/models/coherent_rs.py',ROOT/'reference/coherent_bs.cxx',pilot/'summary.json',pilot/'pion-inputs.json',pilot/'response-0.json',pilot/'response-1.json']
 sources={str(p.relative_to(ROOT)):sha(p) for p in paths};identity=dict(sources=sources,steps={'COH-Ma':[2e-4,5e-5],'COH-Ro':[5e-5,1.25e-5],'CabibboAngle':[2e-4,5e-5]},fd_gate=3e-6,value_gate=3e-11,scope='Both non-FM BS pion-response choices; 120 explicit point states each, all three active XML coordinates')
 ip=out/'processing-identity.json'
 if ip.exists():assert json.loads(ip.read_text())==identity
 atomic_json(ip,identity)
 data=json.loads((pilot/'pion-inputs.json').read_text())
 with Slot():
  import jax
  jax.config.update('jax_enable_x64',True)
  import jax.numpy as jnp
  import numpy as np
  from genie_diff_scanner.models import coherent_bs as m
  native=campaign(out);reuse_native(native,pilot);reuse_native(native,args.reuse)
 checks=[]
 for rs in (False,True):
  fixture=json.loads((pilot/f'response-{int(rs)}.json').read_text());rows=fixture['rows'];p,c,fit,table=inputs(fixture['header'],data);functions=[]
  for target in (1000060120,1000180400):
   for cc in (0,1):
    selected=[(r,n) for r,n in zip(rows,fixture['metadata']) if r[0]==target and r[2]==cc]
    e,q,y,mt,ml=[jnp.asarray(a,dtype=jnp.float64) for a in ([r[3] for r,n in selected],[r[4] for r,n in selected],[r[5] for r,n in selected],[n['target_mass'] for r,n in selected],[n['lepton_mass'] for r,n in selected])]
    def fn(pp,e=e,q=q,y=y,mt=mt,ml=ml,target=target,cc=cc,rs=rs):
     return m.density(pp,e,q,y,mass_number=(target//10)%1000,target_mass=mt,lepton_mass=ml,current='CC' if cc else 'NC',use_rs_pion_xsec=rs,fit=fit,nucleus_table=table,constants=c).value
    functions.append(jax.jit(fn))
  def function(pp):return jnp.concatenate([fn(pp) for fn in functions])
  nominal_path=out/f'response-{int(rs)}-nominal.json'
  with Slot():
   assert sources=={str(q.relative_to(ROOT)):sha(q) for q in paths}
   if nominal_path.exists():
    saved=json.loads(nominal_path.read_text());nominal=np.asarray(saved['value']);ad={k:np.asarray(v) for k,v in saved['jacobian'].items()}
   else:
    nominal=np.asarray(function(p));ad={k:np.asarray(v) for k,v in jax.jacfwd(function)(p).items()};np.testing.assert_allclose(nominal,fixture['native'],rtol=3e-11,atol=1e-30)
    assert all(np.isfinite(v).all() for v in ad.values())
    atomic_json(nominal_path,dict(value=nominal.tolist(),jacobian={k:v.tolist() for k,v in ad.items()},parameters={k:float(v) for k,v in p.items()}))
    print('BS XML nominal derivatives ready',rs,flush=True)
  for key in m.PARAMETER_KEYS:
   checkpoint=out/f'response-{int(rs)}-{key}.json'
   if checkpoint.exists():checks.extend(json.loads(checkpoint.read_text()));print('Resume BS XML',rs,key,flush=True);continue
   records=[]
   with Slot():
    for fraction in identity['steps'][key]:
     step=fraction*max(abs(float(p[key])),.1);pair=[]
     for sign in (-1,1):
      assert sources=={str(q.relative_to(ROOT)):sha(q) for q in paths};value=float(p[key])+sign*step;changed=dict(p);changed[key]=jnp.asarray(value,dtype=jnp.float64)
      raw=native('BergerSehgal',rows,{'model::COH-UseRSPionXSec':int(rs),'model::'+key:value});assert raw[0]['registry'][key]['value']==value and raw[0]['registry']['COH-UseRSPionXSec']['value']==rs
      expected=np.asarray([r['value'] for r in raw[1:]]);actual=np.asarray(function(changed));np.testing.assert_allclose(actual,expected,rtol=3e-11,atol=1e-30);pair.append(expected)
      atomic_json(out/f'response-{int(rs)}-{key}-{fraction}-{sign}.json',dict(value=actual.tolist(),native=expected.tolist(),override=value))
     fd=(pair[1]-pair[0])/(2*step);error=abs(fd-ad[key])*max(abs(float(p[key])),.1)/np.maximum(abs(nominal),1e-30);record=dict(response=rs,key=key,fraction=fraction,step=step,ad=ad[key].tolist(),native_fd=fd.tolist(),scaled_error=error.tolist(),maximum_scaled_error=float(max(error)));records.append(record);atomic_json(out/f'response-{int(rs)}-{key}-progress.json',records)
     print('BS XML',rs,key,fraction,'maximum scaled',max(error),flush=True);assert max(error)<identity['fd_gate']
   atomic_json(checkpoint,records);checks.extend(records)
  jax.clear_caches()
 if args.reuse is not None:
  failure=args.reuse/'response-1-COH-Ro-progress.json'
  previous=json.loads(failure.read_text());coarse=next(r for r in previous if r['fraction']==2e-4)
  assert coarse['maximum_scaled_error']>identity['fd_gate']
  fine=[r for r in checks if r['response'] and r['key']=='COH-Ro'];assert len(fine)==2
  ratios=[coarse['maximum_scaled_error']/fine[0]['maximum_scaled_error'],fine[0]['maximum_scaled_error']/fine[1]['maximum_scaled_error']]
  assert min(ratios)>8,ratios
  atomic_json(out/'radius-fd-curvature.json',dict(passed=True,coarse=coarse,fine=fine,error_reduction_factors=ratios,failed_evidence_sha256=sha(failure),model_and_gate_unchanged=True,interpretation='Ro does not move point support or response selector; all perturbed native values agree with pure. Factor4 step reductions demonstrate central-FD truncation convergence on fixed geometry.'))
 assert len(checks)==12 and sources=={str(q.relative_to(ROOT)):sha(q) for q in paths}
 atomic_json(out/'summary.json',dict(passed=True,processing=identity,checks=checks,points=240,coordinates=3,discrete_profiles=2,native_new=native.calls,native_reused=native.cached,seconds=time.monotonic()-start))
 print('BS all point XML checks passed',flush=True)
if __name__=='__main__':main()
