#!/usr/bin/env python3
"""Native stationary projection with verified prior XML stencils, no fresh FD calls."""
import argparse,json,gzip
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import bosted_christy as r,bosted_christy_xsec as point,bosted_christy_projection as m
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest,configuration_snapshot
from res_mk_validation_lock import heavy
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')
BASE=ROOT/'audit/full-port-execution-2026-10-31/bosted-christy';SEED=BASE/'free-points-v1'

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
 fixture=json.loads((SEED/'fixture.json').read_text());rows=fixture['rows'];old=json.loads((SEED/'progress.json').read_text());keys=fixture['keys']
 paths=[GENIE/'src/Physics/Resonance/XSection/BostedChristyEMPXSec.cxx',GENIE/'src/Framework/Utils/KineUtils.cxx',ROOT/'reference/bosted_christy_projection.cxx',ROOT/'out/reference/bosted-christy-projection-build-command.json']
 native=DirectCampaign(out,ROOT/'out/reference/bosted_christy_projection',paths,genie=GENIE,timeout=120,native_profile='BostedChristyEMPXSec_Fit_free_stationary_actual_mass_Tlctl_projection')
 source={p:sha(ROOT/p) for p in ('src/genie_diff_scanner/models/bosted_christy.py','src/genie_diff_scanner/models/bosted_christy_xsec.py','src/genie_diff_scanner/models/bosted_christy_projection.py','scripts/validate_bosted_christy_projection.py')}
 for p,h in fixture['source_hashes'].items():assert sha(ROOT/p)==h
 identity=json.loads((SEED/'identity.json').read_text());ih=digest(identity);assert configuration_snapshot(GENIE,'G21_11a_00_000')==identity['configuration_namespace']
 checked={}
 def check(p,h):
  if p not in checked:checked[p]=sha(Path(p))
  assert checked[p]==h,p
 for p,h in {**identity['files'],**identity['configuration_namespace']['files']}.items():check(p,h)
 def cached(overrides):
  request=dict(identity=ih,model='Fit',rows=rows,overrides=overrides);key=digest(request);path=SEED/'cache'/(key+'.json');receipt=json.loads(path.read_text());assert receipt['request']==request
  gz=path.with_suffix('.json.gz');check(str(gz),receipt['output_sha256'])
  for p,h in receipt['loaded_image_hashes'].items():check(p,h)
  data=json.loads(gzip.decompress(gz.read_bytes()));assert len(data)==len(rows)+1
  actual=data[0]['response_parameters']|data[0]['free_parameters']
  for k,v in overrides.items():assert (actual[k] if '#' not in k else actual[k.split('#')[0]][int(k.split('#')[1])])==v
  return data,dict(request=key,receipt_sha256=sha(path),output_sha256=receipt['output_sha256'])
 nominal,nominal_receipt=cached({})
 with heavy('Bosted native stationary projection'):data=native('Fit',rows,{})
 meta=data[0];assert meta['response_parameters']==nominal[0]['response_parameters'] and meta['free_parameters']==nominal[0]['free_parameters']
 parameters={k:jnp.asarray(v) for k,v in (meta['response_parameters']|meta['free_parameters']).items()};c=point.Constants(r.Constants(**meta['constants']),**meta['cross_section_constants'])
 expected=np.asarray([item['projected_value'] for item in data[1:]]);jac=np.asarray([item['jacobian'] for item in data[1:]])
 assert np.isfinite(expected).all() and (expected>0).all()
 np.testing.assert_array_equal([item['value'] for item in data[1:]],[item['value'] for item in nominal[1:]])
 np.testing.assert_allclose(expected,np.asarray(old['values'])*jac,rtol=2e-12)
 vector=jnp.asarray([parameters[k] if '#' not in k else parameters[k.split('#')[0]][int(k.split('#')[1])] for k in keys])
 def unpack(v):
  p={};i=0
  for k in (*r.RESPONSE_SCALARS,*point.FREE_SCALARS):p[r.PREFIX+k]=v[i];i+=1
  for k,n in r.RESPONSE_VECTORS.items():p[r.PREFIX+k]=v[i:i+n];i+=n
  return p
 def fn(v):
  p=unpack(v);outputs=[]
  for z in (0,1):
   indices=[i for i,row in enumerate(rows) if row[1]==z];field=lambda k:jnp.asarray([data[i+1][k] for i in indices])
   outputs.append(m.outgoing_density(p,jnp.asarray([rows[i][4] for i in indices]),field('eprime'),field('cosine'),target_z=z,probe=11,constants=c,mass=field('hit_mass'),incident_mass=field('incident_mass'),final_mass=field('final_mass')).value)
  return jnp.concatenate(outputs)
 atomic_json(out/'fixture.json',dict(rows=rows,native=data,keys=keys,source_hashes=source))
 signature=digest(dict(source=source,native=native.identity_hash,seed=ih,seed_progress=sha(SEED/'progress.json')));checkpoint=out/'progress.json';saved=json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(signature=signature);assert saved['signature']==signature
 if 'values' not in saved:
  with heavy('Bosted projection values'):value=np.asarray(jax.jit(fn)(vector));assert np.isfinite(value).all();saved['values']=value.tolist();atomic_json(checkpoint,saved);jax.clear_caches()
 value=np.asarray(saved['values']);value_error=float(np.max(abs(value-expected)/abs(expected)));assert value_error<2e-10,value_error
 if 'jacobian' not in saved:
  with heavy('Bosted projection146 XML derivatives'):gradient=np.asarray(jax.jit(jax.jacfwd(fn))(vector));assert np.isfinite(gradient).all();saved['jacobian']=gradient.tolist();atomic_json(checkpoint,saved);jax.clear_caches()
 gradient=np.asarray(saved['jacobian']);pscale=np.maximum(abs(np.asarray(vector)),1e-4);oldjac=np.asarray(old['jacobian'])*jac[:,None]
 bridge_error=float(np.max(abs(gradient-oldjac)*pscale[None,:]/abs(expected[:,None])));assert bridge_error<2e-10,bridge_error
 receipts=[nominal_receipt];checks=[]
 for col,key in enumerate(keys):
  steps=[]
  for stepinfo in old['checks'][col]['steps']:
   assert old['checks'][col]['key']==key;step=stepinfo['step'];pair=[]
   for sign in (-1,1):
    changed,receipt=cached({key:float(vector[col])+sign*step});receipts.append(receipt);pair.append(np.asarray([item['value'] for item in changed[1:]])*jac)
   fd=(pair[1]-pair[0])/(2*step);error=float(np.max(abs(fd-gradient[:,col])*pscale[col]/abs(expected)));assert error<2e-5,(key,error);steps.append(dict(step=step,scaled_error=error))
  checks.append(dict(key=key,steps=steps))
 atomic_json(out/'xml-bridge.json',dict(passed=True,prior_receipts=receipts,coordinates=len(keys),checks=checks,prior_identity=ih,source_hashes=source,maximum_ad_bridge=bridge_error,new_native_fd_calls=0,reason='Physical hit/lepton masses and the WQ2-to-outgoing geometry have no represented XML dependence; all146 point-model stencils multiplied by native Jacobian after complete identity verification'))
 atomic_json(out/'summary.json',dict(state='passed',source_hashes=source,native_identity_hash=native.identity_hash,values=len(rows),qualified_XML_coordinates=len(keys),maximum_relative_value=value_error,maximum_ad_bridge=bridge_error,maximum_scaled_native_fd=max(s['scaled_error'] for ch in checks for s in ch['steps']),scope='Stationary E10 A1 p/n actual physical hit/lepton masses, named Fit, five WQ2 images; no moving-target, finite outgoing bins or native Integral'))
 print('Bosted projection40 values/all146 XML bridge passed',value_error,bridge_error,flush=True)
if __name__=='__main__':main()
