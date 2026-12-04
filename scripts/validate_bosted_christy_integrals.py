#!/usr/bin/env python3
"""Checkpointed supported-box Bosted native densities, independent adaptive rule and XML partials."""
import argparse,json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import bosted_christy as r,bosted_christy_xsec as point,bosted_christy_integrals as m
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from res_mk_validation_lock import heavy
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')
CUTS={r.PREFIX+k:v for k,v in dict(Wmin=1.2,Wmax=1.8,Q2min=.1,Q2max=1.5).items()}

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--pilot',action='store_true');args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
 paths=[GENIE/'src/Physics/Resonance/XSection/BostedChristyEMPXSec.cxx',GENIE/'src/Physics/Resonance/XSection/BostedChristyEMPXSec.h',ROOT/'reference/bosted_christy_integrals.cxx',ROOT/'out/reference/bosted-christy-integrals-build-command.json']
 native=DirectCampaign(out,ROOT/'out/reference/bosted_christy_integrals',paths,genie=GENIE,timeout=240,native_profile='BostedChristyEMPXSec_Fit_explicit_supported_box_native_XSec_not_Integral')
 source={p:sha(ROOT/p) for p in ('src/genie_diff_scanner/models/bosted_christy.py','src/genie_diff_scanner/models/bosted_christy_xsec.py','src/genie_diff_scanner/models/bosted_christy_integrals.py','src/genie_diff_scanner/models/res_mk_panels.py','scripts/validate_bosted_christy_integrals.py')}
 rules=((24,32),(40,48));gates=dict(native_rule=2e-10,independent_adaptive=2e-7,value_refinement=2e-7,gradient_refinement=2e-5,xml_fd=2e-5);fractions=(1.25e-5,3.125e-6)
 rows=lambda mode,a,b:[[z,2112 if z==0 else 2212,11 if z==0 else -11,10.,1.1,2.,.05,2.,mode,a,b] for z in (0,1)]
 signature=digest(dict(source=source,native=native.identity_hash,cuts=CUTS,rows=rows(0,*rules[-1]),rules=rules,gates=gates,fractions=fractions))
 checkpoint=out/'progress.json';saved=json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(signature=signature,values={},gradients={},checks=[]);assert saved['signature']==signature
 with heavy('Bosted integral native nominal Gaussian'):data=native('Fit',rows(0,*rules[-1]),CUTS)
 meta=data[0];parameters={k:jnp.asarray(v) for k,v in (meta['response_parameters']|meta['free_parameters']).items()};c=point.Constants(r.Constants(**meta['constants']),**meta['cross_section_constants'])
 for k,v in CUTS.items():assert float(parameters[k])==v
 expected=np.asarray([item['value'] for item in data[1:]]);assert np.isfinite(expected).all() and (expected>0).all()
 for z,item in enumerate(data[1:]):assert item['status']==0 and item['actual_a']==1 and item['actual_z']==z and item['active_bounds']==[1.2,1.8,.1,1.5]
 keys=[r.PREFIX+k for k in (*r.RESPONSE_SCALARS,*point.FREE_SCALARS)]+[r.PREFIX+k+'#'+str(i) for k,n in r.RESPONSE_VECTORS.items() for i in range(n)]
 vector=jnp.asarray([parameters[k] if '#' not in k else parameters[k.split('#')[0]][int(k.split('#')[1])] for k in keys])
 def unpack(v):
  p={};i=0
  for k in (*r.RESPONSE_SCALARS,*point.FREE_SCALARS):p[r.PREFIX+k]=v[i];i+=1
  for k,n in r.RESPONSE_VECTORS.items():p[r.PREFIX+k]=v[i:i+n];i+=n
  return p
 atomic_json(out/'fixture.json',dict(rows=rows(0,*rules[-1]),native=data,keys=keys,source_hashes=source,parameters={k:np.asarray(v).tolist() for k,v in parameters.items()}))
 for z in (0,1):
  for wo,qo in rules:
   key=f'z{z}-{wo}-{qo}'
   fn=lambda v:m.supported_box(unpack(v),10.,target_z=z,probe=11 if z==0 else -11,constants=c,w_bounds=(1.1,2.),q2_bounds=(.05,2.),w_order=wo,q_order=qo).value
   if key not in saved['values']:
    with heavy('Bosted integral value '+key):
     value=float(jax.jit(fn)(vector));assert np.isfinite(value);saved['values'][key]=value;atomic_json(checkpoint,saved);jax.clear_caches();print('Bosted integral saved value',key,value,flush=True)
   if not args.pilot and key not in saved['gradients']:
    with heavy('Bosted integral all146 reverse partials '+key):
     value,grad=jax.jit(jax.value_and_grad(fn))(vector);grad=np.asarray(grad);assert np.isfinite(grad).all();np.testing.assert_allclose(value,saved['values'][key],rtol=2e-13)
     saved['gradients'][key]=grad.tolist();atomic_json(checkpoint,saved);jax.clear_caches();print('Bosted integral saved all146 partials',key,flush=True)
 values=np.asarray([saved['values'][f'z{z}-40-48'] for z in (0,1)]);coarse=np.asarray([saved['values'][f'z{z}-24-32'] for z in (0,1)])
 native_error=float(np.max(abs(values-expected)/abs(expected)));refinement=float(np.max(abs(values-coarse)/abs(values)))
 atomic_json(out/'latest-values.json',dict(values=values.tolist(),native=expected.tolist(),native_relative=native_error,value_refinement=refinement))
 assert native_error<gates['native_rule'] and refinement<gates['value_refinement'],(native_error,refinement)
 if 'adaptive' not in saved:
  with heavy('Bosted integral independent adaptive rectangular rule'):adaptive=native('Fit',rows(1,1e-8,1000000),CUTS)
  errors=[]
  for z,item in enumerate(adaptive[1:]):
   assert item['status']==0 and all(panel['status']==0 and panel['evaluations']<panel['cap'] for panel in item['panels']),item
   error=abs(item['value']-values[z])/abs(values[z]);assert error<gates['independent_adaptive'],error;errors.append(error)
  saved['adaptive']=dict(results=adaptive[1:],relative_errors=errors);atomic_json(checkpoint,saved)
 if not args.pilot:
  jac=np.asarray([saved['gradients'][f'z{z}-40-48'] for z in (0,1)]);old=np.asarray([saved['gradients'][f'z{z}-24-32'] for z in (0,1)]);scale=np.maximum(abs(np.asarray(vector)),1e-4)
  gradref=float(np.max(abs(jac-old)*scale[None,:]/abs(values[:,None])));atomic_json(out/'latest-refinement.json',dict(scaled_gradient=gradref));assert gradref<gates['gradient_refinement'],gradref
  pending=[(i,k) for i,k in enumerate(keys) if not any(ch['key']==k for ch in saved['checks'])]
  for start in range(0,len(pending),4):
   with heavy('Bosted integral bounded4-column XML '+str(start//4+1)):
    for col,key in pending[start:start+4]:
     steps=[];parameter=float(vector[col]);pscale=scale[col]
     for fraction in fractions:
      step=fraction*pscale;pair=[]
      for sign in (-1,1):
       requested=parameter+sign*step;changed=native('Fit',rows(0,*rules[-1]),CUTS|{key:requested});actual=changed[0]['response_parameters']|changed[0]['free_parameters'];actual=actual[key] if '#' not in key else actual[key.split('#')[0]][int(key.split('#')[1])];assert actual==requested
       pair.append(np.asarray([row['value'] for row in changed[1:]],float))
      fd=(pair[1]-pair[0])/(2*step);error=float(np.max(abs(fd-jac[:,col])*pscale/abs(values)));latest=dict(step=float(step),scaled_error=error,native_fd=fd.tolist());atomic_json(out/'latest-fd.json',dict(key=key,result=latest))
      assert np.isfinite(error) and error<gates['xml_fd'],(key,error);steps.append(latest)
     saved['checks'].append(dict(key=key,steps=steps,nonzero_ad_count=int(np.count_nonzero(jac[:,col]))));atomic_json(checkpoint,saved);print('Bosted integral',key,'both steps passed',flush=True)
 atomic_json(out/('pilot-summary.json' if args.pilot else 'summary.json'),dict(state='passed',pilot_only=args.pilot,source_hashes=source,native_identity_hash=native.identity_hash,values=2,represented_coordinates=len(keys),qualified_coordinates=len(saved['checks']),maximum_relative=native_error,value_refinement=refinement,gradient_refinement=None if args.pilot else gradref,adaptive_relative=max(saved['adaptive']['relative_errors']),gates=gates,fractions=fractions,scope='E10 free p/n named Fit user W[1.1,2],Q2[.05,2] clipped by explicit live W[1.2,1.8],Q2[.1,1.5]; deterministic supported-box observable, never native Integral'))
if __name__=='__main__':main()
