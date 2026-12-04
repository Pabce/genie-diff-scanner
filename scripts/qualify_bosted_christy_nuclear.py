#!/usr/bin/env python3
"""All XML partials of explicit native nuclear/deuterium Bosted helpers.

No Afit correction, four XSec cuts, or complete nuclear XSec claim. Native
A-map resolution and literal histogram branch weights remain observable.
"""
import argparse,json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import bosted_christy as r,bosted_christy_nuclear as m
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from res_mk_validation_lock import heavy
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')
MAP_PREFIXES=('BostedChristy-FermiMomentum@Pdg=','BostedChristy-SeparationE@Pdg=','BostedChristy-p18@Pdg=')

def flatten_native(data):
 d=data[1:];parts=[np.asarray([x['smear_a'] for x in d]),np.asarray([d[i]['smear_d_proton'] for i in (0,16,17)]),np.asarray([d[i]['smear_d_deuterium'] for i in (0,16,17)]),np.asarray([x['mec2009'] for x in d]),np.asarray([x['emc'] for x in d])]
 scales=[np.broadcast_to(np.maximum(np.max(abs(x),axis=0,keepdims=True),1e-20),x.shape) for x in parts]
 return np.concatenate([x.ravel() for x in parts]),np.concatenate([x.ravel() for x in scales])

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
 tablefile=ROOT/'audit/full-port-execution-2026-10-31/bosted-christy/nuclear-source-v1/table-extraction.json';data=json.loads(tablefile.read_text());assert sha(Path(data['source']))==data['source_sha256'];t=data['tables'];tables=m.SmearingTables(*(jnp.asarray(t[k]) for k in ('fyp','xxp','fyd','avpz','avp2','fydf','avp2f')))
 paths=[GENIE/'src/Physics/Resonance/XSection/BostedChristyEMPXSec.cxx',GENIE/'src/Physics/Resonance/XSection/BostedChristyEMPXSec.h',ROOT/'reference/bosted_christy_nuclear.cxx',ROOT/'out/reference/bosted-christy-nuclear-build-command.json']
 native=DirectCampaign(out,ROOT/'out/reference/bosted_christy_nuclear',paths,genie=GENIE,timeout=120,native_profile='BostedChristyEMPXSec_Fit_nuclear_deuterium_owning_helpers_only_no_XSec')
 source={p:sha(ROOT/p) for p in ('src/genie_diff_scanner/models/bosted_christy.py','src/genie_diff_scanner/models/bosted_christy_nuclear.py','scripts/qualify_bosted_christy_nuclear.py')};source[str(tablefile.relative_to(ROOT))]=sha(tablefile)
 targets=(2,3,4,7,12,16,20,25,38,40,50,51,55,60,61,100)
 rows=[[a,max(a//2,1),2212,11,10.,1.3,.7,0] for a in targets]+[[12,6,2212,11,10.,1.13,.3,0],[12,6,2212,11,10.,1.7,2.,0]]
 controls={r.PREFIX+'UseMEC':1};fractions=(3.125e-6,7.8125e-7);gates=dict(value_scaled=2e-11,xml_scaled_fd=2e-5)
 signature=digest(dict(source=source,native=native.identity_hash,rows=rows,controls=controls,fractions=fractions,gates=gates));checkpoint=out/'progress.json';saved=json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(signature=signature,gradients={},checks=[]);assert saved['signature']==signature
 with heavy('Bosted nuclear XML native nominal'):reference=native('Fit',rows,controls)
 meta=reference[0];assert meta['use_mec'];parameters={k:jnp.asarray(v) for k,v in (meta['response_parameters']|meta['free_parameters']).items()};maps={k:float(v['value']) for k,v in meta['registry'].items() if k.startswith(MAP_PREFIXES)};parameters.update({k:jnp.asarray(v) for k,v in maps.items()})
 scalar_names=(*r.RESPONSE_SCALARS,'PM','AM','MD');vectors=r.RESPONSE_VECTORS|{k:m.NUCLEAR_VECTORS[k] for k in ('MEC','MEC2009','EMCalpha','EMCc')}
 keys=[r.PREFIX+k for k in scalar_names]+[r.PREFIX+k+'#'+str(i) for k,n in vectors.items() for i in range(n)]+sorted(maps)
 theta=jnp.asarray([parameters[k] if '#' not in k else parameters[k.split('#')[0]][int(k.split('#')[1])] for k in keys]);c=r.Constants(**meta['constants']);alpha=meta['cross_section_constants']['alpha']
 def unpack(v):
  p=dict(parameters);offset=0
  for k in scalar_names:p[r.PREFIX+k]=v[offset];offset+=1
  for k,n in vectors.items():p[r.PREFIX+k]=v[offset:offset+n];offset+=n
  for k in sorted(maps):p[k]=v[offset];offset+=1
  return p
 def verify(data,overrides):
  meta=data[0];actual=meta['response_parameters']|meta['free_parameters'];actual.update({k:v['value'] for k,v in meta['registry'].items() if k.startswith(MAP_PREFIXES)})
  for k,v in overrides.items():
   if k==r.PREFIX+'UseMEC':assert meta['use_mec']==bool(v);continue
   assert (actual[k] if '#' not in k else actual[k.split('#')[0]][int(k.split('#')[1])])==v
  for row,item in zip(rows,data[1:]):
   for prefix,field,positive in ((MAP_PREFIXES[0],'selected_kf',True),(MAP_PREFIXES[1],'selected_removal',True),(MAP_PREFIXES[2],'selected_p18',False)):
    assert float(m.selected_map(actual,prefix,row[0],positive_clip=positive))==item[field]
 verify(reference,controls);expected,scale=flatten_native(reference);assert np.isfinite(expected).all()
 q=jnp.asarray([row[6] for row in rows]);w=jnp.asarray([row[5] for row in rows]);unique=jnp.asarray([0,16,17])
 def fn(v):
  p=unpack(v);kf=jnp.stack([m.selected_map(p,MAP_PREFIXES[0],row[0],positive_clip=True) for row in rows]);er=jnp.stack([m.selected_map(p,MAP_PREFIXES[1],row[0],positive_clip=True) for row in rows])
  a=jnp.stack(m.smear_a(p,q,w,.5*kf,er,constants=c,tables=tables,alpha=alpha),axis=-1)
  dp=jnp.stack(m.smear_d(p,q[unique],w[unique],constants=c,tables=tables,alpha=alpha,is_deuterium=False,use_mec=True),axis=-1)
  dd=jnp.stack(m.smear_d(p,q[unique],w[unique],constants=c,tables=tables,alpha=alpha,is_deuterium=True,use_mec=True),axis=-1)
  mec=jnp.stack([m.mec2009(p,row[0],row[6],row[5]) for row in rows]);mass=p[r.PREFIX+'PM'];xs=q/(w*w-mass*mass+q)
  emc=jnp.stack([m.emc(p,xs[i],row[0]) for i,row in enumerate(rows)])
  return jnp.concatenate([x.ravel() for x in (a,dp,dd,mec,emc)])
 atomic_json(out/'fixture.json',dict(rows=rows,native=reference,keys=keys,source_hashes=source,scale=scale.tolist(),selected_outputs='All18 smearA/MEC/EMC and unique rows0/16/17 smearD proton/deuterium'))
 if 'values' not in saved:
  with heavy('Bosted nuclear XML pure values'):
   value=np.asarray(jax.jit(fn)(theta));error=float(np.max(abs(value-expected)/scale));atomic_json(out/'latest-values.json',dict(value=value.tolist(),native=expected.tolist(),scaled_error=error));assert np.isfinite(value).all() and error<gates['value_scaled'],error
   saved.update(values=value.tolist(),value_scaled=error);atomic_json(checkpoint,saved);jax.clear_caches();print('Bosted nuclear',len(value),'helper values passed',error,flush=True)
 jvp=jax.jit(lambda v,d:jax.jvp(fn,(v,),(d,))[1]);pending=[(i,k) for i,k in enumerate(keys) if k not in saved['gradients']]
 for start in range(0,len(pending),8):
  with heavy('Bosted nuclear bounded8 XML JVP columns '+str(start//8+1)):
   for col,key in pending[start:start+8]:
    derivative=np.asarray(jvp(theta,jnp.zeros_like(theta).at[col].set(1.)));assert np.isfinite(derivative).all(),key
    saved['gradients'][key]=derivative.tolist();atomic_json(checkpoint,saved);print('Bosted nuclear saved AD',len(saved['gradients']),'/',len(keys),key,flush=True)
 jax.clear_caches();pending=[(i,k) for i,k in enumerate(keys) if not any(ch['key']==k for ch in saved['checks'])]
 for start in range(0,len(pending),4):
  with heavy('Bosted nuclear bounded4 XML native columns '+str(start//4+1)):
   for col,key in pending[start:start+4]:
    parameter=float(theta[col]);pscale=max(abs(parameter),1e-4);ad=np.asarray(saved['gradients'][key]);steps=[]
    for fraction in fractions:
     step=fraction*pscale;pair=[]
     for sign in (-1,1):
      overrides=controls|{key:parameter+sign*step};changed=native('Fit',rows,overrides);verify(changed,overrides);pair.append(flatten_native(changed)[0])
     fd=(pair[1]-pair[0])/(2*step);error=float(np.max(abs(fd-ad)*pscale/scale));latest=dict(step=step,scaled_error=error,native_fd=fd.tolist());atomic_json(out/'latest-fd.json',dict(key=key,result=latest));assert np.isfinite(error) and error<gates['xml_scaled_fd'],(key,error);steps.append(latest)
    saved['checks'].append(dict(key=key,steps=steps,nonzero_ad_count=int(np.count_nonzero(ad))));atomic_json(checkpoint,saved);print('Bosted nuclear',key,'both FD steps passed',flush=True)
 atomic_json(out/'summary.json',dict(state='passed_bounded_helper_XML',source_hashes=source,native_identity_hash=native.identity_hash,scalar_outputs=len(expected),represented_coordinates=len(keys),qualified_coordinates=len(saved['checks']),maximum_scaled_value=saved['value_scaled'],maximum_scaled_fd=max(s['scaled_error'] for ch in saved['checks'] for s in ch['steps']),gates=gates,fractions=fractions,scope='Explicit selected A-map routes and three WQ2 points in native owning smearing/MEC/EMC helpers, UseMEC true; no Afit/fourcuts/full nuclear XSec/Integral closure'))
if __name__=='__main__':main()
