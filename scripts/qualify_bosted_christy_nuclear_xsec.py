#!/usr/bin/env python3
"""All XML partials of explicit named-Fit D/C12/Ar40 Bosted densities.

Four cut columns are local point partials. Nuclear maps not selected by these
three targets are local zero columns, distinct from owning-helper map closure.
"""
import argparse,json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import bosted_christy as r,bosted_christy_xsec as free,bosted_christy_nuclear as n,bosted_christy_nuclear_xsec as m
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from res_mk_validation_lock import heavy
from validate_bosted_christy_nuclear_xsec import load
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')


def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
 tablefile=ROOT/'audit/full-port-execution-2026-10-31/bosted-christy/nuclear-source-v1/table-extraction.json';data=json.loads(tablefile.read_text());assert sha(Path(data['source']))==data['source_sha256'];t=data['tables'];tables=n.SmearingTables(*(jnp.asarray(t[k]) for k in ('fyp','xxp','fyd','avpz','avp2','fydf','avp2f')))
 paths=[GENIE/'src/Physics/Resonance/XSection/BostedChristyEMPXSec.cxx',GENIE/'src/Physics/Resonance/XSection/BostedChristyEMPXSec.h',ROOT/'reference/bosted_christy_nuclear_xsec.cxx',ROOT/'out/reference/bosted-christy-nuclear-xsec-build-command.json']
 native=DirectCampaign(out,ROOT/'out/reference/bosted_christy_nuclear_xsec',paths,genie=GENIE,timeout=120,native_profile='BostedChristyEMPXSec_Fit_A_ge_2_ion_targets_direct_WQ2_density_no_Integral')
 source={p:sha(ROOT/p) for p in ('src/genie_diff_scanner/models/bosted_christy.py','src/genie_diff_scanner/models/bosted_christy_xsec.py','src/genie_diff_scanner/models/bosted_christy_nuclear.py','src/genie_diff_scanner/models/bosted_christy_nuclear_xsec.py','scripts/validate_bosted_christy_nuclear_xsec.py','scripts/qualify_bosted_christy_nuclear_xsec.py')};source[str(tablefile.relative_to(ROOT))]=sha(tablefile)
 targets=((2,1),(12,6),(40,18));kinematics=((1.08,.1),(1.13,.3),(1.3,.7),(1.7,2.));rows=[[a,z,2212,11,10.,w,q,1] for a,z in targets for w,q in kinematics]
 controls={r.PREFIX+'UseMEC':1};fractions=(3.125e-6,7.8125e-7);gates=dict(value_relative=2e-10,xml_scaled_fd=2e-5)
 signature=digest(dict(source=source,native=native.identity_hash,rows=rows,controls=controls,fractions=fractions,gates=gates));checkpoint=out/'progress.json';saved=json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(signature=signature,gradients={},checks=[]);assert saved['signature']==signature
 with heavy('Bosted full nuclear XML native nominal'):reference=native('Fit',rows,controls)
 meta=reference[0];assert meta['use_mec'];parameters,c=load(meta);maps={k:float(v) for k,v in parameters.items() if k.startswith(m.MAP_PREFIXES)}
 scalar_names=(*r.RESPONSE_SCALARS,*free.FREE_SCALARS,*n.NUCLEAR_SCALARS);vectors=r.RESPONSE_VECTORS|n.NUCLEAR_VECTORS
 keys=[r.PREFIX+k for k in scalar_names]+[r.PREFIX+k+'#'+str(i) for k,nn in vectors.items() for i in range(nn)]+sorted(maps)
 theta=jnp.asarray([parameters[k] if '#' not in k else parameters[k.split('#')[0]][int(k.split('#')[1])] for k in keys])
 def unpack(v):
  p=dict(parameters);offset=0
  for k in scalar_names:p[r.PREFIX+k]=v[offset];offset+=1
  for k,nn in vectors.items():p[r.PREFIX+k]=v[offset:offset+nn];offset+=nn
  for k in sorted(maps):p[k]=v[offset];offset+=1
  return p
 def verify(data,overrides):
  meta=data[0];actual=meta['response_parameters']|meta['free_parameters'];actual.update({k:v['value'] for k,v in meta['registry'].items() if k.startswith(m.MAP_PREFIXES)})
  for k,v in overrides.items():
   if k==r.PREFIX+'UseMEC':assert meta['use_mec']==bool(v);continue
   assert (actual[k] if '#' not in k else actual[k.split('#')[0]][int(k.split('#')[1])])==v
  for row,item in zip(rows,data[1:]):
   assert item['actual_a']==row[0] and item['actual_z']==row[1] and item['actual_hit']==row[2] and item['probe_energy_rest']==row[4] and item['valid_process'] and item['valid_kinematics']
   for prefix,field,positive in zip(m.MAP_PREFIXES,('selected_kf','selected_removal','selected_p18'),(True,True,False)):
    assert float(n.selected_map(actual,prefix,row[0],positive_clip=positive))==item[field]
 verify(reference,controls);expected=np.asarray([row['value'] for row in reference[1:]],float);scale=np.maximum(abs(expected),1e-20);assert np.isfinite(expected).all() and (expected>0).all()
 w=jnp.asarray([row[0] for row in kinematics]);q=jnp.asarray([row[1] for row in kinematics])
 def fn(v):
  p=unpack(v)
  return jnp.concatenate([m.density(p,10.,w,q,mass_number=a,charge=z,probe=11,use_mec=True,constants=c,tables=tables).value for a,z in targets])
 atomic_json(out/'fixture.json',dict(rows=rows,native=reference,keys=keys,source_hashes=source,scale=scale.tolist()))
 if 'values' not in saved:
  with heavy('Bosted full nuclear XML pure values'):
   value=np.asarray(jax.jit(fn)(theta));error=float(np.max(abs(value-expected)/scale));atomic_json(out/'latest-values.json',dict(value=value.tolist(),native=expected.tolist(),relative_error=error));assert np.isfinite(value).all() and error<gates['value_relative'],error
   saved.update(values=value.tolist(),value_relative=error);atomic_json(checkpoint,saved);jax.clear_caches();print('Bosted full nuclear',len(value),'values passed',error,flush=True)
 jvp=jax.jit(lambda v,d:jax.jvp(fn,(v,),(d,))[1]);pending=[(i,k) for i,k in enumerate(keys) if k not in saved['gradients']]
 for start in range(0,len(pending),8):
  with heavy('Bosted full nuclear bounded8 XML JVP columns '+str(start//8+1)):
   for col,key in pending[start:start+8]:
    derivative=np.asarray(jvp(theta,jnp.zeros_like(theta).at[col].set(1.)));assert np.isfinite(derivative).all(),key
    saved['gradients'][key]=derivative.tolist();atomic_json(checkpoint,saved);print('Bosted full nuclear saved AD',len(saved['gradients']),'/',len(keys),key,flush=True)
 jax.clear_caches();pending=[(i,k) for i,k in enumerate(keys) if not any(ch['key']==k for ch in saved['checks'])]
 for start in range(0,len(pending),4):
  with heavy('Bosted full nuclear bounded4 XML native columns '+str(start//4+1)):
   for col,key in pending[start:start+4]:
    parameter=float(theta[col]);pscale=max(abs(parameter),1e-4);ad=np.asarray(saved['gradients'][key]);steps=[]
    for fraction in fractions:
     step=fraction*pscale;pair=[]
     for sign in (-1,1):
      overrides=controls|{key:parameter+sign*step};changed=native('Fit',rows,overrides);verify(changed,overrides);pair.append(np.asarray([row['value'] for row in changed[1:]],float))
     fd=(pair[1]-pair[0])/(2*step);error=float(np.max(abs(fd-ad)*pscale/scale));latest=dict(step=step,scaled_error=error,native_fd=fd.tolist());atomic_json(out/'latest-fd.json',dict(key=key,result=latest));assert np.isfinite(error) and error<gates['xml_scaled_fd'],(key,error);steps.append(latest)
    saved['checks'].append(dict(key=key,steps=steps,nonzero_ad_count=int(np.count_nonzero(ad))));atomic_json(checkpoint,saved);print('Bosted full nuclear',key,'both FD steps passed',flush=True)
 atomic_json(out/'summary.json',dict(state='passed_bounded_nuclear_density_XML',source_hashes=source,native_identity_hash=native.identity_hash,values=len(expected),represented_coordinates=len(keys),qualified_coordinates=len(saved['checks']),maximum_relative_value=saved['value_relative'],maximum_scaled_fd=max(s['scaled_error'] for ch in saved['checks'] for s in ch['steps']),gates=gates,fractions=fractions,scope='Named Fit D/C12/Ar40 e-minus, E10, four WQ2 points, UseMEC true; four cuts and unselected A-map cells have local zero partials only; no arbitrary-map target, moving-cut integral, native Integral or Default profile promotion'))
if __name__=='__main__':main()
