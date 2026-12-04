"""Bounded MAID RS-provider values/allfive scalar FD columns; native immutable."""
import argparse,json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import maid_rs_helicity as m
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from res_mk_validation_lock import heavy
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')


def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
 out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
 owning=GENIE/'src/Physics/Resonance/XSection'
 paths=[owning/f for f in ('MAIDHelicityAmplModelEMp.cxx','MAIDHelicityAmplModelEMp.h','MAIDHelicityAmplModelEMn.cxx','MAIDHelicityAmpl.cxx','RSHelicityAmplModelEMp.cxx','RSHelicityAmplModelEMn.cxx')]
 paths += [GENIE/'src/Framework/ParticleData/BaryonResUtils.cxx',ROOT/'reference/maid_rs_helicity.cxx',ROOT/'out/reference/maid-rs-helicity-build-command.json']
 native=DirectCampaign(out,ROOT/'out/reference/maid_rs_helicity',paths,genie=GENIE,tune='G21_11m_00_000',native_profile='MAID_owning_RSOriginal_RSOriginalP33_actual_nested_EM_p_n')
 source={p:sha(ROOT/p) for p in ('src/genie_diff_scanner/models/maid_rs_helicity.py','src/genie_diff_scanner/models/maid_helicity.py','src/genie_diff_scanner/models/res_em.py','scripts/validate_maid_rs_helicity.py')}
 profiles=[target+':'+profile for target in ('p','n') for profile in ('RSOriginal','RSOriginalP33','RSOriginalP33-QStar')]
 rows=[[name,w,q] for name in m.res_em.NAMES for w in (1.1,1.5,2.1) for q in (0.,.1,1.,3.)]
 gates=dict(value_scaled=2e-12,gradient_scaled=2e-6);fractions=(1e-4,2.5e-5)
 signature=digest(dict(native=native.identity_hash,source=source,profiles=profiles,rows=rows,gates=gates,fractions=fractions))
 cp=out/'progress.json';saved=json.loads(cp.read_text()) if cp.exists() else dict(signature=signature,profiles={});assert saved['signature']==signature
 for profile in profiles:
  label=profile.replace(':','-')
  with heavy('MAID RS nominal '+profile):data=native(profile,rows)
  meta=data[0];assert meta['tune']=='G21_11m_00_000' and meta['profile']==profile.split(':')[1] and meta['neutron']==profile.startswith('n:')
  theta=jnp.asarray([meta['parameters'][key] for key in m.PARAMETERS]);expected=np.asarray([row['values'] for row in data[1:]],float);flags=[row['native_valid'] for row in data[1:]]
  scales=np.maximum(np.max(abs(expected),axis=0),1e-3)
  def fn(vector):
   p=dict(zip(m.PARAMETERS,vector));values=[]
   for name in m.res_em.NAMES:
    selected=[i for i,row in enumerate(rows) if row[0]==name]
    assert len({data[i+1]['mass'] for i in selected})==len({data[i+1]['pole_mass'] for i in selected})==1
    w,q=(jnp.asarray([rows[i][axis] for i in selected]) for axis in (1,2));first=data[selected[0]+1]
    result=m.compute(p,w,q,first['mass'],resonance=name,neutron=meta['neutron'],source=meta['amplitude_source'],pole_mass=first['pole_mass'],alpha=meta['alpha'],q_convention=meta['q_convention'])
    values.append(result.values)
   return jnp.concatenate(values)
  atomic_json(out/(label+'-fixture.json'),dict(rows=rows,native=data,source_hashes=source,scales=scales.tolist(),parameters=list(m.PARAMETERS)))
  record=saved['profiles'].setdefault(profile,dict(checks=[]))
  if 'jacobian' not in record:
   with heavy('MAID RS value andfive scalar Jacobian '+profile):
    value=np.asarray(jax.jit(fn)(theta));jac=np.asarray(jax.jit(jax.jacfwd(fn))(theta))
    error=float(np.max(abs(value-expected)/scales));assert np.isfinite(jac).all() and error<gates['value_scaled'],(profile,error)
   record.update(value=value.tolist(),jacobian=jac.tolist(),maximum_scaled_value=error);atomic_json(cp,saved);jax.clear_caches();print('MAID RS AD checkpoint',profile,len(rows),'rows',flush=True)
  jac=np.asarray(record['jacobian'])
  for col,key in enumerate(m.PARAMETERS):
   if any(check['key']==key for check in record['checks']):continue
   parameter=float(theta[col]);scale=max(abs(parameter),1e-4);steps=[]
   with heavy('MAID RS native XML '+profile+' '+key):
    for fraction in fractions:
     step=fraction*scale;pair=[]
     for sign in (-1,1):
      changed=native(profile,rows,{key:parameter+sign*step});assert changed[0]['parameters'][key]==parameter+sign*step
      assert [row['native_valid'] for row in changed[1:]]==flags
      pair.append(np.asarray([row['values'] for row in changed[1:]],float))
     fd=(pair[1]-pair[0])/(2*step);error=float(np.max(abs(fd-jac[:,:,col])*scale/scales));latest=dict(step=step,scaled_error=error,native_fd=fd.tolist())
     atomic_json(out/'latest-fd.json',dict(profile=profile,key=key,result=latest));assert np.isfinite(error) and error<gates['gradient_scaled'],(profile,key,error)
     steps.append(latest)
   record['checks'].append(dict(key=key,steps=steps,nonzero_ad_count=int(np.count_nonzero(jac[:,:,col]))));atomic_json(cp,saved);print('MAID RS XML checkpoint',profile,key,flush=True)
 atomic_json(out/'summary.json',dict(state='passed_bounded_RS_provider_values_and_five_XML_columns',source_hashes=source,native_identity_hash=native.identity_hash,points=len(profiles)*len(rows),gates=gates,fractions=fractions,profiles={name:dict(columns=len(record['checks']),maximum_scaled_value=record['maximum_scaled_value'],maximum_scaled_fd=max(step['scaled_error'] for check in record['checks'] for step in check['steps']),local_zero_columns=[check['key'] for check in record['checks'] if check['nonzero_ad_count']==0]) for name,record in saved['profiles'].items()},scope='Owning p/n RSOriginal all18resonances and P33 RSLab/QStar sources, positive masses/Mv/Omega and explicit pole masses. Five loaded scalar columns including source-inactive controls; no MAID-fit-alias, cross-section, total or global parameter-domain claim.'))


if __name__=='__main__':main()
