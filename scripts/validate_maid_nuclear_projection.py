"""Stationary nuclear MAID outgoing values against actual native Tl/cos calls."""
from pathlib import Path
import argparse,json
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import maid_nuclear_projection as model,maid_projection as geometry,maid_xsec
from genie_diff_scanner.core.contracts import Target
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from res_mk_validation_lock import heavy
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/maid';GENIE=Path('/Users/pbarham/opt/genie-dev')
PROFILES=('Default','DirectAS-RSOriginal','DirectAS-RSOriginalP33','RSOriginalP33','RSOriginalP33-QStar')
SOURCES=('src/genie_diff_scanner/models/maid_nuclear_projection.py','src/genie_diff_scanner/models/maid_projection.py','src/genie_diff_scanner/models/maid_nuclear.py','src/genie_diff_scanner/models/maid_rs_xsec.py','src/genie_diff_scanner/models/maid_xsec.py','src/genie_diff_scanner/models/maid_helicity.py','src/genie_diff_scanner/models/maid_rs_helicity.py','src/genie_diff_scanner/models/res_em.py','src/genie_diff_scanner/models/res_weak.py','scripts/validate_maid_nuclear_projection.py')

def evaluate(meta,rows,native,ix,rs):
 ion,hit,probe,name=rows[ix[0]][:4];target=Target(ion,(ion//10)%1000,(ion//10000)%1000);h=meta['proton' if hit==2212 else 'neutron'];r=meta['resonances'][name]
 e,ep,cos=(jnp.asarray([native[i][k] for i in ix]) for k in ('energy','eprime','cosine'))
 mi={native[i]['incident_mass'] for i in ix};ml={native[i]['final_mass'] for i in ix};assert len(mi)==len(ml)==1;mi=mi.pop();ml=ml.pop()
 c=maid_xsec.Constants(**{k:meta[k] for k in maid_xsec.Constants._fields});args=dict(target=target,hit=hit,probe=probe,resonance=name,orbital=r['orbital'],constants=c,options=maid_xsec.Options(**meta['options']),selected=r['selected'],incident_mass=mi,final_mass=ml)
 if rs:args.update(rs_source=h['amplitude_source'],pole_mass=r['pole_mass'],q_convention=h['q_convention'])
 else:
  assert not meta['fallback_enabled'] and meta['fallback'] is None;fit=h['fits'].get(name);args.update(coefficients=None if fit is None else jnp.asarray(fit['coefficients']),has=(True,True,True) if fit is None else tuple(fit['has']),apply_width_scale=h['apply_width_scale'],apply_p33_width_scale=h['apply_p33_width_scale'])
 result=model.outgoing_density(meta['parameters'],maid_xsec.ResonanceParameters(*r['parameters']),h['parameters'],e,ep,cos,**args)
 assert np.all(np.asarray(result.value_status)<=1),(ion,hit,probe,name,np.asarray(result.value_status))
 jac=geometry.to_wq2(e,ep,cos,mass=c.proton_mass if hit==2212 else c.neutron_mass,incident_mass=mi,final_mass=ml)[2]
 return np.asarray(result.value),np.asarray(jac)

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
 targets=(1000060120,1000180400,1000260560);names=('P33(1232)','S11(1535)','F35(1905)','F37(1950)');source={p:sha(ROOT/p) for p in SOURCES}
 rows=[[ion,hit,probe,name,10.,w,q] for ion in targets for hit in (2212,2112) for probe in (11,-11,13,-13,15,-15) for name in names for w,q in ((1.2,.7),(1.55,.7),(1.9,2.))]
 seed=BASE/'rs-original-density-seal-v1/XML-fixture.json';seedrows=json.loads(seed.read_text())['rows'];rows += [[ion,*row] for ion in targets for row in seedrows]
 signature=digest(dict(source=source,rows=rows,seed_sha256=sha(seed),profiles=PROFILES));cp=out/'progress.json';saved=json.loads(cp.read_text()) if cp.exists() else dict(signature=signature,profiles=[]);assert saved['signature']==signature
 for profile in PROFILES:
  if any(p['profile']==profile for p in saved['profiles']):continue
  rs=profile!='Default';name='maid_rs_nuclear_projection' if rs else 'maid_nuclear_projection';owning=GENIE/'src/Physics/Resonance/XSection'
  paths=[owning/p for p in ('MAIDRESPXSec.cxx','MAIDRESPXSec.h','MAIDHelicityAmplModelEMp.cxx','MAIDHelicityAmplModelEMn.cxx','RSHelicityAmplModelEMp.cxx','RSHelicityAmplModelEMn.cxx')]+[GENIE/'src/Framework/Interaction/KPhaseSpace.cxx',GENIE/'src/Framework/Utils/KineUtils.cxx',ROOT/'reference'/f'{name}.cxx',ROOT/'out/reference'/(name.replace('_','-')+'-build-command.json')]
  native=DirectCampaign(out/('rs-native' if rs else 'ordinary-native'),ROOT/'out/reference'/name,paths,genie=GENIE,tune='G21_11m_00_000',native_profile='MAID_nuclear_stationary_physicalhit_owning_outgoing_density_noPauli_noFallback')
  with heavy('Nuclear MAID owning outgoing native '+profile):data=native(profile,rows)
  meta=data[0];assert meta['profile']==profile;partial=out/f'{profile}-groups.json';groups=json.loads(partial.read_text()) if partial.exists() else dict(signature=signature,groups=[]);assert groups['signature']==signature
  values=np.zeros(len(rows));jacobians=values.copy()
  for hit in (2212,2112):
   with heavy('Nuclear MAID outgoing six-flavor hit group '+profile+' '+str(hit)):
    for probe in (11,-11,13,-13,15,-15):
     tag=f'{hit}:{probe}';record=next((p for p in groups['groups'] if p['tag']==tag),None)
     if record is None:
      indices=[];v=[];j=[]
      for ion in targets:
       for name_res in meta['resonances']:
        ix=[i for i,r in enumerate(rows) if r[:4]==[ion,hit,probe,name_res]]
        if not ix:continue
        a,b=evaluate(meta,rows,data[1:],ix,rs);indices+=ix;v+=a.tolist();j+=b.tolist()
      record=dict(tag=tag,indices=indices,value=v,jacobian=j);groups['groups'].append(record);atomic_json(partial,groups);print('Nuclear MAID outgoing group saved',profile,tag,flush=True)
     values[record['indices']]=record['value'];jacobians[record['indices']]=record['jacobian']
  expected=np.array([v['projected_value'] for v in data[1:]]);jn=np.array([v['jacobian'] for v in data[1:]]);ve=float(np.max(abs(values-expected)/np.maximum(abs(expected),1e-18)));je=float(np.max(abs(jacobians-jn)/abs(jn)));assert max(ve,je)<2e-11,(profile,ve,je)
  for row,r in zip(rows,data[1:]):
   ion,hit=row[:2];a,z=(ion//10)%1000,(ion//10000)%1000;count=z if hit==2212 else a-z
   assert r['actual_a']==a and r['actual_z']==z and r['species_count']==count and not r['assume_free'] and r['hit_momentum']==0 and r['valid_process'] and abs(r['cosine'])<1
   assert r['hit_energy']==r['mass']==meta['proton_mass' if hit==2212 else 'neutron_mass'] and r['incident_mass']==r['final_mass']==r['lepton_mass']
   np.testing.assert_allclose(r['projected_value'],count*r['assume_free_projected_value'],rtol=3e-15,atol=0)
  report=dict(profile=profile,points=len(rows),maximum_relative_projection=ve,maximum_relative_jacobian=je,native_identity_hash=native.identity_hash);saved['profiles'].append(report);atomic_json(cp,saved)
  atomic_json(out/f'{profile}-fixture.json',dict(rows=rows,native=data,source_hashes=source));atomic_json(out/f'{profile}-comparison.json',report|dict(values=values.tolist(),jacobians=jacobians.tolist()));print('Nuclear MAID outgoing profile saved',report,flush=True)
 atomic_json(out/'summary.json',dict(passed=True,points=len(rows)*len(PROFILES),profiles=saved['profiles'],source_hashes=source,scope='Developing stationary C12/Ar40/Fe56 six-charged outgoing values, ordinaryDefault and fourRS provider names; physical hit masses, one species count. No XML derivatives, fallback projection, nuclear fold, bin/total or tune promotion.'))
if __name__=='__main__':main()
