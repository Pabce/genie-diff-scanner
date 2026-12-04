"""Bounded native owning projection of the four named MAID RS providers."""
from pathlib import Path
import argparse,json
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import maid_rs_xsec as point,maid_projection as projection
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from res_mk_validation_lock import heavy
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev');BASE=ROOT/'audit/full-port-execution-2026-10-31/maid'
PROFILES=('DirectAS-RSOriginal','DirectAS-RSOriginalP33','RSOriginalP33','RSOriginalP33-QStar')
SOURCES=('src/genie_diff_scanner/models/maid_projection.py','src/genie_diff_scanner/models/maid_rs_xsec.py','src/genie_diff_scanner/models/maid_rs_helicity.py','src/genie_diff_scanner/models/maid_xsec.py','src/genie_diff_scanner/models/maid_helicity.py','src/genie_diff_scanner/models/res_em.py','src/genie_diff_scanner/models/res_weak.py','scripts/validate_maid_rs_projection.py','scripts/maid_rs_projection_profile.py')

def evaluate(meta,rows,native,ix):
 hit,probe,name=rows[ix[0]][:3];h=meta['proton' if hit==2212 else 'neutron'];r=meta['resonances'][name]
 e,w,q=(jnp.asarray([rows[i][k] for i in ix]) for k in (3,4,5))
 ep,cos=(jnp.asarray([native[i][k] for i in ix]) for k in ('eprime','cosine'))
 ml={native[i]['final_mass'] for i in ix};mi={native[i]['incident_mass'] for i in ix};assert len(mi)==len(ml)==1;mi=mi.pop();ml=ml.pop()
 c=point.Constants(**{k:meta[k] for k in point.Constants._fields});options=point.Options(**meta['options']);res=point.ResonanceParameters(*r['parameters'])
 args=dict(resonance=name,orbital=r['orbital'],hit=hit,probe=probe,constants=c,options=options,selected=r['selected'],pole_mass=r['pole_mass'],q_convention=h['q_convention'])
 a=point.density(meta['parameters'],res,h['parameters'],e,w,q,lepton_mass=ml,source=h['amplitude_source'],**args)
 b=projection.outgoing_density(meta['parameters'],res,h['parameters'],e,ep,cos,incident_mass=mi,final_mass=ml,rs_source=h['amplitude_source'],**args)
 jac=projection.to_wq2(e,ep,cos,mass=c.proton_mass if hit==2212 else c.neutron_mass,incident_mass=mi,final_mass=ml)[2]
 assert np.all(np.asarray(a.value_status)<=1) and np.all(np.asarray(b.value_status)<=1)
 return np.asarray(a.value),np.asarray(b.value),np.asarray(jac)

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',required=True,type=Path);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
 owning=GENIE/'src/Physics/Resonance/XSection';paths=[owning/n for n in ('MAIDRESPXSec.cxx','MAIDRESPXSec.h','MAIDHelicityAmplModelEMp.cxx','MAIDHelicityAmplModelEMn.cxx','RSHelicityAmplModelEMp.cxx','RSHelicityAmplModelEMn.cxx')]
 paths += [GENIE/'src/Framework/ParticleData/BaryonResUtils.cxx',GENIE/'src/Framework/Interaction/KPhaseSpace.cxx',GENIE/'src/Framework/Utils/KineUtils.cxx',ROOT/'reference/maid_rs_projection.cxx',ROOT/'out/reference/maid-rs-projection-build-command.json']
 native=DirectCampaign(out,ROOT/'out/reference/maid_rs_projection',paths,genie=GENIE,tune='G21_11m_00_000',native_profile='MAID_RS_providers_MAIDW2_stationary_outgoing_free_density_no_fallback_no_parent_cap')
 seed=BASE/'rs-density-xml-v2/DirectAS-RSOriginal-fixture.json';fixture=json.loads(seed.read_text());names=('P33(1232)','S11(1535)','F35(1905)','F37(1950)')
 rows=[[hit,probe,name,10.,w,q] for hit in (2212,2112) for probe in (11,-11,13,-13,15,-15) for name in names for w,q in ((1.2,.7),(1.55,.7),(1.9,2.))]+fixture['rows']
 sources={p:sha(ROOT/p) for p in SOURCES};signature=digest(dict(sources=sources,rows=rows,native=native.identity_hash,seed_sha256=sha(seed)))
 cp=out/'progress.json';saved=json.loads(cp.read_text()) if cp.exists() else dict(signature=signature,profiles=[]);assert saved['signature']==signature
 for profile in PROFILES:
  if any(r['profile']==profile for r in saved['profiles']):continue
  with heavy('MAID RS owning projection native '+profile):data=native(profile,rows)
  meta=data[0];assert meta['profile']==profile;partial=out/(profile+'-groups.json');groups=json.loads(partial.read_text()) if partial.exists() else dict(signature=signature,groups=[]);assert groups['signature']==signature
  values=np.zeros(len(rows));projected=values.copy();jacobians=values.copy()
  for hit in (2212,2112):
   with heavy('MAID RS projection six-flavor hit group '+profile+' '+str(hit)):
    for probe in (11,-11,13,-13,15,-15):
     tag=f'{hit}:{probe}';record=next((g for g in groups['groups'] if g['tag']==tag),None)
     if record is None:
      ix=[];v=[];p=[];j=[]
      for name in meta['resonances']:
       indices=[i for i,r in enumerate(rows) if r[:3]==[hit,probe,name]]
       if not indices:continue
       a,b,c=evaluate(meta,rows,data[1:],indices);ix+=indices;v+=a.tolist();p+=b.tolist();j+=c.tolist()
      record=dict(tag=tag,indices=ix,value=v,projected=p,jacobian=j);groups['groups'].append(record);atomic_json(partial,groups);print('MAID RS projection group saved',profile,tag,flush=True)
     values[record['indices']]=record['value'];projected[record['indices']]=record['projected'];jacobians[record['indices']]=record['jacobian']
  expected=np.asarray([r['value'] for r in data[1:]]);projected_native=np.asarray([r['projected_value'] for r in data[1:]]);jac_native=np.asarray([r['jacobian'] for r in data[1:]])
  error=float(np.max(abs(values-expected)/np.maximum(abs(expected),1e-18)));perror=float(np.max(abs(projected-projected_native)/np.maximum(abs(projected_native),1e-18)));jerror=float(np.max(abs(jacobians-jac_native)/abs(jac_native)))
  assert max(error,perror,jerror)<2e-11,(profile,error,perror,jerror)
  for row,r in zip(rows,data[1:]):
   assert r['actual_a']==1 and r['actual_z']==(row[0]==2212) and r['assume_free'] and r['valid_process'] and abs(r['cosine'])<1 and r['incident_mass']==r['final_mass']==r['lepton_mass']
  report=dict(profile=profile,points=len(rows),maximum_density_scaled=error,maximum_projection_scaled=perror,maximum_relative_jacobian=jerror,zeros=int(np.count_nonzero(expected==0)))
  atomic_json(out/(profile+'-fixture.json'),dict(rows=rows,native=data,source_hashes=sources));atomic_json(out/(profile+'-comparison.json'),report|dict(value=values.tolist(),projected=projected.tolist(),jacobian=jacobians.tolist()))
  saved['profiles'].append(report);atomic_json(cp,saved);print('MAID RS projection profile saved',report,flush=True)
 atomic_json(out/'summary.json',dict(passed=True,points=len(rows)*len(PROFILES),profiles=saved['profiles'],source_hashes=sources,native_identity_hash=native.identity_hash,scope='Four named MAIDW2 RS-provider stationary free outgoing point values, six charged flavors/signs E10 representative resonances and matched E4 electron XML points. No XML derivative, bins, totals, nuclear folds or tune routing promotion.'))
if __name__=='__main__':main()
