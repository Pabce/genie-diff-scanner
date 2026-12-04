"""Selected fresh native XML count bridge plus sealed elementary-XML transport.

Closed ordinary Default elementary profile only;48 availability coordinates excluded. Nuclear momentum,
Pauli effects, bindings, folds and totals are outside this fixed-state profile.
"""
from pathlib import Path
import argparse,json
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from direct_native_campaign import DirectCampaign,sha,digest
from genie_diff_scanner.inventory.native import atomic_json
from res_mk_validation_lock import heavy
from maid_density_profile import resolved
from validate_maid_nuclear import ROOT,GENIE,SOURCES
BASE=ROOT/'audit/full-port-execution-2026-10-31/maid'


def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',required=True,type=Path);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
 profile='Default';seal= json.loads((BASE/'default-density-seal-v1/seal.json').read_text())
 assert seal['state']=='passed_bounded_Default_MAID_density_380_regular_XML' and seal['coordinates']==380
 pilot=json.loads((BASE/'nuclear-pilot-v1/summary.json').read_text());assert pilot['state']=='passed_bounded_stationary_nuclear_values_only'
 for p,h in pilot['source_hashes'].items():assert sha(ROOT/p)==h,p
 for p,h in seal['files'].items():assert sha(p)==h,p
 fixture=json.loads((BASE/'default-density-seal-v1/XML-fixture.json').read_text());state=json.loads((BASE/'default-density-seal-v1/XML-record.json').read_text())
 blocks=sorted(state['AD_blocks'],key=lambda r:r['start']);jac=np.concatenate([np.asarray(b['jacobian']) for b in blocks],axis=1);assert jac.shape==(len(fixture['rows']),380)
 entries=[e for e in fixture['manifest'] if e['disposition']=='regular_local'];assert len(entries)==len(state['checks'])==380 and len(fixture['unqualified_coordinates'])==48
 selected=['model::RES-EM-XSecScale','model::PionMass','model::DeltaMass','proton::MAID2007-A12@S11(1535)-A0','neutron::MAID2007-A12@S11(1535)-A0']
 assert all(any(e['key']==key for e in entries) for key in selected)
 rows=[[ion,*row] for ion in (1000060120,1000180400,1000260560) for row in fixture['rows']]
 expected=np.array([v['value']*((ion//10000)%1000 if row[0]==2212 else (ion//10)%1000-(ion//10000)%1000) for ion in (1000060120,1000180400,1000260560) for row,v in zip(fixture['rows'],fixture['native'][1:])])
 expected_jac=np.concatenate([jac*np.array([(ion//10000)%1000 if row[0]==2212 else (ion//10)%1000-(ion//10000)%1000 for row in fixture['rows']])[:,None] for ion in (1000060120,1000180400,1000260560)])
 identity=json.loads((BASE/'nuclear-pilot-v1/identity.json').read_text())
 native=DirectCampaign(out,ROOT/'out/reference/maid_nuclear',list(map(Path,identity['files'])),genie=GENIE,tune='G21_11m_00_000',native_profile='MAID_stationary_physical_hit_nuclear_species_no_Pauli_fresh_RS_normalization')
 assert native.identity_hash==pilot['native_identity_hash']
 sources={p:sha(ROOT/p) for p in (*SOURCES,'scripts/maid_nuclear_profile.py','scripts/qualify_maid_nuclear.py')}
 signature=digest(dict(source=sources,native=native.identity_hash,free_fixture=sha(BASE/'default-density-seal-v1/XML-fixture.json'),elementary_seal=sha(BASE/'default-density-seal-v1/seal.json'),rows=rows,selected=selected))
 cp=out/'progress.json';saved=json.loads(cp.read_text()) if cp.exists() else dict(signature=signature,checks=[]);assert saved['signature']==signature
 with heavy('RS nuclear MAID selected XML nominal'):data=native(profile,rows)
 def verify(data,overrides):
  meta=data[0]
  assert not meta['fallback_enabled'] and meta['fallback'] is None
  assert meta['options']==fixture['native'][0]['options']
  for k in ('alpha','proton_mass','neutron_mass','photon_test','small_number','q2_min'):assert meta[k]==fixture['native'][0][k]
  for name,r in meta['resonances'].items():
   for k in ('selected','orbital'):assert r[k]==fixture['native'][0]['resonances'][name][k]
  for side in ('proton','neutron'):
   assert meta[side]==fixture['native'][0][side] or overrides
  for item in entries:
   wanted=overrides.get(item['key'],item['nominal']);assert resolved(meta,item)==wanted,(item['key'],resolved(meta,item),wanted)
  for row,r in zip(rows,data[1:]):
   ion,hit=row[:2];a,z=(ion//10)%1000,(ion//10000)%1000;count=z if hit==2212 else a-z
   assert r['actual_a']==a and r['actual_z']==z and r['species_count']==count and not r['assume_free'] and r['hit_momentum']==0
   assert r['mass']==r['hit_energy']==meta['proton_mass' if hit==2212 else 'neutron_mass'] and r['value']==count*r['assume_free_value']
 verify(data,{})
 nominal=np.array([r['value'] for r in data[1:]]);denom=np.maximum(abs(nominal),max(np.max(abs(nominal))*1e-10,1e-18));error=float(np.max(abs(nominal-expected)/denom));assert error<2e-11
 flags=[(r['provider_valid'],r['valid_kinematics']) for r in data[1:]]
 atomic_json(out/'fixture.json',dict(rows=rows,native=data,manifest=entries,expected=expected.tolist(),transported_jacobian=expected_jac.tolist(),free_fixture_sha256=sha(BASE/'default-density-seal-v1/XML-fixture.json'),elementary_seal_sha256=sha(BASE/'default-density-seal-v1/seal.json'),source_hashes=sources))
 for key in selected:
  if any(c['key']==key for c in saved['checks']):continue
  col=next(i for i,e in enumerate(entries) if e['key']==key);item=entries[col];parameter=item['nominal'];scale=max(abs(parameter),1e-4)
  fractions=(2.5e-5,6.25e-6) if item['kind']=='resonance' and item['index'] in (0,1) else (1e-4,2.5e-5);checks=[]
  with heavy('RS nuclear MAID selected native XML '+key):
   for fraction in fractions:
    step=fraction*scale;pair=[]
    for sign in (-1,1):
     overrides={key:parameter+sign*step};changed=native(profile,rows,overrides);verify(changed,overrides)
     assert [(r['provider_valid'],r['valid_kinematics']) for r in changed[1:]]==flags
     pair.append(np.array([r['value'] for r in changed[1:]]))
    fd=(pair[1]-pair[0])/(2*step);err=float(np.max(abs(fd-expected_jac[:,col])*scale/denom))
    check=dict(step=step,native_fd=fd.tolist(),scaled_error=err);atomic_json(out/'latest-fd.json',dict(key=key,check=check));assert err<2e-5,(key,err);checks.append(check)
  saved['checks'].append(dict(key=key,steps=checks));atomic_json(cp,saved);print('RS nuclear MAID native XML saved',key,len(saved['checks']),'/5',flush=True)
 atomic_json(out/'summary.json',dict(passed=True,profile=profile,points=len(rows),transported_XML_coordinates=380,excluded_coordinates=48,fresh_native_coordinates=5,two_step_checks=10,maximum_native_value=error,maximum_native_fd=max(s['scaled_error'] for c in saved['checks'] for s in c['steps']),native_identity_hash=native.identity_hash,source_hashes=sources,scope='C12/Ar40/Fe56 stationary E4 electron p/n; exact species factor transports all380 regular sealed elementary XML partials at matching56 states per target, with5 selected fresh native controls/two steps. Isolated full-coordinate production proof remains separate; no fold/Pauli/general-target/integral claim.'))


if __name__=='__main__':main()
