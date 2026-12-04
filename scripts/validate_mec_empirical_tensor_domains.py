#!/usr/bin/env python3
"""Value-only signed-flavor/pair extension of the selected-SuSA empirical profile."""
from pathlib import Path
import argparse,json,threading,time
from direct_native_campaign import DirectCampaign,sha
from validate_coherent_ar_dependencies import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/mec-general';GENIE=Path('/Users/pbarham/opt/genie-dev');read=lambda p:json.loads(Path(p).read_text())
PAIRS=(('nn',2000000200),('pn',2000000201),('pp',2000000202))
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path);a=ap.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
 # This continuation intentionally waits for the owning full-graph XML closure.
 seal=read(BASE/'empirical-tensor-seal-v1/seal.json');assert seal['passed']
 pilot=BASE/'empirical-tensor-pilot-v1';pid=read(pilot/'processing-identity.json');sources=pid['sources']|{str(Path(__file__).resolve()):sha(__file__)};assert all(sha(p)==h for p,h in sources.items())
 cases=[dict(name=f'Ar40-CC-{probe}',probe=probe,current='CC') for probe in (12,-12,14,-14,16,-16)]+[dict(name='Ar40-EM-11',probe=11,current='EM')]
 identity=dict(sources=sources,seal_sha256=sha(BASE/'empirical-tensor-seal-v1/seal.json'),cases=cases,rows_per_case=3,target=1000180400,energy=.3,overrides=pid['overrides'],orders=[4,8],tolerances=[1e-7,1e-9],native_cap_per_child=5000000,value_gate=3e-6,gradient_scope='No new derivative qualification; value-domain extension only')
 ip=out/'processing-identity.json'
 if ip.exists():assert read(ip)==identity
 atomic_json(ip,identity);stop=threading.Event()
 def pulse():
  while not stop.wait(20):print('Empirical pair/flavor value extension waiting/running; each native vector and rule checkpointed',flush=True)
 threading.Thread(target=pulse,daemon=True).start()
 try:
  bridge=read(BASE/'empirical-tensor-header-bridge-v1/identity.json');binary=ROOT/'out/reference/mec_empirical_tensor_profiled';files=[Path(p) for p in bridge['files'] if Path(p)!=binary]
  with Slot():
   native=DirectCampaign(out,binary,files,genie=GENIE,timeout=300,native_profile=bridge['native_profile'])
   import jax
   jax.config.update('jax_enable_x64',True)
   import jax.numpy as jnp
   import numpy as np
   from genie_diff_scanner.models import mec_empirical_tensor as model,mec_empirical,qel_susav2_general as point
   from genie_diff_scanner.models.nuclear_general import Target,load_fermi_table
   from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
   from genie_diff_scanner.core import Status
  reports=[]
  for case in cases:
   name=case['name'];probe=case['probe'];current=case['current'];rows=[[identity['target'],probe,current,cluster,identity['energy']] for pair,cluster in PAIRS];raws=[]
   for tolerance in identity['tolerances']:
    path=out/f'{name}-native-{tolerance:.0e}.json'
    if path.exists():raw=read(path)
    else:
     with Slot():raw=native('SuSAv2',[row+[tolerance,identity['native_cap_per_child']] for row in rows],identity['overrides']);atomic_json(path,raw)
    h=raw[0];assert h['config']=='Default' and h['qe_config']=='SuSAv2' and h['registry_consumer']=='genie::SuSAv2QELPXSec'
    assert h['explicit_deterministic_child_profile'] and not h['literal_native_stochastic_Integral'] and h['integrator_algorithm']=='genie::MECXSec' and h['integrator_configuration']=='Default'
    for row,expected in zip(raw[1:],rows):
     assert [row[k] for k in ['target','probe','current','cluster','energy']]==expected
     assert [child['hit'] for child in row['children']]==([2112 if probe>0 else 2212] if current=='CC' else [2212,2112])
     for child in row['children']:
      r=child['projection'];assert r['status']==0 and r['calls']==r['evaluations'] and 0<=r['calls']<r['cap']==5000000 and np.isfinite(r['value']) and np.isfinite(r['error_estimate']) and 0<=r['error_estimate']<=tolerance*abs(r['value'])
      if not r['above_threshold']:assert r['value']==0 and r['error_estimate']==0 and r['calls']==0
    assert len(raw)==4;raws.append(raw)
   h=raws[-1][0];native_row=raws[-1][2];table=load_fermi_table(h['resolved_xml']['FermiMomentumTables.xml'],h['kf_table']);profiles=[];assets=[];qe=None;metas={}
   for child in native_row['children']:
    hit=child['hit'];meta=child['projection'];metas[hit]=meta;profile,kf=point.profile_from_table(Target(40,18),probe,hit,table,table_name=h['kf_table'],qvalue_shifter=True,reference_q_value=meta['reference_q_value']);profiles.append(profile)
    p={k:v['value'] for k,v in h['registry'].items() if v['type']=='double'}|kf|{'CKM-Vud':h['ckm_registry']['CKM-Vud']['value'],'EM-Q2-min':h['em_q2_min']}|{k:v['value'] for k,v in h['shifter_registry'].items() if v['type']=='double'};p={k:float(p[k]) for k in point.parameter_keys(profile,p)}|{'NSV-Q3Max':float(meta['q3max'])}
    if qe is not None:assert qe==p
    qe=p;key=profile.kind+'@Pdg=1000060120';path=GENIE/'data/evgen/hadron_tensors/crpa_susav2'/h['tensor_registry'][key]['value']
    with Slot():assets.append(point.load_tensor(path,profile,expected_sha256=sha(path),policy='g21_verified_zero_tail'))
   empirical={k:float(h['empirical_registry'][k]['value']) for k in mec_empirical.rate_keys(current)};parameters={'empirical':empirical,'qe':qe};keys=[(c,k) for c in ('empirical','qe') for k in sorted(parameters[c])];vector=np.array([parameters[c][k] for c,k in keys]);first=next(iter(metas.values()))
   options=dict(incident_mass=first['incident_mass'],final_mass=first['final_mass'],proton_mass=metas[2212]['hit_mass'] if 2212 in metas else first['recoil_mass'],neutron_mass=metas[2112]['hit_mass'] if 2112 in metas else first['recoil_mass'],alpha=h['alpha'],fermi_constant=h['gf'])
   atomic_json(out/f'{name}-inputs.json',dict(case=case,rows=rows,header=h,native_rows=raws[-1][1:],parameters=parameters,keys=keys,vector=vector.tolist(),options=options,assets=[dict(path=x.path,sha256=x.sha256,hit=p.hit) for x,p in zip(assets,profiles)]));rules=[]
   for order in identity['orders']:
    path=out/f'{name}-pure-{order}.json'
    if path.exists():r=read(path)
    else:
     with Slot():
      rule=gauss_legendre(order)
      def fn(v):
       p={c:{k:v[j] for j,(cc,k) in enumerate(keys) if cc==c} for c in ('empirical','qe')}
       result=[model.normal_total(p,tuple(a.tensor for a in assets),tuple(profiles),identity['energy'],rule,cluster=pair,**options) for pair,cluster in PAIRS]
       return jnp.stack([x.total for x in result]),jnp.stack([x.value_status[0] for x in result])
      began=time.monotonic();values,statuses=jax.jit(fn)(jnp.asarray(vector));r=dict(value=np.asarray(values).tolist(),status=np.asarray(statuses).tolist(),seconds=time.monotonic()-began);assert np.isfinite(r['value']).all();atomic_json(path,r);jax.clear_caches();print('Empirical pair/flavor pure value rule checkpoint',name,order,r['seconds'],flush=True)
    rules.append(r)
   value=np.array(rules[-1]['value']);expected=np.array([r['value'] for r in raws[-1][1:]]);denom=np.maximum(abs(expected),max(np.max(abs(expected))*1e-12,1e-300));assert np.array_equal(value[expected==0],expected[expected==0]);assert np.array_equal(np.array(rules[-1]['status'])==Status.PHYSICAL_ZERO,expected==0);assert all(x in (Status.OK,Status.PHYSICAL_ZERO) for x in rules[-1]['status'])
   metrics=dict(native_scaled=float(np.max(abs(value-expected)/denom)),native_refinement=float(np.max(abs(np.array([r['value'] for r in raws[0][1:]])-expected)/denom)),value_refinement=float(np.max(abs(np.array(rules[0]['value'])-value)/denom)))
   r=dict(passed=max(metrics.values())<identity['value_gate'],name=name,values=value.tolist(),native=expected.tolist(),statuses=rules[-1]['status'],**metrics);atomic_json(out/f'{name}-comparison.json',r);assert r['passed'],r;reports.append(r);print('Empirical pair/flavor value comparison passed',r,flush=True)
  assert all(sha(p)==h for p,h in sources.items());atomic_json(out/'summary.json',dict(passed=True,profiles=reports,points=21,sources=sources,native_new=native.calls,native_reused=native.cached,scope='Value-only Ar40 E.3 selected deterministic SuSAv2 composition for all three pair clusters, six signed weak flavors and positive electron. Tau below-threshold zeros and forbidden weak-pair zeros are explicit; no new XML/geometry derivatives, other charged-lepton selectors, stochastic total or tune promotion.'))
 finally:stop.set()
if __name__=='__main__':main()
