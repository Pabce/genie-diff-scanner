#!/usr/bin/env python3
"""Bounded normal empirical parent with live deterministic SuSA QE children."""
from pathlib import Path
import argparse,json,threading,time
from direct_native_campaign import DirectCampaign,sha
from validate_coherent_ar_dependencies import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev');read=lambda p:json.loads(Path(p).read_text())
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
 deps=['models/mec_empirical_tensor.py','models/mec_empirical.py','models/qel_tensor_totals.py','models/qel_susav2_general.py','models/qel_susav2_integrals.py','models/qel_crpa_hybrid.py','models/tensor_weak.py','models/mec_controls.py','models/nuclear_general.py','assets/tensors.py','core/contracts.py']
 sources={str(p):sha(p) for p in [Path(__file__).resolve()]+[ROOT/'src/genie_diff_scanner'/p for p in deps]}
 cases=[dict(name='Ar40-numu-pn',row=[1000180400,14,'CC',2000000201,.3]),dict(name='Ar40-electron-pn',row=[1000180400,11,'EM',2000000201,.3])]
 overrides={'model:QvalueShifterAlg':'genie::QvalueShifter/Default','shifter:QvalueShift@Pdg=1000180400':-.03,'integrator:NSV-Q3Max':.2}
 identity=dict(sources=sources,cases=cases,overrides=overrides,orders=[4,8],tolerances=[1e-7,1e-9],native_cap_per_child=5000000,value_gate=3e-6,gradient_refinement_gate=3e-6)
 ip=out/'processing-identity.json'
 if ip.exists():assert read(ip)==identity
 atomic_json(ip,identity);stop=threading.Event()
 def pulse():
  while not stop.wait(20):print('Empirical tensor composition waiting/running; every native vector and pure rule retained',flush=True)
 threading.Thread(target=pulse,daemon=True).start()
 try:
  prior=read(ROOT/'audit/full-port-execution-2026-10-31/qel-tensor-totals/pilot-xml-v1/identity.json')
  files=[Path(p) for p in prior['files'] if '/out/reference/' not in p]+[ROOT/'reference/mec_empirical_tensor.cxx',ROOT/'reference/empirical_susa_child.h',ROOT/'out/reference/mec-empirical-tensor-build-command.json',GENIE/'src/Physics/Multinucleon/XSection/EmpiricalMECPXSec2015.cxx',GENIE/'src/Framework/EventGen/HybridXSecAlgorithm.cxx']
  with Slot():
   native=DirectCampaign(out,ROOT/'out/reference/mec_empirical_tensor',files,genie=GENIE,timeout=300,native_profile='unchanged_normal_empirical_parent;explicit_owned_deterministic_SuSA_density_projection_children;not_literal_VEGAS_MISER_or_cache')
   import jax
   jax.config.update('jax_enable_x64',True)
   import jax.numpy as jnp
   import numpy as np
   from genie_diff_scanner.models import mec_empirical_tensor as model,mec_empirical,qel_susav2_general as point
   from genie_diff_scanner.models.nuclear_general import Target,load_fermi_table
   from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
  reports=[]
  for case in cases:
   name=case['name'];raws=[]
   for tolerance in identity['tolerances']:
    path=out/f'{name}-native-{tolerance:.0e}.json'
    if path.exists():raw=read(path)
    else:
     with Slot():raw=native('SuSAv2',[case['row']+[tolerance,identity['native_cap_per_child']]],overrides);atomic_json(path,raw)
    h,row=raw;assert h['explicit_deterministic_child_profile'] and not h['literal_native_stochastic_Integral'];assert h['integrator_algorithm']=='genie::MECXSec' and h['integrator_configuration']=='Default'
    for child in row['children']:
     r=child['projection'];assert r['status']==0 and r['calls']==r['evaluations'] and 0<r['calls']<r['cap']==5000000 and np.isfinite(r['value']) and 0<=r['error_estimate']<=tolerance*abs(r['value'])
    raws.append(raw)
   h,native_row=raws[-1];target,probe,current,cluster,e=case['row'];table=load_fermi_table(h['resolved_xml']['FermiMomentumTables.xml'],h['kf_table']);profiles=[];assets=[];qe=None;metas={}
   for child in native_row['children']:
    hit=child['hit'];meta=child['projection'];metas[hit]=meta;profile,kf=point.profile_from_table(Target((target//10)%1000,(target//10000)%1000),probe,hit,table,table_name=h['kf_table'],qvalue_shifter=True,reference_q_value=meta['reference_q_value']);profiles.append(profile)
    p={k:v['value'] for k,v in h['registry'].items() if v['type']=='double'}|kf|{'CKM-Vud':h['ckm_registry']['CKM-Vud']['value'],'EM-Q2-min':h['em_q2_min']}|{k:v['value'] for k,v in h['shifter_registry'].items() if v['type']=='double'};p={k:float(p[k]) for k in point.parameter_keys(profile,p)}|{'NSV-Q3Max':float(meta['q3max'])}
    if qe is not None:assert qe==p
    qe=p;key=profile.kind+'@Pdg=1000060120';path=GENIE/'data/evgen/hadron_tensors/crpa_susav2'/h['tensor_registry'][key]['value']
    with Slot():assets.append(point.load_tensor(path,profile,expected_sha256=sha(path),policy='g21_verified_zero_tail'))
   assert tuple(p.hit for p in profiles)==((2112,) if current=='CC' else (2212,2112))
   empirical={k:float(h['empirical_registry'][k]['value']) for k in mec_empirical.rate_keys(current)};parameters={'empirical':empirical,'qe':qe};keys=[(consumer,key) for consumer in ('empirical','qe') for key in sorted(parameters[consumer])];x=np.array([parameters[c][k] for c,k in keys]);scales=np.maximum(abs(x),.01);first=next(iter(metas.values()))
   proton_mass=metas[2212]['hit_mass'] if 2212 in metas else first['recoil_mass'];neutron_mass=metas[2112]['hit_mass'] if 2112 in metas else first['recoil_mass']
   options=dict(cluster='pn',incident_mass=first['incident_mass'],final_mass=first['final_mass'],proton_mass=proton_mass,neutron_mass=neutron_mass,alpha=h['alpha'],fermi_constant=h['gf'])
   inputs=dict(case=case,keys=keys,parameters=parameters,header=h,native_row=native_row,options=options,asset_hashes={a.path:a.sha256 for a in assets},assets=[dict(path=a.path,sha256=a.sha256,hit=p.hit) for a,p in zip(assets,profiles)])
   atomic_json(out/f'{name}-inputs.json',inputs);rules=[]
   for order in identity['orders']:
    path=out/f'{name}-pure-{order}.json'
    if path.exists():r=read(path)
    else:
     with Slot():
      rule=gauss_legendre(order)
      def fn(v):
       p={c:{k:v[j] for j,(cc,k) in enumerate(keys) if cc==c} for c in ('empirical','qe')}
       return model.normal_total(p,tuple(a.tensor for a in assets),tuple(profiles),e,rule,**options).total
      began=time.monotonic();value,gradient=jax.jit(lambda v:(fn(v),jax.jacfwd(fn)(v)))(jnp.asarray(x));r=dict(value=float(value),gradient=np.asarray(gradient).tolist(),seconds=time.monotonic()-began);assert np.isfinite(r['gradient']).all();atomic_json(path,r);jax.clear_caches();print('Empirical tensor pure rule checkpoint',name,order,r['seconds'],flush=True)
    rules.append(r)
   coarse,fine=rules;value=fine['value'];metrics=dict(native_relative=abs(value-native_row['value'])/abs(value),native_refinement=abs(raws[0][1]['value']-native_row['value'])/abs(native_row['value']),value_refinement=abs(coarse['value']-value)/abs(value),gradient_refinement=float(np.max(abs(np.array(coarse['gradient'])-np.array(fine['gradient']))*scales/abs(value))))
   report=dict(passed=max(metrics.values())<3e-6,name=name,coordinates=len(keys),value=value,**metrics);atomic_json(out/f'{name}-comparison.json',report);assert report['passed'],report;reports.append(report);print('Empirical tensor composition profile passed',report,flush=True)
  assert all(sha(p)==h for p,h in sources.items());atomic_json(out/'summary.json',dict(passed=True,profiles=reports,sources=sources,native_new=native.calls,native_reused=native.cached,scope='Two recorded nuclear Ar40 E.3 normal empirical CC/EM pn rates with explicitly substituted deterministic native SuSA child projections and original species assets; value/selected-gradient refinement only. Native FD/isolated/other species or flavor domains pending; no literal stochastic or tune equality.'))
 finally:stop.set()
if __name__=='__main__':main()
