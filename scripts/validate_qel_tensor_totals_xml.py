#!/usr/bin/env python3
"""Bounded named SuSA native-total-domain pilot, every rule checkpointed."""
from pathlib import Path
import argparse,json,time,threading
from direct_native_campaign import DirectCampaign,sha
from validate_coherent_ar_dependencies import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')
read=lambda p:json.loads(Path(p).read_text())
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
 paths=[Path(__file__).resolve()]+[ROOT/'src/genie_diff_scanner'/p for p in ['models/qel_tensor_totals.py','models/qel_susav2_general.py','models/qel_susav2_integrals.py','models/qel_crpa_hybrid.py','models/tensor_weak.py','models/mec_controls.py','models/nuclear_general.py','assets/tensors.py']];sources={str(p):sha(p) for p in paths}
 cases=[dict(name='Ar40-numu',row=[1000180400,14,2112,.3]),dict(name='Ar40-electron-p',row=[1000180400,11,2212,.3])];overrides={'model:QvalueShifterAlg':'genie::QvalueShifter/Default','shifter:QvalueShift@Pdg=1000180400':-.03,'integrator:NSV-Q3Max':.2}
 identity=dict(sources=sources,cases=cases,overrides=overrides,orders=[4,8],tolerances=[1e-7,1e-9],native_cap=5000000,value_gate=3e-6,gradient_refinement_gate=3e-6)
 ip=out/'processing-identity.json'
 if ip.exists():assert read(ip)==identity
 atomic_json(ip,identity);stop=threading.Event()
 def pulse():
  while not stop.wait(20):print('QE native total-domain pilot waiting/running; each native vector and pure rule checkpointed',flush=True)
 threading.Thread(target=pulse,daemon=True).start()
 try:
  prior=read(ROOT/'audit/full-port-execution-2026-10-31/qel-susav2-general/point-pilot-v2/identity.json');files=[Path(p) for p in prior['files'] if '/out/reference/' not in p]+[ROOT/'reference/qel_susav2_total_domain_xml.cxx',ROOT/'out/reference/qel-susav2-total-domain-xml-build-command.json']+[GENIE/'src'/p for p in ['Physics/Multinucleon/XSection/MECXSec.cxx','Framework/Interaction/KPhaseSpace.cxx']]
  with Slot():
   native=DirectCampaign(out,ROOT/'out/reference/qel_susav2_total_domain_xml',files,genie=GENIE,timeout=300,native_profile='named_SuSAv2_stationary_QE_native_MECXSec_rectangle_threshold;independent_nested_cell_GSL;not_VEGAS_MISER')
   import jax
   jax.config.update('jax_enable_x64',True)
   import jax.numpy as jnp
   import numpy as np
   from genie_diff_scanner.models import qel_tensor_totals as m,qel_susav2_general as point
   from genie_diff_scanner.models.nuclear_general import Target,load_fermi_table
   from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
  reports=[]
  for case in cases:
   name=case['name'];rr=[]
   for tol in identity['tolerances']:
    p=out/f'{name}-native-{tol:.0e}.json'
    if p.exists():r=read(p)
    else:
     with Slot():r=native('SuSAv2',[case['row']+[tol,identity['native_cap']]],overrides);atomic_json(p,r)
    h,v=r;assert h['integrator_registry']['NSV-Q3Max']['value']==.2 and v['q3max']==.2 and v['status']==0 and v['calls']==v['evaluations'] and v['calls']<v['cap'] and np.isfinite(v['error_estimate']);rr.append(r)
   h,meta=rr[-1];target,probe,hit,e=case['row'];table=load_fermi_table(h['resolved_xml']['FermiMomentumTables.xml'],h['kf_table']);profile,kf=point.profile_from_table(Target((target//10)%1000,(target//10000)%1000),probe,hit,table,table_name=h['kf_table'],qvalue_shifter=True,reference_q_value=meta['reference_q_value'])
   parameters={k:v['value'] for k,v in h['registry'].items() if v['type']=='double'}|kf|{'CKM-Vud':h['ckm_registry']['CKM-Vud']['value'],'EM-Q2-min':h['em_q2_min']}|{k:v['value'] for k,v in h['shifter_registry'].items() if v['type']=='double'};parameters={k:float(parameters[k]) for k in point.parameter_keys(profile,parameters)}|{'NSV-Q3Max':float(meta['q3max'])};keys=sorted(parameters);x=np.array([parameters[k] for k in keys]);scales=np.maximum(abs(x),.01)
   key=profile.kind+'@Pdg=1000060120';assetpath=GENIE/'data/evgen/hadron_tensors/crpa_susav2'/h['tensor_registry'][key]['value']
   with Slot():asset=point.load_tensor(assetpath,profile,expected_sha256=sha(assetpath),policy='g21_verified_zero_tail')
   atomic_json(out/f'{name}-inputs.json',dict(case=case,keys=keys,parameters=parameters,meta=meta,header=h,asset_hashes={asset.path:asset.sha256}));rules=[]
   for order in identity['orders']:
    p=out/f'{name}-pure-{order}.json'
    if p.exists():r=read(p)
    else:
     with Slot():
      rule=gauss_legendre(order)
      def fn(v):return m.integral(asset.tensor,profile,dict(zip(keys,v)),e,rule,incident_mass=meta['incident_mass'],final_mass=meta['final_mass'],hit_mass=meta['hit_mass'],recoil_mass=meta['recoil_mass'],alpha=h['alpha'],fermi_constant=h['gf']).total
      began=time.monotonic();value,gradient=jax.jit(lambda v:(fn(v),jax.jacfwd(fn)(v)))(jnp.asarray(x));r=dict(value=float(value),gradient=np.asarray(gradient).tolist(),seconds=time.monotonic()-began);assert np.isfinite(r['gradient']).all();atomic_json(p,r);jax.clear_caches();print('QE total-domain pure rule checkpoint',name,order,r['seconds'],flush=True)
    rules.append(r)
   coarse,fine=rules;v=fine['value'];nr=abs(rr[0][1]['value']-rr[1][1]['value'])/abs(rr[1][1]['value']);ne=abs(v-rr[1][1]['value'])/abs(v);vr=abs(coarse['value']-v)/abs(v);gr=float(np.max(abs(np.asarray(coarse['gradient'])-np.asarray(fine['gradient']))*scales/abs(v)));report=dict(passed=bool(max(nr,ne,vr)<identity['value_gate'] and gr<identity['gradient_refinement_gate']),name=name,value=v,native_relative=ne,native_refinement=nr,value_refinement=vr,gradient_refinement=gr,coordinates=len(keys));atomic_json(out/f'{name}-comparison.json',report);assert report['passed'],report;reports.append(report);print('QE total-domain pilot profile passed',report,flush=True)
  assert all(sha(p)==h for p,h in sources.items());atomic_json(out/'summary.json',dict(passed=True,profiles=reports,sources=sources,native_new=native.calls,native_reused=native.cached,scope='Two recorded stationary Ar40 E.3 profiles with explicit NSV-Q3Max.2, optional QvalueShifter, native threshold and actual MECXSec rectangle. Independent adaptive reference; no native stochastic Integral or full tune equality. XML FD/isolated proof pending.'))
 finally:stop.set()
if __name__=='__main__':main()
