#!/usr/bin/env python3
"""Bounded microscopic native-total-domain projections, separate from stochastic MECXSec."""
from pathlib import Path
import argparse,json,threading,time
from direct_native_campaign import DirectCampaign,sha
from validate_qel_crpa_hybrid import ROOT,GENIE,ASSETS,campaign
from validate_coherent_ar_dependencies import Slot
from genie_diff_scanner.inventory.native import atomic_json

def read(p):return json.loads(Path(p).read_text())
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
 sources={str(p):sha(p) for p in [Path(__file__).resolve(),ROOT/'src/genie_diff_scanner/models/qel_tensor_totals.py',ROOT/'src/genie_diff_scanner/models/qel_crpa_hybrid.py',ROOT/'src/genie_diff_scanner/models/qel_susav2_integrals.py',ROOT/'src/genie_diff_scanner/models/qel_susav2_general.py',ROOT/'src/genie_diff_scanner/models/tensor_weak.py',ROOT/'src/genie_diff_scanner/models/mec_controls.py',ROOT/'src/genie_diff_scanner/models/nuclear_general.py',ROOT/'src/genie_diff_scanner/assets/tensors.py']}
 cases=[dict(name='CRPA-Ca40-nu',config='CRPA',q3max=.2,row=[1000200400,14,2112,.3]),dict(name='HFhybrid-Ar40-antinu',config='HFSuSAv2Hybrid',q3max=.1,row=[1000180400,-14,2212,.3])];overrides={'model:QvalueShifterAlg':'genie::QvalueShifter/Default','shifter:QvalueShiftDefault':.07,'shifter:QvalueShift@Pdg=1000180400':-.03};identity=dict(sources=sources,cases=cases,overrides=overrides,orders=[4,8],tolerances=[1e-7,1e-9],value_gate=3e-6,gradient_refinement_gate=3e-6,native_cap=5000000)
 ip=out/'processing-identity.json'
 if ip.exists():assert read(ip)==identity
 atomic_json(ip,identity);stop=threading.Event()
 def pulse():
  while not stop.wait(20):print('Microscopic QE total-domain pilot waiting/running; every rule and adaptive vector checkpointed',flush=True)
 threading.Thread(target=pulse,daemon=True).start()
 try:
  prior=read(ROOT/'audit/full-port-execution-2026-10-31/qel-crpa-hybrid/point-pilot-v1/identity.json');files=[Path(p) for p in prior['files'] if not p.endswith('/out/reference/qel_crpa_hybrid')]+[ROOT/'reference/qel_crpa_total_domain_checked.cxx',ROOT/'out/reference/qel-crpa-total-domain-checked-build-command.json',GENIE/'src/Physics/Multinucleon/XSection/MECXSec.cxx',GENIE/'src/Framework/Interaction/KPhaseSpace.cxx']
  with Slot():
   native=DirectCampaign(out,ROOT/'out/reference/qel_crpa_total_domain_checked',files,genie=GENIE,timeout=300,native_profile='named_weak_microscopic_hybrid_native_MECXSec_rectangle_threshold;source_routing_union_cell_nested_GSL;not_VEGAS_MISER')
   import jax
   jax.config.update('jax_enable_x64',True)
   import jax.numpy as jnp
   import numpy as np
   from genie_diff_scanner.models import qel_tensor_totals as model,qel_crpa_hybrid as point
   from genie_diff_scanner.models.nuclear_general import Target,load_fermi_table
   from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
  reports=[]
  for case in cases:
   name=case['name'];overrides=identity['overrides']|{'integrator:NSV-Q3Max':case['q3max']};raws=[]
   for tol in identity['tolerances']:
    path=out/f'{name}-native-{tol:.0e}.json'
    if path.exists():raw=read(path)
    else:
     with Slot():raw=native(case['config'],[case['row']+[tol,identity['native_cap']]],overrides);atomic_json(path,raw)
    rr=raw[1];assert raw[0]['integrator_registry']['NSV-Q3Max']['value']==case['q3max'] and rr['q3max']==case['q3max'] and raw[0]['integrator_algorithm']=='genie::MECXSec' and raw[0]['integrator_configuration']=='Default';assert rr['status']==0 and rr['calls']==rr['evaluations'] and rr['calls']<rr['cap'] and np.isfinite(rr['error_estimate']);raws.append(raw)
   h,meta=raws[-1];row=case['row'];target,probe,hit,energy,*bounds=row;table=load_fermi_table(h['resolved_xml']['FermiMomentumTables.xml'],h['kf_table']);profile,kf=point.profile_from_table(Target((target//10)%1000,(target//10000)%1000),probe,hit,case['config'],table,table_name=h['kf_table'],blend_mode=h['registry']['Blend-Mode']['value'],qvalue_shifter=True,reference_q_value=meta['reference_q_value']);assert profile.reference.pdg==meta['reference_tensor_pdg'];parameters={k:v['value'] for k,v in h['registry'].items() if v['type']=='double'}|kf|{'CKM-Vud':h['ckm_registry']['CKM-Vud']['value']}|{k:v['value'] for k,v in h['shifter_registry'].items() if v['type']=='double'};parameters={k:float(parameters[k]) for k in point.parameter_keys(profile,parameters)}|{'NSV-Q3Max':float(meta['q3max'])};keys=sorted(parameters);x=np.array([parameters[k] for k in keys]);scales=np.maximum(abs(x),.01);assets=[]
   with Slot():
    for key in point.tensor_keys(profile):
     path=ASSETS/h['tensor_registry'][key]['value'];assets.append(point.load_tensor(path,profile,key,expected_sha256=sha(path)))
   ts=[a.tensor for a in assets];bank=point.Tensors(*ts) if profile.hybrid else point.Tensors(*ts,None);atomic_json(out/f'{name}-inputs.json',dict(case=case,keys=keys,parameters=parameters,header=h,meta=meta,asset_hashes={a.path:a.sha256 for a in assets}));rules=[]
   for order in identity['orders']:
    path=out/f'{name}-pure-{order}.json'
    if path.exists():r=read(path)
    else:
     with Slot():
      rule=gauss_legendre(order)
      def fn(v):return model.integral(bank,profile,{k:v[i] for i,k in enumerate(keys)},energy,rule,incident_mass=meta['incident_mass'],final_mass=meta['final_mass'],hit_mass=meta['hit_mass'],recoil_mass=meta['recoil_mass'],alpha=h['alpha'],fermi_constant=h['gf']).total
      began=time.monotonic();value,gradient=jax.jit(lambda v:(fn(v),jax.jacfwd(fn)(v)))(jnp.asarray(x));r=dict(value=float(value),gradient=np.asarray(gradient).tolist(),seconds=time.monotonic()-began);assert np.isfinite(r['gradient']).all();atomic_json(path,r);jax.clear_caches();print('Microscopic total-domain pure rule checkpoint',name,order,r['seconds'],flush=True)
    rules.append(r)
   coarse,fine=rules;v=fine['value'];nr=abs(raws[0][1]['value']-raws[1][1]['value'])/abs(raws[1][1]['value']);ne=abs(v-raws[1][1]['value'])/abs(v);vr=abs(coarse['value']-v)/abs(v);gr=float(np.max(abs(np.array(coarse['gradient'])-np.array(fine['gradient']))*scales/abs(v)));r=dict(passed=bool(max(nr,ne,vr)<identity['value_gate'] and gr<identity['gradient_refinement_gate']),name=name,native_relative=ne,native_refinement=nr,value_refinement=vr,gradient_refinement=gr,value=v,coordinates=len(keys));atomic_json(out/f'{name}-comparison.json',r);assert r['passed'],r;reports.append(r);print('Microscopic total-domain comparison passed',r,flush=True)
  assert all(sha(p)==h for p,h in sources.items());atomic_json(out/'summary.json',dict(passed=True,profiles=reports,sources=sources,native_new=native.calls,native_reused=native.cached,scope='Two stated E.3 signed-muon weak CRPA-Ca40 and exponential-HFhybrid-Ar40 stationary native MECXSec lepton rectangles, CRPA NSV-Q3Max.2 and separately bounded HF-hybrid NSV-Q3Max.1 plus optional shifts; previous broader HF profile exhausted its cap and is unqualified. Independent adaptive native density projection and4to8selected-XML-gradient refinement only. Native stochastic/cached total, FD and isolated proof not qualified.'))
 finally:stop.set()
if __name__=='__main__':main()
