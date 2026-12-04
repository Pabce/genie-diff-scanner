#!/usr/bin/env python3
"""Checkpointed deterministic QE rectangle versus independent native adaptive pilot."""
from pathlib import Path
import argparse,json,threading,time
from direct_native_campaign import DirectCampaign,sha
from validate_qel_susav2_general import ROOT,BASE,GENIE,ASSETS
from validate_coherent_ar_dependencies import Slot
from genie_diff_scanner.inventory.native import atomic_json

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path);args=ap.parse_args();out=args.out.resolve();out.mkdir(exist_ok=True,parents=True)
 pilot=BASE/'point-pilot-v2';summary=json.loads((pilot/'summary.json').read_text());assert summary['passed']
 sources=summary['sources']|{str(p):sha(p) for p in (Path(__file__),ROOT/'src/genie_diff_scanner/models/qel_susav2_integrals.py',ROOT/'src/genie_diff_scanner/numerics/moving_boundary.py')};assert all(sha(p)==h for p,h in sources.items())
 profile=dict(sources=sources,orders=[4,8],native_tolerances=[1e-5,1e-6],native_cap=1000000,gate=3e-6,refinement_gate=3e-6)
 ip=out/'processing-identity.json'
 if ip.exists():assert json.loads(ip.read_text())==profile
 atomic_json(ip,profile);old=json.loads((pilot/'identity.json').read_text());files=[Path(p) for p in old['files'] if not p.endswith('/out/reference/qel_susav2_general')]
 files += [ROOT/'reference/qel_susav2_integrals.cxx',ROOT/'out/reference/qel-susav2-integrals-build-command.json']
 stop=threading.Event()
 def pulse():
  while not stop.wait(20):print('SuSA QE finite-bin pilot waiting/running; native tolerance and pure rule checkpoints retained',flush=True)
 threading.Thread(target=pulse,daemon=True).start()
 try:
  with Slot():
   native=DirectCampaign(out,ROOT/'out/reference/qel_susav2_integrals',files,genie=GENIE,timeout=300,native_profile='named_SuSAv2_density_guard_q0q3_finite_rectangle;independent_ROOT_adaptive;no_native_MECXSec_total')
   import jax
   jax.config.update('jax_enable_x64',True)
   import jax.numpy as jnp
   from genie_diff_scanner.models import qel_susav2_general as point,qel_susav2_integrals as model
   from genie_diff_scanner.models.nuclear_general import Target,load_fermi_table
   from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
  overrides={'model:QvalueShifterAlg':'genie::QvalueShifter/Default','shifter:QvalueShiftDefault':.07,'shifter:QvalueShift@Pdg=1000180400':-.03}
  definitions=[dict(name='weak',row=[1000180400,14,2112,1.,.12,.18,.45,.57]),dict(name='em-cut',row=[1000180400,11,2212,1.,.015,.055,.14,.29])]
  reports=[]
  for case in definitions:
   raw=[]
   for tolerance in profile['native_tolerances']:
    path=out/f"{case['name']}-native-{tolerance:.0e}.json"
    if path.exists():r=json.loads(path.read_text())
    else:
     with Slot():r=native('SuSAv2',[case['row']+[tolerance,profile['native_cap']]],overrides);atomic_json(path,r)
    assert r[1]['status']==0 and r[1]['evaluations']<profile['native_cap'],r[1];raw.append(r)
   h,meta=raw[-1];target,probe,hit,energy,*bounds=case['row'];table=load_fermi_table(h['resolved_xml']['FermiMomentumTables.xml'],h['kf_table'])
   pp,kf=point.profile_from_table(Target(40,18),probe,hit,table,table_name=h['kf_table'],qvalue_shifter=True,reference_q_value=meta['reference_q_value'])
   parameters={k:v['value'] for k,v in h['registry'].items() if v['type']=='double'}|kf|{'EM-Q2-min':h['em_q2_min'],'CKM-Vud':h['ckm_registry']['CKM-Vud']['value']}
   parameters|={k:v['value'] for k,v in h['shifter_registry'].items() if v['type']=='double'};parameters={k:float(parameters[k]) for k in point.parameter_keys(pp,parameters)}
   with Slot():
    path=ASSETS/h['tensor_registry'][pp.kind+'@Pdg=1000060120']['value'];asset=point.load_tensor(path,pp,expected_sha256=sha(path),policy='g21_verified_zero_tail')
   results=[]
   for order in profile['orders']:
    path=out/f"{case['name']}-pure-{order}.json"
    if path.exists():r=json.loads(path.read_text())
    else:
     with Slot():
      print('QE finite rectangle pure rule',case['name'],order,flush=True);started=time.monotonic()
      fn=lambda p:model.integral(asset.tensor,pp,p,energy,bounds,gauss_legendre(order),incident_mass=meta['incident_mass'],final_mass=meta['final_mass'],alpha=h['alpha'],fermi_constant=h['gf'])
      value=jax.jit(fn)(parameters);r=dict(value=float(value.total),value_status=int(value.value_status[0]),gradient_status=int(value.gradient_status[0]),parameters=parameters,bounds=bounds,row=case['row'],seconds=time.monotonic()-started);atomic_json(path,r);jax.clear_caches();print('QE rectangle pure checkpoint',case['name'],order,r['value'],r['seconds'],flush=True)
    assert r['value_status']==0;results.append(r)
   a,b=[r['value'] for r in results];x,y=[r[1]['value'] for r in raw];error=abs(b-y)/abs(y);pure_refine=abs(a-b)/abs(b);native_refine=abs(x-y)/abs(y)
   record=dict(name=case['name'],passed=max(error,pure_refine,native_refine)<profile['gate'],native_relative=error,pure_refinement=pure_refine,native_refinement=native_refine,value=b)
   atomic_json(out/(case['name']+'-comparison.json'),record);reports.append(record);print('QE finite rectangle comparison',record,flush=True);assert record['passed']
  assert all(sha(p)==h for p,h in sources.items())
  atomic_json(out/'summary.json',dict(passed=True,scope='Two explicit Ar40 E1 optional-shifter weak/electron rectangles, including moving EM Q2 cut; native density projection and 4→8 value refinement only, no native total or derivative promotion.',sources=sources,profiles=reports,native_new=native.calls,native_reused=native.cached))
 finally:stop.set()
if __name__=='__main__':main()
