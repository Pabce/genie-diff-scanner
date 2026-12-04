#!/usr/bin/env python3
"""Bounded live-XML QE bin qualification with independent native adaptive FD.

Each complete pure rule and native request is checkpointed. Native adaptive
status, evaluation cap, nominal refinement and two FD steps are independent
requirements. Raw production gradient statuses are not promoted by this driver.
"""
from pathlib import Path
import argparse,json,threading,time
from direct_native_campaign import DirectCampaign,sha
from validate_qel_susav2_general import ROOT,BASE,GENIE,ASSETS
from validate_coherent_ar_dependencies import Slot
from genie_diff_scanner.inventory.native import atomic_json

def read(path):return json.loads(Path(path).read_text())
def override_key(key):
 if key=='CKM-Vud':return 'ckm:'+key
 if key=='EM-Q2-min':return 'cut:'+key
 if key.startswith('QvalueShift'):return 'shifter:'+key
 if key.startswith('FermiMomentumTable::'):return 'kf:'+key.rsplit('=',1)[1]
 return 'model:'+key

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--pilot',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--only',nargs='*');args=ap.parse_args();pilot=args.pilot.resolve();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
 prior=read(pilot/'summary.json');assert prior['passed'];sources=prior['sources']|{str(Path(__file__).resolve()):sha(Path(__file__)),str(pilot/'summary.json'):sha(pilot/'summary.json')};assert all(sha(p)==h for p,h in sources.items())
 identity=dict(sources=sources,orders=[4,8],fractions=[1e-3,5e-4],native_tolerance=1e-9,native_cap=2000000,value_gate=3e-6,gradient_refinement_gate=3e-6,fd_gate=3e-5,only=args.only)
 path=out/'processing-identity.json'
 if path.exists():assert read(path)==identity
 atomic_json(path,identity);stop=threading.Event()
 def pulse():
  while not stop.wait(20):print('SuSA QE bin XML qualification waiting/running; pure-rule and native-stencil checkpoints retained',flush=True)
 threading.Thread(target=pulse,daemon=True).start()
 try:
  old=read(pilot/'identity.json');files=[Path(p) for p in old['files'] if not p.endswith('/out/reference/qel_susav2_split_integrals')]+[ROOT/'reference/qel_susav2_split_kinematics.cxx',ROOT/'out/reference/qel-susav2-split-kinematics-build-command.json',GENIE/'src/Framework/Interaction/KPhaseSpace.cxx']
  with Slot():
   native=DirectCampaign(out,ROOT/'out/reference/qel_susav2_split_kinematics',files,genie=GENIE,timeout=300,native_profile='named_SuSAv2_density_guard_q0q3_finite_rectangle;nested_native_tensor_cell_GSL_adaptive;explicit_optional_CommonParam_Kinematics_cut;no_native_MECXSec_total')
   import jax
   jax.config.update('jax_enable_x64',True)
   import jax.numpy as jnp
   import numpy as np
   from genie_diff_scanner.models import qel_susav2_general as point,qel_susav2_integrals as model
   from genie_diff_scanner.models.nuclear_general import Target,load_fermi_table
   from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
  cases=[read(pilot/f'{name}-pure-8.json') for name in ('weak','em-cut')];native_nominal=[read(pilot/f'{name}-native-1e-07.json') for name in ('weak','em-cut')]
  keys=sorted(set().union(*(set(c['parameters']) for c in cases)));values={k:v for c in cases for k,v in c['parameters'].items()};x=np.array([values[k] for k in keys],dtype=float);scales=np.maximum(abs(x),.01)
  atomic_json(out/'fixture.json',dict(keys=keys,values=x.tolist(),scales=scales.tolist(),cases=cases))
  assets={};definitions=[]
  with Slot():
   for case,(header,meta) in zip(cases,native_nominal):
    target,probe,hit,energy,*bounds=case['row'];table=load_fermi_table(header['resolved_xml']['FermiMomentumTables.xml'],header['kf_table']);profile,_=point.profile_from_table(Target(40,18),probe,hit,table,table_name=header['kf_table'],qvalue_shifter=True,reference_q_value=meta['reference_q_value'])
    path=ASSETS/header['tensor_registry'][profile.kind+'@Pdg=1000060120']['value'];asset=point.load_tensor(path,profile,expected_sha256=sha(path),policy='g21_verified_zero_tail');active=tuple(case['parameters']);indices=tuple(keys.index(k) for k in active)
    definitions.append((case,header,meta,profile,asset.tensor,active,indices))
  rules=[]
  for order in identity['orders']:
   results=[]
   for index,(case,header,meta,profile,tensor,active,indices) in enumerate(definitions):
    path=out/f'pure-{order}-{index}.json'
    if path.exists():r=read(path)
    else:
     with Slot():
      rule=gauss_legendre(order);energy=case['row'][3];bounds=case['bounds']
      def fn(v):return model.integral(tensor,profile,{k:v[i] for k,i in zip(active,indices)},energy,bounds,rule,incident_mass=meta['incident_mass'],final_mass=meta['final_mass'],alpha=header['alpha'],fermi_constant=header['gf']).total
      began=time.monotonic();value,grad=jax.jit(lambda v:(fn(v),jax.jacfwd(fn)(v)))(jnp.asarray(x));assert np.isfinite(grad).all();r=dict(value=float(value),gradient=np.asarray(grad).tolist(),seconds=time.monotonic()-began);assert abs(r['value']-case['value'])/abs(case['value'])<identity['value_gate'];atomic_json(path,r);jax.clear_caches();print('QE finite-bin XML rule saved',order,index,r['seconds'],flush=True)
    results.append(r)
   rules.append(results)
  coarse,fine=rules;v=np.array([r['value'] for r in fine]);g=np.array([r['gradient'] for r in fine]);rv=float(np.max(abs(np.array([r['value'] for r in coarse])-v)/abs(v)));rg=float(np.max(abs(np.array([r['gradient'] for r in coarse])-g)*scales/abs(v[:,None])));ref=dict(value=rv,gradient=rg);atomic_json(out/'refinement.json',ref);assert rv<identity['value_gate'] and rg<identity['gradient_refinement_gate'],ref
  base={'model:QvalueShifterAlg':'genie::QvalueShifter/Default'}|{override_key(k):val for k,val in values.items()};rows=[c['row']+[identity['native_tolerance'],identity['native_cap']] for c in cases]
  def observed(overrides,label):
   path=out/(label+'.json')
   if path.exists():raw=read(path)
   else:
    with Slot():raw=native('SuSAv2',rows,overrides);atomic_json(path,raw)
   header=raw[0];assert header['optional_kinematics_added'] and header['kinematics_registry']['EM-Q2-min']['value']==overrides['cut:EM-Q2-min']
   for key in keys:
    val=overrides[override_key(key)]
    if key=='EM-Q2-min':assert header['em_q2_min']==val
    elif key=='CKM-Vud':assert header['ckm_registry'][key]['value']==val
    elif key.startswith('QvalueShift'):assert header['shifter_registry'][key]['value']==val
    elif not key.startswith('FermiMomentumTable::'):assert header['registry'][key]['value']==val
   for r,definition in zip(raw[1:],definitions):
    profile=definition[3];assert r['status']==0 and r['evaluations']==r['calls'] and r['evaluations']<identity['native_cap'],r
    assert r['kf_reference']==overrides[override_key(point.kf_key(profile.table_name,profile.kf_reference_pdg))];assert r['kf_target']==overrides[override_key(point.kf_key(profile.table_name,profile.kf_target_pdg))]
   return np.array([r['value'] for r in raw[1:]])
  nominal=observed(base,'nominal-native');err=float(np.max(abs(nominal-v)/abs(v)));assert err<identity['value_gate'],err
  checks=[]
  for index,key in enumerate(keys):
   if args.only and key not in args.only:continue
   for fraction in identity['fractions']:
    path=out/f'check-{index:02}-{fraction:.0e}.json'
    if path.exists():record=read(path);assert record['passed'];checks.append(record);continue
    step=scales[index]*fraction;pair=[observed(base|{override_key(key):values[key]+sign*step},f'fd-{index:02}-{fraction:.0e}-{sign}') for sign in (-1,1)];fd=(pair[1]-pair[0])/(2*step);error=abs(fd-g[:,index])*scales[index]/abs(v);record=dict(passed=bool(np.max(error)<identity['fd_gate']),key=key,fraction=fraction,step=float(step),native=fd.tolist(),pure=g[:,index].tolist(),scaled_error=error.tolist());atomic_json(path,record);checks.append(record);print('QE bin XML FD checked',key,fraction,float(np.max(error)),flush=True);assert record['passed'],record
  assert all(sha(p)==h for p,h in sources.items());atomic_json(out/'summary.json',dict(passed=True,sources=sources,scope='Two explicit Ar40 E1 optional-shifter weak/electron guard-q0q3 rectangles; native adaptive XML finite differences and pure4to8gradientrefinement only. No native total, general geometry/tie or other model/tune promotion.',coordinates=len({c['key'] for c in checks}),checks=len(checks),max_scaled_fd=max(max(c['scaled_error']) for c in checks),refinement=ref,native_relative=err,native_new=native.calls,native_reused=native.cached))
 finally:stop.set()
if __name__=='__main__':main()
