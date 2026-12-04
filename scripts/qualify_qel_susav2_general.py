#!/usr/bin/env python3
"""Two-step XML finite differences of the explicit general SuSAv2 QE point profile."""
from pathlib import Path
import argparse,json,threading,time
from direct_native_campaign import sha
from validate_qel_susav2_general import campaign,ROOT,BASE,ASSETS
from validate_coherent_ar_dependencies import Slot
from genie_diff_scanner.inventory.native import atomic_json

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--pilot',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True);pilot=args.pilot.resolve()
 source_summary=json.loads((pilot/'summary.json').read_text());assert source_summary['passed']
 sources=source_summary['sources']|{str(Path(__file__)):sha(Path(__file__))}
 assert all(sha(p)==h for p,h in sources.items())
 identity=dict(sources=sources,fractions=[2e-5,1e-5],fd_gate=3e-6,pilot_summary_sha256=sha(pilot/'summary.json'))
 ip=out/'processing-identity.json'
 if ip.exists():assert json.loads(ip.read_text())==identity
 atomic_json(ip,identity);stop=threading.Event()
 def pulse():
  while not stop.wait(20):print('SuSAv2 QE XML derivatives waiting/running; per-coordinate checkpoints and native request resume',flush=True)
 threading.Thread(target=pulse,daemon=True).start()
 try:
  with Slot():
   native=campaign(out)
   import jax
   jax.config.update('jax_enable_x64',True)
   import jax.numpy as jnp
   import numpy as np
   from genie_diff_scanner.models import qel_susav2_general as model
   from genie_diff_scanner.models.nuclear_general import Target,load_fermi_table
  record=json.loads((pilot/'optional.json').read_text());raw=json.loads((pilot/'optional-native.json').read_text());h=raw[0]
  selected=[];seen=set()
  for case,meta in zip(record['cases'],raw[1:]):
   target,probe,hit=case['row'][:3];key=(target,probe,hit)
   if probe not in (11,14,-14) or key in seen or case['pure']<=0:continue
   selected.append((case,meta));seen.add(key)
  assert len(selected)==8
  keys=sorted(set().union(*(set(case['parameters']) for case,_ in selected)))
  values={}
  for case,_ in selected:
   for key,value in case['parameters'].items():
    if key in values:assert values[key]==value
    values[key]=value
  point=np.asarray([values[k] for k in keys],dtype=float)
  atomic_json(out/'fixture.json',dict(keys=keys,values=point.tolist(),cases=[c for c,_ in selected]))
  table=load_fermi_table(h['resolved_xml']['FermiMomentumTables.xml'],h['kf_table']);assets={};functions=[]
  with Slot():
   for case,meta in selected:
    target,probe,hit,energy,kinetic,cosine=case['row'];t=Target((target//10)%1000,(target//10000)%1000)
    profile,_=model.profile_from_table(t,probe,hit,table,table_name=h['kf_table'],qvalue_shifter=True,reference_q_value=meta['reference_q_value'])
    path=ASSETS/h['tensor_registry'][profile.kind+'@Pdg=1000060120']['value']
    if profile.kind not in assets:assets[profile.kind]=model.load_tensor(path,profile,expected_sha256=sha(path),policy='g21_verified_zero_tail')
    active=tuple(case['parameters']);indices=tuple(keys.index(k) for k in active);tensor=assets[profile.kind].tensor
    def fn(x,profile=profile,indices=indices,active=active,tensor=tensor,meta=meta,energy=energy,kinetic=kinetic,cosine=cosine):
     p={k:x[i] for k,i in zip(active,indices)}
     return model.differential(tensor,profile,p,energy,kinetic,cosine,incident_mass=meta['incident_mass'],final_mass=meta['final_mass'],alpha=h['alpha'],fermi_constant=h['gf']).total
    functions.append(fn)
  gradients=[]
  for i,(fn,(case,_)) in enumerate(zip(functions,selected)):
   path=out/f'pure-{i}.json'
   if path.exists():r=json.loads(path.read_text())
   else:
    with Slot():
     value,jac=jax.jit(lambda x:(fn(x),jax.jacfwd(fn)(x)))(jnp.asarray(point));jac=np.asarray(jac);assert np.isfinite(jac).all()
     assert abs(float(value)-case['pure'])/abs(case['pure'])<3e-10
     r=dict(value=float(value),gradient=jac.tolist());atomic_json(path,r);jax.clear_caches();print('QE XML pure Jacobian checkpoint',i,flush=True)
   gradients.append(r)
  def override_key(key):
   if key=='CKM-Vud':return 'ckm:'+key
   if key=='EM-Q2-min':return 'cut:'+key
   if key.startswith('QvalueShift'):return 'shifter:'+key
   if key.startswith('FermiMomentumTable::'):return 'kf:'+key.rsplit('=',1)[1]
   return 'model:'+key
  baseline={'model:QvalueShifterAlg':'genie::QvalueShifter/Default'}|{override_key(k):v for k,v in values.items()}
  rows=[c['row'] for c,_ in selected];checks=[]
  for index,key in enumerate(keys):
   for fraction in identity['fractions']:
    path=out/f'fd-{index:02}-{fraction:.0e}.json'
    if path.exists():r=json.loads(path.read_text());assert r['passed'];checks.append(r);continue
    step=max(abs(values[key]),.01)*fraction;pair=[]
    for sign in (-1,1):
     with Slot():pair.append(native('SuSAv2',rows,baseline|{override_key(key):values[key]+sign*step}))
    fd=np.asarray([(b['value']-a['value'])/(2*step) for a,b in zip(pair[0][1:],pair[1][1:])]);jac=np.asarray([g['gradient'][index] for g in gradients]);nominal=np.asarray([g['value'] for g in gradients]);scale=max(abs(values[key]),.01)
    errors=abs(fd-jac)*scale/abs(nominal)
    r=dict(passed=bool(np.max(errors)<identity['fd_gate']),key=key,fraction=fraction,step=step,native=fd.tolist(),pure=jac.tolist(),scaled_errors=errors.tolist());atomic_json(path,r);checks.append(r);print('QE XML native FD checkpoint',key,fraction,float(np.max(errors)),flush=True);assert r['passed']
  assert all(sha(p)==h for p,h in sources.items())
  atomic_json(out/'summary.json',dict(passed=True,scope='Eight recorded C12/Ar40 electron-species and signed muon CC points; all selected XML/kF/shifter controls at two native steps. No cut-motion integral or other target/provider/tune promotion.',sources=sources,coordinates=len(keys),checks=len(checks),scalar_comparisons=len(checks)*len(selected),max_scaled_fd=max(max(r['scaled_errors']) for r in checks),native_new=native.calls,native_reused=native.cached))
 finally:stop.set()
if __name__=='__main__':main()
