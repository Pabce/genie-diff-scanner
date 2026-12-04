#!/usr/bin/env python3
"""Bounded all-selected-XML microscopic/PW/hybrid QE point qualification.

Each scalar JAX Jacobian and each fresh native configuration is checkpointed;
explicit registry/kF readbacks are required before a derivative is accepted.
"""
from pathlib import Path
import argparse,json,threading,time
from direct_native_campaign import sha
from validate_qel_crpa_hybrid import ROOT,GENIE,ASSETS,CONFIGS,campaign,rows
from qualify_qel_susav2_xml_integrals import override_key
from validate_coherent_ar_dependencies import Slot
from genie_diff_scanner.inventory.native import atomic_json

def read(p):return json.loads(Path(p).read_text())
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--models',nargs='+',choices=CONFIGS,default=list(CONFIGS));ap.add_argument('--linear',action='store_true');args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
 if args.linear:assert all('Hybrid' in name for name in args.models)
 sources={str(p.resolve()):sha(p) for p in [Path(__file__),ROOT/'scripts/validate_qel_crpa_hybrid.py',ROOT/'scripts/qualify_qel_susav2_xml_integrals.py',ROOT/'src/genie_diff_scanner/models/qel_crpa_hybrid.py',ROOT/'src/genie_diff_scanner/models/qel_susav2_general.py',ROOT/'src/genie_diff_scanner/models/tensor_weak.py',ROOT/'src/genie_diff_scanner/models/mec_controls.py',ROOT/'src/genie_diff_scanner/models/nuclear_general.py',ROOT/'src/genie_diff_scanner/assets/tensors.py']}
 selected=[rows()[i] for i in (0,4,6,10,12,16,20,22)];identity=dict(sources=sources,rows=selected,models=args.models,linear=args.linear,steps=[2e-5,1e-5],value_gate=3e-10,fd_gate=3e-6)
 path=out/'processing-identity.json'
 if path.exists():assert read(path)==identity
 atomic_json(path,identity);stop=threading.Event()
 def pulse():
  while not stop.wait(20):print('CRPA XML qualification waiting/running; scalar AD and native-stencil checkpoints retained',flush=True)
 threading.Thread(target=pulse,daemon=True).start()
 try:
  with Slot():
   native=campaign(out)
   import jax
   jax.config.update('jax_enable_x64',True)
   import jax.numpy as jnp
   import numpy as np
   from genie_diff_scanner.models import qel_crpa_hybrid as m
   from genie_diff_scanner.models.nuclear_general import Target,load_fermi_table
  summaries=[]
  for config in args.models:
   directory=out/config;directory.mkdir(exist_ok=True)
   if (directory/'summary.json').exists():report=read(directory/'summary.json');assert report['passed'];summaries.append(report);continue
   overrides={'model:QvalueShifterAlg':'genie::QvalueShifter/Default','shifter:QvalueShiftDefault':.07,'shifter:QvalueShift@Pdg=1000180400':-.03}
   if args.linear:overrides|={'model:Blend-Mode':1,'model:q0-Blend-Start':.02,'model:q0-Blend-End':.12}
   path=directory/'nominal-native.json'
   if path.exists():raw=read(path)
   else:
    with Slot():raw=native(config,selected,overrides);atomic_json(path,raw)
   h=raw[0];table=load_fermi_table(h['resolved_xml']['FermiMomentumTables.xml'],h['kf_table']);definitions=[];assets={};values={}
   with Slot():
    for row,rr in zip(selected,raw[1:]):
     target,probe,hit,e,tl,c=row;t=Target((target//10)%1000,(target//10000)%1000);profile,kf=m.profile_from_table(t,probe,hit,config,table,table_name=h['kf_table'],blend_mode=h['registry']['Blend-Mode']['value'],qvalue_shifter=True,reference_q_value=rr['reference_q_value']);assert profile.reference.pdg==rr['reference_tensor_pdg']
     p={k:v['value'] for k,v in h['registry'].items() if v['type']=='double'}|kf|{'CKM-Vud':h['ckm_registry']['CKM-Vud']['value']}|{k:v['value'] for k,v in h['shifter_registry'].items() if v['type']=='double'};p={k:float(p[k]) for k in m.parameter_keys(profile,p)}
     for k,v in p.items():
      if k in values:assert values[k]==v
      values[k]=v
     ts=[]
     for key in m.tensor_keys(profile):
      path=ASSETS/h['tensor_registry'][key]['value']
      if key not in assets:assets[key]=m.load_tensor(path,profile,key,expected_sha256=sha(path))
      ts.append(assets[key].tensor)
     bank=m.Tensors(*ts) if profile.hybrid else m.Tensors(*ts,None) if profile.needs_microscopic else m.Tensors(None,None,None,ts[0]);definitions.append((row,rr,profile,bank,tuple(sorted(p))))
   keys=sorted(values);x=np.array([values[k] for k in keys]);scales=np.maximum(abs(x),.01);nominal=np.array([r['value'] for r in raw[1:]]);denom=np.maximum(abs(nominal),max(abs(nominal))*1e-12+1e-300);atomic_json(directory/'fixture.json',dict(keys=keys,vector=x.tolist(),scales=scales.tolist(),rows=selected,overrides=overrides,asset_hashes={a.path:a.sha256 for a in assets.values()}));jac=[];vv=[]
   for i,(row,rr,profile,bank,active) in enumerate(definitions):
    path=directory/f'pure-{i}.json'
    if path.exists():r=read(path)
    else:
     indices=[keys.index(k) for k in active]
     def fn(v):return m.differential(bank,profile,{k:v[j] for k,j in zip(active,indices)},*row[3:],incident_mass=rr['incident_mass'],final_mass=rr['final_mass'],alpha=h['alpha'],fermi_constant=h['gf']).total
     with Slot():
      began=time.monotonic();value,grad=jax.jit(lambda v:(fn(v),jax.jacfwd(fn)(v)))(jnp.asarray(x));r=dict(value=float(value),gradient=np.asarray(grad).tolist(),seconds=time.monotonic()-began);assert np.isfinite(r['gradient']).all();atomic_json(path,r);jax.clear_caches();print('CRPA XML scalar AD checkpoint',config,i,flush=True)
    vv.append(r['value']);jac.append(r['gradient'])
   jac=np.asarray(jac);value_error=float(np.max(abs(np.asarray(vv)-nominal)/denom));assert value_error<identity['value_gate'];checks=[];baseline=overrides|{override_key(k):float(v) for k,v in values.items()}
   for col,key in enumerate(keys):
    for fraction in identity['steps']:
     path=directory/f'check-{col:02}-{fraction:.0e}.json'
     if path.exists():r=read(path);assert r['passed'];checks.append(r);continue
     step=scales[col]*fraction;pair=[]
     for sign in (-1,1):
      changed=baseline|{override_key(key):values[key]+sign*step};p=directory/f'native-{col:02}-{fraction:.0e}-{sign}.json'
      if p.exists():r=read(p)
      else:
       with Slot():r=native(config,selected,changed);atomic_json(p,r)
      hh=r[0]
      for k in keys:
       expected=changed[override_key(k)]
       if k.startswith('FermiMomentumTable::'):continue
       reg=hh['ckm_registry'] if k=='CKM-Vud' else hh['shifter_registry'] if k.startswith('QvalueShift') else hh['registry'];assert reg[k]['value']==expected
      for rr,definition in zip(r[1:],definitions):
       profile=definition[2];assert profile.reference.pdg==rr['reference_tensor_pdg']
       if profile.target.pdg!=profile.reference.pdg:
        for field,pdg in [('kf_reference',profile.kf_reference_pdg),('kf_target',profile.kf_target_pdg)]:assert rr[field]==changed[override_key(m.susa.kf_key(profile.table_name,pdg))]
      pair.append(np.array([z['value'] for z in r[1:]]))
     fd=(pair[1]-pair[0])/(2*step);error=abs(fd-jac[:,col])*scales[col]/denom;r=dict(passed=bool(np.max(error)<identity['fd_gate']),key=key,fraction=fraction,step=float(step),native=fd.tolist(),pure=jac[:,col].tolist(),scaled_errors=error.tolist());atomic_json(path,r);assert r['passed'],r;checks.append(r);print('CRPA XML FD passed',config,key,fraction,float(max(error)),flush=True)
   report=dict(passed=True,model=config,linear=args.linear,points=len(selected),coordinates=len(keys),checks=len(checks),max_native_relative=value_error,max_scaled_fd=max(max(c['scaled_errors']) for c in checks));atomic_json(directory/'summary.json',report);summaries.append(report)
  assert all(sha(p)==h for p,h in sources.items());atomic_json(out/'summary.json',dict(passed=True,profiles=summaries,sources=sources,native_new=native.calls,native_reused=native.cached,scope='Eight stated stationary C12/O16/Ar40/Ca40 signed-muon weak points per named profile; all selected active XML coordinates at two native steps with exact readbacks. No full tune/general target/energy/integral promotion.'))
 finally:stop.set()
if __name__=='__main__':main()
