#!/usr/bin/env python3
"""Bounded full-support DIS quadrature with native-node and refinement checks."""
import argparse,fcntl,json,threading,time,shutil
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from genie_diff_scanner.assets.grv98 import load,prepare
from genie_diff_scanner.core import Current,Target
from genie_diff_scanner.models import dis_integrals as geometry,dis_native_total_integrals as di
from genie_diff_scanner.inventory.native import atomic_json
from validate_dis_general import ROOT,GENIE,source_files,parameters,options
from direct_native_campaign import DirectCampaign,sha,digest
from archive_direct_raw import archive_completed

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True,type=Path);ap.add_argument('--current',choices=('CC','NC','EM'),default='CC');ap.add_argument('--xml-profile',action='store_true');ap.add_argument('--orders',type=int,nargs='+',default=[4,6,8]);ap.add_argument('--reuse',type=Path);args=ap.parse_args();out=args.output.resolve()
 if len(args.orders)<2 or any(a>=b for a,b in zip(args.orders,args.orders[1:])) or min(args.orders)<2:raise ValueError('At least two increasing quadrature orders required')
 previous=None
 if args.reuse:
  previous=json.loads((args.reuse/'summary.json').read_text())
  if previous['current']!=args.current or previous['xml_profile']!=args.xml_profile:raise ValueError('Reused campaign has a different physics profile')
  if sha(args.reuse/'validator.py')!=previous['sources']['scripts/validate_dis_full_integrals.py']:raise ValueError('Archived prior validator changed')
  out.mkdir(parents=True,exist_ok=True)
  if not (out/'identity.json').exists():
   shutil.copy2(args.reuse/'identity.json',out/'identity.json')
   shutil.copytree(args.reuse/'cache',out/'cache',dirs_exist_ok=True)
   if (args.reuse/'raw-archive.json').exists():shutil.copy2(args.reuse/'raw-archive.json',out/'raw-archive.json')
 paths=[p for p in source_files() if p.name not in ('dis_general.cxx','dis_general-build-command.json')]
 paths += [ROOT/'reference/dis_total_contract.cxx',ROOT/'out/reference/dis_total_contract-build-command.json',ROOT/'scripts/direct_native_campaign.py']
 paths += [GENIE/'src'/p for p in ('Physics/XSectionIntegration/GSLXSecFunc.cxx','Framework/Utils/XSecSplineList.cxx')]
 native=DirectCampaign(out,ROOT/'out/reference/dis_total_contract',paths,genie=GENIE,timeout=180,native_profile='fresh_process_explicit_skip_process_and_no_nuclear_bits; optional_fresh_DISXSec_total')
 processing_paths=[Path(__file__),ROOT/'scripts/archive_direct_raw.py']+[ROOT/'src/genie_diff_scanner/models'/n for n in ('dis_native_total_integrals.py','dis_native_total.py','dis_integrals.py','dis_general.py','charm_dis.py','dis_structure.py','inelastic_phase_space.py')]
 processing={str(p.relative_to(ROOT)):sha(p) for p in processing_paths}
 current=getattr(Current,args.current);number={'EM':0,'CC':1,'NC':2}[args.current];probe=11 if current==Current.EM else 14;e=10.;m=.938272081
 overrides={'sf:PDF-Q2min':.91,'pdf:PDF-Q2min':.86} if args.xml_profile else {}
 base=[1000060120,2212,probe,number,e,.12,.6,0,0,0,1,m,1,0]
 raw=native('QPM',[base],overrides);p=parameters(raw[0],'QPM');opts=dict(target=Target(1000060120,12,6),hit_pdg=2212,probe_pdg=probe,current=current,mass=m,lepton_mass=raw[1]['lepton_mass'],**options(raw[0],'QPM'))
 opts['phase_space']=opts['phase_space']._replace(em_q2_min=raw[1]['em_q2_min']);opts['nucleon_mass']=m
 grid=prepare(load(GENIE/'data/evgen/pdfs/GRV98lo_patched.LHgrid'));rules=[]
 geom={k:opts[k] for k in ('mass','lepton_mass','current','phase_space','model','pdf_model','charm_pdf_model','charm_off','nucleon_mass')}
 identity=digest(dict(sources=processing,parameters=p,current=args.current,energy=e,native_identity=native.identity_hash,xml_profile=args.xml_profile))
 if previous:
  assert previous['native_identity']==native.identity_hash and previous['parameters']==p
  assert {k:v for k,v in previous['sources'].items() if k!='scripts/validate_dis_full_integrals.py'}=={k:v for k,v in processing.items() if k!='scripts/validate_dis_full_integrals.py'}
  reused=[]
  for result in previous['rules']:
   if result['order'] not in args.orders:continue
   old=args.reuse/f"rule-{result['order']}.json";assert json.loads(old.read_text())==result
   original_identity=digest(dict(sources=previous['sources'],parameters=p,current=args.current,energy=e,native_identity=native.identity_hash,xml_profile=args.xml_profile));assert result['identity']==original_identity
   new=dict(result,identity=identity);checkpoint=out/old.name
   if checkpoint.exists():assert json.loads(checkpoint.read_text())==new
   else:atomic_json(checkpoint,new)
   reused.append(dict(path=str(old.resolve()),sha256=sha(old),old_identity=original_identity,new_identity=identity))
  atomic_json(out/'reuse-bridge.json',dict(physics_sources_unchanged=True,native_identity=native.identity_hash,prior_validator_sha256=sha(args.reuse/'validator.py'),current_validator_sha256=sha(Path(__file__)),rules=reused))
 for order in args.orders:
  checkpoint=out/f'rule-{order}.json'
  if checkpoint.exists():
   result=json.loads(checkpoint.read_text());assert result['identity']==identity;rules.append(result);print('Resume completed full integral rule '+str(order),flush=True);continue
  fn=lambda par:di.integral(grid,par,e,q_order=order,x_order=order,log_panels=12,**opts)
  print(f'Full {args.current} integral compiling/evaluating order{order}',flush=True);start=time.monotonic()
  if args.xml_profile:
   val,grad=jax.jit(jax.value_and_grad(fn))(p);gradient=jax.tree_util.tree_map(float,grad)
  else:val=jax.jit(fn)(p);gradient=None
  value=float(val);assert np.isfinite(value)
  splits=di.threshold_splits(p,e,**geom)
  x,y,w,valid=geometry.nodes(grid,p,e,family='QPM',q_order=order,x_order=order,log_panels=12,em_charm_subtraction=current==Current.EM,q2_splits=splits,**geom);assert valid
  x,y,w=map(np.asarray,(x,y,w));active=w!=0;x,y,w=x[active],y[active],w[active]
  print(f'Full {args.current} rule{order}: evaluating {len(w)} active native nodes',flush=True)
  rows=[]
  for xx,yy in zip(x,y):row=list(base);row[5:7]=[float(xx),float(yy)];rows.append(row)
  native_rows=native('QPM',rows,overrides);expected=float(np.dot(w,np.array([r['value'] for r in native_rows[1:]])))
  np.testing.assert_allclose(value,expected,rtol=5e-10,atol=1e-28)
  result=dict(identity=identity,order=order,value=value,native=expected,native_rows=len(w),gradient=gradient,seconds=time.monotonic()-start)
  atomic_json(checkpoint,result);rules.append(result);archive_completed(out)
  print(f'Full {args.current} integral rule{order} passed native-node comparison: {value:.12g}',flush=True)
 fine,coarse=rules[-1],rules[-2];value_error=abs(fine['value']-coarse['value'])/abs(fine['value']);gradient_error=0.
 if args.xml_profile:
  gradient_error=max(abs(fine['gradient'][c][k]-coarse['gradient'][c][k])*max(abs(v),.1)/abs(fine['value']) for c in p for k,v in p[c].items())
 passed=value_error<3e-7 and gradient_error<5e-5
 atomic_json(out/'summary.json',dict(passed=passed,current=args.current,xml_profile=args.xml_profile,overrides=overrides,parameters=p,rules=rules,value_relative_change=value_error,gradient_scaled_change=gradient_error,value_gate=3e-7,gradient_gate=5e-5,sources=processing,native_identity=native.identity_hash,scope='One full-support fresh-total-compatible density integral; only numerical refinement unless explicit native FD is separately added'))
 assert processing=={str(p.relative_to(ROOT)):sha(p) for p in processing_paths}
 assert passed,('Full integral refinement',value_error,gradient_error)
 print('Full DIS integral pilot refinement passed',flush=True)

if __name__=='__main__':
 stop=threading.Event()
 def pulse():
  while not stop.wait(15):print('Full DIS quadrature waiting/running; completed rules/native vectors checkpointed',flush=True)
 threading.Thread(target=pulse,daemon=True).start()
 try:
  with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
   print('Full DIS quadrature waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main()
 finally:stop.set()
