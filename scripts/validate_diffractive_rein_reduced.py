#!/usr/bin/env python3
"""Bounded current-state native reduced-integral parity/refinement pilot."""
import argparse,json,time
from pathlib import Path
from direct_native_campaign import DirectCampaign,sha
from validate_mec_empirical_reweight import Slot
from validate_diffractive_rein import inputs
from validate_coherent_rs import reuse_native
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')
NATIVE_SOURCES=('Physics/Diffractive/XSection/ReinDFRPXSec.cxx','Physics/Diffractive/XSection/DFRXSec.cxx','Framework/Utils/HadXSUtils.cxx','Framework/Utils/HadXSUtils.h','Framework/EventGen/XSecAlgorithmI.cxx','Framework/Interaction/KPhaseSpace.cxx','Framework/Interaction/Interaction.cxx','Framework/Interaction/Kinematics.cxx','Framework/Interaction/InitialState.cxx','Framework/Interaction/Target.cxx','Framework/Utils/KineUtils.cxx','Physics/XSectionIntegration/GSLXSecFunc.cxx','Framework/Conventions/Constants.h','Framework/Conventions/Controls.h','Framework/Conventions/Units.h')
def campaign(out):
 paths=[ROOT/'reference/diffractive_rein_reduced.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/diffractive-rein-reduced-build-command.json']+[GENIE/'src'/p for p in NATIVE_SOURCES]
 return DirectCampaign(out,ROOT/'out/reference/diffractive_rein_reduced',paths,genie=GENIE,timeout=180,native_profile='separate_ReinDFR_current_state_exactQ2_tPpi;native_midpoint_density_and_phase_bounds;explicit_UpdateWQ2;positive_Epi_tcap;Gauss_or_adaptive_with_error_status_NEval;not_default_DFRXSec')
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--reuse',type=Path);args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
 source_paths=[Path(__file__),ROOT/'src/genie_diff_scanner/models/diffractive_rein.py',ROOT/'src/genie_diff_scanner/models/diffractive_rein_integrals.py',ROOT/'src/genie_diff_scanner/models/inelastic_phase_space.py',ROOT/'reference/diffractive_rein_reduced.cxx']
 sources={str(p.relative_to(ROOT)):sha(p) for p in source_paths};ip=out/'source-identity.json'
 if ip.exists():assert json.loads(ip.read_text())==sources
 atomic_json(ip,sources);start=time.monotonic();cases=[(14,'CC',3.),(14,'NC',3.),(16,'CC',5.)];records=[]
 with Slot():
  import jax
  jax.config.update('jax_enable_x64',True)
  from genie_diff_scanner.models import diffractive_rein_integrals as m
  native=campaign(out);reuse_native(native,args.reuse)
 for order in (32,64,96):
  path=out/f'order-{order}.json'
  if path.exists():records.append(json.loads(path.read_text()));print('Resume reduced DFR order',order,flush=True);continue
  with Slot():
   assert sources=={str(p.relative_to(ROOT)):sha(p) for p in source_paths}
   print('Reduced DFR native and pure order',order,flush=True)
   raw=native('ReinDFR',[[pdg,int(cur=='CC'),e,order,order,0.,4] for pdg,cur,e in cases]);p,table,c,pc=inputs(raw[0]);group=[]
   for (pdg,cur,e),r in zip(cases,raw[1:]):
    opts=dict(mass=r['mass'],lepton_mass=r['lepton_mass'],current=cur,table=table,constants=c,phase_constants=pc)
    fn=jax.jit(jax.value_and_grad(lambda pp:m.integral(pp,e,t_order=order,p_order=order,**opts).value));v,g=fn(p);v=float(v);g={k:float(x) for k,x in g.items()};err=abs(v-r['value'])/abs(v)
    row=dict(probe=pdg,current=cur,energy=e,order=order,parameters={k:float(x) for k,x in p.items()},pure=v,gradient=g,native=r,relative_native_error=err);group.append(row);print('Reduced DFR',cur,e,'value',v,'native relative',err,flush=True)
    assert err<3e-11,(cur,e,err)
    jax.clear_caches()
   atomic_json(path,group);records.append(group)
 refinements=[]
 for i in range(3):
  coarse,fine=records[-2][i],records[-1][i];dv=abs(fine['pure']-coarse['pure'])/abs(fine['pure']);dg=max(abs(fine['gradient'][k]-coarse['gradient'][k])*max(abs(fine['parameters'][k]),.1)/abs(fine['pure']) for k in fine['parameters']);refinements.append(dict(current=fine['current'],energy=fine['energy'],value=dv,gradient=dg))
 atomic_json(out/'refinement.json',refinements)
 adaptive=[]
 for tol in (1e-5,1e-7):
  with Slot():
   print('Reduced DFR independent adaptive',tol,flush=True);r=native('ReinDFR',[[14,1,3.,tol,500000,0.,5]])[1];adaptive.append(r);atomic_json(out/'adaptive-progress.json',adaptive)
   assert r['status']==0 and all(x['status']==0 and x['evaluations']<x['cap'] for x in r['panels']),r
   print('Reduced DFR adaptive value',r['value'],'error',r['error'],'evals',r['evaluations'],'calls',r['native_xsec_calls'],flush=True)
 assert sources=={str(p.relative_to(ROOT)):sha(p) for p in source_paths}
 error=abs(records[-1][0]['pure']-adaptive[-1]['value'])/abs(adaptive[-1]['value'])
 atomic_json(out/'summary.json',dict(passed_point_parity=True,qualified=False,scope='Pilot only; no native total XML FD yet',sources=sources,refinements=refinements,adaptive=adaptive,adaptive_relative_to_order96=error,native_new=native.calls,native_reused=native.cached,seconds=time.monotonic()-start))
if __name__=='__main__':main()
