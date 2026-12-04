#!/usr/bin/env python3
"""Native-point projection and outer-rule refinement for non-FM BS totals."""
from pathlib import Path
import argparse,json,time
from direct_native_campaign import DirectCampaign,sha
from validate_coherent_bs import NATIVE_SOURCES,inputs
from validate_coherent_rs import reuse_native
from validate_mec_empirical_reweight import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')
def campaign(out):
 paths=[ROOT/'reference/coherent_bs_integrals.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/coherent-bs-integrals-build-command.json']+[GENIE/'src'/p for p in NATIVE_SOURCES]
 return DirectCampaign(out,ROOT/'out/reference/coherent_bs_integrals',paths,genie=GENIE,timeout=180,native_profile='native_nonFM_BS100t_Q2y_outer_projection;live_nu_Q2_support_panels;fresh_Q2_y_UpdateX_nuclear_mass;Gauss_or_adaptive_with_NEval_cap;not_literal_default_adaptive_Integral')

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--orders',type=int,nargs='+',default=[8,12,20]);ap.add_argument('--reuse',type=Path);args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
 source_paths=[Path(__file__),ROOT/'scripts/validate_coherent_bs.py',ROOT/'reference/coherent_bs_integrals.cxx',ROOT/'src/genie_diff_scanner/models/coherent_bs.py',ROOT/'src/genie_diff_scanner/models/coherent_bs_integrals.py',ROOT/'src/genie_diff_scanner/models/coherent_rs.py',ROOT/'audit/full-port-execution-2026-10-31/coherent-bs/source/pion-inputs.json'];sources={str(p.relative_to(ROOT)):sha(p) for p in source_paths};ip=out/'processing-identity.json';identity=dict(sources=sources,orders=args.orders,point_projection_gate=3e-10,value_refinement_gate=2e-6,gradient_refinement_gate=2e-5)
 if ip.exists():assert json.loads(ip.read_text())==identity
 atomic_json(ip,identity);data=json.loads(source_paths[-1].read_text())
 with Slot():
  import jax
  jax.config.update('jax_enable_x64',True)
  import jax.numpy as jnp
  from genie_diff_scanner.models import coherent_bs_integrals as m
  native=campaign(out);reuse_native(native,args.reuse)
 cases=[]
 for rs in (False,True):
  for current in ('CC','NC'):
   records=[]
   for order in args.orders:
    path=out/f'case-{int(rs)}-{current}-order{order}.json'
    if path.exists():records.append(json.loads(path.read_text()));print('Resume BS integral rule',rs,current,order,flush=True);continue
    with Slot():
     assert sources=={str(p.relative_to(ROOT)):sha(p) for p in source_paths};print('BS native and pure integral',rs,current,order,flush=True)
     raw=native('BergerSehgal',[[1000060120,14,int(current=='CC'),3.,order,order,2]],{'model::COH-UseRSPionXSec':int(rs)});header,r=raw;p,c,fit,table=inputs(header,data);p['integrator::COH-Q2-max']=jnp.asarray(header['integrator_registry']['COH-Q2-max']['value'],dtype=jnp.float64)
     options=dict(mass_number=12,target_mass=r['target_mass'],lepton_mass=r['lepton_mass'],current=current,use_rs_pion_xsec=rs,fit=fit,nucleus_table=table,constants=c,y_order=order,q_order=order)
     fn=lambda pp:m.integral(pp,3.,**options).value
     value,gradient=jax.jit(lambda pp:(fn(pp),jax.jacfwd(fn)(pp)))(p);value=float(value);gradient={k:float(v) for k,v in gradient.items()};relative=abs(value-r['value'])/abs(value)
     record=dict(use_rs_pion_xsec=rs,current=current,order=order,energy=3.,value=value,gradient=gradient,parameters={k:float(v) for k,v in p.items()},native=r,header=header,relative_native_error=relative);atomic_json(path,record);records.append(record);print('BS integral',rs,current,order,value,'native relative',relative,flush=True);assert relative<identity['point_projection_gate'];jax.clear_caches()
   coarse,fine=records[-2:];dv=abs(fine['value']-coarse['value'])/abs(fine['value']);dg=max(abs(fine['gradient'][k]-coarse['gradient'][k])*max(abs(fine['parameters'][k]),.1)/abs(fine['value']) for k in fine['parameters']);cases.append(dict(use_rs_pion_xsec=rs,current=current,value_refinement=dv,gradient_refinement=dg,fine=fine));atomic_json(out/'refinements.json',cases)
 assert sources=={str(p.relative_to(ROOT)):sha(p) for p in source_paths};passed=all(c['value_refinement']<identity['value_refinement_gate'] and c['gradient_refinement']<identity['gradient_refinement_gate'] for c in cases)
 atomic_json(out/'summary.json',dict(passed=passed,qualified=False,scope='E3 numu C12 CC/NC both pion responses; bounded native-point projection and numerical refinement only, independent adaptive and four XML FD pending',cases=cases,processing=identity,native_new=native.calls,native_reused=native.cached,seconds=time.monotonic()-start));print('BS integral pilot refinement passed',passed,flush=True)
if __name__=='__main__':main()
