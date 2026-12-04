#!/usr/bin/env python3
"""Bounded prototype refinement and native-node check, not a qualification seal."""
import argparse,json,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from direct_native_campaign import sha
from validate_mec_empirical_reweight import Slot
from validate_diffractive_rein import campaign,inputs
from validate_coherent_rs import reuse_native
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.models import diffractive_rein_integrals as m
ROOT=Path(__file__).resolve().parents[1]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);ap.add_argument('--reuse',type=Path);args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
 sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'scripts/validate_diffractive_rein.py',ROOT/'src/genie_diff_scanner/models/diffractive_rein.py',ROOT/'src/genie_diff_scanner/models/diffractive_rein_integrals.py',ROOT/'src/genie_diff_scanner/models/inelastic_phase_space.py']}
 ip=out/'source-identity.json'
 if ip.exists():assert json.loads(ip.read_text())==sources
 atomic_json(ip,sources);(out/'driver-source.py').write_bytes(Path(__file__).read_bytes());results=[]
 with Slot():
  native=campaign(out);reuse_native(native,args.reuse)
 for probe,cc,e in [(14,1,3.),(14,0,3.),(16,1,5.)]:
  with Slot():
   raw=native('ReinDFR',[[probe,cc,e,.05,.5,.1,1]]);p,table,c,pc=inputs(raw[0]);opts=dict(mass=raw[1]['mass'],lepton_mass=raw[1]['lepton_mass'],current='CC' if cc else 'NC',table=table,constants=c,phase_constants=pc)
  record=dict(probe=probe,current='CC' if cc else 'NC',energy=e,rules=[])
  for order in (6,8,12):
   with Slot():
    start=time.monotonic();print('DFR current-state total rule',probe,cc,e,order,flush=True)
    fn=jax.jit(lambda pp:m.quadrature_integral(pp,e,t_order=order,p_order=order,q_order=order,**opts));r=fn(p);value=float(r.value)
    result=dict(order=order,value=value,status=int(r.value_status),gradient_status=int(r.gradient_status),seconds=time.monotonic()-start)
    record['rules'].append(result);atomic_json(out/f'case-{len(results)}.json',record);print(result,flush=True)
    assert int(r.value_status)<=1 and np.isfinite(value)
    if order==8:
     nd=jax.jit(lambda pp:m.nodes(pp,e,t_order=order,p_order=order,q_order=order,**opts))(p)
     x,y,t,w=map(np.asarray,nd[:4]);active=w>0;x,y,t,w=x[active],y[active],t[active],w[active]
     points=[[probe,cc,e,float(xx),float(yy),float(tt),1] for xx,yy,tt in zip(x,y,t)]
     ref=native('ReinDFR',points);nv=float(np.dot(w,np.array([r['value'] for r in ref[1:]])))
     result['native_nodes']=len(points);result['native_sampled_integral']=nv;result['relative_native_difference']=abs(value-nv)/abs(value)
     assert result['relative_native_difference']<3e-11,result
     atomic_json(out/f'case-{len(results)}.json',record)
    jax.clear_caches()
  record['relative_refinement']=abs(record['rules'][-1]['value']-record['rules'][-2]['value'])/abs(record['rules'][-1]['value']);results.append(record);atomic_json(out/'progress.json',results)
 assert sources=={k:sha(ROOT/k) for k in sources}
 atomic_json(out/'summary.json',dict(passed_native_node_checks=True,qualified=False,reason='Prototype refinement observations; independent native integral and all XML total derivatives remain required',sources=sources,cases=results,new_native=native.calls,reused_native=native.cached))
 print('DFR prototype refinement pilot finished',flush=True)
if __name__=='__main__':main()
