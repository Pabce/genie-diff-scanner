#!/usr/bin/env python3
"""Bounded MK native-total status/geometry pilot; independent refinement retained."""
import argparse,fcntl,json,os,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import res_mk as mk,res_mk_integrals as integrals
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha
from validate_res_mk import inputs,source_closure
ROOT=Path(__file__).resolve().parents[1];GENIE=Path(os.environ.get('GENIE','/Users/pbarham/opt/genie-dev'))

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--totals',action='store_true');args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
 build=json.loads((ROOT/'out/reference/res-mk-total-build-receipt.json').read_text());assert build['source_sha256']==sha(ROOT/'reference/res_mk_total.cxx') and build['binary_sha256']==sha(ROOT/'out/reference/res_mk_total')
 sources=source_closure()+[ROOT/'reference/res_mk_total.cxx',ROOT/'out/reference/res-mk-total-build-command.json']
 for name in ('SPPXSecWithCache',):sources.extend((GENIE/'src/Physics/Resonance/XSection').glob(name+'.*'))
 native=DirectCampaign(out,ROOT/'out/reference/res_mk_total',sources,genie=GENIE,timeout=180,native_profile='native_SPPXSec_fresh_total_explicit_skip_bits_and_numerical_status')
 rows=[[ch,probe,e,u,v,z,0.,5] for ch,probe,e in ((2,14,5.),(4,14,5.),(9,-14,5.),(13,-14,5.),(2,16,20.),(9,-16,20.)) for u,v,z in ((.1,.2,.3),(.5,.5,.7),(.8,.8,.2))]
 checks=[]
 for override in ({},{'Wcut':1.6},{'Wcut':1.6,'MK-WMax':1.25}):
  result=native('NoPauliBlock',rows,override);p,c,br=inputs(result[0]);values=[]
  for row,r in zip(rows,result[1:]):
   ch,probe,e,u,v,z,phi,dim=row;cur,_=mk.channel_info(ch,probe)
   value=float(integrals.unit_cube_density(p[cur],e,jnp.array([u,v,z]),channel=ch,probe=probe,branching=br,constants=c,integrator_wcut=override.get('Wcut',-1.)))
   if cur=='CC':np.testing.assert_allclose(value,r['value'],rtol=2e-10,atol=1e-27)
   values.append(dict(row=row,native=r['value'],standalone=value,native_q2_bounds=r['q2_limits'],qualification='CC strict geometry comparison' if cur=='CC' else 'NC numerical-domain observation only'))
  checks.append(dict(overrides=override,checks=values));atomic_json(out/'unit-cube-progress.json',checks);print(f'MK native cube passed {override}, {len(rows)} rows',flush=True)
 if args.totals:
  rows=[[2,14,1.5,1.3,.3,.2,0.,kind] for kind in (0,1)]+[[4,14,1.5,1.3,.3,.2,0.,0]]
  numeric={'Wcut':1.6,'gsl-relative-tolerance':1e-4,'gsl-max-eval':200000,'gsl-min-eval':7500}
  result=native('NoPauliBlock',rows,numeric);p,c,br=inputs(result[0]);atomic_json(out/'native-total-pilot.json',dict(rows=rows,overrides=numeric,output=result))
  np.testing.assert_allclose(result[1]['value'],result[2]['value'],rtol=1e-12,atol=1e-27)
  refined=[]
  for order in (8,16,24):
   started=time.monotonic();fn=jax.jit(lambda:integrals.native_total(p['CC'],1.5,channel=2,probe=14,branching=br,constants=c,integrator_wcut=1.6,w_order=order,q_order=order,pion_order=order))
   value=float(fn());refined.append(dict(order=order,value=value,seconds=time.monotonic()-started,relative_native_error=abs(value-result[1]['value'])/max(abs(result[1]['value']),1e-25)))
   atomic_json(out/'total-refinement.json',refined);print(f'MK total order {order}: {value:.12g}, {refined[-1]["seconds"]:.2f}s',flush=True);jax.clear_caches()
  atomic_json(out/'total-summary.json',dict(state='pilot_only',native=result[1],direct_model_total=result[2],refinement=refined,full_total_qualified=False))
 atomic_json(out/'summary.json',dict(state='CC_unit_cube_passed_NC_numerical_domain_unresolved',point_count=3*len(checks[0]['checks']),strict_CC_points=36,NC_observation_points=18,source_hashes={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'src/genie_diff_scanner/models/res_mk_integrals.py',ROOT/'src/genie_diff_scanner/models/res_mk.py',Path(__file__))},native_identity_hash=native.identity_hash,full_P14_complete=False))

if __name__=='__main__':
 with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
  print('MK native total pilot waiting for shared lock',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main()
