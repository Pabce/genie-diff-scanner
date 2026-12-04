#!/usr/bin/env python3
"""Bounded native finite-projection and live-boundary derivative checks."""
import argparse,fcntl,json,math,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from validate_mec_nieves import ROOT,make_campaign,checked_native
from direct_native_campaign import sha
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.models import mec_nieves as m,mec_nieves_integrals as integrals
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre


def load_fixture(fixture,shifter=True):
    r=fixture['native'];a,z=fixture['profile']['target']
    profile=m.Profile(m.Target(a,z),r['probe'],fixture['profile']['tensor_target'],r['target_q_value'],r['current'],r['channel'],shifter)
    bundle,assets=m.load_bundle({k:v['path'] for k,v in fixture['assets'].items()},profile,expected_sha256={k:v['sha256'] for k,v in fixture['assets'].items()})
    parameters={profile.scale_key:jnp.asarray(1.)}
    if shifter:parameters['QvalueShiftDefault']=jnp.asarray(.2)
    return r,profile,bundle,parameters


def projections(native,out,fixtures):
    records=[]
    for current,probe,channel in [('CC',14,'inclusive'),('NC',-14,'delta_pn')]:
        fixture=next(f for f in fixtures if f['native']['target']==1000180400 and f['native']['probe']==probe and f['native']['current']==current and f['native']['channel']==channel)
        r,profile,bundle,parameters=load_fixture(fixture)
        x,unravel=ravel_pytree(parameters);bounds=(.2217,.2431,.4613,.4877)
        def run(order):
            rule=gauss_legendre(order)
            fn=jax.jit(lambda xx:integrals.integral_q0_q3(bundle,profile,unravel(xx),r['energy'],bounds,rule).total)
            return float(fn(x)),np.asarray(jax.jit(jax.jacfwd(fn))(x))
        print(f'Nieves projection {current} {probe} {channel}: rules 4/6',flush=True)
        low,high=run(4),run(6)
        def reference(xx,order):
            p=unravel(xx);shift=float(m.energy_shift(profile,p))
            e0=sorted({bounds[0],bounds[1],*[float(t)+shift for tensor in (bundle.all,bundle.pn) for t in tensor.q0 if bounds[0]<float(t)+shift<bounds[1]]})
            e3=sorted({bounds[2],bounds[3],*[float(t) for tensor in (bundle.all,bundle.pn) for t in tensor.q3 if bounds[2]<float(t)<bounds[3]]})
            nodes,weights=np.polynomial.legendre.leggauss(order);rows=[];factors=[]
            for a,b in zip(e0[:-1],e0[1:]):
                for c,d in zip(e3[:-1],e3[1:]):
                    for i,n0 in enumerate(nodes):
                        q0=(a+b+(b-a)*n0)/2;ep=r['energy']-q0;kf=math.sqrt(ep*ep-profile.final_mass**2)
                        for j,n3 in enumerate(nodes):
                            q3=(c+d+(d-c)*n3)/2
                            rows.append([r['target'],probe,current,channel,r['energy'],q0,q3,0,1])
                            factors.append(weights[i]*weights[j]*(b-a)*(d-c)/4*q3/(r['energy']*kf))
            data=checked_native(native,rows,p,shifter=True)
            return math.fsum(d['value']*w for d,w in zip(data[1:],factors))
        ref1,ref2=reference(x,6),reference(x,8)
        np.testing.assert_allclose([low[0],high[0],ref1],ref2,rtol=2e-10,atol=1e-25)
        assert np.max(np.abs((low[1]-high[1])*np.maximum(abs(x),.001)))/high[0]<1e-8
        columns=[]
        for i,key in enumerate(sorted(parameters)):
            scale=max(abs(float(x[i])),.001);checks=[]
            for fraction in (2e-4,1e-4):
                step=scale*fraction;plus=np.asarray(x).copy();minus=plus.copy();plus[i]+=step;minus[i]-=step
                fd=(reference(plus,6)-reference(minus,6))/(2*step);error=abs((fd-high[1][i])*scale/high[0])
                assert error<2e-5,(key,error)
                checks.append(dict(step=step,native_fd=fd,scaled_error=error))
            columns.append(dict(parameter=key,ad=float(high[1][i]),checks=checks))
            print(f'Nieves projection {current} {channel}: {key} passed two native FD steps',flush=True)
        records.append(dict(profile=dict(target=r['target'],probe=probe,current=current,channel=channel,energy=r['energy']),parameters={k:float(v) for k,v in parameters.items()},bounds=bounds,
          native=ref2,standalone=high[0],native_refinement_difference=abs(ref2-ref1),standalone_refinement_difference=abs(high[0]-low[0]),columns=columns,
          measure='GeV^-2 per nucleus; finite guard(q0,q3) rectangle, not native MECXSec total'))
        atomic_json(out/'projections.json',records)
    return records


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        while True:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:print('Nieves integral waiting for shared compute lock',flush=True);time.sleep(10)
        start=time.monotonic();native=make_campaign(args.out)
        source=[Path(__file__),ROOT/'src/genie_diff_scanner/models/mec_nieves.py',ROOT/'src/genie_diff_scanner/models/mec_nieves_integrals.py',ROOT/'src/genie_diff_scanner/models/tensor_valencia.py']
        before={str(p.relative_to(ROOT)):sha(p) for p in source}
        fixtures=json.loads((ROOT/'audit/full-port-execution-2026-10-31/mec-general/nieves-v2/fixtures.json').read_text())['cases']
        records=projections(native,args.out,fixtures)
        assert before=={str(p.relative_to(ROOT)):sha(p) for p in source}
        atomic_json(args.out/'summary.json',dict(passed=True,cases=len(records),new_native=native.calls,reused_native=native.cached,seconds=time.monotonic()-start,source_hashes=before))
if __name__=='__main__':main()
