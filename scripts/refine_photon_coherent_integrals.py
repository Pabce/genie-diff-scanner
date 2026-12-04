#!/usr/bin/env python3
"""Bounded pure full-support piecewise-Gauss value/logE refinement.

Choose the next axis by its unchanged value/Jacobian gate violation. Native
qualification is a separate final campaign, never used as a quadrature fit.
"""
import argparse,json,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import photon_coherent_integrals as m,photon_coherent as d
from genie_diff_scanner.models.high_energy_born import Constants as B
from genie_diff_scanner.core import Target
from genie_diff_scanner.inventory.native import atomic_json
from validate_photon_coherent_integrals import slot
from direct_native_campaign import sha
ROOT=Path(__file__).resolve().parents[1]
PANELS=((0.,.01,.03,.07,.15,.3,.5,1.),(0.,.1,.25,.5,1.))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',required=True,type=Path);ap.add_argument('--max-units',type=int,default=18);ap.add_argument('--initial-orders',nargs=3,type=int,default=[8,4,4]);ap.add_argument('--threshold-map',action='store_true');a=ap.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    meta_path=ROOT/'audit/full-port-execution-2026-10-31/photon-coherent/pilot-v1/inputs.json';f=json.loads(meta_path.read_text());c=d.Constants(B(*f['born_constants']),*f['other_constants']);t=Target(1000060120,12,6)
    config=dict(map_version=m.MAP_VERSION,profile='C12 +14 E1e5 full physical chart',panels=PANELS,rule='log-propagator',initial_orders=a.initial_orders,threshold_map=a.threshold_map,maximum_nodes=250000,maximum_new_units=a.max_units,gates=dict(value=2e-7,jacobian=3e-6),native_calls=0)
    config=json.loads(json.dumps(config));cp=out/'config.json'
    if cp.exists():assert json.loads(cp.read_text())==config
    else:atomic_json(cp,config)
    paths=[Path(__file__),ROOT/'scripts/validate_photon_coherent_integrals.py',ROOT/'src/genie_diff_scanner/models/photon_coherent_integrals.py',ROOT/'src/genie_diff_scanner/models/photon_coherent_stable.py',ROOT/'src/genie_diff_scanner/models/photon_coherent.py',ROOT/'src/genie_diff_scanner/models/photon_born.py',ROOT/'src/genie_diff_scanner/models/high_energy_born.py',ROOT/'tests/test_photon_coherent_integrals.py',ROOT/'tests/test_photon_coherent_stable.py',ROOT/'scripts/check_photon_coherent_integrals_isolated.py',meta_path,cp]
    identity={str(p):sha(p) for p in paths};ip=out/'identity.json'
    if ip.exists():assert json.loads(ip.read_text())==identity
    else:atomic_json(ip,identity)
    count=0
    class Budget(Exception):pass
    def evaluate(order):
        nonlocal count
        nodes=int(np.prod(order)*7*4);label='-'.join(map(str,order));arr=out/f'order-{label}.npz';report=arr.with_suffix('.json')
        if report.exists():
            saved=json.loads(report.read_text());assert sha(arr)==saved['sha256'];return saved
        if nodes>250000 or count>=a.max_units:raise Budget(dict(order=order,nodes=nodes,completed_units=count))
        with slot(f'Pure piecewise full chart {order}, {nodes} nodes'):
            fn=lambda loge:m.prediction({},1e5*jnp.exp(loge),target=t,probe_pdg=14,constants=c,orders=order,panels=PANELS,rule='log-propagator',threshold_map=a.threshold_map).values[0]
            start=time.monotonic();value=np.asarray(jax.jit(fn)(0.));jac=np.asarray(jax.jit(jax.jacfwd(fn))(0.));assert np.isfinite(value) and np.isfinite(jac)
            np.savez_compressed(arr,value=value,jacobian=jac);r=dict(order=order,nodes=nodes,value=float(value),jacobian=float(jac),seconds=time.monotonic()-start,sha256=sha(arr));atomic_json(report,r);count+=1;print(r,flush=True);jax.clear_caches()
        return r
    history=[];order=tuple(a.initial_orders)
    try:
        for iteration in range(24):
            baseline=evaluate(order);checks=[]
            for axis in range(3):
                fine=list(order);fine[axis]+=8 if axis==0 else 4;fine=tuple(fine);r=evaluate(fine);den=max(abs(r['value']),1e-300);ve=abs(baseline['value']-r['value'])/den;je=abs(baseline['jacobian']-r['jacobian'])/den;checks.append(dict(axis=axis+1,coarse=order,fine=fine,value=ve,jacobian=je,score=max(ve/2e-7,je/3e-6)))
            state=dict(iteration=iteration,baseline=baseline,checks=checks);history.append(state);atomic_json(out/'progress.json',history)
            if all(r['score']<1 for r in checks):
                combined=tuple(checks[i]['fine'][i] for i in range(3));fine=evaluate(combined);den=abs(fine['value']);ve=abs(fine['value']-baseline['value'])/den;je=abs(fine['jacobian']-baseline['jacobian'])/den
                if ve<2e-7 and je<3e-6:
                    atomic_json(out/'candidate.json',dict(passed=True,coarse=baseline,fine=fine,checks=checks,combined_value=ve,combined_jacobian=je,config=config,scope='Pure numerical candidate only; native FD, isolated execution and independent review remain required'));break
                order=combined
            else:order=tuple(max(checks,key=lambda r:r['score'])['fine'])
        else:raise Budget('Bounded iteration budget reached')
    except Budget as exc:atomic_json(out/'budget-stop.json',dict(reason=str(exc),history=history,scope='No promotion, no scientific gate relaxation'))
    assert all(sha(p)==h for p,h in identity.items());print('Bounded pure refinement complete',flush=True)
if __name__=='__main__':main()
