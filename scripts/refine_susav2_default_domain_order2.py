#!/usr/bin/env python3
"""Cost-tier gate: refine every full-domain order-2 XML partial against 4/8."""
import time
from pathlib import Path
import numpy as np
from susav2_default_domain_common import ROOT,BASE,read,sha,verify,slot,function
from genie_diff_scanner.inventory.native import atomic_json

out=BASE/'order2-refinement-v1';out.mkdir(parents=True,exist_ok=True);pilot=BASE/'pilot-v1'
pi=read(pilot/'processing-identity.json');verify(pi['sources'])
refs=[pilot/f'{n}-{s}.json' for n in ('proton','neutron') for s in ('inputs','pure-4','pure-8','comparison')]
identity=dict(sources=pi['sources']|{str(Path(__file__).resolve()):sha(Path(__file__).resolve())},inputs={str(p):sha(p) for p in refs},order=2,value_gate=3e-6,gradient_gate=3e-6)
ip=out/'identity.json'
if ip.exists():assert read(ip)==identity
atomic_json(ip,identity);reports=[]
for name in ('proton','neutron'):
    case=read(pilot/(name+'-inputs.json'));path=out/(name+'-pure-2.json')
    if path.exists():record=read(path)
    else:
        with slot(name+' full order-2 Jacobian cost gate'):
            import jax
            jax.config.update('jax_enable_x64',True)
            fn,x=function(case,2);scalar=lambda v:fn(v).total;started=time.monotonic()
            value,gradient=jax.jit(lambda v:(scalar(v),jax.jacfwd(scalar)(v)))(x)
            record=dict(value=float(value),gradient=np.asarray(gradient).tolist(),seconds=time.monotonic()-started);assert np.isfinite(value) and np.isfinite(gradient).all();atomic_json(path,record);jax.clear_caches()
    fine=read(pilot/(name+'-pure-8.json'));scales=np.maximum(abs(np.array([case['parameters'][k] for k in case['keys']])),.01)
    errors=(abs(np.array(record['gradient'])-fine['gradient'])*scales/abs(fine['value'])).tolist();value_error=abs(record['value']-fine['value'])/abs(fine['value'])
    report=dict(name=name,passed=bool(value_error<identity['value_gate'] and max(errors)<identity['gradient_gate']),keys=case['keys'],value_error=value_error,gradient_errors=errors,max_gradient_error=max(errors),failed_coordinates=[k for k,e in zip(case['keys'],errors) if e>=identity['gradient_gate']]);atomic_json(out/(name+'-comparison.json'),report);reports.append(report);print('Order-2 full-Jacobian cost gate',report,flush=True)
verify(identity['sources']);verify(identity['inputs']);atomic_json(out/'summary.json',dict(passed=all(r['passed'] for r in reports),profiles=reports))
assert all(r['passed'] for r in reports),reports
