#!/usr/bin/env python3
"""Bounded pure-first full-domain MEC value/full-Jacobian rule refinement."""
from pathlib import Path
import argparse,signal,time
from susav2_mec_domain_common import ROOT,GENIE,BASE,read,sha,verify,slot,sources,function
from genie_diff_scanner.inventory.native import atomic_json

def fixture(out):
    old=ROOT/'audit/full-port-execution-2026-10-31/mec-general/susa-v1'
    baseline=read(old/'baseline.json');case=next(c for c in baseline['cases'] if c['profile']['target']==[40,18] and c['profile']['probe']==11)
    asset=GENIE/'data/evgen/hadron_tensors/susav2/MEC_12C_EM.dat'
    identity=read(old/'identity.json')
    candidates=[Path(p) for p in identity['files'] if p.endswith('.dat') and 'EM' in p]
    if len(candidates)!=1:raise ValueError('Unique original EM asset required')
    asset=candidates[0];verify({str(asset):identity['files'][str(asset)]})
    # G21 actual resolved child value independently read back by native preflight.
    p=case['parameters']|{'NSV-Q3Max':2.}
    f=dict(name='inclusive',energy=1.,profile=dict(table_name='SuSA',kf_target_pdg=case['profile']['kf_target_pdg'],kf_reference_pdg=case['profile']['kf_reference_pdg']),keys=sorted(p),parameters=p,asset=dict(path=str(asset),sha256=sha(asset)),constants=dict(incident_mass=case['native']['incident_mass'],final_mass=case['native']['final_mass'],alpha=1/137.03599976,fermi_constant=1.16639e-5),provenance={str(q):sha(q) for q in [old/'baseline.json',old/'identity.json']})
    path=out/'inputs.json'
    if path.exists():assert read(path)==f
    atomic_json(path,f);return f

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,default=BASE/'pure-v1');ap.add_argument('--orders',type=int,nargs='+',default=[2,4]);args=ap.parse_args()
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    identity=dict(sources=sources(),orders=args.orders,value_gate=3e-6,jacobian_gate=3e-6,unit_cap_seconds=240,coordinate_scaling='max(abs(p),.01)',scope='Ar40 electron E1 inclusive MECEM full default outgoing rectangle; optional dependencies excluded')
    path=out/'processing-identity.json'
    if path.exists():assert read(path)==identity,'Fresh versioned output required'
    atomic_json(path,identity);case=fixture(out)
    import numpy as np
    results=[]
    for order in args.orders:
        path=out/f'pure-{order}.json'
        if path.exists():
            result=read(path);assert result['fixture_sha256']==sha(out/'inputs.json');verify(identity['sources'])
        else:
            with slot(f'pure order{order} fullJac'):
                def timeout(*_):raise TimeoutError('MEC pure unit cap 240s; preserve completed artifacts')
                signal.signal(signal.SIGALRM,timeout);signal.alarm(240)
                import jax
                jax.config.update('jax_enable_x64',True)
                fn,x=function(case,order);scalar=lambda x:fn(x).total;t=time.monotonic()
                value,jac=jax.jit(lambda x:(scalar(x),jax.jacfwd(scalar)(x)))(x)
                value=float(value);jac=np.asarray(jac);pred=jax.jit(fn)(x)
                assert np.isfinite(value) and np.isfinite(jac).all()
                result=dict(value=value,jacobian=jac.tolist(),value_status=np.asarray(pred.value_status).tolist(),gradient_status=np.asarray(pred.gradient_status).tolist(),seconds=time.monotonic()-t,fixture_sha256=sha(out/'inputs.json'))
                verify(identity['sources']);atomic_json(path,result);jax.clear_caches();signal.alarm(0)
                print('MEC pure checkpoint',order,result,flush=True)
        results.append(result)
    a,b=results[-2:];scale=np.maximum(np.abs([case['parameters'][k] for k in case['keys']]),.01)
    rv=abs(a['value']-b['value'])/abs(b['value']);rj=float(np.max(abs(np.array(a['jacobian'])-b['jacobian'])*scale/abs(b['value'])))
    report=dict(passed=bool(max(rv,rj)<3e-6),value_refinement=rv,jacobian_refinement=rj,keys=case['keys'],nsv_gradient=b['jacobian'][case['keys'].index('NSV-Q3Max')],orders=args.orders)
    atomic_json(out/'summary.json',report);print('MEC pure refinement',report,flush=True)
    assert report['passed'],report
if __name__=='__main__':main()
