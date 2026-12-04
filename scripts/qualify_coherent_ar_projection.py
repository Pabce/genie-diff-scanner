#!/usr/bin/env python3
"""Bounded live AR outgoing-projection coordinate AD/native finite differences."""
from pathlib import Path
import argparse,json,threading,time
from direct_native_campaign import DirectCampaign,sha
from validate_coherent_ar_dependencies import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'audit/full-port-execution-2026-10-31/coherent-ar'
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path);args=ap.parse_args()
    out=args.out.resolve();out.mkdir(exist_ok=True,parents=True);pilot=BASE/'projection-pilot-v2'
    while not (pilot/'summary.json').exists():print('AR projection derivative waits for repaired value pilot',flush=True);time.sleep(20)
    summary=json.loads((pilot/'summary.json').read_text());assert summary['passed']
    paths=[Path(p) for p in summary['sources']]+[Path(__file__)]
    sources={str(p):sha(p) for p in paths};assert all(sources[p]==h for p,h in summary['sources'].items())
    profile=dict(sources=sources,steps=[2e-5,1e-5],gradient_gate=3e-5,gradient_refinement_gate=3e-6,orders=[16,32])
    ip=out/'processing-identity.json'
    if ip.exists():assert json.loads(ip.read_text())==profile
    else:atomic_json(ip,profile)
    old=json.loads((pilot/'identity.json').read_text());stop=threading.Event()
    def pulse():
        while not stop.wait(20):print('AR projection derivatives waiting/running; rule and coordinate checkpoints retained',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        with Slot():
            native=DirectCampaign(out,ROOT/'out/reference/coherent_ar_projection',list(old['files']),genie=old['genie'],timeout=600,native_profile=old['native_profile']);assert native.identity==old
            import jax
            jax.config.update('jax_enable_x64',True)
            import jax.numpy as jnp
            import numpy as np
            from genie_diff_scanner.models import coherent_ar_projection as model,coherent_ar_current as current,coherent_ar_eikonal as optical,coherent_ar_nucleus as nucleus,coherent_ar_wrapper as wrapper,coherent_ar
            from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
        ad=[];refinement=[]
        for cc in (0,1):
            raw=json.loads((pilot/f'{cc}-order32-native.json').read_text());h,meta=raw
            nominal=json.loads((pilot/f'{cc}-order32.json').read_text());row=nominal['row'];point=jnp.asarray(row[4:7]);scale=np.maximum(abs(np.asarray(point)),.1)
            c=current.Constants(optical=optical.Constants(**h['constants']),**h['current_constants']);ew=coherent_ar.Electroweak(**h['electroweak']);wc=wrapper.Constants(**h['wrapper_constants'])
            options=dict(mass_number=12,charge=6,current='CC' if cc else 'NC',probe_sign=1,target_mass=meta['target_mass'],lepton_mass=meta['lepton_mass'],direct_lepton_mass=meta['direct_lepton_mass'],pion_mass=meta['direct_pion_mass'],geometry=nucleus.native_geometry(12),constants=c,electroweak=ew,wrapper_constants=wc,normalization_rule=gauss_legendre(128))
            records=[]
            for order in profile['orders']:
                path=out/f'pure-{cc}-order{order}.json'
                if path.exists():record=json.loads(path.read_text())
                else:
                    with Slot():
                        fn=lambda x:model.outgoing_density(*x,polar_rule=gauss_legendre(order),**options).value
                        print('AR projection coordinate Jacobian',cc,order,flush=True);started=time.monotonic()
                        value,gradient=jax.jit(lambda x:(fn(x),jax.jacfwd(fn)(x)))(point);value=float(value);gradient=np.asarray(gradient);assert np.isfinite(gradient).all()
                        record=dict(value=value,gradient=gradient.tolist(),row=row,seconds=time.monotonic()-started)
                        atomic_json(path,record);print('AR projection AD checkpoint',cc,order,record['seconds'],flush=True);jax.clear_caches()
                records.append(record)
            error=float(np.max(abs(np.asarray(records[0]['gradient'])-records[1]['gradient'])*scale)/abs(records[1]['value']))
            refine=dict(current=cc,scaled_error=error,passed=error<profile['gradient_refinement_gate']);atomic_json(out/f'refinement-{cc}.json',refine);assert refine['passed'];refinement.append(refine);ad.append(records[1])
        checks=[]
        for k,name in enumerate(('energy','lepton_energy','lepton_cosine')):
            for fraction in profile['steps']:
                path=out/f'fd-{name}-{fraction:.0e}.json'
                if path.exists():check=json.loads(path.read_text());assert check['passed'];checks.append(check);continue
                rows=[];steps=[]
                for record in ad:
                    step=max(abs(record['row'][4+k]),.1)*fraction;steps.append(step)
                    for sign in (-1,1):row=list(record['row']);row[4+k]+=sign*step;rows.append(row)
                with Slot():
                    raw=native('AlvarezRusoProjection',rows);fd=[];errors=[]
                    for i,(record,step) in enumerate(zip(ad,steps)):
                        derivative=(raw[2*i+2]['value']-raw[2*i+1]['value'])/(2*step);fd.append(derivative)
                        error=abs(derivative-record['gradient'][k])*max(abs(record['row'][4+k]),.1)/abs(record['value']);errors.append(error)
                    check=dict(passed=max(errors)<profile['gradient_gate'],coordinate=name,fraction=fraction,steps=steps,native=fd,pure=[r['gradient'][k] for r in ad],scaled_errors=errors)
                    atomic_json(path,check);checks.append(check);print('AR projection native FD',name,fraction,errors,flush=True);assert check['passed']
        assert sources=={str(p):sha(p) for p in paths}
        atomic_json(out/'summary.json',dict(passed=True,scope='Two E1 C12 muon CC/NC outgoing points; three coordinate derivatives at two steps, 16-to-32 polar gradient refinement. No arbitrary geometry, internal constants, finite bins, total or tune promotion.',sources=sources,checks=len(checks),scalar_checks=12,max_scaled_fd=max(max(c['scaled_errors']) for c in checks),max_gradient_refinement=max(r['scaled_error'] for r in refinement),native_new=native.calls,native_reused=native.cached))
    finally:stop.set()
if __name__=='__main__':main()
