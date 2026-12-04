#!/usr/bin/env python3
"""Checkpointed ordinary-chart AR outgoing projection native/refinement pilot."""
from pathlib import Path
import argparse,json,math,threading,time
from direct_native_campaign import DirectCampaign,sha
from validate_coherent_ar_dependencies import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'audit/full-port-execution-2026-10-31/coherent-ar'

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--orders',nargs=2,type=int,default=(16,32))
    args=ap.parse_args();out=args.out.resolve();out.mkdir(exist_ok=True,parents=True)
    assert 4<=args.orders[0]<args.orders[1]<=128
    old=json.loads((BASE/'wrapper-pilot-v1/processing-identity.json').read_text())
    paths=[Path(p) for p in old if '/scripts/' not in p]
    paths += [ROOT/'src/genie_diff_scanner/models'/p for p in ('coherent_ar_prepared.py','coherent_ar_projection.py')]
    paths += [Path(__file__),ROOT/'src/genie_diff_scanner/numerics/moving_boundary.py',ROOT/'src/genie_diff_scanner/core/contracts.py']
    sources={str(p):sha(p) for p in paths}
    identity=dict(sources=sources,orders=args.orders,normalization_order=128,native_gate=3e-7,refinement_gate=2e-5,
                  profile='ordinary noncollinear q-frame pion chart; phi=pi/6+2pi*k/3; physical Delta branch panels; no native Integral')
    ip=out/'processing-identity.json'
    if ip.exists():assert json.loads(ip.read_text())==identity
    else:atomic_json(ip,identity)
    prior=json.loads((BASE/'wrapper-pilot-v1/identity.json').read_text())
    native_paths=[Path(p) for p in prior['files'] if '/out/reference/' not in p and not p.endswith('/reference/coherent_ar_wrapper.cxx')]
    native_paths += [ROOT/'reference/coherent_ar_projection.cxx',ROOT/'out/reference/coherent-ar-projection-build-command.json']
    stop=threading.Event()
    def pulse():
        while not stop.wait(20):print('AR projection pilot waiting/running; each native scalar and pure rule checkpointed',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        with Slot():
            native=DirectCampaign(out,ROOT/'out/reference/coherent_ar_projection',native_paths,genie=prior['genie'],timeout=600,native_profile=identity['profile'])
            import jax
            jax.config.update('jax_enable_x64',True)
            import jax.numpy as jnp
            from genie_diff_scanner.models import coherent_ar_projection as model,coherent_ar_current as current,coherent_ar_eikonal as optical,coherent_ar_nucleus as nucleus,coherent_ar_wrapper as wrapper,coherent_ar
            from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
            norm=gauss_legendre(128)
        reports=[]
        for cc in (0,1):
            records=[]
            for order in args.orders:
                name=f'{cc}-order{order}';path=out/(name+'.json')
                if path.exists():
                    record=json.loads(path.read_text());assert record['passed_native'];records.append(record);continue
                row=[12,6,cc,14,1.,.65,math.cos(.12),order,3]
                with Slot():
                    raw=native('AlvarezRusoProjection',[row]);atomic_json(out/(name+'-native.json'),raw)
                with Slot():
                    h,meta=raw; c=current.Constants(optical=optical.Constants(**h['constants']),**h['current_constants'])
                    ew=coherent_ar.Electroweak(**h['electroweak']);wc=wrapper.Constants(**h['wrapper_constants'])
                    options=dict(mass_number=12,charge=6,current='CC' if cc else 'NC',probe_sign=1,
                        target_mass=meta['target_mass'],lepton_mass=meta['lepton_mass'],direct_lepton_mass=meta['direct_lepton_mass'],
                        pion_mass=meta['direct_pion_mass'],geometry=nucleus.native_geometry(12),constants=c,electroweak=ew,
                        wrapper_constants=wc,normalization_rule=norm,polar_rule=gauss_legendre(order))
                    print('AR projection pure compile/evaluate',cc,order,flush=True);started=time.monotonic()
                    result=jax.jit(lambda x:model.outgoing_density(*x,**options))(jnp.asarray(row[4:7]));value=float(result.value)
                    error=abs(value-meta['value'])/max(abs(meta['value']),1e-30)
                    record=dict(passed_native=error<identity['native_gate'],row=row,native=meta,pure=value,relative_error=error,
                                value_status=int(result.value_status),gradient_status=int(result.gradient_status),seconds=time.monotonic()-started)
                    atomic_json(path,record);records.append(record);print('AR projection rule checkpoint',cc,order,error,record['seconds'],flush=True)
                    assert record['passed_native'] and record['value_status']==0
                    jax.clear_caches()
            error=abs(records[0]['pure']-records[1]['pure'])/max(abs(records[1]['pure']),1e-30)
            native_error=abs(records[0]['native']['value']-records[1]['native']['value'])/max(abs(records[1]['native']['value']),1e-30)
            reports.append(dict(current='CC' if cc else 'NC',relative_refinement=error,native_relative_refinement=native_error,passed_refinement=max(error,native_error)<identity['refinement_gate']))
            atomic_json(out/f'refinement-{cc}.json',reports[-1])
        assert sources=={str(p):sha(p) for p in paths}
        summary=dict(passed=all(r['passed_refinement'] for r in reports),profiles=reports,sources=sources,native_new=native.calls,native_reused=native.cached,
                     scope='Two C12 E1 muon-neutrino CC/NC outgoing points; explicitly ordinary-chart pion-angle integral; no derivative, finite bin, total or tune promotion')
        atomic_json(out/'summary.json',summary);print('AR projection pilot finished',summary['passed'],flush=True)
    finally:stop.set()

if __name__=='__main__':main()
