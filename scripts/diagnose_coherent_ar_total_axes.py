#!/usr/bin/env python3
"""Bounded, resumable native-only axis diagnosis of the failed raw AR total.

This composes actual native outgoing densities, not COHXSecAR::Integral.
The old pilot is an immutable input. Each batch has a 90 s cap; at most 18 new
native calls are permitted per invocation. No pure Jacobian compilation occurs.
"""
from pathlib import Path
import argparse,json,os,threading
import numpy as np
from direct_native_campaign import DirectCampaign,sha
from validate_coherent_ar_dependencies import Slot
from genie_diff_scanner.inventory.native import atomic_json

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'audit/full-port-execution-2026-10-31/coherent-ar'
read=lambda p:json.loads(Path(p).read_text())

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--rules',nargs='+',default=['6:6:64','12:6:32','6:12:32'])
    args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    rules=[list(map(int,r.split(':'))) for r in args.rules]
    assert all(len(r)==3 and 2<=r[0]<=64 and 2<=r[1]<=64 and 4<=r[2]<=128 for r in rules)
    prior=read(BASE/'full-total-pilot-v1/identity.json')
    for key,value in prior['environment'].items():
        if value is None:os.environ.pop(key,None)
        else:os.environ[key]=value
    files=[Path(p) for p in prior['files'] if p!=str(ROOT/'out/reference/coherent_ar_projection')]
    sources={str(p):sha(p) for p in [Path(__file__),ROOT/'src/genie_diff_scanner/models/coherent_ar_totals.py',ROOT/'src/genie_diff_scanner/models/coherent_ar_total_geometry.py']}
    identity=dict(sources=sources,parent_identity=sha(BASE/'full-total-pilot-v1/identity.json'),rules=rules,
        batch_size=32,call_cap=18,timeout_seconds=90,profile='Native-only one-axis refinement; original live log El/Q2 chart, full support; no gradient or convergence qualification')
    ip=out/'processing-identity.json'
    if ip.exists():assert read(ip)==identity
    else:atomic_json(ip,identity)
    stop=threading.Event()
    def pulse():
        while not stop.wait(20):print('AR total axis diagnosis active; immutable batches checkpointed',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        with Slot():
            native=DirectCampaign(out,ROOT/'out/reference/coherent_ar_projection',files,genie=prior['genie'],timeout=90,native_profile=identity['profile'])
            import jax
            jax.config.update('jax_enable_x64',True)
            from genie_diff_scanner.models import coherent_ar_totals as model,coherent_ar_total_geometry as geo,coherent_ar_current as current,coherent_ar_eikonal as optical,coherent_ar_nucleus as nucleus,coherent_ar_wrapper as wrapper,coherent_ar
            from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
            h,meta=read(BASE/'projection-pilot-v1/0-order32-native.json')
            options=dict(mass_number=12,charge=6,current='NC',probe_sign=1,target_mass=meta['target_mass'],lepton_mass=meta['lepton_mass'],direct_lepton_mass=meta['direct_lepton_mass'],pion_mass=meta['direct_pion_mass'],geometry=nucleus.native_geometry(12),constants=current.Constants(optical=optical.Constants(**h['constants']),**h['current_constants']),electroweak=coherent_ar.Electroweak(**h['electroweak']),wrapper_constants=wrapper.Constants(**h['wrapper_constants']),normalization_rule=gauss_legendre(128))
            edges,status=model.energy_edges(1.,**options);assert int(status)==0;edges=np.asarray(edges)
        summaries=[]
        for ne,nq,npole in rules:
            name=f'e{ne}-q{nq}-p{npole}';path=out/(name+'-nodes.json')
            if path.exists():nodes=read(path)
            else:
                rows=[];weights=[]
                with Slot():
                    en,ew=map(np.asarray,gauss_legendre(ne));qn,qw=map(np.asarray,gauss_legendre(nq))
                    for left,right in zip(edges[:-1],edges[1:]):
                        if right<=left:continue
                        width=np.log(right/left)
                        for u,wu in zip(en,ew):
                            el=left*np.exp(width*u);q=geo.transfer_bounds(1.,el,**model._geometry_options(options));assert int(q.value_status)==0
                            qwidth=np.log(float(q.upper/q.lower))
                            for v,wv in zip(qn,qw):
                                q2=float(q.lower)*np.exp(qwidth*v);den=2*float(q.momentum)
                                rows.append([12,6,0,14,1.,float(el),float((2*el-q2)/den),npole,3]);weights.append(float(wu*wv*el*width*q2*qwidth/den))
                nodes=dict(rows=rows,weights=weights,edges=edges.tolist());atomic_json(path,nodes)
            values=[]
            for start in range(0,len(nodes['rows']),32):
                path=out/(name+f'-native-{start:04d}.json');rows=nodes['rows'][start:start+32]
                # DirectCampaign validates and reuses actual matching scientific
                # payloads and loaded images, even if bookkeeping was interrupted.
                assert native.calls<18,'Per-invocation native call cap reached; resume saved batches'
                with Slot():raw=native('AlvarezRusoProjection',rows)
                if path.exists():assert read(path)==raw
                else:atomic_json(path,raw)
                assert all(r['supported'] and np.isfinite(r['value']) for r in raw[1:])
                values.extend(r['value'] for r in raw[1:]);print('AR axis checkpoint',name,len(values),'/',len(nodes['rows']),flush=True)
            contributions=np.asarray(values)*nodes['weights'];base=read(BASE/'full-total-pilot-v1/e6-q6-p32-comparison.json')['native']
            record=dict(rule=[ne,nq,npole],value=float(sum(contributions)),relative_change_from_6_6_32=float((sum(contributions)-base)/base),nodes=len(values),qualified_total=False)
            atomic_json(out/(name+'-summary.json'),record);summaries.append(record)
        assert all(sha(p)==h for p,h in sources.items())
        atomic_json(out/'summary.json',dict(rules=summaries,qualified_total=False,native_calls=native.calls,native_cached=native.cached,processing_identity=sha(ip)))
        print('AR axis diagnosis complete',summaries,flush=True)
    finally:stop.set()

if __name__=='__main__':main()
