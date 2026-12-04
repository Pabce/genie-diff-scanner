#!/usr/bin/env python3
"""Checkpointed low-order full-support AR total pilot, using native point calls.

Native node agreement and quadrature convergence are reported separately.
This observer composition is not literal native COHXSecAR::Integral.
"""
from pathlib import Path
import argparse,json,math,threading,time
import numpy as np
from direct_native_campaign import DirectCampaign,sha
from validate_coherent_ar_dependencies import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/coherent-ar'
read=lambda p:json.loads(Path(p).read_text())


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--current',choices=['CC','NC'],default='NC');ap.add_argument('--energy',type=float,default=1.);ap.add_argument('--rules',nargs='+',default=['4:4:16','6:6:32']);args=ap.parse_args()
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True);rules=[list(map(int,r.split(':'))) for r in args.rules]
    assert all(len(r)==3 and all(n>=2 for n in r) and 4<=r[2]<=128 for r in rules) and math.isfinite(args.energy) and args.energy>0
    test=BASE/'full-total-tests-v1/result.json';assert read(test)['passed'];prior=read(BASE/'projection-pilot-v1/processing-identity.json');sealpath=BASE/'projection-seal-v1/seal.json';seal=read(sealpath);assert seal['passed']
    sources={p:seal['hashes'][p] for p in prior['sources']}
    for p in [ROOT/'src/genie_diff_scanner/models/coherent_ar_totals.py',ROOT/'src/genie_diff_scanner/models/coherent_ar_total_geometry.py',Path(__file__).resolve()]:sources[str(p)]=sha(p)
    assert all(sha(p)==h for p,h in sources.items())
    seed=BASE/'projection-pilot-v1'/('1-order32-native.json' if args.current=='CC' else '0-order32-native.json');saved=read(seed);h,meta=saved[:2]
    identity=dict(sources=sources,tests_sha256=sha(test),projection_seal_sha256=sha(sealpath),seed_sha256=sha(seed),current=args.current,energy=args.energy,rules=rules,normalization_order=128,native_gate=3e-7,refinement_gate=3e-6,chunk_size=8,
        profile='Deterministic full native-wrapper support; fresh ordinary q-frame projection; live logarithmic El/Q2 chart; no literal COHXSecAR Integral')
    ip=out/'processing-identity.json'
    if ip.exists():assert read(ip)==identity
    atomic_json(ip,identity);stop=threading.Event()
    def pulse():
        while not stop.wait(20):print('AR full-total pilot active/waiting; native batches and each pure rule checkpointed',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        nid=read(BASE/'projection-pilot-v1/identity.json');binary=ROOT/'out/reference/coherent_ar_projection';paths=[Path(p) for p in nid['files'] if Path(p)!=binary]
        with Slot():
            native=DirectCampaign(out,binary,paths,genie=nid['genie'],timeout=180,native_profile=identity['profile'])
            import jax
            jax.config.update('jax_enable_x64',True)
            import jax.numpy as jnp
            from genie_diff_scanner.models import coherent_ar_totals as model,coherent_ar_total_geometry as geo,coherent_ar_current as current,coherent_ar_eikonal as optical,coherent_ar_nucleus as nucleus,coherent_ar_wrapper as wrapper,coherent_ar
            from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
            c=current.Constants(optical=optical.Constants(**h['constants']),**h['current_constants']);ew=coherent_ar.Electroweak(**h['electroweak']);wc=wrapper.Constants(**h['wrapper_constants'])
            options=dict(mass_number=12,charge=6,current=args.current,probe_sign=1,target_mass=meta['target_mass'],lepton_mass=meta['lepton_mass'],direct_lepton_mass=meta['direct_lepton_mass'],pion_mass=meta['direct_pion_mass'],geometry=nucleus.native_geometry(12),constants=c,electroweak=ew,wrapper_constants=wc,normalization_rule=gauss_legendre(128))
        reports=[]
        for ne,nq,npole in rules:
            name=f'e{ne}-q{nq}-p{npole}';nodepath=out/(name+'-nodes.json');options['polar_rule']=gauss_legendre(npole)
            if nodepath.exists():nodes=read(nodepath)
            else:
                with Slot():
                    edges,status=model.energy_edges(args.energy,**options);assert int(status)==0;edges=np.asarray(edges);en,ewt=map(np.asarray,gauss_legendre(ne));qn,qwt=map(np.asarray,gauss_legendre(nq));rows=[];weights=[]
                    for left,right in zip(edges[:-1],edges[1:]):
                        if right<=left:continue
                        width=np.log(right/left)
                        for u,wu in zip(en,ewt):
                            el=left*np.exp(width*u);q=geo.transfer_bounds(args.energy,el,**model._geometry_options(options))
                            if int(q.value_status)==1:continue
                            assert int(q.value_status)==0
                            qwidth=np.log(float(q.upper/q.lower))
                            for v,wv in zip(qn,qwt):
                                q2=float(q.lower)*np.exp(qwidth*v);den=2*args.energy*float(q.momentum);cosine=(2*args.energy*el-options['lepton_mass']**2-q2)/den
                                rows.append([12,6,int(args.current=='CC'),14,args.energy,float(el),float(cosine),npole,3]);weights.append(float(wu*wv*el*width*q2*qwidth/den))
                    nodes=dict(rows=rows,weights=weights,edges=edges.tolist(),rule=[ne,nq,npole]);atomic_json(nodepath,nodes)
            native_values=[]
            for start in range(0,len(nodes['rows']),identity['chunk_size']):
                path=out/(name+f'-native-{start:04d}.json');rows=nodes['rows'][start:start+identity['chunk_size']]
                with Slot():
                    raw=native('AlvarezRusoProjection',rows)
                    if path.exists():assert read(path)==raw
                    else:atomic_json(path,raw)
                assert all(r['supported'] and math.isfinite(r['value']) for r in raw[1:])
                for r in raw[1:]:
                    for key in ('target_mass','lepton_mass','direct_lepton_mass','direct_pion_mass'):assert r[key]==meta[key]
                for key in ('constants','current_constants','electroweak','wrapper_constants'):assert raw[0][key]==h[key]
                native_values.extend(r['value'] for r in raw[1:]);print('AR full-total native checkpoint',name,min(start+identity['chunk_size'],len(nodes['rows'])),'/',len(nodes['rows']),flush=True)
            native_value=float(sum(w*v for w,v in zip(nodes['weights'],native_values)));path=out/(name+'-pure.json')
            if path.exists():pure=read(path)
            else:
                with Slot():
                    er,qr=gauss_legendre(ne),gauss_legendre(nq);fn=lambda e:model.integral(e,er,qr,**options).total;start=time.monotonic();print('AR full-total pure value/E derivative starting',name,flush=True)
                    value,gradient=jax.jit(lambda e:(fn(e),jax.grad(fn)(e)))(jnp.asarray(args.energy));value=float(value);gradient=float(gradient);assert math.isfinite(value) and math.isfinite(gradient)
                    pure=dict(value=value,energy_derivative=gradient,seconds=time.monotonic()-start);atomic_json(path,pure);jax.clear_caches();print('AR full-total pure checkpoint',name,pure['seconds'],flush=True)
            error=abs(pure['value']-native_value)/max(abs(native_value),1e-28)
            record=dict(rule=[ne,nq,npole],native=native_value,pure=pure['value'],energy_derivative=pure['energy_derivative'],native_relative=error,passed_native=error<identity['native_gate'],native_rows=len(native_values));atomic_json(out/(name+'-comparison.json'),record);reports.append(record);assert record['passed_native'],record
        if len(reports)>1:
            coarse,fine=reports[-2:];scale=max(abs(fine['native']),1e-28)
            ref=dict(value=abs(coarse['pure']-fine['pure'])/scale,native=abs(coarse['native']-fine['native'])/scale,energy_derivative=abs(coarse['energy_derivative']-fine['energy_derivative'])*args.energy/scale)
        else:ref={}
        assert all(sha(p)==h for p,h in sources.items())
        atomic_json(out/'summary.json',dict(passed_native=True,refinement_passed=bool(ref and max(ref.values())<identity['refinement_gate']),refinement=ref,rules=reports,processing_identity=sha(ip),native_calls=native.calls,native_cached=native.cached,scope=identity['profile'],qualified_total=False))
        print('AR full-total pilot complete; separate refinement',ref,flush=True)
    finally:stop.set()


if __name__=='__main__':main()
