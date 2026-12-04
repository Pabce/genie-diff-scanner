#!/usr/bin/env python3
"""Finer finite-bin pilot, retaining the failed coarse profile and accepted raw checkpoints."""
from pathlib import Path
import argparse,json,math,threading,time,gzip,hashlib,shutil
import numpy as np
from direct_native_campaign import DirectCampaign,sha
from validate_coherent_ar_dependencies import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/coherent-ar'
read=lambda p:json.loads(Path(p).read_text())


def reuse_complete_rule(old,out,identity):
    """Copy only a hash-checked complete 5/64 result; retain native receipts in place."""
    old_identity=read(old/'processing-identity.json');assert old_identity['rules']==[[4,48],[5,64]]
    for key in ('vector','scales','coordinates','normalization_order','native_gate','value_refinement_gate','gradient_refinement_gate','profile'):
        assert identity[key]==old_identity[key],key
    files={str(old/'processing-identity.json'):sha(old/'processing-identity.json')}
    for p,h in old_identity['sources'].items():assert sha(p)==h;files[p]=h
    nid=read(old/'identity.json');files[str(old/'identity.json')]=sha(old/'identity.json')
    for mapping in (nid['files'],nid['configuration_namespace']['files']):
        for p,h in mapping.items():assert sha(p)==h;files[p]=h
    namespace=nid['configuration_namespace'];assert {str(p.resolve()) for root in namespace['roots'] for p in Path(root).glob('*.xml') if p.is_file()}==set(namespace['files'])
    def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    reused=[]
    for cc in (0,1):
        prefix=f'{cc}-outer5-polar64';paths=[old/(prefix+'-'+kind+'.json') for kind in ('inputs','native','pure')]
        if not all(p.exists() for p in paths):continue
        inp,raw,pure=map(read,paths);assert np.isfinite(pure['value']) and np.isfinite(pure['gradient']).all() and len(pure['gradient'])==5
        key=digest(dict(identity=digest(nid),model='AlvarezRusoProjection',rows=inp['rows'],overrides={}));receipt_path=old/'cache'/(key+'.json');receipt=read(receipt_path);archive=receipt_path.with_suffix('.json.gz');assert sha(archive)==receipt['output_sha256']
        payload=json.loads(gzip.decompress(archive.read_bytes()));original=old/receipt['attempt']/'native.jsonl';assert raw==payload==[json.loads(line) for line in original.read_text().splitlines()]
        assert len(raw)==26 and all(r['supported'] and np.isfinite(r['value']) for r in raw[1:])
        assert inp['header']==raw[0] and inp['meta']==raw[1] and inp['native']==float(sum(w*r['value'] for w,r in zip(inp['weights'],raw[1:])))
        assert abs(pure['value']-inp['native'])/abs(inp['native'])<identity['native_gate']
        for p,h in receipt['loaded_image_hashes'].items():assert sha(p)==h;files[p]=h
        for p in [*paths,receipt_path,archive,original,old/receipt['attempt']/'input.txt']:files[str(p)]=sha(p)
        for p in paths:
            dest=out/p.name
            if dest.exists():assert sha(dest)==sha(p)
            else:shutil.copy2(p,dest)
        reused.append(dict(current=cc,rule=[5,64],request_key=key,old_native_identity=digest(nid),files={str(p):sha(p) for p in paths}))
    assert reused,'No complete accepted-value/finite-AD rule available to reuse'
    manifest=dict(passed=True,scope='Saved raw/native and finite-AD rule reuse only; failed old coarse gradient refinement remains unqualified',reused=reused,files=files)
    path=out/'reused-rule-identity.json'
    if path.exists():assert read(path)==manifest
    else:atomic_json(path,manifest)
    print('Verified finite-bin complete-rule reuse',reused[0]['rule'],len(reused),'current(s)',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--reuse-pilot',type=Path,required=True);a=ap.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    test=BASE/'finite-bin-tests-v1/result.json';assert read(test)['passed'];prior=read(BASE/'projection-pilot-v1/processing-identity.json');seal_path=BASE/'projection-seal-v1/seal.json';seal=read(seal_path);assert seal['passed'];sources={p:seal['hashes'][p] for p in prior['sources']}|{str(ROOT/'src/genie_diff_scanner/models/coherent_ar_integrals.py'):sha(ROOT/'src/genie_diff_scanner/models/coherent_ar_integrals.py'),str(Path(__file__).resolve()):sha(__file__)};assert all(sha(p)==h for p,h in sources.items())
    vector=[1.,.645,.655,math.cos(.125),math.cos(.115)];identity=dict(sources=sources,tests_sha256=sha(test),projection_seal_sha256=sha(seal_path),coordinates=['energy','lepton_energy_lower','lepton_energy_upper','cosine_lower','cosine_upper'],vector=vector,scales=[1.,.65,.65,1.,1.],rules=[[5,64],[7,96]],normalization_order=128,native_gate=3e-7,value_refinement_gate=3e-6,gradient_refinement_gate=3e-6,profile='ordinary noncollinear q-frame projection; wholly-supported forward finite lepton bins; no literal COHXSecAR Integral')
    ip=out/'processing-identity.json'
    if ip.exists():assert read(ip)==identity
    atomic_json(ip,identity);reuse_complete_rule(a.reuse_pilot.resolve(),out,identity);stop=threading.Event()
    def pulse():
        while not stop.wait(20):print('AR finite-bin pilot waiting/running; every native vector and pure rule/Jacobian checkpointed',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        nid=read(BASE/'projection-pilot-v1/identity.json');binary=ROOT/'out/reference/coherent_ar_projection';native_paths=[Path(p) for p in nid['files'] if Path(p)!=binary]
        with Slot():
            native=DirectCampaign(out,binary,native_paths,genie=nid['genie'],timeout=180,native_profile=identity['profile'])
            import jax
            jax.config.update('jax_enable_x64',True)
            import jax.numpy as jnp
            from genie_diff_scanner.models import coherent_ar_integrals as model,coherent_ar_current as current,coherent_ar_eikonal as optical,coherent_ar_nucleus as nucleus,coherent_ar_wrapper as wrapper,coherent_ar
            from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
            norm=gauss_legendre(identity['normalization_order'])
        reports=[]
        for cc in (0,1):
            records=[]
            for outer,polar in identity['rules']:
                name=f'{cc}-outer{outer}-polar{polar}';nodes,weights=np.polynomial.legendre.leggauss(outer);nodes=(nodes+1)/2;weights=weights/2;e,lo,hi,cl,ch=vector
                rows=[[12,6,cc,14,e,float(lo+(hi-lo)*u),float(cl+(ch-cl)*v),polar,3] for u in nodes for v in nodes]
                row_weights=[float(wu*wv*(hi-lo)*(ch-cl)) for wu in weights for wv in weights]
                path=out/(name+'-native.json')
                if path.exists():raw=read(path)
                else:
                    with Slot():raw=native('AlvarezRusoProjection',rows);atomic_json(path,raw)
                assert len(raw)==len(rows)+1 and all(r['supported'] and np.isfinite(r['value']) for r in raw[1:]);h,meta=raw[:2];native_value=float(sum(w*r['value'] for w,r in zip(row_weights,raw[1:])))
                c=current.Constants(optical=optical.Constants(**h['constants']),**h['current_constants']);ew=coherent_ar.Electroweak(**h['electroweak']);wc=wrapper.Constants(**h['wrapper_constants'])
                options=dict(mass_number=12,charge=6,current='CC' if cc else 'NC',probe_sign=1,target_mass=meta['target_mass'],lepton_mass=meta['lepton_mass'],direct_lepton_mass=meta['direct_lepton_mass'],pion_mass=meta['direct_pion_mass'],geometry=nucleus.native_geometry(12),constants=c,electroweak=ew,wrapper_constants=wc,normalization_rule=norm,polar_rule=gauss_legendre(polar))
                atomic_json(out/(name+'-inputs.json'),dict(rows=rows,weights=row_weights,native=native_value,header=h,meta=meta,vector=vector))
                path=out/(name+'-pure.json')
                if path.exists():result=read(path)
                else:
                    with Slot():
                        rule=gauss_legendre(outer);fn=lambda v:model.integral(*v,rule,**options).total;start=time.monotonic();print('AR finite-bin pure rule/Jacobian starting',cc,outer,polar,flush=True)
                        value,grad=jax.jit(lambda v:(fn(v),jax.jacfwd(fn)(v)))(jnp.asarray(vector));value=float(value);grad=np.asarray(grad);assert np.isfinite(value) and np.isfinite(grad).all();result=dict(value=value,gradient=grad.tolist(),seconds=time.monotonic()-start);atomic_json(path,result);jax.clear_caches();print('AR finite-bin pure checkpoint',cc,outer,polar,result['seconds'],flush=True)
                relative=abs(result['value']-native_value)/abs(native_value);assert relative<identity['native_gate'];records.append(dict(outer=outer,polar=polar,native=native_value,pure=result['value'],gradient=result['gradient'],native_relative=relative))
            coarse,fine=records;den=abs(fine['native']);metrics=dict(native_relative=max(x['native_relative'] for x in records),native_refinement=abs(coarse['native']-fine['native'])/den,value_refinement=abs(coarse['pure']-fine['pure'])/den,gradient_refinement=float(np.max(abs(np.array(coarse['gradient'])-fine['gradient'])*identity['scales']/den)))
            accepted=metrics['native_relative']<identity['native_gate'] and max(metrics['native_refinement'],metrics['value_refinement'])<identity['value_refinement_gate'] and metrics['gradient_refinement']<identity['gradient_refinement_gate'];report=dict(passed=accepted,current='CC' if cc else 'NC',rules=records,**metrics);atomic_json(out/f'comparison-{cc}.json',report);assert accepted,report;reports.append(report);print('AR finite-bin refinement comparison passed',report['current'],metrics,flush=True)
        assert all(sha(p)==h for p,h in sources.items());atomic_json(out/'summary.json',dict(passed=True,profiles=reports,sources=sources,native_new=native.calls,native_reused=native.cached,scope='Two recorded C12 E1 positive-muon CC/NC wholly-supported forward lepton bins. Native quadrature projection and outer/polar value/all-five-coordinate refinement only; native FD and isolated proof remain unqualified. No literal COHXSecAR total, arbitrary bins or tune claim.'))
    finally:stop.set()


if __name__=='__main__':main()
