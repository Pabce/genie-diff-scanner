"""All95 XML outgoing partials linked to immutable native density stencils.

The stationary physical masses/map/Jacobian have no represented XML
dependence. Native outgoing ordinates establish the measure independently;
direct pure outgoing JVP columns then test that transport implementation.
"""
from pathlib import Path
import argparse,gzip,json
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import sha,digest
from res_mk_validation_lock import heavy
from maid_rsbw_projection_profile import function
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/maid'
PROFILES=('DirectAS-RSOriginal-RSOriginalBW','DirectAS-RSOriginalP33-RSOriginalBW')


def load_verified(directory,profile,rows,overrides=None):
    identity=json.loads((directory/'identity.json').read_text())
    request=dict(identity=digest(identity),model=profile,rows=rows,overrides=overrides or {})
    path=directory/'cache'/(digest(request)+'.json');receipt=json.loads(path.read_text())
    assert receipt['request']==request and path.stem==digest(request)
    payload=path.with_suffix('.json.gz');assert sha(payload)==receipt['output_sha256']
    data=json.loads(gzip.decompress(payload.read_bytes()))
    assert data==[json.loads(line) for line in (directory/receipt['attempt']/'native.jsonl').read_text().splitlines()]
    return data,dict(receipt=str(path.relative_to(ROOT)),receipt_sha256=sha(path),payload_sha256=sha(payload))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    point_dir=BASE/'rsbw-xml-rs-v2';projection_dir=BASE/'rsbw-projection-pilot-v2'
    sealpath=BASE/'rsbw-full-rs-seal-v1/seal.json';seal=json.loads(sealpath.read_text())
    assert seal['coordinates_per_profile']==95 and seal['two_step_checks']==380
    for path,h in seal['files'].items():assert sha(Path(path))==h,path
    pilot=json.loads((projection_dir/'summary.json').read_text());assert pilot['passed']
    point_progress=json.loads((point_dir/'progress.json').read_text())
    assert seal['files'][str(point_dir/'progress.json')]==sha(point_dir/'progress.json')
    for directory in (point_dir,projection_dir):
        identity=json.loads((directory/'identity.json').read_text());ns=identity['configuration_namespace']
        assert set(ns['files'])=={str(p.resolve())for root in ns['roots']for p in Path(root).glob('*.xml')if p.is_file()}
        for p,h in {**identity['files'],**ns['files']}.items():assert sha(Path(p))==h,p
    source=dict(pilot['source_hashes'])
    source.update({p:sha(ROOT/p)for p in ('scripts/qualify_maid_rsbw_projection.py','scripts/maid_rsbw_projection_profile.py')})
    for p,h in source.items():assert sha(ROOT/p)==h,p
    gates=dict(value=2e-11,AD_transport=2e-10,native_fd=2e-5,width_fd=2e-6)
    inputs={str(p.relative_to(ROOT)):sha(p)for p in (sealpath,point_dir/'progress.json',projection_dir/'summary.json')}
    signature=digest(dict(source=source,inputs=inputs,gates=gates,profiles=PROFILES))
    cp=out/'progress.json';saved=json.loads(cp.read_text())if cp.exists()else dict(signature=signature,profiles={})
    assert saved['signature']==signature
    reports={}
    for profile in PROFILES:
        pf=point_dir/(profile+'-fixture.json');of=projection_dir/(profile+'-fixture.json')
        assert sha(pf)==seal['files'][str(pf)]
        fixture=json.loads(pf.read_text());projection=json.loads(of.read_text());entries=fixture['manifest']
        assert len(entries)==95 and not fixture['unqualified_coordinates']
        direct,receipt=load_verified(projection_dir,profile,projection['rows']);assert direct==projection['native']
        nominal,point_receipt=load_verified(point_dir,profile,fixture['rows']);assert nominal==fixture['native']
        strip=lambda m:{k:v for k,v in m.items()if k!='loaded_images'}
        assert strip(nominal[0])==strip(direct[0])
        lookup={tuple(r):v for r,v in zip(projection['rows'],direct[1:])}
        native_rows=[lookup[tuple(r)]for r in fixture['rows']]
        for before,after in zip(nominal[1:],native_rows):
            for key,value in before.items():assert after[key]==value,(profile,key)
        theta=jnp.asarray([e['nominal']for e in entries],dtype=jnp.float64)
        fn=function(nominal[0],fixture['rows'],native_rows,entries)
        factors=np.array([r['jacobian']for r in native_rows]);expected=np.array([r['projected_value']for r in native_rows])
        scales=np.array(fixture['scales'])*factors;assert np.all(factors>0)
        record=saved['profiles'].setdefault(profile,dict(AD_blocks=[]))
        output_fixture=dict(meta=nominal[0],manifest=entries,rows=fixture['rows'],native_rows=native_rows,
            native=expected.tolist(),jacobians=factors.tolist(),scales=scales.tolist(),source_hashes=source,
            source_point_fixture_sha256=sha(pf),source_projection_fixture_sha256=sha(of),prior_seal_sha256=sha(sealpath),
            point_receipt=point_receipt,projection_receipt=receipt)
        atomic_json(out/(profile+'-fixture.json'),output_fixture)
        if 'value'not in record:
            with heavy('MAID RS BW outgoing value '+profile):value=np.asarray(jax.jit(fn)(theta))
            error=float(np.max(abs(value-expected)/scales));assert error<gates['value']
            record.update(value=value.tolist(),native_value_scaled=error);atomic_json(cp,saved)
        tangent_fn=jax.jit(lambda v,t:jax.vmap(lambda d:jax.jvp(fn,(v,),(d,))[1])(t))
        for start in range(0,95,16):
            if any(b['start']==start for b in record['AD_blocks']):continue
            stop=min(start+16,95);directions=np.zeros((16,95));directions[np.arange(stop-start),np.arange(start,stop)]=1
            with heavy('MAID RS BW outgoing XML JVP '+profile+' '+str(start)):
                jac=np.asarray(tangent_fn(theta,jnp.asarray(directions)))[:stop-start].T;assert np.isfinite(jac).all()
            record['AD_blocks'].append(dict(start=start,stop=stop,jacobian=jac.tolist()));atomic_json(cp,saved)
            print('Saved outgoing95 JVP',profile,stop,'/95',flush=True)
        jac=np.concatenate([np.array(b['jacobian'])for b in sorted(record['AD_blocks'],key=lambda b:b['start'])],axis=1)
        old=point_progress['profiles'][profile];oldjac=np.concatenate([np.array(b['jacobian'])for b in sorted(old['AD_blocks'],key=lambda b:b['start'])],axis=1)
        ps=np.maximum(abs(np.asarray(theta)),1e-4)
        error=float(np.max(abs(jac-oldjac*factors[:,None])*ps[None,:]/scales[:,None]));assert error<gates['AD_transport'],error
        checks=[];receipts=[receipt,point_receipt]
        for col,entry in enumerate(entries):
            oldcheck=next(c for c in old['checks']if c['key']==entry['key']);assert len(oldcheck['steps'])==2
            results=[]
            for step in oldcheck['steps']:
                pair=[]
                for sign in (-1,1):
                    data,ref=load_verified(point_dir,profile,fixture['rows'],{entry['key']:float(entry['nominal']+sign*step['step'])})
                    receipts.append(ref);pair.append(np.array([r['value']for r in data[1:]]))
                original=(pair[1]-pair[0])/(2*step['step']);np.testing.assert_array_equal(original,step['native_fd'])
                fd=original*factors;fd_error=float(np.max(abs(fd-jac[:,col])*ps[col]/scales))
                assert fd_error<gates['width_fd'if entry['kind']=='width_control'else'native_fd'],(profile,entry['key'],fd_error)
                results.append(dict(step=step['step'],scaled_error=fd_error,projected_native_fd=fd.tolist()))
            checks.append(dict(key=entry['key'],steps=results))
        atomic_json(out/(profile+'-transport.json'),dict(checks=checks,verified_native_receipts=receipts,prior_seal_sha256=sha(sealpath),point_fixture_sha256=sha(pf),point_progress_sha256=sha(point_dir/'progress.json'),projection_fixture_sha256=sha(of)))
        reports[profile]=dict(points=len(expected),regular_coordinates=95,two_step_checks=190,
            native_value_scaled=record['native_value_scaled'],maximum_AD_transport_scaled=error,
            maximum_native_fd_scaled=max(s['scaled_error']for c in checks for s in c['steps']))
        atomic_json(out/'reports.json',reports);jax.clear_caches();print('Outgoing profile complete',profile,reports[profile],flush=True)
    atomic_json(out/'summary.json',dict(state='passed_two_RSBW_outgoing_profiles_all95_XML_transport',source_hashes=source,inputs=inputs,gates=gates,profiles=reports,fresh_native_calls=0,
        scope='Two stationary free E4 p/n electron outgoing profiles. All95 native WQ2 XML stencils transported through separately observed physical-mass Jacobian, direct outgoing95 JVP checked. No coordinate/physical-mass derivatives, arbitrary state/branch/tie, finite bin, total or nuclear promotion.'))


if __name__=='__main__':main()
