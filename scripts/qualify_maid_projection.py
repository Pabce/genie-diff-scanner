"""Native WQ2 XML transport through the stationary owning MAID Jacobian.

No new native finite differences: the native coordinate map and determinant
have no represented XML dependence. Direct pure projection JVPs are checked
for every ordinary coordinate before saved native point FD is transported.
"""
import argparse,gzip,json,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import sha,digest
from res_mk_validation_lock import heavy
from maid_projection_profile import function
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/maid'


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    point_dir=BASE/'density-xml-default-v2';projection_dir=BASE/'projection-pilot-v1'
    fixture=json.loads((point_dir/'Default-fixture.json').read_text());projection=json.loads((projection_dir/'Default-fixture.json').read_text())
    for source in (fixture,projection):
        for path,h in source['source_hashes'].items():assert sha(ROOT/path)==h,path
    strip=lambda meta:{k:v for k,v in meta.items() if k!='loaded_images'};assert strip(fixture['native'][0])==strip(projection['native'][0])
    lookup={tuple(row):item for row,item in zip(projection['rows'],projection['native'][1:])};native_rows=[lookup[tuple(row)] for row in fixture['rows']]
    fulltheta=jnp.asarray([v['nominal'] for v in fixture['manifest']],dtype=jnp.float64);active=np.asarray([i for i,v in enumerate(fixture['manifest']) if v['disposition']=='regular_local']);assert len(active)==380
    theta=fulltheta[active];fullfn=function(fixture['native'][0],fixture['rows'],native_rows,fixture['manifest']);fn=lambda v:fullfn(fulltheta.at[active].set(v))
    factors=np.asarray([v['jacobian'] for v in native_rows]);expected=np.asarray([v['projected_value'] for v in native_rows]);scales=np.asarray(fixture['scales'])*factors
    assert np.all(factors>0)
    source={**fixture['source_hashes'],**projection['source_hashes'],**{p:sha(ROOT/p) for p in ('scripts/qualify_maid_projection.py','scripts/maid_projection_profile.py')}}
    gates=dict(value=2e-11,AD_transport=2e-10,native_fd=2e-5)
    signature=digest(dict(source=source,fixture=sha(point_dir/'Default-fixture.json'),projection=sha(projection_dir/'Default-fixture.json'),gates=gates));cp=out/'progress.json';saved=json.loads(cp.read_text()) if cp.exists() else dict(signature=signature,AD_blocks=[]);assert saved['signature']==signature
    if 'value' not in saved:
        with heavy('MAID outgoing projection native value bridge'):value=np.asarray(jax.jit(fn)(theta))
        error=float(np.max(abs(value-expected)/scales));assert error<gates['value'];saved.update(value=value.tolist(),native_value_scaled=error);atomic_json(cp,saved)
    batch=16;tangent_fn=jax.jit(lambda vector,tangents:jax.vmap(lambda d:jax.jvp(fn,(vector,),(d,))[1])(tangents))
    for start in range(0,len(active),batch):
        if any(b['start']==start for b in saved['AD_blocks']):continue
        stop=min(start+batch,len(active));directions=np.zeros((batch,len(active)));directions[np.arange(stop-start),np.arange(start,stop)]=1
        with heavy('MAID outgoing projection XML JVP '+str(start)):
            jac=np.asarray(tangent_fn(theta,jnp.asarray(directions)))[:stop-start].T;assert np.isfinite(jac).all()
        saved['AD_blocks'].append(dict(start=start,stop=stop,jacobian=jac.tolist()));atomic_json(cp,saved);print('MAID projection JVP saved',stop,'/380',flush=True)
    jac=np.concatenate([np.asarray(b['jacobian']) for b in sorted(saved['AD_blocks'],key=lambda b:b['start'])],axis=1)
    point=json.loads((point_dir/'progress.json').read_text())['profiles']['Default'];oldjac=np.concatenate([np.asarray(b['jacobian']) for b in sorted(point['AD_blocks'],key=lambda b:b['start'])],axis=1)
    parameter_scales=np.maximum(abs(np.asarray(theta)),1e-4);transport=float(np.max(abs(jac-oldjac*factors[:,None])*parameter_scales[None,:]/scales[:,None]));assert transport<gates['AD_transport'],transport
    atomic_json(out/'AD-transport.json',dict(passed=True,columns=380,points=len(expected),maximum_scaled=transport,source_hashes=source))
    while not (point_dir/'summary.json').exists():
        point=json.loads((point_dir/'progress.json').read_text())['profiles']['Default'];print('MAID projection awaiting source native FD closure',len(point['checks']),'/380; all projected JVP columns checkpointed',flush=True);time.sleep(30)
    summary=json.loads((point_dir/'summary.json').read_text());point=json.loads((point_dir/'progress.json').read_text())['profiles']['Default'];assert len(point['checks'])==380
    for path,h in source.items():assert sha(ROOT/path)==h,path
    checks=[]
    for col,(entry,check) in enumerate(zip([fixture['manifest'][i] for i in active],point['checks'])):
        assert entry['key']==check['key'];results=[]
        for step in check['steps']:
            fd=np.asarray(step['native_fd'])*factors;error=float(np.max(abs(fd-jac[:,col])*parameter_scales[col]/scales));assert error<gates['native_fd'],(entry['key'],error)
            results.append(dict(step=step['step'],scaled_error=error,projected_native_fd=fd.tolist()))
        checks.append(dict(key=entry['key'],steps=results))
    verified=[]
    for directory in (point_dir,projection_dir):
        identity=json.loads((directory/'identity.json').read_text());identity_hash=digest(identity)
        ns=identity['configuration_namespace'];current={str(p.resolve()) for root in ns['roots'] for p in Path(root).glob('*.xml') if p.is_file()};assert current==set(ns['files'])
        for path,h in identity['files'].items():assert sha(path)==h,path
        for path,h in ns['files'].items():assert sha(path)==h,path
        for path in (directory/'cache').glob('*.json'):
            receipt=json.loads(path.read_text());assert receipt['request']['identity']==identity_hash and path.stem==digest(receipt['request']);payload=path.with_suffix('.json.gz');assert sha(payload)==receipt['output_sha256'];data=json.loads(gzip.decompress(payload.read_bytes()));assert len(data)==1+len(receipt['request']['rows'])
            verified.append(dict(receipt=str(path.relative_to(ROOT)),receipt_sha256=sha(path),output_sha256=sha(payload)))
    atomic_json(out/'native-transport-checks.json',dict(checks=checks,verified_native_receipts=verified))
    atomic_json(out/'summary.json',dict(state='passed_Default_outgoing_projection_380_XML_transport',source_hashes=source,gates=gates,points=len(expected),regular_coordinates=380,excluded_coordinates=48,native_value_scaled=saved['native_value_scaled'],maximum_AD_transport_scaled=transport,maximum_native_fd_scaled=max(s['scaled_error'] for c in checks for s in c['steps']),native_receipts_verified=len(verified),fresh_native_calls=0,scope='Stationary free E4 p/n electron outgoing point profile; native WQ2 XML FD transported by independently verified XML-independent physical-mass Jacobian. No Eprime/cosine/physical-mass derivatives, finite bins, RS-provider numerical projection or total promotion.'))
if __name__=='__main__':main()
