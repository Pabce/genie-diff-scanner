"""Saved native XML transport through a static count and physical-mass map.

Both prerequisite seals and exact nuclear projection requests are mandatory.
This processor launches no physics computation; actual all-coordinate nuclear
production operators are checked by the separately isolated proof.
"""
from pathlib import Path
import argparse,gzip,json,hashlib
import numpy as np
from direct_native_campaign import sha,digest
from genie_diff_scanner.inventory.native import atomic_json
from res_mk_validation_lock import heavy
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/maid'
PROFILE='Default'


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);files={}
    def read(p):
        p=Path(p);files[str(p)]=sha(p);return json.loads(p.read_text())
    def verify(mapping):
        for p,h in mapping.items():assert sha(p)==h,p;files[p]=h
    with heavy('Nuclear MAID outgoing saved XML transport and identity verification'):
        nuclear_seal_path=BASE/'nuclear-default-seal-v1/seal.json';free_seal_path=BASE/'default-projection-seal-v1/seal.json'
        ns=read(nuclear_seal_path);fs=read(free_seal_path)
        assert ns['state']=='passed_bounded_stationary_nuclear_Default_MAID' and ns['transported_coordinates']==380
        assert fs['state']=='passed_bounded_ordinary_MAID_outgoing_projection' and fs['coordinates']==380
        verify(ns['files']);verify(fs['files'])
        ppath=BASE/'nuclear-default-xml-v1/fixture.json';point=read(ppath);assert files[str(ppath)]==ns['files'][str(ppath)]
        progress_path=BASE/'nuclear-default-xml-v1/progress.json';point_progress=read(progress_path);assert files[str(progress_path)]==ns['files'][str(progress_path)]
        pilot_dir=BASE/'nuclear-projection-pilot-v1';pilot=read(pilot_dir/'summary.json');assert pilot['passed'] and pilot['points']==3000;verify({str(ROOT/p):h for p,h in pilot['source_hashes'].items()})
        projection_path=pilot_dir/f'{PROFILE}-fixture.json';projection=read(projection_path)
        native_dir=pilot_dir/'ordinary-native';identity=read(native_dir/'identity.json');verify(identity['files']);namespace=identity['configuration_namespace'];verify(namespace['files'])
        assert set(namespace['files'])=={str(p.resolve())for r in namespace['roots']for p in Path(r).glob('*.xml')if p.is_file()}
        assert identity['environment']['GXMLPATH'] is None and identity['genie_commit']=='b230cbdd6b35bedcd0725cd0962a9ff57d58d695'
        request=dict(identity=digest(identity),model=PROFILE,rows=projection['rows'],overrides={});key=digest(request)
        receipt_path=native_dir/'cache'/f'{key}.json';receipt=read(receipt_path);assert receipt['request']==request
        packed=receipt_path.with_suffix('.json.gz');assert sha(packed)==receipt['output_sha256'];files[str(packed)]=sha(packed)
        data=json.loads(gzip.decompress(packed.read_bytes()));raw=native_dir/receipt['attempt']/'native.jsonl';files[str(raw)]=sha(raw)
        assert data==projection['native']==[json.loads(line)for line in raw.read_text().splitlines()]
        verify(receipt['loaded_image_hashes'])
        for name,path in data[0]['resolved_xml'].items():assert Path(path).resolve()==next((Path(r)/name).resolve()for r in namespace['roots']if(Path(r)/name).is_file())
        strip=lambda h:{k:v for k,v in h.items()if k!='loaded_images'};assert strip(point['native'][0])==strip(projection['native'][0])
        lookup={tuple(row):r for row,r in zip(projection['rows'],data[1:])};native_rows=[lookup[tuple(row)]for row in point['rows']]
        factor=np.asarray([r['jacobian']for r in native_rows]);assert np.isfinite(factor).all() and (factor>0).all()
        values=np.asarray([r['projected_value']for r in native_rows]);pointvalues=np.asarray([r['value']for r in point['native'][1:]])
        counts=[]
        for row,p,r in zip(point['rows'],point['native'][1:],native_rows):
            ion,hit=row[:2];a,z=(ion//10)%1000,(ion//10000)%1000;count=z if hit==2212 else a-z;counts.append(count)
            assert r['actual_a']==p['actual_a']==a and r['actual_z']==p['actual_z']==z and r['species_count']==p['species_count']==count
            assert r['hit_momentum']==p['hit_momentum']==0 and r['hit_energy']==p['hit_energy']==r['mass']==p['mass']
            assert not r['assume_free'] and not p['assume_free'] and r['valid_process'] and abs(r['cosine'])<1
            assert r['value']==p['value'] and r['incident_mass']==r['final_mass']==r['lepton_mass']
        counts=np.asarray(counts);scale=np.maximum(abs(values),max(float(np.max(abs(values)))*1e-10,1e-18))
        value_error=float(np.max(abs(values-pointvalues*factor)/scale));assert value_error<2e-11
        oldjac=np.asarray(point['transported_jacobian']);assert oldjac.shape==(168,380);jac=oldjac*factor[:,None]
        free_fixture=read(BASE/'default-density-seal-v1/XML-fixture.json');record=read(BASE/'default-density-seal-v1/XML-record.json')
        free_progress=read(BASE/'projection-xml-bridge-v1/progress.json');freejac=np.concatenate([np.asarray(b['jacobian'])for b in sorted(free_progress['AD_blocks'],key=lambda b:b['start'])],axis=1)
        assert freejac.shape==(56,380) and len(record['checks'])==380 and point['manifest']==[e for e in free_fixture['manifest'] if e['disposition']=='regular_local'] and len(free_fixture['unqualified_coordinates'])==48
        row_index={tuple(row):i for i,row in enumerate(free_fixture['rows'])};ix=np.asarray([row_index[tuple(row[1:])]for row in point['rows']])
        ps=np.maximum(abs(np.asarray([e['nominal']for e in point['manifest']])),1e-4)
        transport=float(np.max(abs(jac-freejac[ix]*counts[:,None])*ps/scale[:,None]));assert transport<2e-10
        checks=[]
        for col,(entry,check)in enumerate(zip(point['manifest'],record['checks'])):
            assert entry['key']==check['key'] and len(check['steps'])==2;steps=[]
            for step in check['steps']:
                fd=np.asarray(step['native_fd'])[ix]*counts*factor;error=float(np.max(abs(fd-jac[:,col])*ps[col]/scale));assert error<2e-5,(entry['key'],error)
                steps.append(dict(step=step['step'],native_fd=fd.tolist(),scaled_error=error))
            checks.append(dict(key=entry['key'],steps=steps))
        selected=[]
        for check in point_progress['checks']:
            col=next(i for i,e in enumerate(point['manifest'])if e['key']==check['key']);steps=[]
            for step in check['steps']:
                fd=np.asarray(step['native_fd'])*factor;error=float(np.max(abs(fd-jac[:,col])*ps[col]/scale));assert error<2e-5
                steps.append(dict(step=step['step'],native_fd=fd.tolist(),scaled_error=error))
            assert len(steps)==2;selected.append(dict(key=check['key'],steps=steps))
        source={**point['source_hashes'],**projection['source_hashes'],**{p:sha(ROOT/p)for p in ('scripts/maid_nuclear_projection_profile.py','scripts/qualify_maid_nuclear_projection.py')}}
        verify({str(ROOT/p):h for p,h in source.items()})
        atomic_json(out/'fixture.json',dict(rows=point['rows'],native=[projection['native'][0],*native_rows],manifest=point['manifest'],transported_jacobian=jac.tolist(),source_hashes=source,point_fixture_sha256=sha(ppath),projection_fixture_sha256=sha(projection_path),nuclear_seal_sha256=sha(nuclear_seal_path),free_projection_seal_sha256=sha(free_seal_path)))
        atomic_json(out/'checks.json',dict(inherited=checks,selected_nuclear=selected))
        atomic_json(out/'summary.json',dict(passed=True,profile=PROFILE,points=168,coordinates=380,inherited_two_step_checks=760,selected_nuclear_two_step_checks=10,maximum_map_value_scaled=value_error,maximum_AD_composition_scaled=transport,maximum_native_fd=max(s['scaled_error']for c in checks+selected for s in c['steps']),source_hashes=source,files=files,fresh_native_calls=0,scope='Matched E4 C12/Ar40/Fe56 p/n electron states: sealed native WQ2 XML stencils transported by independently checked native physical-mass Jacobian and static species count. Prior support/status branches retained. Actual nuclear outgoing isolated operators are a separate required proof; no physical-mass/kinematic derivative, finite bin, nuclear fold or full-total claim.'))
    print('Nuclear RS MAID outgoing XML transport passed:168 points,all380 coordinates',flush=True)


if __name__=='__main__':main()
