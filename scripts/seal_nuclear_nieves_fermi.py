#!/usr/bin/env python3
"""Verify saved nuclear-provider values, all selected-cell FDs and isolation.

Standard-library/NumPy bookkeeping only. No native process or JAX execution.
"""
from pathlib import Path
import hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-nieves-fermi'
OUT=BASE/'seal-v1';OUT.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
files={};images={};native_rows=0;native_records=0


def verify(mapping):
    for name,digest in mapping.items():
        if name in files:
            assert files[name]==digest
            continue
        assert sha(name)==digest,(name,digest)
        files[name]=digest


def record(path):
    path=Path(path);files[str(path)]=sha(path)
    return read(path)


def vector(directory):
    global native_rows,native_records
    receipt=record(directory/'receipt.json');request=directory/'request.txt';output=directory/'native.jsonl'
    verify({str(request):receipt['request_sha256'],str(output):receipt['output_sha256']})
    verify(receipt['images']);images.update(receipt['images'])
    meta,*rows=map(json.loads,output.read_text().splitlines())
    requested=[[float(v) for v in line.split()] for line in request.read_text().splitlines()]
    assert len(rows)==len(requested)
    for r,x in zip(rows,requested):assert [r[k] for k in ('a','z','sign','radius','q0','momentum','mass')]==x
    command=receipt['command'];assert command[1:3]==[str(request),str(output)]
    provider,table=command[3:5]
    assert meta['provider']==('genie::LocalFGM' if provider=='LFG' else 'genie::FGMBodekRitchie')
    assert meta['lfg_empty_target']==(provider=='LFG') and meta['table_active']==(provider=='BR')
    assert meta['table_name']==table and meta['provider_config']=='Default'
    for arg in command[5:]:
        key,value=arg.split('=');pdg,species=key[3:].split(':')
        assert meta['table_entries'][pdg][species=='n']==float(value)
    if provider=='BR':
        entries={int(k):v for k,v in meta['table_entries'].items()}
        for r in rows:
            ion=1000000000+10000*r['z']+10*r['a']
            selected=ion if ion in entries else min(sorted(entries),key=lambda p:abs(p//10000%1000-r['z']))
            assert r['selected_table_key']==selected
            assert r['kf_initial']==entries[selected][r['sign']>0]
            assert r['kf_final']==entries[selected][r['sign']<0]
    values=np.asarray([[r[k] for k in ('density','central_density','kf_initial','kf_final','symmetric_kf')]+r['coefficients']+[r[k] for k in ('imaginary','t0','r00')] for r in rows])
    assert np.isfinite(values).all();native_rows+=len(rows);native_records+=1
    return values


pilot=BASE/'pilot-v1';xml=BASE/'xml-v1';standalone=BASE/'standalone-v1'
for folder in (pilot,xml,standalone):
    identity=record(folder/'identity.json');verify(identity['files'])
    if 'external' in identity:
        verify(identity['external']);config=Path('/Users/pbarham/opt/genie-dev/config')
        expected={p for p in identity['external'] if Path(p).suffix=='.xml' and Path(p).is_relative_to(config)}
        assert expected=={str(p) for p in config.rglob('*.xml') if p.is_file()}
    if 'build' in identity:
        verify(identity['build']['sources']);verify({str(ROOT/'out/reference/nuclear_nieves_fermi'):identity['build']['binary_sha256']})
    summary=record(folder/'summary.json');assert summary['passed']
    if 'files' in summary:verify(summary['files'])
pilot_error=0.
for provider in ('LFG','BR'):
    for name in ('Default','SuSA'):
        folder=pilot/f'{provider}-{name}';result=record(folder/'result.json');verify(result['files'])
        values=vector(folder)
        for path in sorted(folder.glob('group-*.npz')):
            array=np.load(path);np.testing.assert_array_equal(array['native'],values[array['indices']])
            error=float(np.max(abs(array['pure']-array['native'])/np.maximum(abs(array['native']),1e-12)))
            group=record(path.with_suffix('.json'));verify({str(path):group['array_sha256']})
            assert error==group['maximum_scaled'] and error<3e-10;pilot_error=max(pilot_error,error)
for path in (pilot/'LFG-Default').glob('group-*.npz'):
    a=np.load(path);b=np.load(pilot/'LFG-SuSA'/path.name)
    np.testing.assert_array_equal(a['pure'],b['pure']);np.testing.assert_array_equal(a['native'],b['native'])
identity=read(xml/'identity.json');checks=0;maximum_fd=0.;xml_value=0.
for name,profile in identity['profiles'].items():
    folder=xml/name;pure=record(folder/'pure.json');values=np.asarray(pure['values']);jac=np.asarray(pure['jacobian'])
    keys=list(profile['parameters']);nominal=np.asarray(list(profile['parameters'].values()));scale=np.maximum(abs(nominal),.01)
    native=vector(folder/'nominal');denominator=np.maximum(abs(native),1e-12)
    error=float(np.max(abs(values-native)/denominator));assert error<identity['value_gate'];xml_value=max(xml_value,error)
    for i,key in enumerate(keys):
        saved=record(folder/f'coordinate-{i:02d}.json');verify(saved['files'])
        assert len(saved['checks'])==2
        for fraction,check in zip(identity['steps'],saved['checks']):
            step=fraction*scale[i];assert check['key']==key and check['step']==step
            minus=vector(folder/f'coordinate-{i:02d}-h{fraction:g}-s-1')
            plus=vector(folder/f'coordinate-{i:02d}-h{fraction:g}-s1')
            fd=(plus-minus)/(2*step);np.testing.assert_array_equal(fd,check['native_fd']);np.testing.assert_array_equal(jac[...,i],check['analytic'])
            error=float(np.max(abs(fd-jac[...,i])*scale[i]/denominator))
            assert error==check['scaled_error'] and error<identity['gradient_gate'];checks+=1;maximum_fd=max(maximum_fd,error)
    assert record(folder/'summary.json')['passed']
isolated=record(standalone/'summary.json');assert isolated['groups']==6 and isolated['states']==36
for folder in sorted(standalone.glob('*-*')):
    if not folder.is_dir():continue
    result=record(folder/'result.json');receipt=record(folder/'receipt.json');verify(receipt['files'])
    assert result['passed'] and receipt['returncode']==0 and result['python_isolated']
    assert not any(result[k] for k in ('native_images','native_modules','forbidden_attempts','reference_repository_reads'))
    verify({str(ROOT/p):h for p,h in result['production_source_hashes'].items()})
for p in (BASE/'build-tests-v1/tests.json',BASE.parent/'review-nieves-fermi/source.json',Path(__file__)):
    files[str(p)]=sha(p)
result=dict(passed=True,scope=identity['scope'],native_records=native_records,native_rows=native_rows,runtime_images=len(images),
    pilot_points=288,maximum_pilot_value=pilot_error,XML_profiles=2,selected_XML_cells_per_profile=6,
    state_coordinates=['radius'],native_two_step_checks=checks,maximum_XML_value=xml_value,maximum_scaled_native_fd=maximum_fd,
    isolated_groups=6,isolated_states=36,isolated_coordinates_per_profile=7,
    qualification='Helper values and selected-cell/radius derivatives only; no cross section, nuclear state average, binding or total promotion',
    no_native_or_JAX_calls=True,files=files)
assert checks==28 and native_records==62 and native_rows==1332
temporary=OUT/'seal.json.tmp';temporary.write_text(json.dumps(result,indent=2)+'\n');temporary.replace(OUT/'seal.json')
print({k:v for k,v in result.items() if k!='files'},flush=True)
