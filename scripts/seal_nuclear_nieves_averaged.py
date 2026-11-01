#!/usr/bin/env python3
"""Saved averaged-tensor receipts/FD/isolation audit; stdlib and NumPy only."""
from pathlib import Path
import hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-nieves-averaged'
OUT=BASE/'seal-v1';OUT.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
files={};images={};records=0;row_count=0


def verify(mapping):
    for p,h in mapping.items():
        if p in files:assert files[p]==h
        else:assert sha(p)==h,p;files[p]=h


def record(p):
    p=Path(p);files[str(p)]=sha(p);return read(p)


def vector(folder):
    global records,row_count
    receipt=record(folder/'receipt.json');request=folder/'request.txt';output=folder/'native.jsonl'
    verify({str(request):receipt['request_sha256'],str(output):receipt['output_sha256']});verify(receipt['images']);images.update(receipt['images'])
    meta,*rows=map(json.loads,output.read_text().splitlines());requested=[[float(v) for v in line.split()] for line in request.read_text().splitlines()]
    assert len(rows)==len(requested)==16
    for row,x in zip(rows,requested):assert [row[k] for k in ('a','z','sign','radius','q0','momentum','mass')]+row['neutrino']+row['lepton']==x
    command=receipt['command'];assert command[1:3]==[str(request),str(output)];provider,table,rpa=command[3:6]
    assert meta['provider']==('genie::LocalFGM' if provider=='LFG' else 'genie::FGMBodekRitchie') and meta['provider_config']=='Default'
    assert meta['lfg_empty_target']==(provider=='LFG') and meta['table_active']==(provider=='BR') and meta['table_name']==table
    assert meta['print_debug_data'] and not meta['assume_free'] and meta['rpa']==bool(int(rpa))
    assert meta['registry']['PrintDebugData']['value'] and meta['registry']['RPA']['value']==bool(int(rpa))
    assert meta['registry']['FormFactorsAlg']['value']==dict(name='genie::LwlynSmithFFCC',config='Dipole')
    assert meta['ff_registry']['ElasticFormFactorsModel']['value']==dict(name='genie::BBA07ELFormFactorsModel',config='Default')
    assert meta['ff_registry']['AxialFormFactorModel']['value']==dict(name='genie::DipoleAxialFormFactorModel',config='Default')
    entries={int(k):v for k,v in meta['table_entries'].items()}
    for arg in command[6:]:
        key,value=arg.split('=')
        if key.startswith('KF@'):
            ion,species=key[3:].split(':');assert entries[int(ion)][species=='n']==float(value)
        else:
            found=[meta[group][key]['value'] for group in ('registry','elastic_registry','axial_registry') if key in meta[group]]
            assert found and all(v==float(value) for v in found)
    if provider=='BR':
        for row in rows:
            ion=1000000000+10000*row['z']+10*row['a'];selected=ion if ion in entries else min(sorted(entries),key=lambda p:abs(p//10000%1000-row['z']))
            assert row['selected_table_key']==selected and row['kf_initial']==entries[selected][row['sign']>0] and row['kf_final']==entries[selected][row['sign']<0]
    values=np.asarray([row['value'] for row in rows]);assert np.isfinite(values).all();records+=1;row_count+=len(rows)
    diagnostic=Path(str(output)+'.tensors.txt');files[str(diagnostic)]=sha(diagnostic)
    return meta,rows,values


pilot=BASE/'pilot-v1';xml=BASE/'xml-v1';isolated=BASE/'standalone-v1'
for folder in (pilot,xml,isolated):
    identity=record(folder/'identity.json');verify(identity['files'])
    if 'external' in identity:
        verify(identity['external']);config=Path('/Users/pbarham/opt/genie-dev/config')
        expected={p for p in identity['external'] if Path(p).suffix=='.xml' and Path(p).is_relative_to(config)}
        assert expected=={str(p) for p in config.rglob('*.xml') if p.is_file()}
    if 'build' in identity:
        verify(identity['build']['sources']);binary='nuclear_nieves_averaged' if folder==pilot else 'nuclear_nieves_averaged_xml'
        verify({str(ROOT/'out/reference'/binary):identity['build']['binary_sha256']})
    summary=record(folder/'summary.json');assert summary['passed']
    if 'files' in summary:verify(summary['files'])
maximum_value=0.;maximum_ff=0.
for name in ('LFG-Default-RPA0','LFG-Default-RPA1','BR-Default-RPA1','BR-SuSA-RPA1'):
    folder=pilot/name;result=record(folder/'result.json');verify(result['files']);meta,rows,values=vector(folder)
    for path in sorted(folder.glob('group-*.npz')):
        rec=record(path.with_suffix('.json'));verify({str(path):rec['array_sha256']});a=np.load(path);indices=a['indices']
        np.testing.assert_array_equal(a['native'],values[indices]);ff=np.asarray([rows[i]['form_factors'] for i in indices])
        error=float(np.max(abs(a['pure']-a['native'])/np.maximum(abs(a['native']),1e-12)))
        ef=float(np.max(abs(a['form_factors']-ff)/np.maximum(abs(ff),1e-12)))
        assert error==rec['maximum_scaled'] and ef==rec['maximum_ff_scaled'] and max(error,ef)<3e-10
        maximum_value=max(maximum_value,error);maximum_ff=max(maximum_ff,ef)
identity=read(xml/'identity.json');keys=identity['keys'];scale=np.asarray(identity['scales']);pure_meta=record(xml/'pure.json');verify({str(xml/'pure.npz'):pure_meta['sha256']});a=np.load(xml/'pure.npz');value,jac=a['value'],a['jacobian']
np.testing.assert_array_equal(a['vector'],identity['vector']);np.testing.assert_array_equal(a['scales'],scale)
meta,nominal_rows,nominal=vector(xml/'nominal');denom=np.maximum(abs(nominal),1e-12);error=float(np.max(abs(value-nominal)/denom));assert error<identity['value_gate']
nominal_meta=record(xml/'nominal-comparison.json');verify(nominal_meta['files']);assert error==nominal_meta['maximum_scaled']
maximum_fd=0.;checks=0
for i,key in enumerate(keys):
    done=record(xml/f'coordinate-{i:02d}.json');verify(done['files']);assert len(done['checks'])==2
    for fraction,check in zip(identity['steps'],done['checks']):
        step=fraction*scale[i];assert check['key']==key and check['step']==step;pair=[]
        for sign in (-1,1):
            _,rows,vals=vector(xml/f'coordinate-{i:02d}-h{fraction:g}-s{sign}');pair.append(vals)
            assert all((r['imaginary']>meta['native_small'])==(n['imaginary']>meta['native_small']) for r,n in zip(rows,nominal_rows))
        fd=(pair[1]-pair[0])/(2*step);np.testing.assert_array_equal(fd,check['native_fd']);np.testing.assert_array_equal(jac[:,i],check['analytic'])
        err=float(np.max(abs(fd-jac[:,i])*scale[i]/denom));assert err==check['scaled_error'] and err<identity['gradient_gate'];maximum_fd=max(maximum_fd,err);checks+=1
fixture=record(isolated/'inputs.json');np.testing.assert_array_equal(fixture['jacobian'],jac);np.testing.assert_array_equal(fixture['native'],nominal)
for group in range(4):
    folder=isolated/f'group-{group}';result=record(folder/'result.json');receipt=record(folder/'receipt.json');verify(receipt['files'])
    assert result['passed'] and receipt['returncode']==0 and result['python_isolated'] and result['explicit_input_sha256']==sha(isolated/'inputs.json')
    assert not any(result[k] for k in ('native_images','native_modules','forbidden_attempts','reference_repository_reads'));verify({str(ROOT/p):h for p,h in result['production_source_hashes'].items()})
    ids=np.arange(4*group,4*(group+1));direction=np.linspace(-.2,.2,len(keys))*scale;cotangent=np.linspace(.7,1.3,4)
    values=record(folder/'values.json');tangent=np.asarray(record(folder/'jvp.json'));adjoint=np.asarray(record(folder/'vjp.json'))
    for mode in ('eager','compiled'):assert np.max(abs(np.asarray(values[mode])-nominal[ids])/denom[ids])<3e-10
    assert np.max(abs(tangent-jac[ids]@direction)/denom[ids])<2e-9
    assert np.max(abs(adjoint-cotangent@jac[ids])*scale)/np.sum(denom[ids])<2e-9
    assert abs(tangent@cotangent-direction@adjoint)/np.sum(denom[ids])<2e-9
for p in (BASE/'build-tests-v1/summary.json',BASE.parent/'review-nuclear-nieves-averaged/source.json',BASE.parent/'review-nuclear-nieves-averaged/xml-observer-source.json',Path(__file__)):
    files[str(p)]=sha(p)
result=dict(passed=True,scope=identity['scope'],native_records=records,native_rows=row_count,runtime_images=len(images),pilot_points=64,maximum_pilot_value=maximum_value,maximum_pilot_FF=maximum_ff,XML_points=16,FF_XML=40,selected_table_XML=4,state_coordinates=['radius'],two_step_checks=checks,maximum_XML_value=error,maximum_native_fd=maximum_fd,isolated_groups=4,isolated_coordinates=45,qualification='Defined bound-nucleus averaged tensor dependency only; no physical cross section, free/OnShell branch, nuclear state average or total',no_native_or_JAX_calls=True,files=files)
assert checks==90 and records==185 and row_count==2960
tmp=OUT/'seal.json.tmp';tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(OUT/'seal.json');print({k:v for k,v in result.items() if k!='files'},flush=True)
