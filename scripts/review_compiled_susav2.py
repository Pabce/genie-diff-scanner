#!/usr/bin/env python3
"""Independent arithmetic/read-only review of compiled SuSAv2 saved replay.

No JAX, native binary or scientific rerun; reconstruct selected operators and
native finite-difference comparisons from canonical sealed records.
"""
from pathlib import Path
import argparse,gzip,hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'audit/full-port-execution-2026-10-31/qel-susav2-general'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--campaign',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--direct-values',type=Path);a=ap.parse_args();campaign=a.campaign.resolve();summary=read(campaign/'summary.json');identity=read(campaign/'identity.json');assert summary['passed'] and summary['profiles']==10
    for p,h in summary['files'].items():assert sha(p)==h,p
    for p,h in identity['sources'].items():assert sha(p)==h,p
    for name in ('seal-v1/seal.json',):
        seal=read(BASE/name);assert seal['passed']
        for p,h in seal['files'].items():assert sha(p)==h,p
    results={};max_products=0.;max_saved=0.
    for name in identity['fixture_names']:
        unit=campaign/name;f=read(unit/'fixture.json');r=json.loads(gzip.decompress((unit/'result.json.gz').read_bytes()));receipt=read(unit/'receipt.json');assert receipt['passed'] and receipt['identity_sha256']==sha(campaign/'identity.json') and receipt['result_sha256']==sha(unit/'result.json.gz') and receipt['fixture_sha256']==sha(unit/'fixture.json')
        assert r['passed'] and r['isolated'] and not r['reference_reads'] and not r['native_modules'] and not r['forbidden_attempts']
        assert r['cwd']==r['home']==receipt['cwd'] and Path(r['cwd']).is_absolute() and not r['cwd'].startswith('/var/')
        assert not any(k.startswith(('GENIE','ROOT','GXML','DYLD','LD_LIBRARY')) for k in receipt['environment'])
        assert np.all(np.asarray(r['raw_gradient_status'])==7) and np.all(np.asarray(r['gradient_status'])<=1) and np.all(np.asarray(r['value_status'])<=1)
        expected=np.asarray(f['jacobian']);actual=np.asarray(r['jacobian']);p=f['spec']['parameters'];keys=sorted(p);assert r['parameter_names']==keys and r['free_parameters']==keys
        scale=np.maximum(np.abs([p[k] for k in keys]),.01);den=max(abs(np.asarray(f['expected'])).max(),1e-300)
        saved=float(np.max(abs(actual-expected)*scale)/den);products=max(float(np.max(abs(np.asarray(r['jvp'])-expected@np.asarray(r['direction'])))/den),float(np.max(abs(np.asarray(r['basis_vjp'])-expected)*scale)/den))
        assert saved<3e-8 and products<3e-8
        assert r['explicit_asset_reads']==[f['spec']['assets'][0]['path']]
        for image in r['loaded_images']:assert not any(s in image for s in ('/genie-dev/','/Cellar/root/','libGFw','libGPh','libLHAPDF','libAPFEL'))
        for path,h in r['production_source_hashes'].items():assert sha(path)==h
        max_products=max(max_products,products);max_saved=max(max_saved,saved);results[name]=(f,r)
    # Reassemble the full saved union to ensure zero entries are actual inactive
    # profile coordinates, rather than silently omitted active dependencies.
    fixture=read(BASE/'xml-points-v1/fixture.json');keys=fixture['keys'];jac=np.zeros((8,len(keys)));values=[]
    for i in range(8):
        f,r=results[f'point-{i}'];values.append(r['values'][0])
        for k,v in zip(r['parameter_names'],r['jacobian'][0]):jac[i,keys.index(k)]=v
    values=np.asarray(values);checks=[]
    for record in sorted((BASE/'xml-points-v1').glob('fd-*.json')):
        d=read(record);key=d['key']
        if key=='EM-Q2-min':continue # Superseded unrelated legacy observer.
        error=np.abs(np.asarray(d['native'])-jac[:,keys.index(key)])*max(abs(fixture['values'][keys.index(key)]),.01)/np.abs(values)
        assert error.max()<3e-6
        checks.append(dict(kind='point',key=key,fraction=d['fraction'],max_scaled=float(error.max())))
    for check in read(BASE/'cut-point-proof-v2/summary.json')['checks']:
        fraction=check['fraction'];pair=[read(BASE/f'cut-point-proof-v2/cut-{fraction:.0e}-{sign}.json') for sign in (-1,1)]
        for sign,raw in zip((-1,1),pair):assert raw[0]['em_q2_min']==.02+sign*check['step']
        fd=np.asarray([(right['value']-left['value'])/(2*check['step']) for left,right in zip(pair[0][1:],pair[1][1:])]);error=abs(fd-jac[:,keys.index('EM-Q2-min')])*.02/abs(values);assert error.max()<3e-6
        checks.append(dict(kind='point',key='EM-Q2-min',fraction=fraction,max_scaled=float(error.max())))
    fixture=read(BASE/'split-integral-xml-v3/fixture.json');keys=fixture['keys'];jac=np.zeros((2,len(keys)));values=[]
    for i in range(2):
        f,r=results[f'bin-{i}'];values.append(r['values'][0])
        for k,v in zip(r['parameter_names'],r['jacobian'][0]):jac[i,keys.index(k)]=v
        coarse=read(BASE/f'split-integral-xml-v3/pure-4-{i}.json')['value'];expected_error=abs(r['values'][0]-coarse)
        assert abs(r['errors'][0][0]-expected_error)<=1e-12*max(abs(r['values'][0]),1e-300)
    values=np.asarray(values)
    for path in sorted((BASE/'split-integral-xml-v3').glob('check-*.json')):
        d=read(path);key=d['key'];index=keys.index(key);fraction=d['fraction'];pair=[read(BASE/f'split-integral-xml-v3/fd-{index:02}-{fraction:.0e}-{sign}.json') for sign in (-1,1)]
        for sign,raw in zip((-1,1),pair):
            if key=='EM-Q2-min':assert raw[0]['em_q2_min']==fixture['values'][index]+sign*d['step']
            for row in raw[1:]:assert row['status']==0 and row['calls']==row['evaluations']<row['cap']
        fd=np.asarray([(right['value']-left['value'])/(2*d['step']) for left,right in zip(pair[0][1:],pair[1][1:])]);error=abs(fd-jac[:,index])*fixture['scales'][index]/abs(values);assert error.max()<3e-5
        checks.append(dict(kind='bin',key=key,fraction=fraction,max_scaled=float(error.max())))
    assert len(checks)==38 and len({c['key'] for c in checks if c['kind']=='point'})==10 and len({c['key'] for c in checks if c['kind']=='bin'})==9
    direct_profiles=0;direct_max=None
    if a.direct_values is not None:
        direct=a.direct_values.resolve();d=read(direct/'summary.json');assert d['passed'] and d['evaluation']=='direct unwrapped batch evaluation' and d['AD_reruns']==0
        for p,h in d['files'].items():assert sha(p)==h
        di=read(direct/'identity.json');assert di['prior_summary_sha256']==sha(campaign/'summary.json')
        for p,h in di['sources'].items():assert sha(p)==h
        for name in d['profiles']:
            unit=direct/name;r=json.loads(gzip.decompress((unit/'result.json.gz').read_bytes()));receipt=read(unit/'receipt.json');f=read(campaign/name/'fixture.json')
            assert receipt['identity_sha256']==sha(direct/'identity.json') and receipt['result_sha256']==sha(unit/'result.json.gz') and receipt['fixture_sha256']==sha(campaign/name/'fixture.json')
            assert r['passed'] and r['evaluation']=='direct unwrapped batch evaluation' and r['isolated'] and not r['reference_reads'] and not r['native_modules'] and not r['forbidden_attempts']
            assert r['home']==r['cwd']==receipt['cwd'] and not r['cwd'].startswith('/var/')
            for p,h in r['production_source_hashes'].items():assert sha(p)==h
            assert r['explicit_asset_reads']==[f['spec']['assets'][0]['path']]
            error=float(np.max(abs(np.asarray(r['values'])-f['expected']))/max(np.max(abs(np.asarray(f['expected']))),1e-300));assert error<3e-10
            assert np.all(np.asarray(r['value_status'])<=1) and np.all(np.asarray(r['raw_gradient_status'])==7)
            for image in r['loaded_images']:assert not any(s in image for s in ('/genie-dev/','/Cellar/root/','libGFw','libGPh','libLHAPDF','libAPFEL'))
        direct_profiles=len(d['profiles']);direct_max=d['max_value_scaled']
    output=a.output.resolve();output.parent.mkdir(parents=True,exist_ok=True)
    report=dict(passed=True,native_or_JAX_reruns=0,profiles=10,direct_unwrapped_profiles=direct_profiles,direct_unwrapped_max_scaled=direct_max,point_coordinates=10,bin_coordinates=9,two_step_native_checks=len(checks),max_saved_jacobian_scaled=max_saved,max_operator_scaled=max_products,checks=checks,scope='Numerical compiled adapter of exact saved named ModelConfig1 profiles only; native qualified domain unchanged',campaign_summary_sha256=sha(campaign/'summary.json'),review_source_sha256=sha(__file__))
    tmp=output.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');tmp.replace(output);print('Independent compiled SuSAv2 arithmetic review passed',flush=True)
if __name__=='__main__':main()
