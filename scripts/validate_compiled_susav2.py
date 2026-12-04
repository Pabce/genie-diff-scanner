#!/usr/bin/env python3
"""Replay sealed named SuSAv2 point/bin profiles via the common compiled API.

No new native computation. Source/runtime/asset provenance is rehashed, then
one fresh isolated operator process per saved profile runs under the heavy lock.
"""
from dataclasses import asdict
from pathlib import Path
import argparse,fcntl,gzip,hashlib,json,os,subprocess,tempfile,threading,time
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'audit/full-port-execution-2026-10-31/qel-susav2-general'
ASSETS=Path('/Users/pbarham/opt/genie-dev/data/evgen/hadron_tensors/crpa_susav2')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def read_result(p):return json.loads(gzip.decompress(Path(p).read_bytes()))
def save(p,d):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def fixture(case,header,meta,keys,gradient,observable,index):
    target,probe,hit,*coordinates=case['row'];em=probe==11;ar=target==1000180400
    kind=('QE_EM_proton' if hit==2212 else 'QE_EM_neutron') if em else 'QE_Full'
    asset=ASSETS/header['tensor_registry'][kind+'@Pdg=1000060120']['value']
    parameters=case['parameters'];active=sorted(parameters)
    spec=dict(schema_version=1,algorithm='genie::SuSAv2QELPXSec',configuration='SuSAv2',reference_profile='sealed general named SuSAv2 / optional shifter / actual optional Kinematics cut where EM',parameters=parameters,selectors={'Model-Config':1,'FermiMomentumTable':'SuSA'},assets=[dict(path=str(asset.resolve()),sha256=sha(asset),policy='g21_verified_zero_tail' if em else 'strict',kind=kind)],constants=dict(incident_mass=meta['incident_mass'],final_mass=meta['final_mass'],alpha=header['alpha'],fermi_constant=header['gf']),profile=dict(target_pdg=target,probe_pdg=probe,hit_pdg=hit,kf_target_pdg=1000200400 if ar else 1000060120,kf_reference_pdg=1000060120,qvalue_shifter=True,reference_q_value=meta['reference_q_value']))
    return dict(name=f'{"bin" if observable=="guard_q0_q3_bin" else "point"}-{index}',spec=spec,observable=observable,target=target,A=40 if ar else 12,Z=18 if ar else 6,probe=probe,hit=hit,current='EM' if em else 'CC',points=[coordinates],expected=[case.get('pure',case.get('value'))],jacobian=[[gradient[keys.index(k)] for k in active]],measure=dict(coordinates=[] if observable=='guard_q0_q3_bin' else ['Tl','costheta_l'],units='GeV^-2' if observable=='guard_q0_q3_bin' else 'GeV^-3',normalization='per_nucleus',kind='integral' if observable=='guard_q0_q3_bin' else 'density',support_description='finite native guard-q0/q3 rectangle' if observable=='guard_q0_q3_bin' else ''),numerics=dict(order=4,relative_tolerance=3e-6,absolute_tolerance=1e-30))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--only',nargs='*');a=ap.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    stop=threading.Event();state={'unit':'verify saved seal'}
    def pulse():
        while not stop.wait(20):print('Compiled SuSAv2 progress:',state['unit'],'; atomic profile checkpoints/resume active',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        seal_path=BASE/'seal-v1/seal.json';review_path=BASE.parent/'review-qel-susav2-results/result.json';seal=read(seal_path);review=read(review_path);assert seal['passed'] and review['passed']
        verified=seal['files']|review['files']
        for p,h in verified.items():assert sha(p)==h,('Existing evidence/source/runtime drift',p)
        for name in ('cut-point-proof-v2','split-integral-xml-v3'):assert read(BASE/name/'summary.json')['passed']
        save(out/'saved-evidence.json',dict(passed=True,seal_sha256=sha(seal_path),review_sha256=sha(review_path),verified_files=len(verified),native_calls=0,jax_runs=0,point_values=seal['point_values'],point_coordinates=seal['point_XML_coordinates'],bin_coordinates=seal['bin_XML_coordinates'],superseding_cut_point='cut-point-proof-v2',superseding_bin='split-integral-xml-v3'))
        print('Verified',len(verified),'saved provenance files; no native reruns',flush=True)
        point_fixture=read(BASE/'xml-points-v1/fixture.json');native=read(BASE/'point-pilot-v2/optional-native.json');fixtures=[]
        for i,case in enumerate(point_fixture['cases']):
            allcases=read(BASE/'point-pilot-v2/optional.json')['cases'];idx=next(j for j,c in enumerate(allcases) if c['row']==case['row']);meta=native[idx+1]
            gradient=read(BASE/f'xml-points-v1/pure-{i}.json')['gradient']
            fixtures.append(fixture(case,native[0],meta,point_fixture['keys'],gradient,'d2Sigma_dTl_dcostheta',i))
        bin_fixture=read(BASE/'split-integral-xml-v3/fixture.json')
        for i,(case,name) in enumerate(zip(bin_fixture['cases'],('weak','em-cut'))):
            header,meta=read(BASE/f'split-integral-pilot-v1/{name}-native-1e-07.json')
            gradient=read(BASE/f'split-integral-xml-v3/pure-8-{i}.json')['gradient']
            fixtures.append(fixture(case,header,meta,bin_fixture['keys'],gradient,'guard_q0_q3_bin',i))
        worker=ROOT/'scripts/check_compiled_susav2_isolated.py'
        sources={str(p):sha(p) for p in [Path(__file__).resolve(),worker,ROOT/'src/genie_diff_scanner/core/susav2.py',ROOT/'src/genie_diff_scanner/core/compiled.py',ROOT/'tests/test_compiled_susav2.py']}
        for p,h in seal['files'].items():
            if p.startswith(str(ROOT/'src/')):sources[p]=h
        identity=dict(sources=sources,saved_seal=sha(seal_path),saved_review=sha(review_path),fixture_names=[f['name'] for f in fixtures])
        ip=out/'identity.json'
        if ip.exists():assert read(ip)==identity,'New source revision needs a fresh versioned output'
        else:save(ip,identity)
        for f in fixtures:
            if a.only and f['name'] not in a.only:continue
            unit=out/f['name'];unit.mkdir(exist_ok=True);inp=unit/'fixture.json';res=unit/'result.json.gz';receipt=unit/'receipt.json'
            if inp.exists():assert read(inp)==f
            else:save(inp,f)
            if receipt.exists():
                r=read(receipt);assert r['identity_sha256']==sha(ip) and r['fixture_sha256']==sha(inp) and r['result_sha256']==sha(res) and read_result(res)['passed'];print('Resumed verified',f['name'],flush=True);continue
            state['unit']=f['name']+' waiting for compute lock'
            with tempfile.TemporaryDirectory(prefix='compiled-susav2-') as scratch:
                home=Path(scratch).resolve();environment=dict(HOME=str(home),PATH='/usr/bin:/bin',LANG='C.UTF-8',JAX_PLATFORMS='cpu')
                command=[str(ROOT/'.venv/bin/python'),'-I',str(worker),str(inp),str(res)]
                with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX);state['unit']=f['name']+' isolated eager/JIT/full-Jac/JVP/full-basis VJP';began=time.monotonic()
                    with (unit/'stdout.log').open('w') as log:
                        result=subprocess.run(command,cwd=home,env=environment,stdout=log,stderr=subprocess.STDOUT,timeout=900)
                    if result.returncode:raise RuntimeError('Preserved failed operator unit: '+str(unit/'stdout.log'))
                    r=read_result(res);assert r['passed'] and not r['reference_reads'] and not r['forbidden_attempts'] and not r['native_modules']
                    assert r['fixture_sha256']==sha(inp)
                    for p,h in r['production_source_hashes'].items():assert sha(p)==h
                    save(receipt,dict(passed=True,identity_sha256=sha(ip),fixture_sha256=sha(inp),result_sha256=sha(res),command=command,environment=environment,cwd=str(home),seconds=time.monotonic()-began))
                print('Checkpoint',f['name'],'passed in',round(time.monotonic()-began,2),'seconds',flush=True);time.sleep(2)
        completed=[f['name'] for f in fixtures if (out/f['name']/'receipt.json').exists()]
        if len(completed)==len(fixtures):
            results=[read_result(out/f['name']/'result.json.gz') for f in fixtures]
            save(out/'summary.json',dict(passed=True,profiles=len(results),point_profiles=8,bin_profiles=2,operators=['value','fullJac','JVP','full-basis VJP'],native_reruns=0,verified_saved_files=len(verified),max_value_scaled=max(r['value_scaled'] for r in results),max_jacobian_scaled=max(r['jacobian_scaled'] for r in results),max_jvp_scaled=max(r['jvp_scaled'] for r in results),max_vjp_scaled=max(r['vjp_scaled'] for r in results),scope='Exact saved optional-shifter C12/Ar40 electron p/n and signed muon points plus two Ar40 guard bins; numerical adapter replay only; native qualification unchanged',files={str(p):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='summary.json'}))
        print('Compiled SuSAv2 saved profiles completed:',len(completed),'of',len(fixtures),flush=True)
    finally:stop.set()
if __name__=='__main__':main()
