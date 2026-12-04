#!/usr/bin/env python3
"""Five isolated pure operator modes/species with identity-bound resume."""
from pathlib import Path
import argparse,gzip,os,subprocess,tempfile,time
from susav2_default_domain_common import ROOT,BASE,read,sha,verify,slot
from genie_diff_scanner.inventory.native import atomic_json

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,default=BASE/'isolated-v1');args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    pilot=BASE/'pilot-v1';assert read(pilot/'summary.json')['passed'];pi=read(pilot/'processing-identity.json');verify(pi['sources'])
    worker=ROOT/'scripts/check_susav2_default_domain_isolated.py';sources=pi['sources']|{str(p):sha(p) for p in (Path(__file__).resolve(),worker)}
    refs=[pilot/f'{n}-{s}.json' for n in ('proton','neutron') for s in ('inputs','pure-8','comparison')]
    identity=dict(sources=sources,input_files={str(p):sha(p) for p in refs},modes=['direct','jit','jacobian','jvp','vjp'],timeout_seconds=180,operator_gate=3e-8)
    ip=out/'processing-identity.json'
    if ip.exists():assert read(ip)==identity
    atomic_json(ip,identity);reports=[]
    for name in ('proton','neutron'):
        fixture=read(pilot/(name+'-inputs.json'))|{'expected':read(pilot/(name+'-pure-8.json'))}
        sourcefixture=out/(name+'-fixture.json');atomic_json(sourcefixture,fixture)
        for mode in identity['modes']:
            label=name+'-'+mode;receipt=out/(label+'-receipt.json');result=out/(label+'.json.gz')
            if receipt.exists():
                record=read(receipt);assert record['passed'] and record['source_fixture_sha256']==sha(sourcefixture) and record['output_sha256']==sha(result)
                verify(record['sources']);reports.append(record);print('Verified isolated default-domain resume',label,flush=True);continue
            with tempfile.TemporaryDirectory(prefix='susav2-default-isolated-') as directory:
                home=Path(directory).resolve();isolated_fixture=home/'fixture.json';isolated_fixture.write_bytes(sourcefixture.read_bytes());isolated_output=home/'result.json.gz'
                env={'PATH':'/usr/bin:/bin','HOME':str(home),'TMPDIR':str(home),'JAX_ENABLE_X64':'true','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1','PYTHONHASHSEED':'0'}
                command=[str(ROOT/'.venv/bin/python'),'-I',str(worker),str(isolated_fixture),str(isolated_output),mode];started=time.monotonic()
                stdout=out/(label+'.stdout.log');stderr=out/(label+'.stderr.log')
                try:
                    with slot(label),stdout.open('w') as so,stderr.open('w') as se:
                        child=subprocess.Popen(command,cwd=home,env=env,stdout=so,stderr=se)
                        try:code=child.wait(timeout=identity['timeout_seconds'])
                        except subprocess.TimeoutExpired:child.kill();child.wait();raise TimeoutError('Isolated operator exceeded fixed 180s budget')
                    if code:raise RuntimeError('Isolated operator exit '+str(code))
                    result.write_bytes(isolated_output.read_bytes());raw=__import__('json').loads(gzip.decompress(result.read_bytes()));assert raw['passed'];verify(raw['production_source_hashes'])
                    record=dict(passed=True,name=name,mode=mode,sources=sources,source_fixture_sha256=sha(sourcefixture),output_sha256=sha(result),stdout_sha256=sha(stdout),stderr_sha256=sha(stderr),seconds=time.monotonic()-started,scaled_error=raw['scaled_error'],command=command,env=env)
                    atomic_json(receipt,record);reports.append(record);print('Isolated default-domain checkpoint',label,record['seconds'],record['scaled_error'],flush=True)
                except Exception as exc:
                    atomic_json(out/(label+'-failure.json'),dict(passed=False,sources=sources,source_fixture_sha256=sha(sourcefixture),exception=type(exc).__name__,message=str(exc),stdout_sha256=sha(stdout) if stdout.exists() else None,stderr_sha256=sha(stderr) if stderr.exists() else None));raise
    verify(sources);verify(identity['input_files']);atomic_json(out/'summary.json',dict(passed=True,profiles=2,modes=len(reports),maximum_scaled_error=max(r['scaled_error'] for r in reports),scope='Original declared EM p/n assets only; raw full/default-domain direct,JIT,full-Jacobian,JVP,VJP availability; native qualification remains separate.'))

if __name__=='__main__':main()
