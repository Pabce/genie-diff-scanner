#!/usr/bin/env python3
"""Fresh guarded direct unwrapped batch values for one point and both bins."""
from pathlib import Path
import argparse,fcntl,gzip,hashlib,json,subprocess,tempfile,threading,time
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def result(p):return json.loads(gzip.decompress(Path(p).read_bytes()))
def save(p,d):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--campaign',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();campaign=a.campaign.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);prior=read(campaign/'summary.json');assert prior['passed']
    for p,h in read(campaign/'identity.json')['sources'].items():assert sha(p)==h,p
    worker=ROOT/'scripts/check_compiled_susav2_values_isolated.py';names=('point-0','bin-0','bin-1')
    identity=dict(evaluation='direct unwrapped batch evaluation',prior_summary_sha256=sha(campaign/'summary.json'),sources={str(p):sha(p) for p in (Path(__file__).resolve(),worker)},fixtures={name:sha(campaign/name/'fixture.json') for name in names})
    ip=out/'identity.json'
    if ip.exists():assert read(ip)==identity
    else:save(ip,identity)
    stop=threading.Event();state={'name':'waiting'}
    def pulse():
        while not stop.wait(20):print('Direct unwrapped SuSAv2 value:',state['name'],'; atomic per-profile resume active',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        for name in names:
            state['name']=name+' waiting for compute lock';unit=out/name;unit.mkdir(exist_ok=True);inp=campaign/name/'fixture.json';res=unit/'result.json.gz';receipt=unit/'receipt.json'
            if receipt.exists():
                r=read(receipt);assert r['identity_sha256']==sha(ip) and r['result_sha256']==sha(res) and result(res)['passed'];print('Resumed direct value',name,flush=True);continue
            with tempfile.TemporaryDirectory(prefix='susav2-unwrapped-') as scratch:
                home=Path(scratch).resolve();environment=dict(HOME=str(home),PATH='/usr/bin:/bin',LANG='C.UTF-8',JAX_PLATFORMS='cpu');command=[str(ROOT/'.venv/bin/python'),'-I',str(worker),str(inp),str(res)]
                with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX);state['name']=name+' running direct unwrapped batch';began=time.monotonic()
                    with (unit/'stdout.log').open('w') as log:process=subprocess.run(command,cwd=home,env=environment,stdout=log,stderr=subprocess.STDOUT,timeout=300)
                    if process.returncode:raise RuntimeError('Preserved direct-value failure: '+str(unit/'stdout.log'))
                    r=result(res);assert r['passed'] and r['fixture_sha256']==sha(inp) and not r['reference_reads'] and not r['forbidden_attempts'] and not r['native_modules']
                    for p,h in r['production_source_hashes'].items():assert sha(p)==h
                    save(receipt,dict(passed=True,identity_sha256=sha(ip),result_sha256=sha(res),fixture_sha256=sha(inp),command=command,environment=environment,cwd=str(home),seconds=time.monotonic()-began))
                print('Direct unwrapped value checkpoint',name,round(time.monotonic()-began,2),'seconds',flush=True);time.sleep(2)
        save(out/'summary.json',dict(passed=True,evaluation='direct unwrapped batch evaluation',profiles=list(names),native_calls=0,AD_reruns=0,max_value_scaled=max(result(out/name/'result.json.gz')['value_scaled'] for name in names),files={str(p):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='summary.json'}))
    finally:stop.set()
if __name__=='__main__':main()
