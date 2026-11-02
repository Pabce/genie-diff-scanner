#!/usr/bin/env python3
"""Run one explicit full-coordinate PhotonCOH integral fixture under -I guard."""
import argparse,fcntl,hashlib,json,os,subprocess,sys,threading,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--campaign',type=Path,required=True);ap.add_argument('--order',required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();campaign=a.campaign.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    config=read(campaign/'config.json');sources=read(campaign/'identity.json');assert all(sha(p)==h for p,h in sources.items())
    meta=read(ROOT/'audit/full-port-execution-2026-10-31/photon-coherent/pilot-v1/inputs.json');order=tuple(map(int,a.order.split(',')));label='-'.join(map(str,order));arr=campaign/f'order-{label}.npz';report=read(arr.with_suffix('.json'));assert report['finite'] and sha(arr)==report['sha256'];v=np.load(arr)
    fixture=dict(threshold_map=config.get('threshold_map',False),panels=config.get('panels',[[0.,1.],[0.,1.]]),profile=config['profile'],rule=config['rule'],bounds=config['bounds'],orders=order,vector=v['vector'].tolist(),scales=v['scales'].tolist(),expected=v['value'].tolist(),jacobian=v['jacobian'].tolist(),born_constants=meta['born_constants'],other_constants=meta['other_constants'])
    inp=out/'fixture.json';result=out/'result.json';receipt=out/'receipt.json';worker=ROOT/'scripts/check_photon_coherent_integrals_isolated.py'
    if inp.exists():assert read(inp)==fixture
    else:save(inp,fixture)
    identity={str(p):sha(p) for p in (Path(__file__),worker,inp,arr,arr.with_suffix('.json'),campaign/'identity.json')}
    if receipt.exists():
        r=read(receipt);assert r['identity']==identity and sha(result)==r['result_sha256'] and read(result)['passed'];print('Isolated integral proof verified from checkpoint',flush=True);return
    environment={'HOME':str(Path.home()),'PATH':'/usr/bin:/bin','LANG':'C.UTF-8','JAX_PLATFORMS':'cpu'}
    command=[str(ROOT/'.venv/bin/python'),'-I',str(worker),str(inp),str(result)]
    stop=threading.Event()
    def pulse():
        while not stop.wait(20):print('PhotonCOH isolated integral: waiting/running; fixture checkpoint saved',flush=True)
    thread=threading.Thread(target=pulse,daemon=True);thread.start()
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);started=time.monotonic()
            with (out/'stdout.log').open('w') as log:
                process=subprocess.Popen(command,env=environment,stdout=log,stderr=subprocess.STDOUT)
                while True:
                    try:code=process.wait(timeout=15);break
                    except subprocess.TimeoutExpired:
                        if time.monotonic()-started>300:process.kill();process.wait();raise TimeoutError('Preserved incomplete isolated integral proof')
            if code:raise RuntimeError('Isolated worker failed; inspect '+str(out/'stdout.log'))
            r=read(result);assert r['passed'] and not r['reference_reads'] and not r['native_modules'] and not r['forbidden_attempts']
            for p,h in r['production_source_hashes'].items():assert sha(p)==h
            save(receipt,dict(passed=True,command=command,environment=environment,identity=identity,result_sha256=sha(result),seconds=time.monotonic()-started))
        time.sleep(2)
    finally:stop.set();thread.join()
    assert all(sha(p)==h for p,h in sources.items());print('PhotonCOH isolated integral operators passed',flush=True)
if __name__=='__main__':main()
