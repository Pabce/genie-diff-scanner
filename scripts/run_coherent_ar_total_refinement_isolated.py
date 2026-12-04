#!/usr/bin/env python3
"""One receipt-checked, time-capped native-free composite AR total execution."""
from pathlib import Path
import argparse,json,os,signal,subprocess,sys,time
from direct_native_campaign import sha
from validate_coherent_ar_dependencies import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/coherent-ar'
read=lambda p:json.loads(Path(p).read_text())
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--mode',required=True,choices=['direct','jit','jac','jvp','vjp']);ap.add_argument('--timeout',type=int,default=180);ap.add_argument('--fixture',type=Path)
    args=ap.parse_args();assert 10<=args.timeout<=240;out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if args.fixture:fixture=read(args.fixture)
    else:
        seed=BASE/'projection-pilot-v1/0-order32-native.json';header,meta=read(seed);expected=BASE/'full-total-continuation-v1/panel-value-e6-q12/e6-q12-p32-summary.json'
        fixture=dict(header=header,metadata=meta,energy=1.,energy_orders=[6]*9,transfer_order=12,polar_order=32,transfer_scale=.02,expected_value=read(expected)['value'],evidence={str(p):sha(p) for p in (seed,expected)})
    fp=out/'inputs.json'
    if fp.exists():assert read(fp)==fixture
    else:atomic_json(fp,fixture)
    worker=ROOT/'scripts/coherent_ar_total_isolated_refinement_worker.py'
    closure=list((ROOT/'src/genie_diff_scanner/models').glob('coherent_ar*.py'))
    closure += [ROOT/'src/genie_diff_scanner'/p for p in ('__init__.py','models/__init__.py','core/__init__.py','core/contracts.py','core/compiled.py','core/composition.py','numerics/__init__.py','numerics/moving_boundary.py')]
    sources={str(p):sha(p) for p in closure if p.exists()}
    environment={'HOME':os.environ['HOME'],'PATH':'/usr/bin:/bin','LANG':'C.UTF-8','JAX_PLATFORMS':'cpu'}
    identity=dict(sources=sources,worker_sha256=sha(worker),controller_sha256=sha(Path(__file__)),fixture_sha256=sha(fp),mode=args.mode,timeout=args.timeout,environment=environment)
    ip=out/(args.mode+'-identity.json');receipt=out/(args.mode+'-receipt.json');result=out/(args.mode+'-result.json')
    if ip.exists():assert read(ip)==identity
    else:atomic_json(ip,identity)
    if receipt.exists():
        r=read(receipt);assert r['passed'] and sha(result)==r['result_sha256'];print('Resuming verified isolated AR total',args.mode,flush=True);return
    command=[sys.executable,'-I',str(worker),str(fp),str(result),args.mode]
    with Slot(),(out/(args.mode+'-stdout.log')).open('a') as stream:
        start=time.monotonic()
        child=subprocess.Popen(command,env=environment,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while True:
                try:code=child.wait(timeout=max(.1,min(20,args.timeout-(time.monotonic()-start))));break
                except subprocess.TimeoutExpired:
                    elapsed=time.monotonic()-start;print('Isolated AR total',args.mode,'active',round(elapsed),'s; partial log preserved',flush=True)
                    if elapsed>args.timeout:raise TimeoutError('Isolated AR total exceeded explicit cap')
        except BaseException:
            os.killpg(child.pid,signal.SIGKILL);child.wait();atomic_json(out/(args.mode+'-failure.json'),dict(command=command,seconds=time.monotonic()-start,returncode=child.returncode,timeout=args.timeout));raise
    assert code==0,(code,str(out/(args.mode+'-stdout.log')))
    report=read(result)
    assert report['passed'] and all(sha(p)==h for p,h in sources.items())
    assert all(sources.get(str(ROOT/p))==h for p,h in report['production_source_hashes'].items())
    atomic_json(receipt,dict(passed=True,command=command,seconds=time.monotonic()-start,result_sha256=sha(result),processing_identity=sha(ip),qualified_total=False))
    print('Isolated AR total complete',args.mode,read(result)['seconds'],flush=True)
if __name__=='__main__':main()
