#!/usr/bin/env python3
"""Recover bookkeeping from an intact atomic isolated result; no numerical run."""
from pathlib import Path
import argparse,json,math,sys
from direct_native_campaign import sha
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1]
read=lambda p:json.loads(Path(p).read_text())
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--directory',type=Path,required=True);ap.add_argument('--mode',choices=['direct','jit','jac','jvp','vjp'],required=True);args=ap.parse_args();out=args.directory.resolve()
    ip=out/(args.mode+'-identity.json');rp=out/(args.mode+'-result.json');receipt=out/(args.mode+'-receipt.json');fixture=out/'inputs.json'
    identity=read(ip);result=read(rp);inputs=read(fixture)
    assert result['passed'] and result['mode']==args.mode and result['python_isolated']
    assert result['worker_sha256']==identity['worker_sha256'] and result['fixture_sha256']==identity['fixture_sha256']==sha(fixture)
    assert not result['native_images'] and not result['native_modules'] and not result['forbidden_attempts']
    assert all(sha(p)==h for p,h in identity['sources'].items())
    assert all(identity['sources'].get(str(ROOT/p))==h for p,h in result['production_source_hashes'].items())
    assert math.isfinite(result['value'])
    if args.mode in ('jac','jvp','vjp'):assert result['energy_derivative'] is not None and math.isfinite(result['energy_derivative'])
    if inputs.get('expected_value') is not None:assert abs(result['value']-inputs['expected_value'])/abs(inputs['expected_value'])<3e-7
    else:assert inputs.get('purpose')=='pure numerical rule refinement'
    worker_candidates=list((ROOT/'scripts').glob('coherent_ar_total_isolated*worker.py'))
    assert any(sha(p)==identity['worker_sha256'] for p in worker_candidates),'Original declared worker bytes are required'
    if receipt.exists():
        old=read(receipt);assert old['passed'] and old['result_sha256']==sha(rp) and old['processing_identity']==sha(ip)
        print('Existing AR operator receipt verified; no recovery or numerical run',flush=True);return
    atomic_json(receipt,dict(passed=True,command=[sys.executable,str(Path(__file__).resolve()),*sys.argv[1:]],seconds=result['seconds'],result_sha256=sha(rp),processing_identity=sha(ip),qualified_total=False,recovered_without_numerical_execution=True,recovery_source_sha256=sha(Path(__file__))))
    print('Recovered intact AR operator result receipt; no numerical execution',flush=True)
if __name__=='__main__':main()
