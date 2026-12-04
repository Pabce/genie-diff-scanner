#!/usr/bin/env python3
"""Cold and warm CPU timing for the qualified finite DIS differential batches."""
import argparse,fcntl,gzip,json,time,statistics
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from genie_diff_scanner.assets.grv98 import load,prepare
from genie_diff_scanner.inventory.native import atomic_json
from validate_dis_general import ROOT,predictor
from direct_native_campaign import sha


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    base=ROOT/'audit/full-port-execution-2026-10-31/dis-general';data=base/'xsec-xml-v3'
    started=time.perf_counter();grid=prepare(load(ROOT/'out/runtime-assets/GRV98lo_patched.LHgrid'));jax.block_until_ready(grid);preparation=time.perf_counter()-started
    profiles=[]
    for label in ('CHARM-GRV','QPM-BY'):
        fixture=json.loads((data/(label+'-summary.json')).read_text());model=fixture['model'];rows=fixture['rows']
        for receipt in (data/'cache').glob('*.json'):
            r=json.loads(receipt.read_text())
            if r['request']['model']==model and r['request']['rows']==rows and r['request']['overrides']==fixture['overrides']:
                raw=json.loads(gzip.decompress(receipt.with_suffix('.json.gz').read_bytes()));break
        else:raise RuntimeError('Missing qualified profile')
        fn=predictor(grid,rows,raw,model);vector,unravel=ravel_pytree(fixture['parameters']);flat=lambda v:fn(unravel(v));direction=jnp.linspace(.01,.02,len(vector));cot=jnp.ones(len(rows))
        calls={'value':(jax.jit(flat),(vector,)), 'jacobian':(jax.jit(jax.jacfwd(flat)),(vector,)),
            'jvp':(jax.jit(lambda v,d:jax.jvp(flat,(v,),(d,))[1]),(vector,direction)),
            'vjp':(jax.jit(lambda v,c:jax.vjp(flat,v)[1](c)[0]),(vector,cot))}
        record=dict(profile=label,points=len(rows),xml_coordinates=len(vector),timings={})
        for name,(call,arguments) in calls.items():
            print('Benchmarking '+label+' '+name,flush=True);start=time.perf_counter();result=call(*arguments);jax.block_until_ready(result);cold=time.perf_counter()-start
            samples=[]
            for _ in range(11):
                start=time.perf_counter();jax.block_until_ready(call(*arguments));samples.append(time.perf_counter()-start)
            record['timings'][name]=dict(cold_seconds=cold,warm_median_seconds=statistics.median(samples),warm_min_seconds=min(samples),warm_samples_seconds=samples)
            atomic_json(out/(label+'-progress.json'),record)
        profiles.append(record)
    paths=[Path(__file__),ROOT/'scripts/validate_dis_general.py',*[ROOT/'src/genie_diff_scanner/models'/p for p in ('dis_general.py','charm_dis.py','inelastic_phase_space.py','dis_structure.py')]]
    atomic_json(out/'summary.json',dict(passed=True,asset_preparation_seconds=preparation,profiles=profiles,jax=jax.__version__,devices=[str(x) for x in jax.devices()],x64=True,
        source_hashes={str(p.relative_to(ROOT)):sha(p) for p in paths},scope='Bounded density batches only; no inclusive total, nuclear fold or end-to-end fit throughput claim'))

if __name__=='__main__':
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        print('DIS benchmark waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main()
