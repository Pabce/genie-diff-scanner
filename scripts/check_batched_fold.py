#!/usr/bin/env python3
"""Bounded, checkpointed parity and warm timings for current-topology batching."""
import argparse,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from run_all_xml_fit import load_assets
from benchmark_xml_fit import save,digest
from validation_progress import progress
from genie_diff_scanner.observables import c12,inelastic_c12 as fold
from genie_diff_scanner.observables.sparse_c12 import SparseFold
from genie_diff_scanner.observables.batched_c12 import BatchedFold
from genie_diff_scanner.inference.fit_spec import FitSpec

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('preparation','baseline','out'):ap.add_argument('--'+key,type=Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    data,model,assets=load_assets(a.preparation);old=json.loads((a.baseline/'identity.json').read_text())
    bound=FitSpec.from_dict(old['spec']).bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001))
    z=np.asarray(json.loads((a.baseline/'history.json').read_text())[-1]['z'])
    ids=np.linspace(0,len(data)-1,12,dtype=int);points=np.c_[data['E_GeV'],data['E_GeV']-data['omega_GeV'],np.cos(np.deg2rad(data['theta_deg']))][ids]
    identity=dict(baseline=digest(a.baseline/'history.json'),indices=ids.tolist(),sources={str(p):digest(p) for p in Path('src').rglob('*.py')},driver=digest(__file__))
    ip=a.out/'identity.json'
    if ip.exists() and json.loads(ip.read_text())!=identity:raise ValueError('Changed benchmark identity')
    save(ip,identity);jax.config.update('jax_compilation_cache_dir',str(a.out/'jax-cache'))
    records=[];path=a.out/'results.json'
    if path.exists():records=json.loads(path.read_text())
    with progress('Batched fold parity and timing'):
        for component,rule in [('res',(2,20,4,256)),('dis',(2,2,4,256))]:
            f=SparseFold(model,bound,fold.rules(*rule),component=component,join_stride=8)
            shared=f.shared_factory.prepare(z,True)
            def serial():return [f.evaluate(z,p,True,shared=shared) for p in points]
            with ThreadPoolExecutor(max_workers=3) as pool:
                def threaded():return list(pool.map(lambda p:f.evaluate(z,p,True,shared=shared),points))
                ref=serial();rv=np.array([r[0] for r in ref]);rg=np.array([r[1] for r in ref])
                funcs=[('serial',serial),('threads3',threaded)]
                for size in (2,4,8):
                    b=BatchedFold(f,size)
                    funcs.append((f'batch{size}',lambda b=b:b.evaluate_many(z,points,True,shared=shared)))
                for name,fn in funcs:
                    if any(r['component']==component and r['mode']==name for r in records):continue
                    start=time.perf_counter();raw=fn();cold=time.perf_counter()-start
                    if name.startswith('batch'):v,g,_=raw
                    else:v=np.array([r[0] for r in raw]);g=np.array([r[1] for r in raw])
                    sigma=2*np.pi*data['error_random_nb_sr_GeV'][ids]
                    dv=float(np.max(abs(v-rv)/sigma[:,None]));dg=float(np.max(abs(g-rg)/sigma[:,None,None]))
                    elapsed=[]
                    for _ in range(3):
                        start=time.perf_counter();fn();elapsed.append(time.perf_counter()-start)
                    r=dict(component=component,mode=name,cold_seconds=cold,warm_seconds=elapsed,median=float(np.median(elapsed)),value_sigma=dv,gradient_sigma=dg,passed=max(dv,dg)<1e-8)
                    records.append(r);save(path,records);print(r,flush=True)
                    if not r['passed']:raise RuntimeError('Batching parity failed')
if __name__=='__main__':main()
