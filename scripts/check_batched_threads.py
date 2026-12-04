#!/usr/bin/env python3
"""Checkpointed 3-worker scalar/batched direct-fold parity and warm timings."""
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
    ap.add_argument('--start',type=int,default=200);ap.add_argument('--count',type=int,default=24)
    ap.add_argument('--repeats',type=int,default=7)
    ap.add_argument('--warm-gate',action='store_true',help='After compilation wait for OUT/go-warm to coordinate an uncontended timing window')
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if min(a.count,a.repeats)<1 or a.start<0:raise ValueError('Positive count/repeats and nonnegative start required')
    data,model,assets=load_assets(a.preparation);old=json.loads((a.baseline/'identity.json').read_text())
    if a.start+a.count>len(data):raise ValueError('Point range exceeds data')
    bound=FitSpec.from_dict(old['spec']).bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001))
    z=np.asarray(json.loads((a.baseline/'history.json').read_text())[-1]['z'])
    ids=np.arange(a.start,a.start+a.count);points=np.c_[data['E_GeV'],data['E_GeV']-data['omega_GeV'],np.cos(np.deg2rad(data['theta_deg']))][ids]
    sigma=2*np.pi*data['error_random_nb_sr_GeV'][ids]
    sources=['observables/sparse_c12.py','observables/batched_c12.py','observables/angular_c12.py','observables/shared_c12.py','models/res_em.py','models/dis_em.py','models/dis_join.py','models/nuclear_c12.py','assets/grv98.py']
    identity=dict(baseline=digest(a.baseline/'history.json'),indices=ids.tolist(),z=z.tolist(),workers=3,columns=len(z),repeats=a.repeats,rules={'res':[2,20,4,256],'dis':[2,2,4,256]},join_stride=8,pdf_mode='native',sources={str(p):digest(p) for p in [Path('src/genie_diff_scanner')/s for s in sources]},driver=digest(__file__),assets=assets['assets'])
    ip=a.out/'identity.json'
    if ip.exists() and json.loads(ip.read_text())!=identity:raise ValueError('Changed benchmark identity')
    save(ip,identity);jax.config.update('jax_compilation_cache_dir',str(a.out/'jax-cache'))
    path=a.out/'results.json';records=json.loads(path.read_text()) if path.exists() else []
    modes=[]
    with ThreadPoolExecutor(max_workers=3) as pool,progress('Three-worker scalar/batch compilation and coordinated warm timing'):
        for component,rule in identity['rules'].items():
            f=SparseFold(model,bound,fold.rules(*rule),component=component,join_stride=8,pdf_mode='native')
            shared=f.shared_factory.prepare(z,True)
            def scalar(f=f,shared=shared):
                rows=list(pool.map(lambda p:f.evaluate(z,p,True,shared=shared),points))
                return np.array([r[0] for r in rows]),np.array([r[1] for r in rows]),[r[2] for r in rows]
            funcs=[('scalar',scalar)]
            for size in (2,4,8):
                b=BatchedFold(f,size);groups=[points[i:i+size] for i in range(0,len(points),size)]
                def batched(b=b,groups=groups,shared=shared):
                    rows=list(pool.map(lambda pts:b.evaluate_many(z,pts,True,shared=shared),groups))
                    return np.concatenate([r[0] for r in rows]),np.concatenate([r[1] for r in rows]),sum([r[2] for r in rows],[])
                funcs.append((f'batch{size}',batched))
            reference=None
            for name,fn in funcs:
                start=time.perf_counter();v,g,counts=fn();seconds=time.perf_counter()-start
                if reference is None:reference=(v,g,counts)
                rv,rg,rc=reference;dv=float(np.max(abs(v-rv)/sigma[:,None]));dg=float(np.max(abs(g-rg)/sigma[:,None,None]))
                np.testing.assert_allclose(v,rv,rtol=2e-11,atol=1e-9);np.testing.assert_allclose(g,rg,rtol=2e-9,atol=2e-8)
                if counts!=rc:raise RuntimeError('Batch active-node counts changed')
                np.savez(a.out/f'{component}-{name}.npz',z=z,points=points,value=v,jacobian=g)
                row=dict(component=component,mode=name,cold_seconds=seconds,value_sigma=dv,gradient_sigma=dg,active_nodes=sum(sum(c) for c in counts),passed=max(dv,dg)<1e-8)
                save(a.out/f'{component}-{name}-compile.json',row);print('COMPILED',row,flush=True)
                if not row['passed']:raise RuntimeError('Batch parity failed')
                modes.append((component,name,fn,row))
        save(a.out/'ready.json',dict(status='compiled',modes=len(modes),waiting_for_gate=a.warm_gate))
        if a.warm_gate:
            print('READY: all modes compiled; waiting for go-warm file',flush=True)
            while not (a.out/'go-warm').exists():time.sleep(.2)
        # Interleave modes each round to reduce systematic temperature/drift bias.
        measured={(c,n):[] for c,n,_,_ in modes}
        for rep in range(a.repeats):
            for component,name,fn,_ in modes[rep%len(modes):]+modes[:rep%len(modes)]:
                start=time.perf_counter();fn();measured[(component,name)].append(time.perf_counter()-start)
            save(a.out/'warm-checkpoint.json',dict(completed_rounds=rep+1,times={c+'-'+n:v for (c,n),v in measured.items()}));print('WARM ROUND',rep+1,'/',a.repeats,flush=True)
        records=[dict(row,warm_seconds=measured[(component,name)],median_seconds=float(np.median(measured[(component,name)]))) for component,name,_,row in modes]
        save(path,records)
    summary=dict(points=ids.tolist(),workers=3,columns=len(z),passed=all(r['passed'] for r in records),scope='Same 24 contiguous points and three workers; includes topology/host overhead, excludes equally shared preparation; warm timings after explicit coordination gate.')
    for component in identity['rules']:
        rows=[r for r in records if r['component']==component];base=next(r['median_seconds'] for r in rows if r['mode']=='scalar')
        summary[component]={r['mode']:dict(seconds=r['median_seconds'],speedup=base/r['median_seconds']) for r in rows}
    save(a.out/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
