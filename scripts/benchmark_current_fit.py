#!/usr/bin/env python3
"""Checkpointed fresh AD benchmark at a saved physical vector.

--code-root selects an archived implementation for a paired comparison. Every
timed call computes all requested points anew. Source identities, compilation,
warm-up, cached replay and fresh timing remain explicit and separate.
"""
import argparse,hashlib,json,sys,time,platform
from pathlib import Path

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--fit',type=Path,required=True)
ap.add_argument('--preparation',type=Path,required=True)
ap.add_argument('--out',type=Path,required=True)
ap.add_argument('--code-root',type=Path,default=Path(__file__).resolve().parents[1])
ap.add_argument('--workers',type=int,default=3)
ap.add_argument('--repeats',type=int,default=3)
ap.add_argument('--indices',help='Comma-separated diagnostic subset; default all data')
ap.add_argument('--reference',type=Path,help='Independent saved prediction.npz at the identical vector')
ap.add_argument('--native-join',action='store_true',help='Ablation: retain original spline evaluation when supported')
ap.add_argument('--dis-x-rules',type=Path,help='Explicit experimental numerical-rule override, recorded in identity')
a=ap.parse_args()
if not 1<=a.workers<=8 or a.repeats<1:raise ValueError('Invalid worker/repetition count')
sys.path.insert(0,str(a.code_root.resolve()/'src'));sys.path.insert(0,str(a.code_root.resolve()/'scripts'))
from run_all_xml_fit import Evaluator,load_assets,evaluator_options,digest,save,c12,FitSpec,NativeKNOConstraints
from benchmark_round2_full import compare
from validation_progress import progress
import jax
import numpy as np
fit=json.loads((a.fit/'identity.json').read_text());history=json.loads((a.fit/'history.json').read_text());z=np.asarray(history[-1]['z'])
options=evaluator_options(fit)
if a.dis_x_rules:options['dis_x_rules']=json.loads(a.dis_x_rules.read_text())
data,model,assets=load_assets(a.preparation)
for key in ('data','assets','indices'):
    if assets[key]!=fit[key]:raise ValueError('Changed preparation: '+key)
bound=FitSpec.from_dict(fit['spec']).bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001))
guard=NativeKNOConstraints(bound);assert guard.check(z)['passed']
indices=list(range(len(data))) if a.indices is None else [int(i) for i in a.indices.split(',')]
sources={str(p.relative_to(a.code_root)):digest(p) for p in sorted((a.code_root/'src').rglob('*.py'))}
sources['scripts/run_all_xml_fit.py']=digest(a.code_root/'scripts/run_all_xml_fit.py')
identity=dict(fit_identity=digest(a.fit/'identity.json'),history=digest(a.fit/'history.json'),z=z.tolist(),
              sources=sources,driver=digest(__file__),code_root=str(a.code_root.resolve()),
              workers=a.workers,repeats=a.repeats,indices=indices,native_join=a.native_join,
              reference=None if a.reference is None else dict(path=str(a.reference.resolve()),sha256=digest(a.reference)),
              rules=fit['rules'],join_strides=fit['join_strides'],res_w_rules=fit.get('res_w_rules'),
              dis_x_rules=options.get('dis_x_rules'),
              jax=jax.__version__,numpy=np.__version__,platform=platform.platform(),constraints=guard.receipt())
a.out.mkdir(parents=True,exist_ok=True);ip=a.out/'identity.json'
if ip.exists() and json.loads(ip.read_text())!=identity:raise ValueError('Benchmark identity changed')
save(ip,identity)
jax.config.update('jax_compilation_cache_dir',str(Path(fit['compilation_cache']).resolve()))
jax.config.update('jax_persistent_cache_min_compile_time_secs',0)
e=Evaluator(data,model,bound,a.out/'setup',fit['rules'],workers=a.workers,join_strides=fit['join_strides'],**options)
if a.native_join:
    from genie_diff_scanner.observables.shared_c12 import SharedParameters
    from genie_diff_scanner.observables.inelastic_c12 import rules
    e.shared_factory=SharedParameters(bound,rules(normalization=fit['rules']['coarse'][0][3]).normalization,polynomial_join=False)
reference=None
if a.reference:
    with np.load(a.reference) as r:
        assert np.array_equal(r['z'],z) and np.array_equal(r['indices'],indices)
        reference=(r['value'],r['jacobian'])
calls=json.loads((a.out/'calls.json').read_text()) if (a.out/'calls.json').exists() else []
def run(phase,repeat=None):
    directory=a.out/(phase if repeat is None else f'{phase}-{repeat}')
    attempt=0
    while (directory/f'attempt-{attempt}').exists():attempt+=1
    directory=directory/f'attempt-{attempt}';directory.mkdir(parents=True);e.out=directory
    print('START',phase,repeat,flush=True);start=time.perf_counter()
    value,jac=e.evaluate(z,'coarse',True,indices);seconds=time.perf_counter()-start
    timing=json.loads((directory/'evaluation-timings.jsonl').read_text());assert timing['computed_points']==len(indices)
    np.savez(directory/'prediction.npz',z=z,indices=indices,value=value,jacobian=jac)
    parity=compare(reference,(value,jac),data[indices]) if reference is not None else None
    row=dict(phase=phase,repeat=repeat,seconds=seconds,evaluation=timing,parity=parity,
             prediction=str((directory/'prediction.npz').relative_to(a.out)),sha256=digest(directory/'prediction.npz'))
    calls.append(row);save(a.out/'calls.json',calls);print('CHECKPOINT',phase,repeat,seconds,parity,flush=True)
    if parity is not None and not parity['passed']:raise ValueError('Parity failed')
    return value,jac
try:
    with progress('Fresh current-fit benchmark'):
        warm=run('compile');run('warmup')
        if reference is None:reference=warm
        for rep in range(a.repeats):
            existing=[r for r in calls if r['phase']=='timed' and r['repeat']==rep]
            if existing:
                assert len(existing)==1 and digest(a.out/existing[0]['prediction'])==existing[0]['sha256']
                print('REUSE verified timing',rep,flush=True)
            else:run('timed',rep)
    if any(digest(a.code_root/p)!=h for p,h in sources.items()):raise ValueError('Sources changed during benchmark')
    timed=[r for r in calls if r['phase']=='timed'];assert len(timed)==a.repeats
    summary=dict(passed=all(r['parity']['passed'] for r in timed),points=len(indices),columns=len(z),
                 median_seconds=float(np.median([r['seconds'] for r in timed])),calls=timed,
                 scope='Fresh values and all-column derivatives including host work and checkpoint I/O; compilation/warm-up separate')
    save(a.out/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
finally:
    if e.pool:e.pool.shutdown(wait=True,cancel_futures=True)
