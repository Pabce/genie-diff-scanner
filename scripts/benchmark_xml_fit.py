#!/usr/bin/env python3
"""Checkpointed expanded XML fit on the unchanged four-spectrum benchmark.

Reuse only proven-identical preparation and hash-verified native-kernel nodes.
The fit specification controls selection/scaling; physics remains in the library.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import time
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.observables import c12
from genie_diff_scanner.inference.fit_spec import FitSpec
from genie_diff_scanner.inference.preparation import PreparedFit,strategy
from benchmark_sealock_fit import assemble_files,save as write_json
from genie_diff_scanner.inference.projected_descent import scaled_bounds,projected_step,projected_gradient,feasible_difference
from validation_progress import progress
from fit_quality import report as quality_report

ROOT=Path(__file__).resolve().parents[1]


def save(path,data):
    def clean(value):
        if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [clean(v) for v in value]
        if isinstance(value,float) and not np.isfinite(value):return None
        return value
    write_json(path,clean(data))


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def preparation_proof(seed,reference):
    """Allow only the audited evaluation-only change to the prepared module."""
    name='src/genie_diff_scanner/observables/prepared_c12.py'
    old=subprocess.check_output(['git','show',reference+':'+name],cwd=ROOT,text=True)
    if hashlib.sha256(old.encode()).hexdigest()!=seed['source'][name]:
        raise ValueError('Historical preparation source does not match saved receipt')
    def preparation_tree(text):
        return [ast.dump(n,include_attributes=False) for n in ast.parse(text).body
                if not isinstance(n,ast.FunctionDef) or n.name not in ('values','_values_from_parameters')]
    if preparation_tree(old)!=preparation_tree((ROOT/name).read_text()):
        raise ValueError('Preparation code changed; regenerate the quadrature')
    for path,sha in seed['source'].items():
        if path!=name and digest(ROOT/path)!=sha:raise ValueError('Preparation dependency changed: '+path)
    return dict(reference_commit=reference,recorded_source_sha256=seed['source'][name],
                current_source_sha256=digest(ROOT/name),
                comparison='All module AST nodes identical except values and _values_from_parameters; all prior dependency files byte-identical')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=Path,required=True,help='Existing eight-control prepared run')
    ap.add_argument('--spec',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--steps',type=int,default=50)
    ap.add_argument('--reference-commit',default='a4c880f')
    ap.add_argument('--resume-from',type=Path,help='Migrate a verified physics checkpoint after a driver-only repair')
    args=ap.parse_args()
    if args.steps<1:ap.error('Positive step budget required')
    out=args.out.resolve();seed_dir=args.seed.resolve()
    seed=json.loads((seed_dir/'identity.json').read_text())
    seed_summary=json.loads((seed_dir/'summary.json').read_text())
    spec_data=json.loads(args.spec.read_text());spec=FitSpec.from_dict(spec_data);bound=spec.bind()
    lower,upper=scaled_bounds(bound)
    if any(c.prior_sigma is not None for c in spec.free):raise ValueError('This comparison benchmark uses no priors')
    if seed['parameters']!=json.loads(json.dumps(jax.tree.map(float,bound.fixed))):raise ValueError('Preparation parameter vector mismatch')
    if seed['jax']!=jax.__version__ or seed['join_mode']!='scanner_cached':raise ValueError('Seed runtime/join contract mismatch')
    data_path=Path(seed['data']['path'])
    if digest(data_path)!=seed['data']['sha256']:raise ValueError('Dataset changed')
    for path,sha in seed['assets'].items():
        if digest(path)!=sha:raise ValueError('Asset changed: '+path)
    data=np.genfromtxt(data_path,delimiter=',',names=True)
    if len(data)!=250 or not np.all(data['error_random_nb_sr_GeV']>0):raise ValueError('Invalid unchanged benchmark')
    points=np.stack([data['E_GeV'],data['E_GeV']-data['omega_GeV'],np.cos(np.deg2rad(data['theta_deg']))],axis=1)
    report=strategy(bound,points)
    if report['strategy']!='exact_res_and_spline':raise ValueError('Selected fit requires general preparation; this runner consumes certified exact quadrature')
    proof=preparation_proof(seed,args.reference_commit)
    identity=dict(schema=1,data=seed['data'],assets=seed['assets'],spec=spec_data,orders=seed['orders'],
                  parameters=seed['parameters'],join_mode=seed['join_mode'],jax=jax.__version__,
                  source={str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/'src').rglob('*.py'))},
                  driver=digest(__file__),assembler=digest(ROOT/'scripts/benchmark_sealock_fit.py'),
                  seed_identity_sha256=digest(seed_dir/'identity.json'),preparation_proof=proof,
                  objective='mean squared residual / released random errors; no priors; point prediction / (2*pi)',
                  platform=platform.platform(),devices=[str(d) for d in jax.devices()])
    if args.resume_from:
        previous=json.loads((args.resume_from/'identity.json').read_text())
        for key in ('data','assets','spec','orders','parameters','join_mode','jax','seed_identity_sha256'):
            if previous[key]!=identity[key]:raise ValueError('Checkpoint migration mismatch: '+key)
        for path,sha in previous['source'].items():
            if identity['source'].get(path)!=sha:raise ValueError('Physics source changed across migration: '+path)
        identity['resume']=dict(path=str(args.resume_from.resolve()),history_sha256=digest(args.resume_from/'history.json'),
                               identity_sha256=digest(args.resume_from/'identity.json'),
                               contract='same physics/data/spec; driver repaired for projected steps and feasible FD')
    out.mkdir(parents=True,exist_ok=True)
    ip=out/'identity.json'
    if ip.exists() and json.loads(ip.read_text())!=identity:raise ValueError('Resume identity mismatch')
    if not ip.exists() and any(out.iterdir()):raise ValueError('Use a fresh output directory')
    save(ip,identity);save(out/'execution-plan.json',report)
    if args.resume_from and not (out/'history.json').exists():
        for name in ('history.json','periodic-refinement.json'):
            save(out/name,json.loads((args.resume_from/name).read_text()))
    jax.config.update('jax_compilation_cache_dir',str(out/'jax-cache'))
    tensor_dir=next(Path(p).parent for p in seed['assets'] if p.endswith('MEC_EM.dat'))
    pdf=next(p for p in seed['assets'] if p.endswith('.LHgrid'))
    model,_=c12.load(tensor_dir,pdf,qe_asset_policy='g21_verified_zero_tail')
    plans=[];checkpoint_receipts=[];start=time.perf_counter()
    with progress('Verify saved quadrature and stream exact prefix sums'):
        for level in range(2):
            paths=[seed_dir/f'level-{level}'/f'point-{i:03d}.npz' for i in range(len(data))]
            for i,path in enumerate(paths):
                rec=json.loads(path.with_suffix('.json').read_text())
                if digest(path)!=rec['sha256']:raise ValueError('Corrupt quadrature checkpoint: '+str(path))
                checkpoint_receipts.append(dict(path=str(path),sha256=rec['sha256']))
                if i%50==0:print(f'Verified level {level}, {i+1}/{len(data)} point checkpoints',flush=True)
            plans.append(assemble_files(paths,bound.fixed))
            print(f'Assembled level {level}; cumulative {time.perf_counter()-start:.1f}s',flush=True)
    save(out/'reused-checkpoints.json',checkpoint_receipts)
    assembly_seconds=time.perf_counter()-start
    plan_bytes=[sum(x.nbytes for x in jax.tree.leaves(p) if hasattr(x,'nbytes')) for p in plans]
    save(out/'preparation.json',dict(reused_original_preparation_seconds=seed_summary['preparation_seconds'],assembly_seconds=assembly_seconds,plan_bytes=plan_bytes))
    points=jnp.asarray(points);observed=jnp.asarray(data['xsec_nb_sr_GeV']);errors=jnp.asarray(data['error_random_nb_sr_GeV'])
    def components(plan,model,z):
        # Plan arrays are dynamic JIT arguments, never multi-GB closed constants.
        fit=PreparedFit(bound,model,points,(),(plan,plan),plan.tensor,report,'scanner_cached')
        return fit.components(z)
    def loss(plan,model,z):
        return jnp.mean(((components(plan,model,z).sum(axis=1)/(2*jnp.pi)-observed)/errors)**2)
    evaluate=jax.jit(components);jacobian=jax.jit(jax.jacfwd(components,argnums=2))
    lf=jax.jit(loss);vg=jax.jit(jax.value_and_grad(loss,argnums=2))
    z0=jnp.zeros(len(spec.free));compilation={}
    with progress('Compile expanded prediction and scalar loss/gradient'):
        for level,plan in enumerate(plans):
            for name,fn in [('values',evaluate),('jacobian',jacobian),('loss',lf),('loss_gradient',vg)]:
                t=time.perf_counter();fn.lower(plan,model,z0).compile()
                compilation[f'{level}:{name}']=time.perf_counter()-t
                save(out/'compilation.json',compilation)
    def compare(z):
        va,vb=[evaluate(p,model,z) for p in plans];ja,jb=[jacobian(p,model,z) for p in plans]
        dv=np.asarray(abs(va-vb)/(2*jnp.pi*errors[:,None]));dg=np.asarray(abs(ja-jb)/(2*jnp.pi*errors[:,None,None]))
        return dict(z=np.asarray(z).tolist(),max_component_error_sigma=float(dv.max()),max_scaled_jacobian_error_sigma=float(dg.max()),
                    worst_gradient_point=int(np.unravel_index(dg.argmax(),dg.shape)[0]),
                    passed=bool(np.isfinite(dv).all() and np.isfinite(dg).all() and dv.max()<.02 and dg.max()<.02))
    comparisons=[]
    for z in (z0,z0+jnp.linspace(-.1,.1,len(z0)),z0-jnp.linspace(-.1,.1,len(z0))):
        item=compare(z);comparisons.append(item);save(out/'refinement.json',comparisons)
        print('Initial refinement:',item,flush=True)
    if not all(c['passed'] for c in comparisons):raise RuntimeError('Expanded gradients failed quadrature refinement')
    plan=plans[1]
    nominal=np.asarray(evaluate(plan,model,z0))/(2*np.pi)
    with np.load(seed_dir/'predictions.npz') as prior:
        np.testing.assert_allclose(nominal,prior['initial'],rtol=2e-12,atol=1e-8)
    def finite_difference(z,label):
        gradient=np.asarray(vg(plan,model,z)[1]);fds=[];stencils=[]
        for h in (1e-4,1e-5):
            rows=[feasible_difference(lambda x:lf(plan,model,jnp.asarray(x)),z,i,h) for i in range(len(z))]
            fds.append([x[0] for x in rows]);stencils.append([x[1] for x in rows])
        passed=bool(np.allclose(gradient,fds[-1],rtol=2e-3,atol=2e-4))
        item=dict(label=label,steps=[1e-4,1e-5],gradient=gradient.tolist(),finite_differences=fds,stencils=stencils,
                  max_absolute_error=float(np.max(abs(gradient-np.asarray(fds[-1])))),passed=passed)
        save(out/f'finite-difference-{label}.json',item)
        if not passed:raise RuntimeError('Finite-difference failure: '+label)
    finite_difference(z0,'initial')
    path=out/'history.json';history=json.loads(path.read_text()) if path.exists() else []
    z=jnp.asarray(history[-1]['z']) if history else z0
    if not compare(z)['passed']:raise RuntimeError('Resume point fails refinement')
    value,g=vg(plan,model,z);jax.block_until_ready((value,g))
    if history and not np.isclose(value,history[-1]['chi2_per_point'],rtol=1e-12,atol=1e-12):
        raise RuntimeError('Saved checkpoint loss changed')
    timings=[]
    for _ in range(10):
        t=time.perf_counter();jax.block_until_ready(vg(plan,model,z));timings.append(time.perf_counter()-t)
    def record(step,value,g,seconds,alpha,trials):
        history.append(dict(step=step,chi2_per_point=float(value),z=z.tolist(),theta=bound.physical(z).tolist(),
                            gradient=g.tolist(),gradient_norm=float(jnp.linalg.norm(g)),
                            projected_gradient_norm=float(np.linalg.norm(projected_gradient(z,g,lower,upper))),
                            seconds=seconds,alpha=alpha,line_search_trials=trials))
        save(path,history)
        print(f'Step {step}: chi2/N={float(value):.8f}, |g|={float(jnp.linalg.norm(g)):.5g}, alpha={alpha:.5g}',flush=True)
    if not history:record(0,value,g,0.,0.,0)
    periodic_path=out/'periodic-refinement.json'
    periodic=json.loads(periodic_path.read_text()) if periodic_path.exists() else []
    start=time.perf_counter();reason='step_budget'
    for step in range(history[-1]['step']+1,args.steps+1):
        t=time.perf_counter();alpha=.1
        for trial in range(30):
            candidate=jnp.asarray(projected_step(z,g,alpha,lower,upper));candidate_value=lf(plan,model,candidate)
            slope=float(g@(candidate-z))
            if slope<0 and np.isfinite(candidate_value) and float(candidate_value)<=float(value)+1e-4*slope:break
            alpha*=.5
        else:reason='line_search_stalled';break
        z=candidate;value,g=vg(plan,model,z);jax.block_until_ready((value,g))
        if not np.isfinite(g).all():raise RuntimeError('Nonfinite gradient after trial step')
        record(step,value,g,time.perf_counter()-t,alpha,trial+1)
        if step%5==0:
            check=compare(z);check['step']=step;periodic.append(check);save(periodic_path,periodic)
            if not check['passed']:raise RuntimeError('Step failed refinement; preserve checkpoint and refine before resuming')
    fit_seconds=time.perf_counter()-start
    final=compare(z);save(out/'final-refinement.json',final)
    if not final['passed']:raise RuntimeError('Final refinement failed')
    finite_difference(z,'final')
    prediction=np.asarray(evaluate(plan,model,z))/(2*np.pi)
    weighted_jac=np.asarray(jacobian(plan,model,z)).sum(axis=1)/(2*np.pi*np.asarray(errors)[:,None])
    np.save(out/'weighted-residual-jacobian.npy',weighted_jac)
    quality=quality_report(data,prediction.sum(axis=1),weighted_jac)
    active=[]
    for c,x in zip(spec.free,np.asarray(bound.physical(z))):
        for label,limit in [('lower',c.lower),('upper',c.upper)]:
            if limit is not None and abs(x-limit)<1e-7*c.scale:active.append(dict(name=c.name,bound=label,value=float(x)))
    quality['checked_active_bounds']=active
    if active:
        unconstrained=quality
        fixed={c['name'] for c in active};keep=[i for i,c in enumerate(spec.free) if c.name not in fixed]
        quality=quality_report(data,prediction.sum(axis=1),weighted_jac[:,keep])
        quality['method']='local-linear joint leverage conditional on active bounds held fixed; diagonal random errors; no priors'
        quality['interpretation']='conditional active-set dof approximation; not a tangent-cone/p-value or convergence claim'
        quality['checked_active_bounds']=active;quality['unconstrained_diagnostic']=unconstrained
    save(out/'fit-quality.json',quality)
    u,s,vh=np.linalg.svd(weighted_jac,full_matrices=False)
    norms=np.linalg.norm(weighted_jac,axis=0);cosines=(weighted_jac.T@weighted_jac)/np.outer(norms,norms)
    correlations=[dict(first=spec.free[i].name,second=spec.free[j].name,cosine=float(cosines[i,j])) for i in range(len(z)) for j in range(i+1,len(z)) if abs(cosines[i,j])>.95]
    save(out/'identifiability.json',dict(singular_values=s.tolist(),right_singular_vectors=vh.tolist(),
                                       ranks={str(t):int(np.sum(s>t*s[0])) for t in (1e-10,1e-8,1e-6)},
                                       strongly_aligned_columns=correlations,parameter_names=[c.name for c in spec.free]))
    np.savez(out/'predictions.npz',initial=nominal,final=prediction,data=data)
    summary=dict(steps=history[-1]['step'],stop_reason=reason,convergence_claim=False,
                 initial_chi2_per_point=history[0]['chi2_per_point'],final_chi2_per_point=float(value),
                 parameters={c.name:float(x) for c,x in zip(spec.free,bound.physical(z))},
                 fit_bounds={c.name:dict(lower=c.lower,upper=c.upper) for c in spec.free},
                 fit_wall_seconds_including_refinement=fit_seconds,descent_seconds=sum(h['seconds'] for h in history),
                 scalar_loss_gradient_seconds=timings,assembly_seconds=assembly_seconds,lowering_and_compilation_seconds=compilation,
                 plan_bytes=plan_bytes,peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if platform.system()=='Darwin' else 1024),
                 final_refinement=final,cut_floor=float(plan.cut_floor),fit_quality=quality['global'],active_bounds=active,
                 comparison_8_parameter_chi2_per_point=seed_summary['final_chi2_per_point'])
    save(out/'summary.json',summary)
    print('Expanded benchmark complete:',json.dumps(summary),flush=True)


if __name__=='__main__':main()
