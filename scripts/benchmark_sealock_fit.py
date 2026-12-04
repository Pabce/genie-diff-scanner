#!/usr/bin/env python3
"""Checkpointed eight-control diagnostic on four Sealock C12 point spectra.

Inputs are external; errors must be the tabulated random errors. This is a
numerical optimization benchmark, not a covariance-complete physics tune.
"""
import argparse,hashlib,json,os,platform,resource,shutil,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.observables import c12,inelastic_c12 as fold,prepared_c12 as fast
from validation_progress import progress
from fit_quality import report as fit_quality_report
from genie_diff_scanner.numerics import spline_quadrature

NOMINAL=np.array([1.,1.,1.,.84,1.05,1.7,1.,1.])
SCALES=np.array([.1,.1,.1,.084,.105,.17,.1,.5])


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def load_point(path):
    with np.load(path) as d:
        return dict(tensor=d['tensor'],res=d['res'],q2=float(d['q2']),ceiling=float(d['ceiling']),
                    species=[(d['wo0'],d['weight0']),(d['wo1'],d['weight1'])])
def save_point(path,x):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez(stream,tensor=x['tensor'],res=x['res'],q2=x['q2'],ceiling=x['ceiling'],
                           wo0=x['species'][0][0],weight0=x['species'][0][1],wo1=x['species'][1][0],weight1=x['species'][1][1])
    tmp.replace(path)


def assemble_files(paths,params):
    """Stream saved nodes one point/species at a time, bounding host memory."""
    metadata=[]
    for path in paths:
        with np.load(path) as d:metadata.append({k:np.array(d[k]) for k in ('tensor','res','q2','ceiling')})
    species=[]
    for n in range(2):
        capacity=sum(json.loads(path.with_suffix('.json').read_text())['nodes'][n]+1 for path in paths)
        def stream():
            for path in paths:
                with np.load(path) as d:yield d[f'wo{n}'],d[f'weight{n}']
        species.append(spline_quadrature.prepare(stream(),capacity=capacity))
    return fast.Prepared(jnp.asarray(np.stack([d['tensor'] for d in metadata])),jnp.asarray(np.stack([d['res'] for d in metadata])),
                         jnp.asarray([float(d['q2']) for d in metadata]),tuple(species),params,
                         jnp.asarray(max(float(d['ceiling']) for d in metadata)))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,required=True);ap.add_argument('--tensor-dir',type=Path,required=True)
    ap.add_argument('--pdf',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--steps',type=int,default=50);ap.add_argument('--prepare-only',action='store_true')
    ap.add_argument('--orders',default='4,48,8:6,96,12')
    ap.add_argument('--reuse-quadrature-from',type=Path)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    jax.config.update('jax_compilation_cache_dir',str(a.out/'jax-cache'))
    data=np.genfromtxt(a.data,delimiter=',',names=True)
    if len(data)!=250 or not all(np.isfinite(data[n]).all() for n in data.dtype.names) or not np.all(data['error_random_nb_sr_GeV']>0):raise ValueError('Expected 250 points with positive random errors')
    energies,counts=np.unique(data['E_GeV'],return_counts=True)
    if not (np.allclose(energies,[.961,1.108,1.299,1.501]) and np.array_equal(counts,[60,61,65,64]) and np.all(data['theta_deg']==37.5)):
        raise ValueError('Unexpected benchmark selection')
    orders=[tuple(map(int,o.split(','))) for o in a.orders.split(':')]
    if len(orders)!=2:raise ValueError('Supply coarse and refined orders')
    assets=[a.pdf]+sorted(a.tensor_dir.glob('SuSAv2_1000060120_*EM*.dat'))
    identity={'schema':1,'data':{'path':str(a.data.resolve()),'sha256':digest(a.data)},
              'assets':{str(x.resolve()):digest(x) for x in assets},'orders':orders,'join_mode':'scanner_cached',
              'source':{str(p):digest(p) for p in sorted(Path('src').rglob('*.py'))},'jax':jax.__version__,
              'parameters':jax.tree.map(float,c12.Parameters()),'fit_parameters':c12.INITIAL_FIT,'scales':SCALES.tolist(),
              'objective':'mean squared residual using random errors; no priors; point predictions / (2*pi)',
              'platform':platform.platform(),'devices':[str(x) for x in jax.devices()]}
    identity=json.loads(json.dumps(identity))
    ip=a.out/'identity.json'
    if ip.exists() and json.loads(ip.read_text())!=identity:raise ValueError('Checkpoint identity mismatch; use a fresh output directory')
    save(ip,identity)
    save(a.out/'driver.json',{'sha256':digest(Path(__file__)),'steps':a.steps,'gradient_budget_sigma':.02,'value_budget_sigma':.02})
    model,_=c12.load(a.tensor_dir,a.pdf,qe_asset_policy='g21_verified_zero_tail');p=c12.Parameters()
    seed=None
    if a.reuse_quadrature_from:
        seed=json.loads((a.reuse_quadrature_from/'identity.json').read_text())
        # Prefix summation consumes the quadrature; it cannot change its nodes
        # or fixed kernel weights. All preparation physics must match exactly.
        for key in identity:
            if key in ('orders','source'):continue
            if seed[key]!=identity[key]:raise ValueError('Reuse identity mismatch: '+key)
        consumer='src/genie_diff_scanner/numerics/spline_quadrature.py'
        if {k:v for k,v in seed['source'].items() if k!=consumer}!={k:v for k,v in identity['source'].items() if k!=consumer}:
            raise ValueError('Preparation source mismatch')
    plans=[];prep_seconds=[];prep_start=time.perf_counter()

    for level,order in enumerate(orders):
        folder=a.out/f'level-{level}';folder.mkdir(exist_ok=True);points=[];total=0.
        for i,row in enumerate(data):
            path=folder/f'point-{i:03d}.npz';receipt=path.with_suffix('.json')
            if seed and list(order) in seed['orders'] and not path.exists():
                old=a.reuse_quadrature_from/f"level-{seed['orders'].index(list(order))}"/path.name
                if old.exists() and old.with_suffix('.json').exists():
                    if json.loads(old.with_suffix('.json').read_text())['sha256']!=digest(old):raise ValueError('Bad reuse receipt')
                    try:os.link(old,path)
                    except OSError:shutil.copyfile(old,path)
                    shutil.copyfile(old.with_suffix('.json'),receipt)
            if path.exists() and receipt.exists() and json.loads(receipt.read_text())['sha256']!=digest(path):raise ValueError('Corrupt point checkpoint: '+str(path))
            if path.exists() and not receipt.exists():path.rename(path.with_suffix('.unreceipted-'+str(time.time_ns())))
            if path.exists() and receipt.exists():
                total+=json.loads(receipt.read_text())['seconds']
            else:
                print(f'Preparing level {level}, point {i+1}/250: E={row["E_GeV"]}, omega={row["omega_GeV"]}',flush=True)
                t=time.perf_counter()
                with progress(f'Point {i+1}/250 level {level}'):
                    x=fast.prepare_point(model,p,(row['E_GeV'],row['E_GeV']-row['omega_GeV'],np.cos(np.deg2rad(row['theta_deg']))),fold.rules(*order))
                seconds=time.perf_counter()-t;total+=seconds
                save_point(path,x);save(receipt,{'sha256':digest(path),'seconds':seconds,'nodes':[len(s[0]) for s in x['species']]})
                print(f'Saved point {i+1}/250, level {level}, {seconds:.3f}s; cumulative {total:.1f}s',flush=True)
                del x
            points.append(path)
        print(f'Assembling level {level} prefix moments',flush=True)
        with progress(f'Assemble level {level}'):plans.append(assemble_files(points,p))
        prep_seconds.append(total);del points
    plan_bytes=[sum(x.nbytes for x in jax.tree.leaves(plan) if hasattr(x,'nbytes')) for plan in plans]
    save(a.out/'preparation.json',{'seconds':prep_seconds,'cut_floor':float(plans[0].cut_floor),'preparation_or_resume_wall_seconds':time.perf_counter()-prep_start,'plan_bytes':plan_bytes})
    errors=jnp.asarray(data['error_random_nb_sr_GeV']);observed=jnp.asarray(data['xsec_nb_sr_GeV'])
    evaluate=jax.jit(fast.values)
    jacobian=jax.jit(jax.jacfwd(fast.values,argnums=1))
    def loss(plan,z):
        prediction=fast.values(plan,jnp.asarray(NOMINAL)+SCALES*z).sum(axis=1)/(2*jnp.pi)
        return jnp.mean(((prediction-observed)/errors)**2)
    vg=jax.jit(jax.value_and_grad(loss,argnums=1));lf=jax.jit(loss)
    def compare(theta):
        va,vb=[evaluate(x,theta) for x in plans];ja,jb=[jacobian(x,theta) for x in plans]
        dv=np.asarray(abs(va-vb)/(2*jnp.pi*errors[:,None]));dj=np.asarray(abs(ja-jb)*SCALES/(2*jnp.pi*errors[:,None,None]))
        z=(theta-NOMINAL)/SCALES;la,ga=vg(plans[0],z);lb,gb=vg(plans[1],z)
        return {'theta':np.asarray(theta).tolist(),'max_component_error_sigma':float(dv.max()),
                'max_scaled_jacobian_error_sigma':float(dj.max()),'worst_value_point':int(np.unravel_index(dv.argmax(),dv.shape)[0]),
                'worst_gradient_point':int(np.unravel_index(dj.argmax(),dj.shape)[0]),
                'loss_coarse':float(la),'loss_refined':float(lb),'gradient_coarse':ga.tolist(),'gradient_refined':gb.tolist(),
                'passed':bool(np.isfinite(dv).all() and np.isfinite(dj).all() and dv.max()<.02 and dj.max()<.02)}
    compile_times={}
    with progress('Compile prepared prediction and derivative executables'):
        for level,plan in enumerate(plans):
            for name,fn,x in [('values',evaluate,jnp.asarray(NOMINAL)),('jacobian',jacobian,jnp.asarray(NOMINAL)),
                              ('loss_gradient',vg,jnp.zeros(8)),('loss',lf,jnp.zeros(8))]:
                t=time.perf_counter();fn.lower(plan,x).compile();compile_times[f'{level}:{name}']=time.perf_counter()-t
                save(a.out/'compilation.json',compile_times)
    comparisons=[]
    with progress('Compile and verify quadrature values and eight derivatives'):
        for theta in (NOMINAL,NOMINAL+np.array([.05,-.03,.05,-.03,.08,-.01,.05,-.1]),NOMINAL+np.array([-.05,.03,-.05,.03,-.08,.08,-.05,.1])):
            comparisons.append(compare(jnp.asarray(theta)))
            save(a.out/'refinement.json',comparisons)
            print('Refinement',comparisons[-1],flush=True)
    if not all(r['passed'] for r in comparisons):raise RuntimeError('Refinement failed; preserve points and refine before fitting')
    if a.prepare_only:return
    plan=plans[1];histpath=a.out/'history.json'
    history=json.loads(histpath.read_text()) if histpath.exists() else []
    z=jnp.asarray(history[-1]['z'] if history else np.zeros(8))
    with progress('Compile scalar-loss optimizer'):
        t=time.perf_counter();value,g=vg(plan,z);jax.block_until_ready((value,g));compile_seconds=time.perf_counter()-t
    timings=[]
    for _ in range(10):
        t=time.perf_counter();jax.block_until_ready(vg(plan,z));timings.append(time.perf_counter()-t)
    def record(step,value,g,seconds,alpha,trials):
        item={'step':step,'chi2_per_point':float(value),'z':z.tolist(),'theta':(NOMINAL+SCALES*np.asarray(z)).tolist(),
              'gradient':g.tolist(),'gradient_norm':float(jnp.linalg.norm(g)),'seconds':seconds,'alpha':alpha,'line_search_trials':trials}
        history.append(item);save(histpath,history)
        print(f'Step {step}: chi2/N={float(value):.8f}; |gradient|={item["gradient_norm"]:.5g}; {seconds:.4f}s; alpha={alpha}',flush=True)
    if not history:record(0,value,g,0.,0.,0)
    fit_start=time.perf_counter()
    periodic=json.loads((a.out/'periodic-refinement.json').read_text()) if (a.out/'periodic-refinement.json').exists() else []
    reason='step_budget'
    for step in range(history[-1]['step']+1,a.steps+1):
        t=time.perf_counter();alpha=.1;norm2=float(g@g)
        for trial in range(30):
            candidate=z-alpha*g
            trial_value=lf(plan,candidate)
            if np.isfinite(trial_value) and float(trial_value)<=float(value)-1e-4*alpha*norm2:break
            alpha*=.5
        else:reason='line_search_stalled';break
        z=candidate;value,g=vg(plan,z);jax.block_until_ready((value,g));record(step,value,g,time.perf_counter()-t,alpha,trial+1)
        if step%5==0:
            check=compare(NOMINAL+SCALES*z);check['step']=step;periodic.append(check)
            save(a.out/'periodic-refinement.json',periodic)
            if not check['passed']:raise RuntimeError('Accepted step failed refinement; refine before continuing')
    fit_wall=time.perf_counter()-fit_start
    final=compare(NOMINAL+SCALES*z);save(a.out/'final-refinement.json',final)
    components=np.asarray(evaluate(plan,NOMINAL+SCALES*z))/(2*np.pi)
    initial=np.asarray(evaluate(plan,jnp.asarray(NOMINAL)))/(2*np.pi)
    np.savez(a.out/'predictions.npz',initial=initial,final=components,data=data)
    residual_jac=np.asarray(jacobian(plan,NOMINAL+SCALES*z)).sum(axis=1)*SCALES/(2*np.pi*np.asarray(errors)[:,None])
    singular=np.linalg.svd(residual_jac,compute_uv=False)
    np.save(a.out/'weighted-residual-jacobian.npy',residual_jac)
    save(a.out/'fit-quality.json',fit_quality_report(data,components.sum(axis=1),residual_jac))
    summary={'plan_bytes':plan_bytes,'peak_process_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if platform.system()=='Darwin' else 1024),'scaled_residual_jacobian_singular_values':singular.tolist(),'fit_wall_seconds_including_refinement':fit_wall,'steps':history[-1]['step'],'stop_reason':reason,'initial_chi2_per_point':history[0]['chi2_per_point'],
             'final_chi2_per_point':float(value),'parameters':dict(zip(c12.INITIAL_FIT,(NOMINAL+SCALES*np.asarray(z)).tolist())),
             'preparation_seconds':prep_seconds,'scalar_loss_gradient_seconds':timings,'warmup_call_seconds':compile_seconds,'lowering_and_compilation_seconds':compile_times,
             'descent_seconds':sum(h['seconds'] for h in history),'final_refinement':final,
             'cut_floor':float(plan.cut_floor),'convergence_claim':False,'per_spectrum_chi2_per_point':{
                 str(e):float(np.mean(((components.sum(axis=1)[data['E_GeV']==e]-np.asarray(observed)[data['E_GeV']==e])/np.asarray(errors)[data['E_GeV']==e])**2)) for e in energies}}
    save(a.out/'summary.json',summary)
    if not final['passed']:raise RuntimeError('Final point failed refinement; result is not accepted')
    print('Benchmark complete',json.dumps(summary),flush=True)


if __name__=='__main__':main()
