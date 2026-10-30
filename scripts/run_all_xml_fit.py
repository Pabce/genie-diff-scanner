#!/usr/bin/env python3
"""Checkpointed live-physics descent with every supported G21 XML control.

No prepared response densities are reused: all quadrature nodes, measures,
PDFs, form factors and native DIS spline coefficients remain differentiable.
"""
import argparse, hashlib, json, time, shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from diff_xsec.observables import c12,inelastic_c12 as fold
from diff_xsec.observables.sparse_c12 import SparseFold
from diff_xsec.observables.shared_c12 import SharedParameters
from diff_xsec.inference.fit_spec import FitSpec
from diff_xsec.inference.native_kno import NativeKNOConstraints
from diff_xsec.inference.smooth_branches import SmoothBranches
from diff_xsec.inference import lbfgs
from benchmark_xml_fit import digest,save
from validation_progress import progress
from fit_quality import report as quality_report
ROOT=Path(__file__).resolve().parents[1]


def load_assets(preparation):
    identity=json.loads((preparation/'identity.json').read_text())
    for path,sha in identity['assets'].items():
        if digest(path)!=sha:raise ValueError('Asset changed: '+path)
    if digest(identity['data']['path'])!=identity['data']['sha256']:raise ValueError('Data changed')
    data=np.genfromtxt(identity['data']['path'],delimiter=',',names=True)[identity['indices']]
    model,_=c12.load(next(Path(x).parent for x in identity['assets'] if x.endswith('MEC_EM.dat')),next(x for x in identity['assets'] if x.endswith('.LHgrid')),qe_asset_policy='g21_verified_zero_tail')
    return data,model,identity


class Evaluator:
    def __init__(self,data,model,bound,out,rules,workers=1,join_strides=None):
        if any(c.prior_sigma is not None for c in bound.spec.free):
            raise ValueError('This diagnostic uses no priors; prior terms are not implemented here')
        self.data,self.model,self.bound,self.out=data,model,bound,out
        self.fit_level='coarse'
        self.pool=ThreadPoolExecutor(max_workers=workers) if workers>1 else None
        self.points=np.stack([data['E_GeV'],data['E_GeV']-data['omega_GeV'],np.cos(np.deg2rad(data['theta_deg']))],axis=1)
        normalizations={r[3] for rs in rules.values() for r in rs}
        if len(normalizations)!=1:raise ValueError('Shared normalization rule must match all components and levels')
        self.shared_factory=SharedParameters(bound,fold.rules(normalization=next(iter(normalizations))).normalization)
        join_strides=join_strides or {name:1 for name in rules}
        self.folds={name:[SparseFold(model,bound,fold.rules(*r),chunk=16384,component=comp,shared_factory=self.shared_factory,join_stride=join_strides[name]) for comp,r in zip(('res','dis'),rs)] for name,rs in rules.items()}
        def tensors(z):
            p=bound.unpack(z);v,status=jax.vmap(lambda point:c12._tensors(model,p,*point))(self.points)
            valid=bound.valid(z)&jnp.all((status==0)|(status==1))
            valid &= jnp.all(jax.vmap(lambda pt:fold.valid(p.inelastic,*pt)&fold.join_valid(p.inelastic,'scanner_cached')&~fold.nonsmooth(p.inelastic,*pt,'scanner_cached'))(self.points))
            return jnp.where(valid,v,jnp.nan)
        self.tensors=jax.jit(tensors);self.tensor_jac=jax.jit(jax.jacrev(tensors))

    def evaluate(self,z,level='fine',gradient=True,indices=None):
        started=time.perf_counter()
        z=np.asarray(z);indices=list(range(len(self.data))) if indices is None else list(indices)
        key=hashlib.sha256(z.astype('<f8').tobytes()).hexdigest()
        cache=self.out/'evaluations'/level/key;cache.mkdir(parents=True,exist_ok=True)
        save(cache/'parameters.json',dict(z=z.tolist(),theta=np.asarray(self.bound.physical(z)).tolist()))
        tensor=np.asarray(self.tensors(z));tj=np.asarray(self.tensor_jac(z)) if gradient else None
        if not np.isfinite(tensor).all():raise ValueError('Invalid/nonsmooth tensor or inelastic inputs')
        shared=self.shared_factory.prepare(z,gradient)
        values=[];jac=[];start=time.perf_counter()
        def at(i):
            path=cache/f'point-{i:03d}.npz';v=g=None;computed=False;nodes=0
            if path.exists():
                with np.load(path) as saved:
                    if not np.array_equal(saved['z'],z):raise ValueError('Evaluation cache collision')
                    if not gradient or 'jacobian' in saved:v=saved['value'];g=saved['jacobian'] if gradient else None
            if v is None:
                computed=True
                v=np.zeros(2);g=np.zeros((2,len(z)))
                for component in self.folds[level]:
                    vv,gg,counts=component.evaluate(z,self.points[i],gradient,shared=shared);v+=vv;g+=gg;nodes+=sum(counts)
                if not np.isfinite(v).all() or (gradient and not np.isfinite(g).all()):raise RuntimeError(f'Nonfinite point {i}')
                record=dict(z=z,value=v)
                if gradient:record['jacobian']=g
                temp=path.with_suffix('.tmp.npz');np.savez(temp,**record);temp.replace(path)
            return i,v,g,computed,nodes
        rows=self.pool.map(at,indices) if self.pool else map(at,indices)
        try:
            computed_points=active_nodes=0
            for j,(i,v,g,computed,nodes) in enumerate(rows):
                computed_points+=int(computed);active_nodes+=nodes
                values.append(np.r_[tensor[i],v])
                if gradient:jac.append(np.concatenate([tj[i],g]))
                if (j+1)%25==0 or j+1==len(indices):print(f'{level} {"AD" if gradient else "value"}: {j+1}/{len(indices)} points ({time.perf_counter()-start:.1f} s)',flush=True)
        except BaseException:
            if self.pool:self.pool.shutdown(wait=True,cancel_futures=True);self.pool=None
            raise
        with (self.out/'evaluation-timings.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(key=key,level=level,gradient=gradient,points=len(indices),computed_points=computed_points,active_nodes=active_nodes,seconds=time.perf_counter()-started))+'\n')
        return np.asarray(values)/(2*np.pi),np.asarray(jac)/(2*np.pi) if gradient else None

    def objective(self,z,gradient=True):
        v,g=self.evaluate(z,self.fit_level,gradient=gradient);r=(v.sum(axis=1)-self.data['xsec_nb_sr_GeV'])/self.data['error_random_nb_sr_GeV']
        loss=float(np.mean(r*r));grad=2*np.mean(r[:,None]*g.sum(axis=1)/self.data['error_random_nb_sr_GeV'][:,None],axis=0) if gradient else None
        return loss,grad,v,g


def refinement(evaluator,z,output,indices=None):
    a,ga=evaluator.evaluate(z,'coarse',True,indices);b,gb=evaluator.evaluate(z,'fine',True,indices)
    errors=evaluator.data['error_random_nb_sr_GeV'];errors=errors if indices is None else errors[indices]
    dv=abs(a-b)/errors[:,None];dg=abs(ga-gb)/errors[:,None,None]
    report=dict(max_value_sigma=float(dv.max()),max_gradient_sigma=float(dg.max()),worst_value=list(map(int,np.unravel_index(dv.argmax(),dv.shape))),worst_gradient=list(map(int,np.unravel_index(dg.argmax(),dg.shape))),passed=bool(dv.max()<.02 and dg.max()<.02),indices=indices or 'all')
    save(output,report);print('Refinement',report,flush=True)
    if not report['passed']:raise RuntimeError('Refinement failed; preserve checkpoints for repair')
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--preparation',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--spec',type=Path,default=ROOT/'config/xml-fit-all-supported.json');ap.add_argument('--steps',type=int,default=20);ap.add_argument('--validate-only',action='store_true');ap.add_argument('--workers',type=int,default=3);ap.add_argument('--resume-from',type=Path);ap.add_argument('--join-strides',type=int,nargs=2,default=[8,4],metavar=('COARSE','FINE'));a=ap.parse_args()
    if not 1<=a.workers<=8:raise ValueError('Use between one and eight workers')
    if a.steps<0:raise ValueError('Step budget must be nonnegative')
    a.out.mkdir(parents=True,exist_ok=True)
    data,model,assets=load_assets(a.preparation);specdata=json.loads(a.spec.read_text());spec=FitSpec.from_dict(specdata)
    # GENIE's GRV code maps nominal Q2 <= 0.8 to 0.80001 internally.
    bound=spec.bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001));constraints=NativeKNOConstraints(bound)
    rules={'coarse':[(2,20,4,256),(2,2,4,256)],'fine':[(3,28,6,256),(3,4,6,256)]}
    identity=dict(spec=specdata,centers=np.asarray(bound.centers).tolist(),pdf_floor_branch='Q2min > 0.8; nominal-equivalent center 0.80001',rules=rules,fit_level='coarse',data=assets['data'],assets=assets['assets'],indices=assets['indices'],constraints=constraints.receipt(),sources={str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/'src').rglob('*.py'))},driver=digest(__file__),jax=jax.__version__)
    identity['workers']=a.workers
    identity['join_strides']=dict(zip(('coarse','fine'),a.join_strides))
    identity=json.loads(json.dumps(identity))
    if a.resume_from:
        previous=json.loads((a.resume_from/'identity.json').read_text())
        for key in ('spec','centers','pdf_floor_branch','rules','join_strides','fit_level','data','assets','indices','constraints','sources','jax'):
            if identity[key]!=previous[key]:raise ValueError('Incompatible resume dependency: '+key)
        identity['resume_from']=dict(path=str(a.resume_from.resolve()),identity=digest(a.resume_from/'identity.json'),history=digest(a.resume_from/'history.json'))
    path=a.out/'identity.json'
    if path.exists() and json.loads(path.read_text())!=identity:raise ValueError('Run identity changed; use fresh output')
    if not path.exists() and any(a.out.iterdir()):raise ValueError('Unidentified output; preserve it and choose a fresh directory')
    if not path.exists() and a.resume_from:
        for name in ('evaluations','jax-cache'):
            shutil.copytree(a.resume_from/name,a.out/name)
        for name in ('history.json','initial-refinement.json','finite-difference-step-0.json'):
            if (a.resume_from/name).exists():shutil.copy2(a.resume_from/name,a.out/name)
    save(path,identity);jax.config.update('jax_compilation_cache_dir',str(a.out/'jax-cache'))
    evaluator=Evaluator(data,model,bound,a.out,rules,a.workers,identity['join_strides']);branches=SmoothBranches(bound,model,evaluator.points)
    def project(z):
        z=constraints.project(z);branches.select(z);return constraints.project(branches.project(z))
    z0=project(np.zeros(len(spec.free)))
    hp=a.out/'history.json';history=json.loads(hp.read_text()) if hp.exists() else []
    if history and history[-1]['step']>a.steps:raise ValueError('Cannot rewind a later checkpoint with a smaller step budget')
    with progress('Validate initial all-XML quadrature'):
        if not (a.out/'initial-refinement.json').exists():refinement(evaluator,z0,a.out/'initial-refinement.json')
        elif not json.loads((a.out/'initial-refinement.json').read_text())['passed']:raise RuntimeError('Failed initial refinement')
    z=np.asarray(history[-1]['z']) if history else z0
    with progress('Evaluate full 36-control objective'):objective,g,values,jac=evaluator.objective(z)
    if history and not np.isclose(objective,history[-1]['chi2_per_point'],rtol=1e-12):raise ValueError('Resume loss changed')
    def record(step,seconds,trials,alpha):
        check=constraints.check(z)
        if not check['passed']:raise RuntimeError('Incompatible accepted point')
        history.append(dict(step=step,z=z.tolist(),theta=np.asarray(bound.physical(z)).tolist(),gradient=g.tolist(),chi2_per_point=objective,seconds=seconds,line_search_trials=trials,alpha=alpha,native_compatibility=check))
        save(hp,history);print(f'ACCEPTED {step}: chi2/N={objective:.9f}, {seconds:.1f} s',flush=True)
    if not history:record(0,0.,0,0.)
    if a.validate_only:return
    memory=[]
    for x,y in zip(history,history[1:]):memory=lbfgs.update(memory,np.asarray(y['z'])-x['z'],np.asarray(y['gradient'])-x['gradient'])
    reason='step_budget'
    for step in range(history[-1]['step']+1,a.steps+1):
        start=time.perf_counter();direction=lbfgs.direction(g,memory)
        # Scaled-coordinate trust radius limits untested extrapolation per step.
        direction*=min(1.,2/max(np.linalg.norm(direction),1e-30))
        if g@(project(z+direction)-z)>=0:direction=-g/max(1.,np.linalg.norm(g));memory=[]
        alpha=1.
        for trial in range(20):
            candidate=project(z+alpha*direction)
            if not constraints.check(candidate)['passed']:alpha*=.5;continue
            try:
                with progress(f'Step {step}, line search {trial+1}'):loss,newg,newvalues,newjac=evaluator.objective(candidate,True)
            except ValueError:alpha*=.5;continue
            slope=g@(candidate-z)
            if slope<0 and np.isfinite(loss) and loss<=objective+1e-4*slope:break
            alpha*=.5
        else:reason='line_search_stalled';break
        newloss=loss;values,jac=newvalues,newjac
        memory=lbfgs.update(memory,candidate-z,newg-g)
        z=candidate;objective=newloss;g=newg;record(step,time.perf_counter()-start,trial+1,alpha)
        if step%5==0:
            with progress(f'Refinement at step {step}'):refinement(evaluator,z,a.out/f'refinement-step-{step}.json')
    with progress('Final quadrature validation'):ref=refinement(evaluator,z,a.out/'final-refinement.json')
    weighted=jac.sum(axis=1)/data['error_random_nb_sr_GeV'][:,None];np.save(a.out/'weighted-residual-jacobian.npy',weighted)
    active=[];normals=[]
    for i,c in enumerate(spec.free):
        value=float(bound.physical(z)[i])
        for label,limit in [('lower',c.lower),('upper',c.upper)]:
            if limit is not None and abs(value-limit)<1e-7*c.scale:active.append(dict(name=c.name,bound=label,value=value));normals.append(np.eye(len(z))[i])
    physical=constraints.active(z);normals.extend(np.array(x['normal']) for x in physical)
    quality=quality_report(data,values.sum(axis=1),weighted)
    if normals:
        unconstrained=quality;_,s,vt=np.linalg.svd(normals,full_matrices=True);rank=np.sum(s>1e-10*s[0]);quality=quality_report(data,values.sum(axis=1),weighted@vt[rank:].T);quality['unconstrained_diagnostic']=unconstrained
    quality.update(checked_active_bounds=active,checked_active_constraints=physical);save(a.out/'fit-quality.json',quality)
    initial,_=evaluator.evaluate(z0,evaluator.fit_level,gradient=False);np.savez(a.out/'predictions.npz',data=data,initial=initial,final=values)
    summary=dict(steps=history[-1]['step'],optimizer='projected L-BFGS with trust-radius limit',stop_reason=reason,convergence_claim=False,initial_chi2_per_point=history[0]['chi2_per_point'],final_chi2_per_point=objective,parameters={c.name:float(v) for c,v in zip(spec.free,bound.physical(z))},fit_bounds={c.name:dict(lower=c.lower,upper=c.upper) for c in spec.free},fit_quality=quality['global'],active_bounds=active,active_constraints=physical,descent_seconds=sum(x['seconds'] for x in history),final_refinement=ref,native_compatibility=constraints.check(z))
    save(a.out/'summary.json',summary);print('Completed',json.dumps(summary),flush=True)

if __name__=='__main__':main()
