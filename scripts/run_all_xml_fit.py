#!/usr/bin/env python3
"""Checkpointed live-physics descent with every supported G21 XML control.

All live XML dependencies remain differentiable. Optional prepared RES
primitives cache only fixed physics and are qualified at every new vector.
"""
import argparse, hashlib, json, time, shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.observables import c12,inelastic_c12 as fold
from genie_diff_scanner.observables.sparse_c12 import SparseFold
from genie_diff_scanner.observables.shared_c12 import SharedParameters
from genie_diff_scanner.inference.fit_spec import FitSpec
from genie_diff_scanner.inference.native_kno import NativeKNOConstraints
from genie_diff_scanner.inference.smooth_branches import SmoothBranches
from genie_diff_scanner.inference import lbfgs,gauss_newton,trust_region
from genie_diff_scanner.numerics.refinement import objective_difference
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


def evaluator_options(identity):
    """Reconstruct the exact numerical path in every independent check."""
    if identity.get('res_preparation'):
        info=identity['res_preparation'];directory=Path(info['path'])
        for name in ('identity','manifest'):
            if digest(directory/(name+'.json'))!=info[name]:raise ValueError('RES collection changed: '+name)
    return dict(fold_options=identity.get('fold_options'),
                res_preparation=identity.get('res_preparation',{}).get('path'),
                dis_x_rules=identity.get('dis_x_rules'),adaptive_dis=identity.get('adaptive_dis',False),
                batch_size=identity.get('batch_size',1),res_w_rules=identity.get('res_w_rules'))


def check_res_manifest(directory,points):
    directory=Path(directory);manifest=json.loads((directory/'manifest.json').read_text())
    if digest(directory/'identity.json')!=manifest['identity']:raise ValueError('RES preparation identity changed')
    identity=json.loads((directory/'identity.json').read_text())
    if not np.array_equal(np.asarray(identity['points']),points):raise ValueError('RES preparation points changed')
    for i in range(len(points)):
        for level in ('lower','upper'):
            name=f'{level}/point-{i:03d}';item=manifest['plans'][name];plan=directory/name
            if digest(plan/'identity.json')!=item['identity']:raise ValueError('RES plan identity changed: '+name)
            receipt=json.loads((plan/'receipt.json').read_text())
            if receipt['sha256']!=item['prepared']:raise ValueError('RES plan receipt changed: '+name)
    return manifest


class Evaluator:
    def __init__(self,data,model,bound,out,rules,workers=1,join_strides=None,fold_options=None,res_preparation=None,dis_x_rules=None,adaptive_dis=False,batch_size=1,res_w_rules=None):
        if any(c.prior_sigma is not None for c in bound.spec.free):
            raise ValueError('This diagnostic uses no priors; prior terms are not implemented here')
        self.data,self.model,self.bound,self.out=data,model,bound,out
        self.fit_level='coarse';self.batch_size=batch_size
        if not isinstance(batch_size,int) or batch_size<1:raise ValueError('Positive integer batch size required')
        self.pool=ThreadPoolExecutor(max_workers=workers) if workers>1 else None
        self.points=np.stack([data['E_GeV'],data['E_GeV']-data['omega_GeV'],np.cos(np.deg2rad(data['theta_deg']))],axis=1)
        normalizations={r[3] for rs in rules.values() for r in rs}
        if len(normalizations)!=1:raise ValueError('Shared normalization rule must match all components and levels')
        normalization=next(iter(normalizations))
        self.shared_factory=SharedParameters(bound,fold.rules(normalization=normalization).normalization)
        join_strides=join_strides or {name:1 for name in rules}
        fold_options=fold_options or {}
        self.folds={name:[SparseFold(model,bound,fold.rules(*r),chunk=16384,component=comp,shared_factory=self.shared_factory,join_stride=join_strides[name],**fold_options) for comp,r in zip(('res','dis'),rs)] for name,rs in rules.items()}
        if batch_size>1:
            from genie_diff_scanner.observables.batched_c12 import BatchedFold
            self.folds={name:[BatchedFold(f,batch_size) for f in fs] for name,fs in self.folds.items()}
        if res_w_rules:
            if res_preparation:raise ValueError('Choose direct W-outer or prepared RES')
            from genie_diff_scanner.observables.res_w_c12 import RESWFold,Rules
            for level,rule in res_w_rules.items():
                self.folds[level][0]=RESWFold(model,bound,Rules(**rule),shared_factory=self.shared_factory)
        self.prepared_res={}
        self.adaptive_dis={}
        if res_preparation is not None:
            check_res_manifest(res_preparation,self.points)
            from genie_diff_scanner.observables.res_cumulative import load,CumulativeFold
            from genie_diff_scanner.observables.qualified_res import QualifiedRES
            from genie_diff_scanner.observables.adaptive_c12 import AdaptiveFold,LocalRule
            fallback=AdaptiveFold.build(model,bound,'res',rules=[LocalRule(2,20,4),LocalRule(3,28,6),LocalRule(4,40,8)],normalization=normalization,shared_factory=self.shared_factory)
            for i,point in enumerate(self.points):
                plans=[CumulativeFold(bound,load(Path(res_preparation)/level/f'point-{i:03d}'),normalization=normalization) for level in ('lower','upper')]
                self.prepared_res[i]=QualifiedRES(*plans,2*np.pi*data['error_random_nb_sr_GeV'][i],fallback=fallback)
                if (i+1)%25==0:print(f'Loaded qualified RES primitives: {i+1}/{len(self.points)}',flush=True)
        if dis_x_rules is not None:
            from genie_diff_scanner.observables.dis_x_c12 import DisXFold,Rules
            for level,rule in dis_x_rules.items():
                settings=dict(rule);implementation=settings.pop('implementation','staged')
                if implementation=='fused':
                    from genie_diff_scanner.observables.dis_x_fused import FusedDisXFold,Rules as FusedRules
                    self.folds[level][1]=FusedDisXFold(model,bound,FusedRules(**settings),shared_factory=self.shared_factory)
                elif implementation=='staged':
                    self.folds[level][1]=DisXFold(model,bound,Rules(**settings),shared_factory=self.shared_factory)
                else:raise ValueError('Unknown x-outer DIS implementation: '+implementation)
        if adaptive_dis:
            if dis_x_rules:raise ValueError('Choose adaptive direct DIS or experimental x-ordered DIS')
            from genie_diff_scanner.observables.adaptive_c12 import AdaptiveFold,AdaptiveComponent
            adaptive=AdaptiveFold.build(model,bound,'dis',normalization=normalization,shared_factory=self.shared_factory,**fold_options)
            self.adaptive_dis={i:AdaptiveComponent(adaptive,2*np.pi*data['error_random_nb_sr_GeV'][i]) for i in range(len(data))}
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
        shared=self.shared_factory.prepare(z,gradient or bool(self.prepared_res) or bool(self.adaptive_dis))
        values=[];jac=[];start=time.perf_counter()
        def load_row(i):
            path=cache/f'point-{i:03d}.npz';v=g=None
            qualified=level==self.fit_level and i in self.prepared_res
            adaptive=level==self.fit_level and i in self.adaptive_dis
            receipt_path=path.with_suffix('.json')
            complete=path.exists() and (not (qualified or adaptive) or receipt_path.exists())
            if complete:
                if qualified:
                    receipt=json.loads(receipt_path.read_text())['res']
                    if receipt['backend']=='cumulative' and not receipt['primitive_comparison']['passed']:raise ValueError('Unqualified cached RES prediction')
                    if receipt['backend'] not in ('cumulative','direct_adaptive'):raise ValueError('Unknown cached RES backend')
                    if receipt['backend']=='direct_adaptive' and not receipt['comparisons'][-1]['passed']:raise ValueError('Unqualified cached direct RES')
                if adaptive:
                    receipt=json.loads(receipt_path.read_text())['dis']
                    if receipt['backend']!='direct_adaptive' or not receipt['comparisons'][-1]['passed']:raise ValueError('Unqualified cached adaptive DIS')
                with np.load(path) as saved:
                    if not np.array_equal(saved['z'],z):raise ValueError('Evaluation cache collision')
                    if not gradient or 'jacobian' in saved:v=saved['value'];g=saved['jacobian'] if gradient else None
            return v,g
        def at_many(ids):
            found={i:load_row(i) for i in ids};pending=[i for i in ids if found[i][0] is None]
            nodes={i:0 for i in ids};receipts={i:{} for i in pending}
            if pending:
                vv=np.zeros((len(pending),2));gg=np.zeros((len(pending),2,len(z)))
                for channel,component in enumerate(self.folds[level]):
                    special=self.prepared_res if channel==0 else self.adaptive_dis
                    if hasattr(component,'evaluate_many') and not (level==self.fit_level and any(i in special for i in pending)):
                        v,g,counts=component.evaluate_many(z,self.points[pending],gradient,shared=shared);vv+=v;gg+=g
                        for i,count in zip(pending,counts):nodes[i]+=sum(count)
                    else:
                        for k,i in enumerate(pending):
                            current=special.get(i,component) if level==self.fit_level else component
                            v,g,counts=current.evaluate(z,self.points[i],gradient,shared=shared);vv[k]+=v;gg[k]+=g;nodes[i]+=sum(counts)
                            if getattr(current,'last_receipt',None) is not None:receipts[i][current.component]=current.last_receipt
                if not np.isfinite(vv).all() or (gradient and not np.isfinite(gg).all()):raise RuntimeError(f'Nonfinite points {pending}')
                for k,i in enumerate(pending):
                    path=cache/f'point-{i:03d}.npz';record=dict(z=z,value=vv[k])
                    if gradient:record['jacobian']=gg[k]
                    if receipts[i]:save(path.with_suffix('.json'),receipts[i])
                    temp=path.with_suffix('.tmp.npz');np.savez(temp,**record);temp.replace(path)
                    found[i]=(vv[k],gg[k] if gradient else None)
            return [(i,*found[i],i in pending,nodes[i]) for i in ids]
        groups=[indices[i:i+self.batch_size] for i in range(0,len(indices),self.batch_size)]
        batches=self.pool.map(at_many,groups) if self.pool else map(at_many,groups)
        rows=(row for batch in batches for row in batch)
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
    data=evaluator.data['xsec_nb_sr_GeV'];data=data if indices is None else data[indices]
    loss_check=objective_difference((a,ga),(b,gb),data,errors)
    delta=float(np.linalg.norm(loss_check['gradient_difference']));reference=float(np.linalg.norm(loss_check['reference_gradient']))
    relative=delta/max(reference,1e-12)
    report=dict(max_value_sigma=float(dv.max()),max_gradient_sigma=float(dg.max()),worst_value=list(map(int,np.unravel_index(dv.argmax(),dv.shape))),worst_gradient=list(map(int,np.unravel_index(dg.argmax(),dg.shape))),passed=bool(dv.max()<.02 and dg.max()<.02 and relative<.05),indices=indices or 'all',loss_difference=loss_check['loss_difference'],objective_gradient_difference_norm=delta,reference_gradient_norm=reference,objective_gradient_relative_error=relative)
    save(output,report);print('Refinement',report,flush=True)
    if not report['passed']:raise RuntimeError('Refinement failed; preserve checkpoints for repair')
    return report


def restart_seed(directory,identity,step=None):
    """Transfer parameters/controller, never numerical caches or qualification.

    Numerical rules and the orchestration driver may change between stages.
    The physical model, data, coordinates, constraints and optimizer must match.
    """
    directory=Path(directory)
    previous=json.loads((directory/'identity.json').read_text())
    for key in ('spec','centers','pdf_floor_branch','data','assets','indices',
                'constraints','sources','jax','optimizer','profile_normalizations',
                'trust_metric','trust_policy'):
        if identity[key]!=previous[key]:raise ValueError('Incompatible restart dependency: '+key)
    history=json.loads((directory/'history.json').read_text())
    rows=history[-1:] if step is None else [row for row in history if row['step']==step]
    if len(rows)!=1:raise ValueError('Missing or ambiguous restart checkpoint')
    row=rows[0];z=np.asarray(row['z'],dtype=float)
    if z.shape!=(len(identity['centers']),) or not np.isfinite(z).all():
        raise ValueError('Invalid restart coordinates')
    scales=np.asarray([c.get('scale',1.) for c in identity['spec']['free']])
    if not np.allclose(np.asarray(identity['centers'])+scales*z,row['theta'],rtol=0,atol=1e-12):
        raise ValueError('Restart physical coordinates disagree')
    trust_region.State.from_dict(row['trust_state'])
    return dict(path=str(directory.resolve()),identity=digest(directory/'identity.json'),
                history=digest(directory/'history.json'),entry=row,
                qualification='parameters only; recompute and refine before descent')


def parameter_seed(path,identity):
    """An explicit physical starting point, requalified under the current model.

    Unlike an exact restart this may come from a different model/domain. No
    response, gradient, optimizer state, or old qualification is imported.
    """
    payload=json.loads(Path(path).read_text());parameters=payload['parameters']
    names=[c['name'] for c in identity['spec']['free']]
    if set(parameters)!=set(names):raise ValueError('Starting parameters must name every fitted control exactly once')
    theta=np.asarray([parameters[n] for n in names],dtype=float)
    if not np.isfinite(theta).all():raise ValueError('Nonfinite starting parameters')
    scales=np.asarray([c.get('scale',1.) for c in identity['spec']['free']])
    z=(theta-np.asarray(identity['centers']))/scales
    return dict(path=str(Path(path).resolve()),sha256=digest(path),provenance=payload.get('provenance'),
                entry=dict(step=0,z=z.tolist(),theta=theta.tolist(),trust_state=trust_region.State().to_dict()),
                qualification='external physical starting values only; current model/domain must pass initial refinement; optimizer state reset')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--preparation',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--spec',type=Path,default=ROOT/'config/xml-fit-all-supported.json');ap.add_argument('--steps',type=int,default=20);ap.add_argument('--validate-only',action='store_true');ap.add_argument('--workers',type=int,default=3);ap.add_argument('--resume-from',type=Path);ap.add_argument('--join-strides',type=int,nargs=2,default=[8,4],metavar=('COARSE','FINE'))
    ap.add_argument('--derivative-mode',choices=['fused','vjp','jacobian'],default='fused')
    ap.add_argument('--angular-mode',choices=['factored','legacy'],default='factored')
    ap.add_argument('--res-preparation',type=Path)
    ap.add_argument('--dis-x-rules',type=Path,help='Experimental JSON level-to-rule mapping')
    ap.add_argument('--adaptive-dis',action='store_true',help='Check DIS local value/derivative rule at every vector; slower than current coarse rule')
    ap.add_argument('--optimizer',choices=['lbfgs','gauss-newton','adaptive-gauss-newton'],default='lbfgs')
    ap.add_argument('--profile-normalizations',action='store_true')
    ap.add_argument('--trust-metric',choices=['identity','sensitivity'],default='identity')
    ap.add_argument('--batch-size',type=int,default=1)
    ap.add_argument('--compilation-cache',type=Path,help='Optional shared local JAX executable cache; never a physics-response cache')
    ap.add_argument('--pdf-mode',choices=['native','slice'],default='native')
    ap.add_argument('--res-w-rules',type=Path,help='Experimental direct W-outer JSON level-to-rule mapping')
    ap.add_argument('--start-from',type=Path,help='Start a fresh numerical stage from saved parameters; requalify without copying caches')
    ap.add_argument('--start-step',type=int,help='Checkpoint for --start-from; default is its latest accepted step')
    ap.add_argument('--quadrature-rules',type=Path,help='JSON coarse/fine RES/DIS [momentum,W,phi,normalization] orders')
    ap.add_argument('--start-parameters',type=Path,help='JSON physical values for every fitted control; requalify under current model/domain and reset optimizer')
    a=ap.parse_args()
    if not 1<=a.workers<=8:raise ValueError('Use between one and eight workers')
    if a.steps<0:raise ValueError('Step budget must be nonnegative')
    if sum(x is not None for x in (a.start_from,a.resume_from,a.start_parameters))>1:raise ValueError('Choose exact resume, numerical restart, or physical starting values')
    if a.start_step is not None and (not a.start_from or a.start_step<0):raise ValueError('--start-step requires --start-from and a nonnegative step')
    if a.profile_normalizations and a.optimizer!='adaptive-gauss-newton':raise ValueError('Profiling currently requires adaptive Gauss-Newton')
    a.out.mkdir(parents=True,exist_ok=True)
    data,model,assets=load_assets(a.preparation);specdata=json.loads(a.spec.read_text());spec=FitSpec.from_dict(specdata)
    # GENIE's GRV code maps nominal Q2 <= 0.8 to 0.80001 internally.
    bound=spec.bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001));constraints=NativeKNOConstraints(bound)
    rules={'coarse':[(2,20,4,256),(2,2,4,256)],'fine':[(3,28,6,256),(3,4,6,256)]}
    if a.quadrature_rules:
        rules=json.loads(a.quadrature_rules.read_text())
        if (set(rules)!={'coarse','fine'} or
            any(not isinstance(rs,list) or len(rs)!=2 or
                any(not isinstance(r,list) or len(r)!=4 or
                    any(type(n) is not int or n<2 for n in r) for r in rs)
                for rs in rules.values())):
            raise ValueError('Quadrature rules require coarse/fine pairs of four integer orders >= 2')
    identity=dict(spec=specdata,centers=np.asarray(bound.centers).tolist(),pdf_floor_branch='Q2min > 0.8; nominal-equivalent center 0.80001',rules=rules,fit_level='coarse',data=assets['data'],assets=assets['assets'],indices=assets['indices'],constraints=constraints.receipt(),sources={str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/'src').rglob('*.py'))},driver=digest(__file__),jax=jax.__version__)
    identity['workers']=a.workers
    identity['join_strides']=dict(zip(('coarse','fine'),a.join_strides))
    identity['fold_options']=dict(derivative_mode=a.derivative_mode,angular_mode=a.angular_mode,pdf_mode=a.pdf_mode)
    identity['res_preparation']=dict(path=str(a.res_preparation.resolve()),manifest=digest(a.res_preparation/'manifest.json'),identity=digest(a.res_preparation/'identity.json')) if a.res_preparation else {}
    identity['dis_x_rules']=json.loads(a.dis_x_rules.read_text()) if a.dis_x_rules else None
    identity['adaptive_dis']=a.adaptive_dis
    identity['optimizer']=a.optimizer
    identity['batch_size']=a.batch_size
    identity['compilation_cache']=str((a.compilation_cache or a.out/'jax-cache').resolve())
    identity['res_w_rules']=json.loads(a.res_w_rules.read_text()) if a.res_w_rules else None
    identity['profile_normalizations']=a.profile_normalizations
    identity['trust_metric']=a.trust_metric
    from dataclasses import asdict
    identity['trust_policy']=asdict(trust_region.Policy())
    identity=json.loads(json.dumps(identity))
    seed=restart_seed(a.start_from,identity,a.start_step) if a.start_from else None
    if seed:identity['start_from']=seed
    if a.start_parameters:
        seed=parameter_seed(a.start_parameters,identity);identity['start_parameters']=seed
    if a.resume_from:
        previous=json.loads((a.resume_from/'identity.json').read_text())
        for key in ('spec','centers','pdf_floor_branch','rules','join_strides','fold_options','res_preparation','dis_x_rules','adaptive_dis','optimizer','batch_size','res_w_rules','profile_normalizations','trust_metric','trust_policy','fit_level','data','assets','indices','constraints','sources','driver','jax'):
            if identity[key]!=previous[key]:raise ValueError('Incompatible resume dependency: '+key)
        identity['resume_from']=dict(path=str(a.resume_from.resolve()),identity=digest(a.resume_from/'identity.json'),history=digest(a.resume_from/'history.json'))
    path=a.out/'identity.json'
    if path.exists() and json.loads(path.read_text())!=identity:raise ValueError('Run identity changed; use fresh output')
    if not path.exists() and any(a.out.iterdir()):raise ValueError('Unidentified output; preserve it and choose a fresh directory')
    if not path.exists() and a.resume_from:
        for name in ('evaluations','jax-cache'):
            if (a.resume_from/name).exists():shutil.copytree(a.resume_from/name,a.out/name)
        for name in ('history.json','optimizer-state.json','trust-trials.jsonl','initial-refinement.json','finite-difference-step-0.json'):
            if (a.resume_from/name).exists():shutil.copy2(a.resume_from/name,a.out/name)
    save(path,identity);jax.config.update('jax_compilation_cache_dir',identity['compilation_cache'])
    evaluator=Evaluator(data,model,bound,a.out,rules,a.workers,identity['join_strides'],**evaluator_options(identity));branches=SmoothBranches(bound,model,evaluator.points)
    def project(z):
        z=constraints.project(z);branches.select(z);return constraints.project(branches.project(z))
    z0=project(np.zeros(len(spec.free)))
    starting_z=np.asarray(seed['entry']['z']) if seed else z0
    if seed and (not constraints.check(starting_z)['passed'] or
                 not np.array_equal(project(starting_z),starting_z)):
        raise ValueError('Restart parameters require projection; preserve and inspect the source checkpoint')
    hp=a.out/'history.json';history=json.loads(hp.read_text()) if hp.exists() else []
    if history and history[-1]['step']>a.steps:raise ValueError('Cannot rewind a later checkpoint with a smaller step budget')
    with progress('Validate initial all-XML quadrature'):
        if not (a.out/'initial-refinement.json').exists():refinement(evaluator,starting_z,a.out/'initial-refinement.json')
        elif not json.loads((a.out/'initial-refinement.json').read_text())['passed']:raise RuntimeError('Failed initial refinement')
    z=np.asarray(history[-1]['z']) if history else starting_z
    with progress('Evaluate full 36-control objective'):objective,g,values,jac=evaluator.objective(z)
    if history and not np.isclose(objective,history[-1]['chi2_per_point'],rtol=1e-12):raise ValueError('Resume loss changed')
    state=trust_region.State.from_dict(history[-1]['trust_state']) if history and 'trust_state' in history[-1] else (trust_region.State.from_dict(seed['entry']['trust_state']) if seed else trust_region.State())
    controller_path=a.out/'optimizer-state.json'
    if controller_path.exists():
        checkpoint=json.loads(controller_path.read_text())
        if history and checkpoint['base_step']==history[-1]['step'] and np.array_equal(checkpoint['base_z'],z) and not checkpoint['assessment']['accept']:
            state=trust_region.State.from_dict(checkpoint['assessment']['state'])
    profiler=None;profile_jac=None;profile_receipt=None
    if a.profile_normalizations:
        from genie_diff_scanner.inference.profiled_c12 import ProfiledEvaluator
        profiler=ProfiledEvaluator(evaluator)
    def record(step,seconds,trials,alpha,**extra):
        check=constraints.check(z)
        if not check['passed']:raise RuntimeError('Incompatible accepted point')
        history.append(dict(step=step,z=z.tolist(),theta=np.asarray(bound.physical(z)).tolist(),gradient=g.tolist(),chi2_per_point=objective,seconds=seconds,line_search_trials=trials,alpha=alpha,native_compatibility=check,trust_state=state.to_dict(),**extra))
        save(hp,history);print(f'ACCEPTED {step}: chi2/N={objective:.9f}, {seconds:.1f} s',flush=True)
    if not history:record(0,0.,0,0.,**(dict(kind='numerical_restart',source_step=seed['entry']['step']) if seed else {}))
    if a.validate_only:return
    if profiler and a.steps>0 and not history[-1].get('profile_fallback',False):
        start=time.perf_counter()
        with progress('Solve three fitted component normalizations'):loss,pg,pv,pj=profiler.objective(z)
        if not constraints.check(profiler.last_z)['passed']:raise RuntimeError('Profiled scales violate native constraints')
        profile_jac=profiler.last_outer_jacobian;profile_receipt=profiler.receipt
        if history[-1]['step']==0:
            if loss>objective+1e-12*max(1.,objective):raise RuntimeError('Normalization solve increased objective')
            z=profiler.last_z;objective,g,values,jac=loss,pg,pv,pj
            record(1,time.perf_counter()-start,0,1.,kind='normalization_profile',profile=profile_receipt)
        elif not np.allclose(profiler.last_z,z,rtol=0,atol=1e-7):raise ValueError('Resume profiling changed fitted scales')
    memory=[]
    for x,y in zip(history,history[1:]):memory=lbfgs.update(memory,np.asarray(y['z'])-x['z'],np.asarray(y['gradient'])-x['gradient'])
    reason='step_budget'
    for step in range(history[-1]['step']+1,a.steps+1):
        start=time.perf_counter()
        if a.optimizer=='adaptive-gauss-newton':
            error=data['error_random_nb_sr_GeV'];residual=(values.sum(axis=1)-data['xsec_nb_sr_GeV'])/error
            use_profile=profiler is not None and profile_jac is not None
            outer=profiler.outer_indices if use_profile else np.arange(len(z))
            weighted=profile_jac if use_profile else jac.sum(axis=1)/error[:,None]
            metric=gauss_newton.sensitivity_metric(weighted) if a.trust_metric=='sensitivity' else np.ones(len(outer))
            accepted=False
            for trial in range(20):
                proposal=gauss_newton.solve(residual,weighted,radius=state.radius,metric=metric,damping=state.damping)
                direction=np.zeros_like(z);direction[outer]=proposal.step
                candidate=project(z+direction);actual=(candidate-z)[outer]
                predicted=gauss_newton.predicted_reduction(residual,weighted,actual)
                if 0<predicted<=trust_region.prediction_floor(residual):reason='prediction_below_precision';break
                trial_residual=None;trial_start=time.perf_counter();failure=None
                if predicted>0 and constraints.check(candidate)['passed']:
                    try:
                        with progress(f'Step {step}, trust trial {trial+1}'):
                            loss,newg,newvalues,newjac=(profiler if use_profile else evaluator).objective(candidate,True)
                        if use_profile:
                            candidate=profiler.last_z
                            newprofile_jac=profiler.last_outer_jacobian;newprofile_receipt=profiler.receipt
                        if not constraints.check(candidate)['passed']:raise ValueError('Profiled candidate violates native constraints')
                        actual=(candidate-z)[outer]
                        trial_residual=(newvalues.sum(axis=1)-data['xsec_nb_sr_GeV'])/error
                    except ValueError as exc:failure=str(exc)
                assessment=trust_region.assess(state,residual,weighted,actual,trial_residual,metric=metric,step_damping=proposal.damping)
                receipt=dict(base_step=history[-1]['step'],trial=trial+1,base_z=z.tolist(),candidate_z=candidate.tolist(),
                    state_before=state.to_dict(),assessment=assessment.to_dict(),rank=proposal.rank,
                    profiled=use_profile,seconds=time.perf_counter()-trial_start,failure=failure)
                with (a.out/'trust-trials.jsonl').open('a') as stream:stream.write(json.dumps(receipt)+'\n')
                save(controller_path,receipt)
                state=assessment.state
                print(f'TRUST {step}/{trial+1}: {assessment.reason}, rho={assessment.rho}, radius={state.radius:.4g}',flush=True)
                if assessment.accept:
                    z=candidate;objective,g,values,jac=loss,newg,newvalues,newjac
                    if use_profile:profile_jac,profile_receipt=newprofile_jac,newprofile_receipt
                    record(step,time.perf_counter()-start,trial+1,1.,kind='adaptive_gauss_newton',profile=profile_receipt,profile_fallback=bool(profiler and not use_profile),trust_assessment=assessment.to_dict())
                    accepted=True;break
                if assessment.reason=='prediction_below_precision':reason=assessment.reason;break
            if not accepted:
                if reason=='step_budget':reason='trust_region_stalled'
                break
        else:
            if a.optimizer=='gauss-newton':
                error=data['error_random_nb_sr_GeV']
                direction=gauss_newton.direction((values.sum(axis=1)-data['xsec_nb_sr_GeV'])/error,jac.sum(axis=1)/error[:,None],radius=2.)
            else:direction=lbfgs.direction(g,memory)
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
    summary=dict(steps=history[-1]['step'],optimizer=a.optimizer,profile_normalizations=a.profile_normalizations,trust_state=state.to_dict(),stop_reason=reason,convergence_claim=False,initial_chi2_per_point=history[0]['chi2_per_point'],final_chi2_per_point=objective,parameters={c.name:float(v) for c,v in zip(spec.free,bound.physical(z))},fit_bounds={c.name:dict(lower=c.lower,upper=c.upper) for c in spec.free},fit_quality=quality['global'],active_bounds=active,active_constraints=physical,descent_seconds=sum(x['seconds'] for x in history),final_refinement=ref,native_compatibility=constraints.check(z))
    save(a.out/'summary.json',summary);print('Completed',json.dumps(summary),flush=True)

if __name__=='__main__':main()
