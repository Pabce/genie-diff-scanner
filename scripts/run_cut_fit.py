#!/usr/bin/env python3
"""Resume the eleven-control descent with native moving-boundary measures."""
import argparse,json,time,resource,platform
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.inference.fit_spec import FitSpec
from genie_diff_scanner.inference.projected_descent import scaled_bounds,projected_step,projected_gradient,feasible_difference
from genie_diff_scanner.inference import lbfgs
from genie_diff_scanner.inference.native_kno import NativeKNOConstraints as Constraints
from genie_diff_scanner.inference.smooth_branches import SmoothBranches
from check_cut_fit import load,functions
from benchmark_xml_fit import digest,save
from fit_quality import report as quality_report
from validation_progress import progress

ROOT=Path(__file__).resolve().parents[1]

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--preparation',type=Path,required=True);ap.add_argument('--spec',type=Path,required=True);ap.add_argument('--start-from',type=Path,help='Omit for a fresh nominal-G21 descent');ap.add_argument('--out',type=Path,required=True);ap.add_argument('--steps',type=int,default=500);ap.add_argument('--optimizer',choices=['gradient','lbfgs'],default='lbfgs');a=ap.parse_args()
 a.out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
 with progress('Load moving-cut preparation'):data,model,plans,prep_identity=load(a.preparation)
 setup=time.perf_counter()-start;spec_data=json.loads(a.spec.read_text());spec=FitSpec.from_dict(spec_data);bound,value,jac,loss,vg=functions(data,spec)
 constraints=Constraints(bound);lower,upper=constraints.lower,constraints.upper;errors=data['error_random_nb_sr_GeV']
 source=dict(steps=0,parameters={c.name:center for c,center in zip(spec.free,bound.centers)})
 source_identity=None;source_path=None
 if a.start_from:
  source_identity=json.loads((a.start_from/'identity.json').read_text());source_path=a.start_from/'summary.json'
  if source_path.exists():source=json.loads(source_path.read_text())
  else:
   source_path=a.start_from/'history.json';last=json.loads(source_path.read_text())[-1]
   source=dict(steps=last['step'],parameters={c['name']:v for c,v in zip(source_identity['spec']['free'],last['theta'])},final_chi2_per_point=last['chi2_per_point'])
  previous_contract=source_identity
  if 'data' not in previous_contract:
   previous_file=Path(source_identity['preparation_path'])/'identity.json'
   if digest(previous_file)!=source_identity['preparation_identity']:raise ValueError('Warm-start preparation identity changed')
   previous_contract=json.loads(previous_file.read_text())
  if previous_contract['data']!=prep_identity['data'] or previous_contract['assets']!=prep_identity['assets']:raise ValueError('Warm-start data/assets changed')
 identity=dict(spec=spec_data,optimizer=a.optimizer,constraints=constraints.receipt(),native_branches=True,data=prep_identity['data'],assets=prep_identity['assets'],preparation_identity=digest(a.preparation/'identity.json'),preparation_path=str(a.preparation.resolve()),start_from=str(a.start_from.resolve()) if a.start_from else 'nominal G21',start_identity=digest(a.start_from/'identity.json') if a.start_from else None,start_checkpoint=digest(source_path) if source_path else None,
 sources={str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/'src').rglob('*.py'))},driver=digest(__file__),harness=digest(ROOT/'scripts/check_cut_fit.py'),jax=jax.__version__)
 ip=a.out/'identity.json'
 if ip.exists() and json.loads(ip.read_text())!=identity:raise ValueError('Run identity mismatch')
 if not ip.exists() and any(a.out.iterdir()):raise ValueError('Unidentified output')
 save(ip,identity);jax.config.update('jax_compilation_cache_dir',str(a.out/'jax-cache'))
 z0=jnp.asarray(np.array([(source['parameters'][c.name]-center)/c.scale for c,center in zip(spec.free,bound.centers)]))
 if not constraints.check(z0)['passed']:raise ValueError('Initial checkpoint violates GENIE compatibility; select a valid checkpoint')
 points=np.stack([data['E_GeV'],data['E_GeV']-data['omega_GeV'],np.cos(np.deg2rad(data['theta_deg']))],axis=1)
 branches=SmoothBranches(bound,model,points);branches.select(z0)
 def project(z):return constraints.project(branches.project(z))
 z0=jnp.asarray(project(z0))
 compile_start=time.perf_counter()
 with progress('Compile moving-cut fit'):
  for p in plans:jax.block_until_ready((value(p,model,z0),jac(p,model,z0),vg(p,model,z0)))
 compile_seconds=time.perf_counter()-compile_start
 def compare(z):
  va,vb=[np.asarray(value(p,model,z)) for p in plans];ga,gb=[np.asarray(jac(p,model,z)) for p in plans]
  dv=abs(va-vb)/(2*np.pi*errors[:,None]);dg=abs(ga-gb)/(2*np.pi*errors[:,None,None])
  return dict(max_value_sigma=float(dv.max()),max_gradient_sigma=float(dg.max()),passed=bool(np.isfinite(vb).all() and np.isfinite(gb).all() and dv.max()<.02 and dg.max()<.02))
 def finite_difference(z,label):
  g=np.asarray(vg(plans[1],model,z)[1]);fd=[];stencils=[]
  for h in (1e-4,1e-5):
   rows=[]
   for i in range(len(z)):
    step=branches.fd_step(i,h)
    rows.append(feasible_difference(lambda x:loss(plans[1],model,jnp.asarray(x)) if branches.contains(x) and constraints.check(x)['passed'] else np.nan,z,i,step))
   fd.append([r[0] for r in rows]);stencils.append([r[1] for r in rows])
  rec=dict(gradient=g.tolist(),finite_differences=fd,stencils=stencils,max_absolute_error=float(np.max(abs(g-np.array(fd[-1])))),passed=bool(np.allclose(g,fd[-1],rtol=2e-3,atol=2e-4)))
  save(a.out/f'finite-difference-{label}.json',rec)
  if not rec['passed']:raise RuntimeError('Whole loss FD failed: '+label)
 check=compare(z0);save(a.out/'initial-refinement.json',check)
 if not check['passed']:raise RuntimeError('Warm start does not refine')
 if not a.start_from:
  parity=dict(start='nominal G21',passed=True)
 elif (a.start_from/'predictions.npz').exists():
  with np.load(a.start_from/'predictions.npz') as old:delta=(np.asarray(value(plans[1],model,z0))/(2*np.pi)-old['final'])/errors[:,None]
  parity=dict(max_error_sigma=float(abs(delta).max()),passed=bool(abs(delta).max()<.02))
 else:
  current=float(loss(plans[1],model,z0));parity=dict(reference_loss=source['final_chi2_per_point'],current_loss=current,passed=bool(np.isclose(current,source['final_chi2_per_point'],rtol=1e-8)))
 save(a.out/'warm-start-parity.json',parity)
 if not parity['passed']:raise RuntimeError('Warm-start checkpoint changed')
 finite_difference(z0,'initial')
 hp=a.out/'history.json';history=json.loads(hp.read_text()) if hp.exists() else [];z=jnp.asarray(history[-1]['z']) if history else z0
 branches.select(z)
 if not constraints.check(z)['passed']:raise ValueError('Resume checkpoint violates GENIE compatibility')
 if not compare(z)['passed']:raise RuntimeError('Resume point fails refinement')
 objective,g=vg(plans[1],model,z);jax.block_until_ready((objective,g))
 if history and not np.isclose(objective,history[-1]['chi2_per_point'],rtol=1e-12):raise RuntimeError('Checkpoint loss changed')
 def record(step,seconds,alpha,trials,kind='smooth_descent'):
  compatibility=constraints.check(z)
  if not compatibility['passed']:raise RuntimeError('Refusing incompatible accepted checkpoint')
  h=dict(step=step,chi2_per_point=float(objective),z=z.tolist(),theta=bound.physical(z).tolist(),gradient=g.tolist(),gradient_norm=float(jnp.linalg.norm(g)),projected_gradient_norm=float(np.linalg.norm(np.asarray(z)-project(np.asarray(z)-np.asarray(g)))),seconds=seconds,alpha=alpha,line_search_trials=trials,kind=kind,native_branch=list(map(float,branches.raw)),native_compatibility=compatibility)
  history.append(h);save(hp,history);print(f'Step {step}: chi2/N={float(objective):.8f}, Wcut={float(bound.unpack(z).inelastic.common.wcut):.7f}, |projected g|={h["projected_gradient_norm"]:.5g}',flush=True)
 if not history:record(0,0.,0.,0)
 memory=[]
 for prev,next_ in zip(history,history[1:]):
  memory=[] if next_.get('kind')=='native_branch_crossing' else lbfgs.update(memory,np.asarray(next_['z'])-prev['z'],np.asarray(next_['gradient'])-prev['gradient'])
 rp=a.out/'periodic-refinement.json';checks=json.loads(rp.read_text()) if rp.exists() else [];reason='step_budget';start=time.perf_counter()
 for step in range(history[-1]['step']+1,a.steps+1):
  t=time.perf_counter();alpha=1. if a.optimizer=='lbfgs' else .1
  crossing=None;neighbor_checks=[]
  if branches.active(np.asarray(z)):
   for test in branches.neighbors(z):
    try:test=constraints.project(test)
    except ValueError:continue
    if not constraints.check(test)['passed']:continue
    test_value=float(loss(plans[1],model,jnp.asarray(test)))
    neighbor_checks.append(dict(Wcut=branches.physical(test),loss=test_value))
    if np.isfinite(test_value) and test_value<float(objective)-1e-10 and (crossing is None or test_value<crossing[0]):crossing=(test_value,test)
   save(a.out/'last-neighbor-check.json',dict(step=step,checks=neighbor_checks))
  direction=lbfgs.direction(g,memory) if a.optimizer=='lbfgs' else -np.asarray(g)
  feasible=project(np.asarray(z)+direction)-np.asarray(z)
  if float(g@feasible)>=0:direction=-np.asarray(g);memory=[]
  if crossing is not None:
   candidate=jnp.asarray(crossing[1]);branches.select(candidate);memory=[];trial=len(neighbor_checks)-1;alpha=0.
  else:
   for trial in range(30):
    try:candidate=jnp.asarray(project(np.asarray(z)+alpha*direction))
    except ValueError:alpha*=.5;continue
    if not constraints.check(candidate)['passed']:alpha*=.5;continue
    v=loss(plans[1],model,candidate);slope=float(g@(candidate-z))
    if slope<0 and np.isfinite(v) and float(v)<=float(objective)+1e-4*slope:break
    alpha*=.5
   else:reason='line_search_stalled';break
  old_z=z;old_g=g;z=candidate;objective,g=vg(plans[1],model,z);jax.block_until_ready((objective,g))
  if crossing is None:memory=lbfgs.update(memory,np.asarray(z-old_z),np.asarray(g-old_g))
  if not np.isfinite(g).all():raise RuntimeError('Nonfinite accepted gradient')
  record(step,time.perf_counter()-t,alpha,trial+1,'native_branch_crossing' if crossing is not None else 'smooth_descent')
  if step%5==0:
   check=compare(z);check['step']=step;checks.append(check);save(rp,checks)
   if not check['passed']:raise RuntimeError('Refinement failed; keep checkpoint for numerical repair')
  if history[-1]['projected_gradient_norm']<1e-6:
   # Evaluate neighboring branches on the next iteration before stopping.
   if not branches.active(np.asarray(z)):reason='projected_gradient_tolerance';break
   if crossing is None and neighbor_checks:reason='stationary_within_native_branch';break
 wall=time.perf_counter()-start;check=compare(z);save(a.out/'final-refinement.json',check)
 if not check['passed']:raise RuntimeError('Endpoint refinement failed')
 finite_difference(z,'final');timings=[]
 for _ in range(20):
  t=time.perf_counter();jax.block_until_ready(vg(plans[1],model,z));timings.append(time.perf_counter()-t)
 final=np.asarray(value(plans[1],model,z))/(2*np.pi);nominal=np.asarray(value(plans[1],model,jnp.zeros_like(z)))/(2*np.pi)
 weighted=np.asarray(jac(plans[1],model,z)).sum(axis=1)/(2*np.pi*errors[:,None]);np.save(a.out/'weighted-residual-jacobian.npy',weighted)
 quality=quality_report(data,final.sum(axis=1),weighted);active=[]
 for c,x in zip(spec.free,np.asarray(bound.physical(z))):
  for label,limit in [('lower',c.lower),('upper',c.upper)]:
   if limit is not None and abs(x-limit)<1e-7*c.scale:active.append(dict(name=c.name,bound=label,value=float(x)))
 quality['checked_active_bounds']=active
 physical_active=constraints.active(np.asarray(z))+branches.active(np.asarray(z));quality['checked_active_constraints']=physical_active
 if active or physical_active:
  original=quality;normals=[np.eye(len(z))[i] for i,c in enumerate(spec.free) if c.name in {x['name'] for x in active}]+[np.array(c['normal']) for c in physical_active]
  _,singular,vt=np.linalg.svd(np.array(normals),full_matrices=True);rank=int(np.sum(singular>1e-10*singular[0]));tangent=vt[rank:].T
  quality=quality_report(data,final.sum(axis=1),weighted@tangent);quality.update(checked_active_bounds=active,checked_active_constraints=physical_active,unconstrained_diagnostic=original,interpretation='local-linear dof conditional on the tangent of fixed active constraints')
 save(a.out/'fit-quality.json',quality)
 u,s,vh=np.linalg.svd(weighted,full_matrices=False);save(a.out/'identifiability.json',dict(singular_values=s.tolist(),right_singular_vectors=vh.tolist(),ranks={str(t):int(np.sum(s>t*s[0])) for t in (1e-10,1e-8,1e-6)},parameter_names=[c.name for c in spec.free]))
 np.savez(a.out/'predictions.npz',data=data,initial=nominal,final=final)
 summary=dict(steps=history[-1]['step'],optimizer=a.optimizer,stop_reason=reason,convergence_claim=reason=='projected_gradient_tolerance',native_compatibility=constraints.check(z),initial_chi2_per_point=history[0]['chi2_per_point'],final_chi2_per_point=float(objective),
 parameters={c.name:float(x) for c,x in zip(spec.free,bound.physical(z))},fit_bounds={c.name:dict(lower=c.lower,upper=c.upper) for c in spec.free},
 cut_floor=None,fit_quality=quality['global'],active_bounds=active,active_constraints=physical_active,fit_wall_seconds_including_refinement=wall,descent_seconds=sum(r['seconds'] for r in history),
 scalar_loss_gradient_seconds=timings,assembly_seconds=setup,compilation_seconds=compile_seconds,plan_bytes=[sum(x.nbytes for x in jax.tree.leaves(p)) for p in plans],
 peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if platform.system()=='Darwin' else 1024),initial_source_step=source['steps'],final_refinement=check)
 save(a.out/'summary.json',summary);print('Moving-cut fit complete',json.dumps(summary),flush=True)

if __name__=='__main__':main()
