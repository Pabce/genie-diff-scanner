#!/usr/bin/env python3
"""Value, moving-boundary gradient and timing checks on prepared native measures."""
import argparse,json,time,ast
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.observables import c12,cut_density_c12 as cut
from genie_diff_scanner.inference.fit_spec import FitSpec
from genie_diff_scanner.inference.preparation import FAST_XML
from benchmark_xml_fit import digest,save
from validation_progress import progress


def load(preparation):
 identity=json.loads((preparation/'identity.json').read_text())
 root=Path(__file__).resolve().parents[1]
 # This consumer/planner is not imported by native density preparation. Its
 # later route wiring does not invalidate the already computed quadrature.
 for path,sha in identity['source'].items():
  if path=='src/genie_diff_scanner/inference/preparation.py':continue
  if digest(root/path)==sha:continue
  if path=='src/genie_diff_scanner/numerics/cut_measure.py':
   old=preparation/'source-before-consumer-change/cut_measure.py'
   if digest(old)!=sha:raise ValueError('Unverified preparation source archive')
   def tree(text):return [ast.dump(n,include_attributes=False) for n in ast.parse(text).body if not isinstance(n,ast.FunctionDef) or n.name!='joined']
   if tree(old.read_text())==tree((root/path).read_text()):continue
  raise ValueError('Preparation dependency changed: '+path)
 for path,sha in identity['assets'].items():
  if digest(path)!=sha:raise ValueError('Asset changed')
 if digest(identity['data']['path'])!=identity['data']['sha256']:raise ValueError('Data changed')
 data=np.genfromtxt(identity['data']['path'],delimiter=',',names=True)
 model,_=c12.load(next(Path(x).parent for x in identity['assets'] if x.endswith('MEC_EM.dat')),next(x for x in identity['assets'] if x.endswith('.LHgrid')),qe_asset_policy='g21_verified_zero_tail')
 plans=[]
 for level in [0,1]:
  points=[]
  for i in identity['indices']:
   path=preparation/f'level-{level}'/f'point-{i:03d}.npz'
   if digest(path)!=json.loads(path.with_suffix('.json').read_text())['sha256']:raise ValueError('Bad preparation checkpoint')
   points.append(cut.load_point(path))
  plans.append(cut.assemble(points))
 return data[identity['indices']],model,plans,identity


def functions(data,spec):
 bound=spec.bind()
 unsupported={c.name for c in bound.controls}-FAST_XML
 if unsupported:raise ValueError('This benchmark would freeze selected dependencies: '+', '.join(sorted(unsupported))+'. Use inference.preparation.prepare for the general fold.')
 if any(c.prior_sigma is not None for c in spec.free):raise ValueError('This diagnostic benchmark has no priors; use the generic fitting API for priors')
 points=jnp.asarray(np.stack([data['E_GeV'],data['E_GeV']-data['omega_GeV'],np.cos(np.deg2rad(data['theta_deg']))],axis=1))
 def components(plan,model,z):
  p=bound.unpack(z);inelastic=cut.values(plan,p)
  tensors,status=jax.vmap(lambda point:c12._tensors(model,p,*point))(points)
  good=(status[:,0]<=2)&(status[:,1]==0)
  from genie_diff_scanner.observables import inelastic_c12 as fold
  good &= jax.vmap(lambda point:fold.valid(p.inelastic,*point)&~fold.nonsmooth(p.inelastic,*point,'scanner_cached',include_pdf_floor=False))(points)
  return jnp.where((bound.valid(z)&good)[:,None],jnp.concatenate([tensors,inelastic],axis=1),jnp.nan)
 def loss(plan,model,z):return jnp.mean(((components(plan,model,z).sum(axis=1)/(2*jnp.pi)-data['xsec_nb_sr_GeV'])/data['error_random_nb_sr_GeV'])**2)
 return bound,jax.jit(components),jax.jit(jax.jacfwd(components,argnums=2)),jax.jit(loss),jax.jit(jax.value_and_grad(loss,argnums=2))


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preparation',type=Path,required=True);ap.add_argument('--spec',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 with progress('Load Gaussian measures'):data,model,plans,identity=load(a.preparation)
 spec=FitSpec.from_dict(json.loads(a.spec.read_text()));bound,value,jac,loss,vg=functions(data,spec)
 z0=jnp.zeros(len(spec.free));errors=data['error_random_nb_sr_GeV'];start=time.perf_counter()
 with progress('Compile cut values and derivatives'):
  for p in plans:jax.block_until_ready((value(p,model,z0),jac(p,model,z0),vg(p,model,z0)))
 print('Compilation',time.perf_counter()-start,flush=True)
 reports=[];cut_index=next(i for i,c in enumerate(spec.free) if c.name=='Wcut')
 for wc in [1.7,1.69,1.6865,1.67,1.64,1.6,1.5,1.3,1.1]:
  z=z0.at[cut_index].set((wc-bound.centers[cut_index])/spec.free[cut_index].scale)
  va,vb=[np.asarray(value(p,model,z)) for p in plans];ga,gb=[np.asarray(jac(p,model,z)) for p in plans]
  dv=abs(va-vb)/(2*np.pi*errors[:,None]);dg=abs(ga-gb)/(2*np.pi*errors[:,None,None])
  fd=[]
  for h in [1e-5,3e-6]:
   delta=jnp.zeros_like(z).at[cut_index].set(h)
   fd.append((np.asarray(value(plans[1],model,z+delta))-np.asarray(value(plans[1],model,z-delta)))/(2*h))
  diff=abs(fd[-1]-gb[:,:,cut_index])/(2*np.pi*errors[:,None])
  rec=dict(Wcut=wc,max_value_sigma=float(dv.max()),max_gradient_sigma=float(dg.max()),worst_value_point=int(np.unravel_index(dv.argmax(),dv.shape)[0]),worst_gradient_point=int(np.unravel_index(dg.argmax(),dg.shape)[0]),max_fd_sigma=float(diff.max()),passed=bool(np.isfinite(vb).all() and np.isfinite(gb).all() and dv.max()<.02 and dg.max()<.02 and diff.max()<.002))
  reports.append(rec);save(a.out/'checks.json',reports);print(rec,flush=True)
 timings=[]
 for _ in range(20):
  start=time.perf_counter();jax.block_until_ready(vg(plans[1],model,z0));timings.append(time.perf_counter()-start)
 save(a.out/'timing.json',dict(loss_gradient_seconds=timings,plan_bytes=[sum(x.nbytes for x in jax.tree.leaves(p)) for p in plans]))
 with np.load('audit/xml-descent-2026-10-30/expanded-v2/predictions.npz') as prior:
  delta=(np.asarray(value(plans[1],model,z0))/(2*np.pi)-prior['initial'])/errors[:,None]
 save(a.out/'previous-nominal.json',dict(max_error_sigma=float(abs(delta).max()),passed=bool(abs(delta).max()<.02)))
 print('Median loss/gradient ms',np.median(timings)*1000,flush=True)
 if not all(r['passed'] for r in reports):raise RuntimeError('Some cut regimes need more refinement')

if __name__=='__main__':main()
