#!/usr/bin/env python3
"""Checkpointed Bardin deterministic native-density integrals and shape AD."""
import argparse,fcntl,json,threading,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
stop=threading.Event()
def pulse():
 while not stop.wait(20):print('Bardin integrals waiting/running; each rule/profile checkpointed',flush=True)
threading.Thread(target=pulse,daemon=True).start()
try:
 with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
  print('Bardin integrals waiting for slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
  import jax
  jax.config.update('jax_enable_x64',True)
  import jax.numpy as jnp
  import numpy as np
  from direct_native_campaign import DirectCampaign,sha
  from genie_diff_scanner.inventory.native import atomic_json
  from genie_diff_scanner.models import bardin_imd as b,bardin_integrals as bi
  ap=argparse.ArgumentParser();ap.add_argument('--output',required=True,type=Path);ap.add_argument('--reuse-pure',type=Path)
  ap.add_argument('--source-bridge',type=Path);ap.add_argument('--li2-profile',choices=('converged','native_qk31'),default='converged')
  args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
  base=ROOT/'audit/full-port-execution-2026-10-31/bardin';audit=json.loads((base/'source-v1/findings.json').read_text());seed=json.loads((base/'native-diagnostic-v1/density-native.json').read_text());c=b.Constants(**seed['metadata']['constants']);fm=seed['values'][0]['final_mass']
  native=DirectCampaign(out,ROOT/'out/reference/bardin',[Path(p) for p in audit['source_hashes']]+[ROOT/'reference/bardin.cxx',ROOT/'out/reference/bardin-build-command.json'],genie=Path('/Users/pbarham/opt/genie-dev'),native_profile='ordinary_Bardin_factory; exact_compiled_Li2_observer_and_direct_IMD_y')
  sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'src/genie_diff_scanner/models/bardin_imd.py',ROOT/'src/genie_diff_scanner/models/bardin_integrals.py',ROOT/'src/genie_diff_scanner/models/bardin_quadrature.py']}
  identity_path=out/'processing.json'
  if identity_path.exists():assert json.loads(identity_path.read_text())==sources
  atomic_json(identity_path,sources)
  if args.reuse_pure:
   assert args.li2_profile=='converged','A different numerical profile cannot reuse converged calculations'
   old_identity=json.loads((args.reuse_pure/'processing.json').read_text())
   if args.source_bridge:
    bridge=json.loads(args.source_bridge.read_text());assert bridge['passed'] and bridge['all_converged_values_gradients_bit_exact']
    assert bridge['old_sources']==old_identity
    for path in ('src/genie_diff_scanner/models/bardin_imd.py','src/genie_diff_scanner/models/bardin_integrals.py','src/genie_diff_scanner/models/bardin_quadrature.py'):assert bridge['sources'][path]==sources[path]
    atomic_json(out/'source-bridge.json',dict(path=str(args.source_bridge.resolve()),sha256=sha(args.source_bridge)))
   else:
    for path in ('src/genie_diff_scanner/models/bardin_imd.py','src/genie_diff_scanner/models/bardin_integrals.py'):assert old_identity[path]==sources[path]
  profile=dict(li2_profile=args.li2_profile,li2_order=128,native_mesh_split=args.li2_profile=='native_qk31',fd_policy='threshold-distance/quarter-endpoint-distance-v1')
  profile_path=out/'numerical-profile.json'
  if profile_path.exists():assert json.loads(profile_path.read_text())==profile
  atomic_json(profile_path,profile)
  gates=dict(native_density_integral=2e-8,value_refinement=2e-8,gradient_refinement=2e-6,native_gradient=2e-5,native_adaptive_total=5e-4)
  atomic_json(out/'budgets.json',gates)
  profiles=[(11.,0.,1.),(20.,0.,1.),(100.,0.,1.),(1e4,0.,1.),(20.,.05,.2),(100.,.1,.7)]
  def release():
   fcntl.flock(lock,fcntl.LOCK_UN);time.sleep(2);print('Bardin integral waiting for next slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
   assert sources=={p:sha(ROOT/p) for p in sources}
  def native_integral(q,order,label):
   y,w=bi.nodes(*q,order=order,constants=c,final_mass=fm,li2_profile=args.li2_profile);yy,ww=np.asarray(y),np.asarray(w)
   rows=[[1000010010,float(q[0]),float(y),0,0] for y in yy]
   raw=native('DENSITY',rows);assert all(r['target_Z']==1 for r in raw[1:]);value=float(ww@np.asarray([r['value'] for r in raw[1:]]))
   atomic_json(out/(label+'-native.json'),dict(parameters=list(map(float,q)),order=order,value=value,nodes=yy.tolist(),weights=ww.tolist()))
   return value
  records=[]
  for order in (32,64,128):
   fn=jax.jit(jax.value_and_grad(lambda q:bi.integral({},q[0],q[1],q[2],order=order,li2_order=128,constants=c,final_mass=fm,li2_profile=args.li2_profile)))
   for index,q in enumerate(profiles):
    path=out/f'rule-{order}-profile-{index}.json'
    already_complete=path.exists();recovered_pure=False;calls_before=native.calls
    if path.exists():record=json.loads(path.read_text());print('Resume Bardin integral',order,index,flush=True)
    else:
     t=time.monotonic();recovery=args.reuse_pure/path.name if args.reuse_pure else None
     if recovery and recovery.exists():
      recovered_pure=True
      saved=json.loads(recovery.read_text());assert saved['parameters']==list(q) and saved['order']==order and saved['index']==index
      if args.source_bridge:
       proof=json.loads((args.source_bridge.parent/path.name).read_text())
       assert proof['bit_exact'] and proof['prior_sha256']==sha(recovery)
      value=saved['value'];grad=np.asarray(saved['gradient']);print('Recover pure Bardin result',order,index,flush=True)
     else:value,grad=fn(jnp.array(q));value=float(value);grad=np.asarray(grad)
     nv=native_integral(q,order,f'rule-{order}-profile-{index}')
     record=dict(order=order,index=index,parameters=q,value=value,gradient=grad.tolist(),native_value=nv,native_scaled_error=abs(value-nv)/max(abs(nv),1e-24),seconds=time.monotonic()-t)
     if recovery and recovery.exists():record['pure_recovery']=dict(path=str(recovery.resolve()),sha256=sha(recovery))
     atomic_json(path,record);print('Bardin integral',order,index,'value',value,'native error',record['native_scaled_error'],flush=True)
    records.append(record)
    # Resume verification does no heavy numerical work. Batch these immutable
    # cache checks; newly computed rules/profiles still yield the shared slot.
    if not (already_complete or recovered_pure) or native.calls>calls_before:release()
  fine=[r for r in records if r['order']==128];coarse=[r for r in records if r['order']==64]
  value_change=max(abs(f['value']-c0['value'])/max(abs(f['value']),1e-24) for f,c0 in zip(fine,coarse))
  gradient_change=max(float(np.max(abs(np.array(f['gradient'])-np.array(c0['gradient']))*np.maximum(abs(np.array(f['parameters'])),1.)))/max(abs(f['value']),1e-24) for f,c0 in zip(fine,coarse))
  atomic_json(out/'refinement.json',dict(value_scaled=value_change,gradient_scaled=gradient_change))
  print('Bardin integral refinement',value_change,gradient_change,flush=True)
  # Native Integral copies the interaction, losing the free-electron bit.
  total_rows=[[target,e,.001,free,1] for e in (11.,20.,100.,1e4) for target,free in ((1000010010,0),(1000060120,0),(1000060120,1))]
  totals=native('DENSITY',total_rows);total_checks=[]
  for row,v in zip(total_rows,totals[1:]):
   pure=fine[(11.,20.,100.,1e4).index(row[1])]['value']*v['target_Z'];error=abs(pure-v['native_total'])/max(abs(pure),1e-24)
   total_checks.append(dict(row=row,pure=pure,native=v['native_total'],scaled_error=error))
  atomic_json(out/'native-adaptive-totals.json',dict(metadata=totals[0],checks=total_checks));release()
  checks=[]
  # Refinement is a prerequisite to expensive FD, not evidence from smooth values.
  if value_change<gates['value_refinement'] and gradient_change<gates['gradient_refinement']:
   for index,q in enumerate(profiles):
    for col,name in enumerate(('energy','lower','upper')):
     # Keep stencils inside the local support/clipping branch. Energy steps
     # use threshold distance; finite-bin endpoints use their nearest physical
     # boundary distance. The two fractions still differ by exactly four.
     if col==0:
      threshold=.5*(c.muon_mass*c.muon_mass-c.electron_mass*c.electron_mass)/c.electron_mass
      scale=min(max(abs(q[col]),.1),q[0]-threshold)
     else:
      support_lo,support_hi,_=b.support(q[0],constants=c,final_mass=fm)
      distance=min(abs(q[col]-float(support_lo)),abs(q[col]-float(support_hi)),abs(q[2]-q[1]))
      assert distance>0,'Coincident endpoint needs one-sided derivative disposition'
      scale=min(max(abs(q[col]),.1),.25*distance/2e-4)
     assert scale>0
     for fraction in (2e-4,5e-5):
      step=fraction*scale;pair=[]
      for sign in (-1,1):
       changed=list(q);changed[col]+=sign*step;pair.append(native_integral(changed,128,f'fd-{index}-{name}-{fraction}-{sign}'))
      fd=(pair[1]-pair[0])/(2*step);ad=fine[index]['gradient'][col];error=abs(fd-ad)*max(abs(q[col]),.1)/max(abs(fine[index]['value']),1e-24)
      record=dict(index=index,coordinate=name,fraction=fraction,step=step,step_scale=scale,native_fd=fd,ad=ad,scaled_error=error);checks.append(record);atomic_json(out/'gradient-progress.json',checks)
     print('Bardin integral FD',index,name,'max',max(c0['scaled_error'] for c0 in checks[-2:]),flush=True);release()
  passed=(value_change<gates['value_refinement'] and gradient_change<gates['gradient_refinement'] and max(r['native_scaled_error'] for r in records)<gates['native_density_integral'] and len(checks)==36 and max(c0['scaled_error'] for c0 in checks)<gates['native_gradient'])
  atomic_json(out/'summary.json',dict(passed=passed,li2_profile=args.li2_profile,profiles=profiles,gates=gates,sources=sources,value_refinement=value_change,gradient_refinement=gradient_change,gradient_checks=checks,native_adaptive_passed=max(c0['scaled_error'] for c0 in total_checks)<gates['native_adaptive_total'],native_adaptive_max_scaled_error=max(c0['scaled_error'] for c0 in total_checks),native_identity=native.identity_hash,native_new=native.calls,native_reused=native.cached))
finally:stop.set()
