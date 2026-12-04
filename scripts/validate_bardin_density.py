#!/usr/bin/env python3
"""Bardin broad support matrix and live-energy/y native finite differences."""
import argparse,fcntl,json,threading,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
stop=threading.Event()
def pulse():
 while not stop.wait(20):print('Bardin density qualification waiting/running; rules and FD batches checkpointed',flush=True)
threading.Thread(target=pulse,daemon=True).start()
try:
 with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
  print('Bardin density qualification waiting for slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
  import jax
  jax.config.update('jax_enable_x64',True)
  import jax.numpy as jnp
  import numpy as np
  from direct_native_campaign import DirectCampaign,sha
  from genie_diff_scanner.inventory.native import atomic_json
  from genie_diff_scanner.models import bardin_imd as b
  ap=argparse.ArgumentParser();ap.add_argument('--output',required=True,type=Path);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
  base=ROOT/'audit/full-port-execution-2026-10-31/bardin';audit=json.loads((base/'source-v1/findings.json').read_text());seed=json.loads((base/'native-diagnostic-v1/density-native.json').read_text())
  c=b.Constants(**seed['metadata']['constants']);fm=seed['values'][0]['final_mass'];me,mm,gf,alpha=c
  native=DirectCampaign(out,ROOT/'out/reference/bardin',[Path(p) for p in audit['source_hashes']]+[ROOT/'reference/bardin.cxx',ROOT/'out/reference/bardin-build-command.json'],genie=Path('/Users/pbarham/opt/genie-dev'),native_profile='ordinary_Bardin_factory; exact_compiled_Li2_observer_and_direct_IMD_y')
  sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'src/genie_diff_scanner/models/bardin_imd.py']}
  gates=dict(value_scaled=2e-8,gradient_scaled=2e-5,rule_refinement_scaled=1e-9)
  atomic_json(out/'budgets.json',gates)
  threshold=.5*(mm*mm-me*me)/me
  energies=[5.,10.,np.nextafter(threshold,-np.inf),threshold,np.nextafter(threshold,np.inf),threshold*(1+1e-4),11.,12.,20.,100.,1e4,1e6]
  rows=[];kinds=[]
  for energy in energies:
   re=.5*me/energy;r=(mm*mm/(me*me))*re;lo=1-min(1+re+r*re/(1+re),1-1e-5);hi=1-(fm*fm+me*me)/(2*me*energy)-1e-6
   points=[('interior',lo+(hi-lo)*f) for f in (1e-6,.001,.01,.1,.5,.9,.99,.999,1-1e-6)]
   for edge in (0.,1e-6,lo,hi,1-r-re,1.):
    # Native text extraction rejects subnormal tokens at zero. These two
    # outside-support sentinels use the smallest normal value instead.
    below=np.nextafter(edge,-np.inf) if edge else -np.finfo(float).tiny
    above=np.nextafter(edge,np.inf) if edge else np.finfo(float).tiny
    points += [('boundary',below),('boundary',edge),('boundary',above)]
   for target,free in ((1000010010,0),(1000060120,0),(1000260560,0),(1000060120,1)):
    for kind,y in points:rows.append([target,energy,float(y),free,0]);kinds.append(kind)
  raw=native('DENSITY',rows);assert all(v['target_Z']==(a[0]//10000)%1000 for a,v in zip(rows,raw[1:]))
  expected=np.array([r['value'] for r in raw[1:]]);electrons=np.array([1 if a[3] else v['target_Z'] for a,v in zip(rows,raw[1:])]);a=np.array(rows)
  scale=np.maximum(abs(expected),2*gf*gf*me*a[:,1]*electrons/np.pi*1e-8)
  atomic_json(out/'matrix-native.json',dict(rows=rows,kinds=kinds,metadata=raw[0],values=raw[1:]))
  results=[]
  for order in (32,64,128):
   fn=jax.jit(jax.vmap(lambda e,y,n:b.density({},e,y,electrons=n,constants=c,final_mass=fm,li2_order=order)))
   values=np.asarray(fn(a[:,1],a[:,2],electrons));errors=abs(values-expected)/scale;interior=np.array(kinds)=='interior'
   record=dict(order=order,values=values.tolist(),max_scaled_error=float(np.max(errors)),max_interior_scaled_error=float(np.max(errors[interior])),worst_index=int(np.argmax(errors)),support_mismatches=np.flatnonzero((values==0)!=(expected==0)).tolist())
   results.append(record);atomic_json(out/f'rule-{order}.json',record);print('Bardin rule',order,'max',record['max_scaled_error'],'interior',record['max_interior_scaled_error'],'support mismatches',len(record['support_mismatches']),flush=True)
   fcntl.flock(lock,fcntl.LOCK_UN);time.sleep(2);fcntl.flock(lock,fcntl.LOCK_EX)
  # Independent native stencils hold each other physical coordinate fixed.
  selected=[]
  for e in (11.,12.,20.,100.,1e4,1e6):
   lo,hi,_=b.support(e,constants=c,final_mass=fm)
   for f in (.01,.5,.99):selected.append([e,float(lo+(hi-lo)*f)])
  selected=np.asarray(selected);pfn=jax.jit(jax.vmap(lambda q:b.density({},q[0],q[1],constants=c,final_mass=fm,li2_order=128)))
  jac=np.asarray(jax.vmap(jax.jacfwd(lambda q:b.density({},q[0],q[1],constants=c,final_mass=fm,li2_order=128)))(jnp.asarray(selected)))
  value=np.asarray(pfn(selected));checks=[]
  for col,name in enumerate(('energy','y')):
   for fraction in (2e-5,5e-6):
    steps=fraction*(selected[:,0] if col==0 else np.minimum(selected[:,1]-1e-5,1-(fm*fm+me*me)/(2*me*selected[:,0])-1e-6-selected[:,1]))
    pair=[]
    for sign in (-1,1):
     q=selected.copy();q[:,col]+=sign*steps;rr=native('DENSITY',[[1000010010,float(e),float(y),0,0] for e,y in q]);assert all(r['target_Z']==1 for r in rr[1:]);pair.append(np.array([r['value'] for r in rr[1:]]))
    fd=(pair[1]-pair[0])/(2*steps);natural=selected[:,0] if col==0 else np.ones(len(selected));error=abs(fd-jac[:,col])*natural/np.maximum(abs(value),1e-24)
    record=dict(coordinate=name,fraction=fraction,max_scaled_error=float(np.max(error)),worst_index=int(np.argmax(error)),errors=error.tolist(),native_fd=fd.tolist(),ad=jac[:,col].tolist())
    checks.append(record);atomic_json(out/'gradient-progress.json',checks);print('Bardin FD',name,fraction,'max',record['max_scaled_error'],flush=True)
    fcntl.flock(lock,fcntl.LOCK_UN);time.sleep(2);fcntl.flock(lock,fcntl.LOCK_EX)
  refinement=float(np.max(abs(np.array(results[-1]['values'])-np.array(results[-2]['values']))/scale))
  assert sources=={p:sha(ROOT/p) for p in sources}
  passed=(results[-1]['max_scaled_error']<gates['value_scaled'] and not results[-1]['support_mismatches'] and refinement<gates['rule_refinement_scaled'] and max(c['max_scaled_error'] for c in checks)<gates['gradient_scaled'])
  atomic_json(out/'summary.json',dict(passed=passed,points=len(rows),sources=sources,gates=gates,refinement_64_128=refinement,gradient_checks=checks,native_identity=native.identity_hash,native_new=native.calls,native_reused=native.cached,
    domain='Diagnostic matrix E5 to1e6 GeV; point value and E/y gradients only; no promotion beyond passing subset'))
finally:stop.set()
