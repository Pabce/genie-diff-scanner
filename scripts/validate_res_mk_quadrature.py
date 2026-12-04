#!/usr/bin/env python3
"""Resumable native-density MK quadrature comparisons, distinct from GSL totals."""
import argparse,contextlib,fcntl,json,os,time
import threading
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import res_mk as mk,res_mk_integrals as integrals
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from validate_res_mk import inputs,source_closure
ROOT=Path(__file__).resolve().parents[1];GENIE=Path(os.environ.get('GENIE','/Users/pbarham/opt/genie-dev'))

@contextlib.contextmanager
def heavy(label):
 with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
  started=time.monotonic();stop=threading.Event()
  print(f'Waiting for shared compute: {label}',flush=True)
  def heartbeat():
   while not stop.wait(30):print(f'Waiting for shared compute: {label}, {time.monotonic()-started:.0f}s',flush=True)
  watcher=threading.Thread(target=heartbeat,daemon=True);watcher.start()
  try:fcntl.flock(lock,fcntl.LOCK_EX)
  finally:stop.set();watcher.join()
  print(f'Acquired compute: {label}',flush=True)
  try:yield
  finally:fcntl.flock(lock,fcntl.LOCK_UN)
 time.sleep(2)

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--orders',default='12,24,40');parser.add_argument('--xml',action='store_true');parser.add_argument('--xml-order',type=int,default=24);args=parser.parse_args()
 out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);started=time.monotonic();orders=tuple(map(int,args.orders.split(',')))
 build=json.loads((ROOT/'out/reference/res-mk-quadrature-build-receipt.json').read_text());assert build['source_sha256']==sha(ROOT/'reference/res_mk_quadrature.cxx') and build['binary_sha256']==sha(ROOT/'out/reference/res_mk_quadrature')
 source=source_closure()+[ROOT/'reference/res_mk_quadrature.cxx',ROOT/'out/reference/res-mk-quadrature-build-command.json']
 native=DirectCampaign(out,ROOT/'out/reference/res_mk_quadrature',source,genie=GENIE,timeout=240,native_profile='native_XSec_deterministic_W_Q2_pion_quadrature_separate_from_GSL_total')
 cases=[dict(name='CC-native-integrand',channel=2,probe=14,energy=1.5,dimension=6),dict(name='NC-supported-density',channel=4,probe=14,energy=1.5,dimension=7)]
 overrides={'Wcut':1.7,'MK-WMax':1.55}
 def rows(order):return [[c['channel'],c['probe'],c['energy'],order,order,order,0,c['dimension']] for c in cases]
 def call(order,extra=None,locked=False):
  coordinates=rows(order);configuration={**overrides,**(extra or {})}
  request=dict(identity=native.identity_hash,model='NoPauliBlock',rows=coordinates,overrides=configuration)
  # This campaign owns its immutable cache; the helper still verifies all
  # request/output/runtime identities on this read-only path.
  if locked or (native.cache/(digest(request)+'.json')).exists():return native('NoPauliBlock',coordinates,configuration)
  with heavy('MK native quadrature '+str(order)+' '+str(extra or {})):return native('NoPauliBlock',coordinates,configuration)
 base=call(orders[0]);p,c,br=inputs(base[0]);nominal={**p['CC'],**p['NC'],'Wcut':overrides['Wcut']};keys=tuple(sorted(nominal));vector=jnp.array([nominal[k] for k in keys])
 sources={str(f.relative_to(ROOT)):sha(f) for f in [Path(__file__),*[ROOT/'src/genie_diff_scanner/models'/('res_mk'+suffix+'.py') for suffix in ('','_background','_resonance','_integrals','_panels')]]}
 signature=digest(dict(native_identity=native.identity_hash,source=sources,cases=cases,parameters=p,constants=c._asdict(),branching=br,overrides=overrides))
 checkpoint=out/'jax-progress.json';saved=json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(signature=signature,rules={})
 if saved['signature']!=signature:raise ValueError('Processing identity changed; preserve completed work and choose a new output directory')
 def fn(v,case,order):
  cur,_=mk.channel_info(case['channel'],case['probe']);pars={key:v[keys.index(key)] for key in mk.parameter_keys(cur)}
  method=integrals.native_total if case['dimension']==6 else integrals.supported_integral
  return method(pars,case['energy'],channel=case['channel'],probe=case['probe'],constants=c,branching=br,integrator_wcut=v[keys.index('Wcut')],w_order=order,q_order=order,pion_order=order)
 for order in dict.fromkeys((*orders,*((args.xml_order,) if args.xml else ()))):
  result=base if order==orders[0] else call(order)
  rule=saved['rules'].setdefault(str(order),[])
  for i,case in enumerate(cases):
   if i<len(rule):print(f'Resume saved MK rule {order} case {case["name"]}',flush=True);continue
   with heavy('MK JAX rule '+str(order)+' '+case['name']):
    t=time.monotonic();fun=lambda v:fn(v,case,order);value=float(jax.jit(fun)(vector));jac=np.asarray(jax.jit(jax.jacfwd(fun))(vector));assert np.all(np.isfinite(jac))
    expected=result[i+1]['value'];assert result[i+1]['integration_status']==0
    np.testing.assert_allclose(value,expected,rtol=5e-8,atol=1e-27)
    rule.append(dict(case=case,value=value,native=expected,jacobian=jac.tolist(),seconds=time.monotonic()-t,native_evaluations=result[i+1]['evaluations']))
    atomic_json(checkpoint,saved);print(f'MK rule {order} {case["name"]}: {value:.12g}; native relative {abs(value-expected)/abs(expected):.3g}',flush=True);jax.clear_caches()
 refinement=[]
 for a,b in zip(orders[:-1],orders[1:]):
  for i,case in enumerate(cases):
   low,high=saved['rules'][str(a)][i],saved['rules'][str(b)][i];scale=max(abs(high['value']),1e-25);parscale=np.maximum(abs(np.asarray(vector)),1e-4)
   refinement.append(dict(case=case['name'],orders=[a,b],relative_value=abs(high['value']-low['value'])/scale,scaled_gradient=float(np.max(abs(np.array(high['jacobian'])-np.array(low['jacobian']))*parscale/scale))))
 atomic_json(out/'refinement.json',refinement)
 if args.xml:
  rule=saved['rules'][str(args.xml_order)];jac=np.array([r['jacobian'] for r in rule]);values=np.array([r['value'] for r in rule]);scale=np.maximum(abs(values),1e-25);checks=[]
  for ki,key in enumerate(keys):
   cached=True
   for fraction in (5e-5,1.25e-5):
    step=fraction*max(abs(nominal[key]),1e-4)
    for sign in (-1,1):
     request=dict(identity=native.identity_hash,model='NoPauliBlock',rows=rows(args.xml_order),overrides={**overrides,key:nominal[key]+sign*step})
     cached &= (native.cache/(digest(request)+'.json')).exists()
   with contextlib.nullcontext() if cached else heavy('MK XML coordinate '+key):
    for fraction in (5e-5,1.25e-5):
     step=fraction*max(abs(nominal[key]),1e-4);pair=[]
     for sign in (-1,1):pair.append(np.array([r['value'] for r in call(args.xml_order,{key:nominal[key]+sign*step},locked=True)[1:]]))
     fd=(pair[1]-pair[0])/(2*step);error=float(np.max(abs(fd-jac[:,ki])*max(abs(nominal[key]),1e-4)/scale));assert error<2e-4,(key,error)
     checks.append(dict(key=key,step=step,scaled_error=error,ad=jac[:,ki].tolist(),native_fd=fd.tolist()));atomic_json(out/'xml-progress.json',dict(signature=signature,checks=checks))
    print(f'MK integral XML {ki+1}/{len(keys)} {key}: passed',flush=True)
  atomic_json(out/'xml-summary.json',dict(state='passed',keys=keys,checks=checks,maximum_scaled_derivative_error=max(r['scaled_error'] for r in checks),order=args.xml_order))
 atomic_json(out/'summary.json',dict(state='pilot_passed',signature=signature,source_hashes=sources,native_identity_hash=native.identity_hash,orders=orders,cases=cases,keys=keys,refinement=refinement,seconds=time.monotonic()-started,full_total_qualified=False,native_GSL_NC_total_qualified=False,units='GeV^-2 per free hit nucleon'))

if __name__=='__main__':main()
