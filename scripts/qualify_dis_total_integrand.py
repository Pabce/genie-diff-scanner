#!/usr/bin/env python3
"""Check the explicit fresh-DIS-total density and its separately resolved child."""
import argparse,fcntl,threading,time,math
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
import numpy as np
from validate_dis_general import ROOT,GENIE,source_files,parameters,options
from direct_native_campaign import DirectCampaign,sha
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.assets.grv98 import load,prepare
from genie_diff_scanner.core import Target,Current
from genie_diff_scanner.models import dis_native_total as total,charm_dis


def predictor(grid,rows,raw):
 groups={}
 for i,(row,result) in enumerate(zip(rows,raw[1:])):
  t,h,p,c,e,x,y,q,sea,assume,nonuc,mass,skip,dototal=row
  key=(t,h,p,c,q,sea,mass,result['lepton_mass'],result['em_q2_min'])
  groups.setdefault(key,[]).append((i,e,x,y))
 compiled=[]
 for key,items in groups.items():
  t,h,p,c,q,sea,mass,ml,cut=key;opts=dict(target=Target(t,(t//10)%1000,(t//10000)%1000),hit_pdg=h,probe_pdg=p,current=(Current.EM,Current.CC,Current.NC)[c],mass=mass,lepton_mass=ml,hit_quark=(q,bool(sea)) if q else None,**options(raw[0],'QPM'))
  opts['phase_space']=opts['phase_space']._replace(em_q2_min=cut)
  def build(opts):
   def point(par,e,x,y):
    v=total.qpm_fresh_integrand(grid,par,e,x,y,**opts)
    common={k:opts[k] for k in ('target','hit_pdg','mass','lepton_mass','hit_quark','phase_space')}
    common.update(nucleon_mass=.938272081 if opts['hit_pdg']==2212 else .939565413,pdf_model=opts['charm_pdf_model'])
    if opts['current']==Current.EM:
     child=total._em_charm(grid,par,e,x,y,constants=opts['constants'],**common)
    else:
     child=charm_dis.aivazis_dxy(grid,dict(charm=par['charm'],pdf=par['charm_pdf']),e,x,y,current=opts['current'],probe_pdg=opts['probe_pdg'],constants=charm_dis.Constants(opts['constants'].gf,opts['constants'].w_mass),**common)
    return jnp.stack((v,child))
   return jax.jit(jax.vmap(point,in_axes=(None,0,0,0)))
  a=np.asarray(items);compiled.append((a[:,0].astype(int),jnp.array(a[:,1]),jnp.array(a[:,2]),jnp.array(a[:,3]),build(opts)))
 def fn(par):
  result=jnp.zeros((len(rows),2))
  for index,e,x,y,fn in compiled:result=result.at[index].set(fn(par,e,x,y))
  return result
 return fn



def slow_topology(grid,par,rows,raw):
 result=[];sp=par['structure'];xs=np.asarray(grid.x);qs=np.asarray(grid.q2);diags=np.asarray(grid.diagonals)
 for row,native in zip(rows,raw[1:]):
  t,h,probe,current,e,x,y,q,sea,assume,nonuc,mass,skip,dototal=row
  if current!=1 or not native['valid_kinematics'] or x<=0 or y<=0:result.append(None);continue
  q2=2*mass*e*x*y
  xi=2*x*(q2+sp['BY-B'])/(q2*(1+math.sqrt(1+4*.938272081**2*x*x/q2))+2*sp['BY-A']*x)
  xc=xi*(1+sp['Charm-Mass']**2/q2);w2=mass*mass+q2*(1/xi-1)
  active=0<=xc<1 and w2>(mass+1.870)**2
  if not active:result.append(False);continue
  lookup=max(q2,sp['PDF-Q2min'],par['pdf']['PDF-Q2min']);lookup=min(.80001 if lookup<=.8 else lookup,qs[-1]);xx=np.clip(xc,xs[0],xs[-1])
  i=int(np.clip(np.searchsorted(xs,xx,side='right')-1,0,len(xs)-2));j=int(np.clip(np.searchsorted(qs,lookup,side='right')-1,0,len(qs)-2))
  u=math.log(xx/xs[i])/math.log(xs[i+1]/xs[i]);v=math.log(lookup/qs[j])/math.log(qs[j+1]/qs[j]);tri=u>=v if diags[i,j] else u+v<=1
  result.append([i,j,bool(tri)])
 return result


def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--xml',action='store_true');args=ap.parse_args();out=args.output.resolve()
 sources=[p for p in source_files() if p.name not in ('dis_general.cxx','dis_general-build-command.json')]
 sources += [ROOT/'reference/dis_total_contract.cxx',ROOT/'out/reference/dis_total_contract-build-command.json',ROOT/'scripts/direct_native_campaign.py']
 sources += [GENIE/'src'/s for s in ('Physics/XSectionIntegration/GSLXSecFunc.cxx','Framework/Utils/XSecSplineList.cxx')]
 native=DirectCampaign(out,ROOT/'out/reference/dis_total_contract',sources,genie=GENIE,native_profile='fresh_process_explicit_skip_process_and_no_nuclear_bits; optional_fresh_DISXSec_total')
 paths=[Path(__file__),ROOT/'src/genie_diff_scanner/models/dis_native_total.py',ROOT/'src/genie_diff_scanner/models/dis_general.py',ROOT/'src/genie_diff_scanner/models/charm_dis.py']
 processing={str(p.relative_to(ROOT)):sha(p) for p in paths}
 grid=prepare(load(GENIE/'data/evgen/pdfs/GRV98lo_patched.LHgrid'))
 branches=[(1000060120,2212,11,0),(1000260560,2112,-11,0),(1000180400,2112,13,0),(1000822080,2212,-15,0),(1000060120,2212,14,1),(1000060120,2112,-14,1),(1000060120,2212,14,2),(1000060120,2112,-14,2)]
 rows=[]
 for t,h,p,c in branches:
  for e,x,y in [(100.,.12,.6),(10.,.2,.3),(3.,.05,.3),(10.,0.,.3)]:rows.append([t,h,p,c,e,x,y,0,0,0,1,.938272081 if h==2212 else .939565413,1,0])
 if not args.xml:
  for q,sea in [(1,0),(1,1),(-1,1),(3,1),(-3,1),(2,0),(4,1)]:rows.append([1000060120,2212,-11,0,100.,.12,.6,q,sea,0,1,.83,1,0])
 overrides={'sf:PDF-Q2min':.91,'pdf:PDF-Q2min':.86} if args.xml else {}
 raw=native('QPM',rows,overrides);p=parameters(raw[0],'QPM');fn=predictor(grid,rows,raw);actual=np.asarray(fn(p));expected=np.array([[r['value'],r['charm_value']] for r in raw[1:]])
 np.testing.assert_allclose(actual,expected,rtol=5e-11,atol=1e-28)
 print(f'Fresh total integrand/child values passed {len(rows)} points',flush=True)
 checks=[]
 if args.xml:
  vector,unravel=ravel_pytree(p);flat=lambda v:fn(unravel(v));jac=np.asarray(jax.jacfwd(flat)(vector));assert np.isfinite(jac).all();atomic_json(out/'jacobian.json',jac.tolist())
  keys=[(c,k) for c in sorted(p) for k in sorted(p[c])]
  for col,(consumer,key) in enumerate(keys):
   origin=p[consumer][key];prefix={'xsec':'top','structure':'sf','pdf':'pdf','charm':'charm'}[consumer]
   fractions=(5e-6,1.25e-6) if (consumer,key)==('structure','Charm-Mass') else (5e-5,1.25e-5)
   for frac in fractions:
    step=frac*max(abs(origin),.1);pair=[]
    for sign in (-1,1):
     rr=native('QPM',rows,{**overrides,prefix+':'+key:origin+sign*step});pp=parameters(rr[0],'QPM');vv=np.asarray(fn(pp));nn=np.array([[r['value'],r['charm_value']] for r in rr[1:]])
     np.testing.assert_allclose(vv,nn,rtol=5e-11,atol=1e-28)
     if (consumer,key)==('structure','Charm-Mass'):
      topology=slow_topology(grid,pp,rows,raw);assert topology==slow_topology(grid,p,rows,raw),'SF Charm-Mass FD crossed a PDF patch'
      atomic_json(out/f'slow-topology-{frac}-{sign}.json',dict(step=step,sign=sign,nominal=slow_topology(grid,p,rows,raw),perturbed=topology))
     for c in p:
      for k in p[c]:assert pp[c][k]==(origin+sign*step if (c,k)==(consumer,key) else p[c][k]),('consumer mutation',c,k)
     pair.append(nn)
    fd=(pair[1]-pair[0])/(2*step);err=float(np.max(abs(fd-jac[:,:,col])*max(abs(origin),.1)/np.maximum(abs(expected),1e-20)))
    rec=dict(consumer=consumer,key=key,step=step,max_scaled_error=err);checks.append(rec);atomic_json(out/'progress.json',checks)
    assert err<3e-5,rec
   print('Fresh total integrand XML passed '+consumer+':'+key,flush=True)
  direction=jnp.linspace(.01,.02,len(vector));cot=jnp.ones(expected.shape);_,jvp=jax.jvp(flat,(vector,),(direction,));_,pull=jax.vjp(flat,vector)
  np.testing.assert_allclose(jnp.vdot(jvp,cot),jnp.vdot(direction,pull(cot)[0]),rtol=1e-11,atol=1e-24)
 assert processing=={str(p.relative_to(ROOT)):sha(p) for p in paths},'Processing changed'
 atomic_json(out/'summary.json',dict(passed=True,overrides=overrides,rows=rows,parameters=p,native=expected.tolist(),standalone=actual.tolist(),checks=checks,sources=processing,native_identity=native.identity_hash,native_new=native.calls,native_cached=native.cached,scope='Fresh-total-compatible integrand and nested charm values; no integrated total qualification'))

if __name__=='__main__':
 stop=threading.Event()
 def pulse():
  while not stop.wait(15):print('Fresh DIS total density check waiting/running; atomic native checkpoints active',flush=True)
 threading.Thread(target=pulse,daemon=True).start()
 try:
  with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
   print('Fresh DIS total density waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main()
 finally:stop.set()
