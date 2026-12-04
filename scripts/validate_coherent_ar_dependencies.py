#!/usr/bin/env python3
"""Checkpointed native density/eikonal dependency and coordinate FD proof."""
from pathlib import Path
import argparse,fcntl,json,threading,time
from direct_native_campaign import DirectCampaign,sha
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')

class Slot:
 def __enter__(self):
  self.file=(ROOT/'out/full-port-heavy.lock').open('a+');self.stop=threading.Event()
  def pulse():
   while not self.stop.wait(15):print('AR dependencies waiting for shared compute slot',flush=True)
  threading.Thread(target=pulse,daemon=True).start();print('AR dependency phase queued',flush=True)
  fcntl.flock(self.file,fcntl.LOCK_EX);self.stop.set()
 def __exit__(self,*args):
  fcntl.flock(self.file,fcntl.LOCK_UN);self.file.close();time.sleep(2)

def campaign(out):
 files=[ROOT/'reference/coherent_ar_dependencies.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/coherent-ar-dependencies-build-command.json']
 files += [GENIE/'src'/p for p in ('Physics/Coherent/XSection/AlvarezRusoCOHPiPXSec.cxx','Physics/Coherent/XSection/AlvarezRusoCOHPiPDXSec.cxx','Physics/Coherent/XSection/AlvarezRusoCOHPiPDXSec.h','Physics/Coherent/XSection/ARConstants.cxx','Physics/Coherent/XSection/ARConstants.h','Physics/Coherent/XSection/ARSampledNucleus.cxx','Physics/Coherent/XSection/ARSampledNucleus.h','Physics/Coherent/XSection/AREikonalSolution.cxx','Physics/Coherent/XSection/AREikonalSolution.h','Physics/Coherent/XSection/ARWFSolution.cxx','Physics/Coherent/XSection/ARWavefunction.cxx','Physics/Coherent/XSection/COHXSecAR.cxx','Framework/Numerical/IntegrationTools.cxx','Framework/Conventions/Constants.h')]
 return DirectCampaign(out,ROOT/'out/reference/coherent_ar_dependencies',files,genie=GENIE,timeout=180,native_profile='public_ARSampledNucleus_and_AREikonalSolution_Element;explicit_final_pion_current;native_sampling20;no_coherent_XSec_or_Integral')

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path);args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
 paths=[Path(__file__),ROOT/'src/genie_diff_scanner/models/coherent_ar_nucleus.py',ROOT/'src/genie_diff_scanner/models/coherent_ar_eikonal.py',ROOT/'src/genie_diff_scanner/numerics/moving_boundary.py'];sources={str(p):sha(p) for p in paths};ip=out/'processing-identity.json'
 profile=dict(sources=sources,normalization_orders=[128,256],value_gate=2e-10,fd_gate=3e-6,fd_steps=[2e-5,1e-5])
 if ip.exists():assert json.loads(ip.read_text())==profile
 atomic_json(ip,profile)
 with Slot():
  import jax
  jax.config.update('jax_enable_x64',True)
  import jax.numpy as jnp
  import numpy as np
  from genie_diff_scanner.models import coherent_ar_nucleus as n,coherent_ar_eikonal as m
  from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
  native=campaign(out);rule=gauss_legendre(256);coarse=gauss_legendre(128)
 targets=[(4,2),(7,3),(12,6),(16,8),(20,10),(40,18),(56,26),(208,82)]
 rows=[[a,z,1,2,r,0.,2.] for a,z in targets for r in (0.,.5,1.5,3.,6.,10.)]
 rows += [[a,z,cc,1,r,co,e] for a,z in ((12,6),(40,18)) for cc in (0,1) for r,co,e in ((.8,.3,1.8),(2.,-.7,2.4),(3.,.85,3.2))]
 path=out/'values.json'
 if path.exists():record=json.loads(path.read_text());print('AR saved value processing reused',flush=True)
 else:
  with Slot():
   raw=native('AlvarezRusoDependencies',rows);c=m.Constants(**raw[0]['constants']);pred=[];expected=[];errors=[];sample_error=0.
   for row,rr in zip(rows,raw[1:]):
    a,z,cc,mode,r,co,e=row;g=n.native_geometry(a);d=n.density(r,mass_number=a,geometry=g,rule=rule);dc=n.density(r,mass_number=a,geometry=g,rule=coarse)
    assert int(d.value_status)==0
    v=np.asarray([d.matter,d.centres]);want=np.asarray([rr['matter'],rr['centres']]);pred.extend(v.tolist());expected.extend(want.tolist());errors.extend((abs(v-np.asarray([dc.matter,dc.centres]))/np.maximum(abs(v),1e-30)).tolist())
    if mode==2:
     sample_error=max(sample_error,float(np.max(abs(np.asarray(n.sample_points(0.,g.radius_max))-rr['sample_points_1']))),float(np.max(abs(np.asarray(n.sample_points(-g.radius_max,g.radius_max))-rr['sample_points_2']))))
    else:
     result=m.element(r,co,e,mass_number=a,charge=z,geometry=g,pion_mass=rr['pion_mass'],constants=c,normalization_rule=rule);assert int(result.value_status)==0
     pred.extend([float(result.value.real),float(result.value.imag)]);expected.extend([rr['real'],rr['imag']])
   scale=np.maximum(abs(np.asarray(expected)),1e-8);err=float(np.max(abs(np.asarray(pred)-expected)/scale));refine=max(errors);passed=err<profile['value_gate'] and refine<2e-11 and sample_error<2e-14
   record=dict(passed=passed,rows=rows,header=raw[0],native_rows=raw[1:],pure=pred,native=expected,max_scaled=err,normalization_refinement=refine,sample_max_absolute=sample_error)
   atomic_json(path,record);print('AR dependency values',err,'refinement',refine,'sampling',sample_error,passed,flush=True)
 assert record['passed']
 c=m.Constants(**record['header']['constants']);base=[[a,z,cc,1,.8,.3,1.8] for a,z in ((12,6),(40,18)) for cc in (0,1)]
 # Coordinate AD and all native two-step pairs are persisted independently.
 adpath=out/'derivatives.json'
 if adpath.exists():ad=json.loads(adpath.read_text())
 else:
  with Slot():
   ad=[]
   for row in base:
    a,z,cc,_,r,co,e=row;g=n.native_geometry(a);mpi=c.charged_pion_mass if cc else record['header']['neutral_pion_mass']
    def fn(x):
     v=m.element(*x,mass_number=a,charge=z,geometry=g,pion_mass=mpi,constants=c,normalization_rule=rule).value
     return jnp.stack((v.real,v.imag))
    x=jnp.asarray([r,co,e],dtype=jnp.float64);v,jac=jax.jit(lambda t:(fn(t),jax.jacfwd(fn)(t)))(x)
    ad.append(dict(row=row,value=np.asarray(v).tolist(),jacobian=np.asarray(jac).tolist()))
   atomic_json(adpath,ad);print('AR coordinate AD saved',flush=True)
 checks=[]
 for k,name in enumerate(('radius','cosine','energy')):
  for step in profile['fd_steps']:
   p=out/f'fd-{name}-{step:.0e}.json'
   if p.exists():check=json.loads(p.read_text());checks.append(check);continue
   with Slot():
    perturbed=[]
    for row in base:
     for sign in (-1,1):v=list(row);v[4+k]+=sign*step;perturbed.append(v)
    raw=native('AlvarezRusoDependencies',perturbed);vals=np.asarray([[v['real'],v['imag']] for v in raw[1:]]).reshape(4,2,2);fd=(vals[:,1]-vals[:,0])/(2*step);analytic=np.asarray([v['jacobian'] for v in ad])[:,:,k];scale=np.maximum(np.linalg.norm(np.asarray([v['value'] for v in ad]),axis=1),1e-8);error=float(np.max(np.linalg.norm(fd-analytic,axis=1)/scale));check=dict(passed=error<profile['fd_gate'],coordinate=name,step=step,native=fd.tolist(),pure=analytic.tolist(),scaled_error=error)
    atomic_json(p,check);checks.append(check);print('AR native FD',name,step,error,check['passed'],flush=True);assert check['passed']
 assert sources=={str(p):sha(p) for p in paths}
 atomic_json(out/'summary.json',dict(passed=record['passed'] and all(c['passed'] for c in checks),scope='Explicit density and native20 discrete optical-path dependencies; no coherent current/cross-section/total qualification',rows=len(rows),wave_cases=12,density_cases=48,coordinate_fd_checks=len(checks),scalar_fd_comparisons=len(checks)*8,max_scaled_value=record['max_scaled'],max_scaled_fd=max(c['scaled_error'] for c in checks),native_calls=native.calls,native_cached=native.cached,processing_identity=sha(ip),sources=sources))
 print('AR dependency campaign complete',flush=True)
if __name__=='__main__':main()
