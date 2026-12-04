#!/usr/bin/env python3
"""Bounded developing AR current/fivefold point pilot, no total promotion."""
from pathlib import Path
import argparse,json
from validate_coherent_ar_dependencies import Slot,campaign as dependency_campaign
from direct_native_campaign import DirectCampaign,sha
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')


def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
 sources=[ROOT/'src/genie_diff_scanner/models'/p for p in ('coherent_ar.py','coherent_ar_current.py','coherent_ar_diagrams.py','coherent_ar_bessel.py','coherent_ar_nucleus.py','coherent_ar_eikonal.py')]+[Path(__file__)]
 identity={str(p):sha(p) for p in sources};ip=out/'processing-identity.json'
 if ip.exists():assert json.loads(ip.read_text())==identity
 atomic_json(ip,identity)
 with Slot():
  import jax
  jax.config.update('jax_enable_x64',True)
  import jax.numpy as jnp
  import numpy as np
  from genie_diff_scanner.models import coherent_ar as model,coherent_ar_current as current,coherent_ar_nucleus as n,coherent_ar_eikonal as e,coherent_ar_bessel as bessel
  from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
  # Same exact native source closure as dependency observer, with separate binary.
  dep=dependency_campaign(out/'dependency-identity-only')
  paths=[Path(p) for p in dep.identity['files'] if Path(p).suffix not in ('.dylib',) and '/out/reference/' not in p and 'coherent_ar_dependencies.cxx' not in p]
  paths += [ROOT/'reference/coherent_ar_current.cxx',ROOT/'out/reference/coherent-ar-current-build-command.json']
  native=DirectCampaign(out,ROOT/'out/reference/coherent_ar_current',paths,genie=GENIE,timeout=180,
                        native_profile='fresh_AR_direct_DXSec;public_current_readback_by_access_visibility_only;muon_CC_massless_NC;native_sampling20;no_Interaction_wrapper_or_total')
  rule=gauss_legendre(128)
 bs=[-100.,-20.,-8.,-7.9999,-1.,0.,1e-8,1.,7.9999,8.,20.,100.]
 brow=[[12,6,1,1,x,0.,0.,0.,0.,0] for x in bs]
 path=out/'bessel.json'
 if path.exists():b=json.loads(path.read_text())
 else:
  with Slot():
   raw=native('AlvarezRusoCurrent',brow);want=np.asarray([[x['j0'],x['j1']] for x in raw[1:]]);p=np.stack(bessel.j0_j1(jnp.asarray(bs)),axis=-1);err=float(np.max(abs(p-want)));b=dict(passed=err<2e-14,inputs=bs,pure=p.tolist(),native=want.tolist(),max_absolute=err,header=raw[0]);atomic_json(path,b);print('AR ROOT Bessel comparison',err,flush=True)
 assert b['passed'];c=current.Constants(optical=e.Constants(**b['header']['constants']),**b['header']['current_constants']);ew=model.Electroweak(**b['header']['electroweak'])
 records=[]
 for cc in (0,1):
  path=out/f'current-{cc}.json'
  if path.exists():records.append(json.loads(path.read_text()));continue
  with Slot():
   rows=[[12,6,cc,1,en,el,tl,tp,phi,1] for en,el,tl,tp,phi in ((1.,.65,.12,.18,.7),(2.,1.6,.08,.12,1.2))]
   raw=native('AlvarezRusoCurrent',rows);mpi=raw[1]['pion_mass'];ml=raw[1]['lepton_mass'];g=n.native_geometry(12)
   fn=jax.jit(lambda x:model.density(*x,mass_number=12,charge=6,current='CC' if cc else 'NC',probe_sign=1,lepton_mass=ml,pion_mass=mpi,geometry=g,constants=c,electroweak=ew,normalization_rule=rule))
   values=[];currents=[];expected=[];jexpected=[]
   for row,rr in zip(rows,raw[1:]):
    print('AR full current JAX point',cc,row[4:9],flush=True);result=fn(jnp.asarray(row[4:9]));value=float(result.value);j=np.asarray(result.hadronic_current);want=np.asarray(rr['current']);want=want[:,0]+1j*want[:,1]
    values.append(value);currents.append(np.stack((j.real,j.imag),axis=-1).tolist());expected.append(rr['value']);jexpected.append(rr['current']);assert int(result.value_status)==0
   error=float(np.max(abs(np.asarray(values)-expected)/np.maximum(abs(np.asarray(expected)),1e-20)));jerror=float(np.max(abs(np.asarray(currents)-jexpected)/np.maximum(np.linalg.norm(np.asarray(jexpected),axis=-1)[...,None],1e-12)));passed=error<2e-7 and jerror<2e-7
   record=dict(passed=passed,rows=rows,pure=values,native=expected,current_pure=currents,current_native=jexpected,max_relative=error,current_max_scaled=jerror,header=raw[0],native_rows=raw[1:]);atomic_json(path,record);records.append(record);print('AR full current comparison',cc,error,jerror,passed,flush=True);jax.clear_caches();assert passed
 assert identity=={str(p):sha(p) for p in sources}
 atomic_json(out/'summary.json',dict(passed=True,scope='Four direct muon C12 current/fivefold point pilots; no derivative/integral/tune qualification',sources=identity,points=4,bessel_points=len(bs),max_relative=max(v['max_relative'] for v in records),native_new=native.calls,native_reused=native.cached))
if __name__=='__main__':main()
