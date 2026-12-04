#!/usr/bin/env python3
"""Prepared/direct AD bridge and bounded native azimuthal Fourier proof."""
from pathlib import Path
import argparse,json,math
from direct_native_campaign import DirectCampaign,sha
from validate_coherent_ar_dependencies import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/coherent-ar'


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();out=args.out.resolve();out.mkdir(exist_ok=True,parents=True)
    old=json.loads((BASE/'current-coordinate-v2/processing-identity.json').read_text())
    paths=[Path(p) for p in old['sources'] if '/scripts/' not in p]+[ROOT/'src/genie_diff_scanner/models/coherent_ar_prepared.py',Path(__file__)]
    identity={str(p):sha(p) for p in paths};ip=out/'processing-identity.json'
    if ip.exists():assert json.loads(ip.read_text())==identity
    else:atomic_json(ip,identity)
    fixture=[json.loads((BASE/'current-coordinate-v2'/f'pure-{cc}.json').read_text()) for cc in (0,1)]
    with Slot():
        import numpy as np
        import jax
        jax.config.update('jax_enable_x64',True)
        import jax.numpy as jnp
        from genie_diff_scanner.models import coherent_ar_prepared as m,coherent_ar_current as current,coherent_ar_eikonal as e,coherent_ar_nucleus as n,coherent_ar
        from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
        prior=json.loads((BASE/'current-pilot-v1/identity.json').read_text())
        native=DirectCampaign(out,ROOT/'out/reference/coherent_ar_current',list(prior['files']),genie=prior['genie'],timeout=300,native_profile=prior['native_profile']);assert native.identity==prior
        header=fixture[0]['constants'];c=current.Constants(optical=e.Constants(**header['constants']),**header['current_constants']);ew=coherent_ar.Electroweak(**header['electroweak']);rule=gauss_legendre(128)
    ad=[]
    for cc,record in enumerate(fixture):
        path=out/f'prepared-{cc}.json'
        if path.exists():result=json.loads(path.read_text());assert result['passed'];ad.append(result);continue
        with Slot():
            row=record['row'];meta=record['metadata']
            def fn(x):return m.density(*x,mass_number=12,charge=6,current='CC' if cc else 'NC',probe_sign=1,lepton_mass=meta['lepton_mass'],pion_mass=meta['pion_mass'],geometry=n.native_geometry(12),constants=c,electroweak=ew,normalization_rule=rule).value
            print('Prepared AR value/coordinate AD bridge',cc,flush=True)
            value,gradient=jax.jit(lambda x:(fn(x),jax.jacfwd(fn)(x)))(jnp.asarray(row[4:9]));value=float(value);gradient=np.asarray(gradient)
            ve=abs(value-record['value'])/abs(record['value']);ge=float(np.max(abs(gradient-record['gradient']))/abs(record['value']))
            result=dict(passed=max(ve,ge)<2e-7,value=value,gradient=gradient.tolist(),value_error=ve,gradient_error=ge,evidence_sha256=sha(BASE/'current-coordinate-v2'/f'pure-{cc}.json'))
            atomic_json(path,result);ad.append(result);jax.clear_caches();print('Prepared AR bridge',cc,ve,ge,result['passed'],flush=True);assert result['passed']
    fourier=[]
    for cc,record in enumerate(fixture):
        path=out/f'fourier-{cc}.json'
        if path.exists():result=json.loads(path.read_text());assert result['passed'];fourier.append(result);continue
        with Slot():
            row=record['row'];beam,el,theta=row[4:7];hb=header['constants']['hbar'];ml=record['metadata']['lepton_mass'];kl=math.sqrt((el/hb)**2-ml*ml)
            q=np.asarray([-kl*math.sin(theta),0.,beam/hb-kl*math.cos(theta)]);q/=np.linalg.norm(q);first=np.asarray([q[2],0.,-q[0]]);second=np.asarray([0.,1.,0.])
            phis=np.concatenate((2*np.pi*np.arange(3)/3,np.pi/6+2*np.pi*np.arange(6)/6));rows=[]
            for u in (.7,.97):
                for phi in phis:
                    direction=u*q+math.sqrt(1-u*u)*(math.cos(phi)*first+math.sin(phi)*second)
                    rows.append([12,6,cc,1,beam,el,theta,float(math.acos(np.clip(direction[2],-1.,1.))),float(math.atan2(direction[1],direction[0])),1])
            raw=native('AlvarezRusoCurrent',rows);j=np.asarray([v['current'] for v in raw[1:]]);j=j[...,0]+1j*j[...,1];j=j.reshape(2,9,4);rates=np.asarray([v['value'] for v in raw[1:]]).reshape(2,9)
            constant=np.mean(j[:,:3],axis=1);cosine=2*np.mean(j[:,:3]*np.cos(phis[:3])[None,:,None],axis=1);sine=2*np.mean(j[:,:3]*np.sin(phis[:3])[None,:,None],axis=1)
            predicted=constant[:,None,:]+cosine[:,None,:]*np.cos(phis[3:])[None,:,None]+sine[:,None,:]*np.sin(phis[3:])[None,:,None]
            error=float(np.max(abs(predicted-j[:,3:])/np.maximum(np.max(abs(j),axis=(1,2))[:,None,None],1e-16)))
            means3=np.mean(rates[:,:3],axis=1);means6=np.mean(rates[:,3:],axis=1);rate_error=float(np.max(abs(means3-means6)/np.maximum(abs(means6),1e-30)))
            result=dict(passed=max(error,rate_error)<2e-8,polar_cosines=[.7,.97],azimuths=phis.tolist(),current_max_scaled=error,three_vs_six_rate_mean_error=rate_error,means3=means3.tolist(),means6=means6.tolist(),rows=rows)
            atomic_json(path,result);fourier.append(result);print('Native AR Fourier proof',cc,error,rate_error,result['passed'],flush=True);assert result['passed']
    assert identity=={str(p):sha(p) for p in paths}
    atomic_json(out/'summary.json',dict(passed=True,scope='Two prepared/direct value+5-coordinate AD bridges and four fixed-q-pion-angle native Fourier cases; no integral/refinement qualification',prepared_max_gradient_error=max(x['gradient_error'] for x in ad),fourier_max_scaled=max(x['current_max_scaled'] for x in fourier),azimuth_mean_max_relative=max(x['three_vs_six_rate_mean_error'] for x in fourier),native_new=native.calls,native_reused=native.cached,sources=identity))


if __name__=='__main__':main()
