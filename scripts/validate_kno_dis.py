#!/usr/bin/env python3
"""Independent native uncached KNO composition and consumer XML checks."""
import argparse,fcntl,threading,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
import numpy as np
from direct_native_campaign import DirectCampaign,sha
from validate_dis_general import ROOT,GENIE,source_files,parameters as dis_parameters,options
from genie_diff_scanner.assets.grv98 import load,prepare
from genie_diff_scanner.core import Target,Current
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.models import agky_kno,dis_general,dis_native_total,kno_dis


def sources():
    paths=[p for p in source_files() if p.name not in ('dis_general.cxx','dis_general-build-command.json')]
    paths += [ROOT/'reference/kno_dis.cxx',ROOT/'out/reference/kno_dis-build-command.json',ROOT/'scripts/direct_native_campaign.py']
    paths += [GENIE/'src'/p for p in ('Physics/DeepInelastic/XSection/KNOTunedQPMDISPXSec.cxx',
        'Physics/DeepInelastic/XSection/KNOTunedQPMDISPXSec.h','Physics/Hadronization/AGKYLowW2019.cxx',
        'Physics/Hadronization/AGKYLowW2019.h','Framework/Interaction/Target.cxx')]
    return paths


def parameters(meta):
    return dict(join={k:float(meta['join_registry'][k]['value']) for k in ('Wcut','NRB-EM-XSecScale')},
        hadronizer={k:float(meta['hadronizer_registry'][k]['value']) for k in agky_kno.KEYS},
        dis=dis_parameters(meta,'QPM'))


def predictor(grid,rows,raw):
    groups={}
    for i,(row,result) in enumerate(zip(rows,raw[1:])):
        t,h,p,c,e,x,y,q,sea,assume,nonuc,mass,skip,dototal=row
        if dototal or skip!=nonuc or (skip and assume):raise ValueError('Unsupported oracle flag profile')
        key=(t,h,p,c,q,sea,assume,nonuc,mass,skip,result['lepton_mass'],result['em_q2_min'])
        groups.setdefault(key,[]).append((i,e,x,y))
    compiled=[]
    for key,items in groups.items():
        t,h,p,c,q,sea,assume,nonuc,mass,skip,ml,cut=key
        opts=dict(target=Target(t,(t//10)%1000,(t//10000)%1000),hit_pdg=h,probe_pdg=p,
            current=(Current.EM,Current.CC,Current.NC)[c],mass=mass,lepton_mass=ml,
            hit_quark=(q,bool(sea)) if q else None,**options(raw[0],'QPM'))
        opts['phase_space']=opts['phase_space']._replace(em_q2_min=cut)
        if not skip:opts.update(assume_free_nucleon=bool(assume),no_nuclear_correction=bool(nonuc))
        def build(opts,skip):
            def point(par,e,x,y):
                value=kno_dis.uncached_dxy(grid,par,e,x,y,fresh_total_profile=bool(skip),**opts)
                bare=(dis_native_total.qpm_fresh_integrand if skip else dis_general.qpm_dxy)(grid,par['dis'],e,x,y,**opts)
                mass=opts['mass'];w=jnp.sqrt(jnp.maximum(0.,mass*mass+2*mass*e*y*(1-x)))
                factor=agky_kno.uncached_join(par['join'],par['hadronizer'],e,x,y,w,
                    probe_pdg=opts['probe_pdg'],hit_pdg=opts['hit_pdg'],current=opts['current'],
                    nucleon_mass=.938272081 if opts['hit_pdg']==2212 else .939565413)
                return jnp.stack((value,bare,factor))
            return jax.jit(jax.vmap(point,in_axes=(None,0,0,0)))
        a=np.asarray(items);compiled.append((a[:,0].astype(int),jnp.asarray(a[:,1:]),build(opts,skip)))
    def fn(par):
        result=jnp.zeros((len(rows),3))
        for index,a,f in compiled:result=result.at[index].set(f(par,a[:,0],a[:,1],a[:,2]))
        return result
    return fn


def fixtures(xml):
    rows=[]
    for current in range(3):
        probes=(11,-11) if current==0 else (14,-14)
        if not xml:probes=(11,-11,13,-13,15,-15) if current==0 else (12,-12,14,-14,16,-16)
        for hit in (2212,2112):
            for probe in probes:
                mass=.938272081 if hit==2212 else .939565413
                for fresh in (0,1):
                    for w in ((1.25,1.55,1.85,2.25) if xml else (1.05,1.1,1.25,1.55,1.65,1.85,2.25)):
                        e=20.;x=.21;y=(w*w-mass*mass)/(2*mass*e*(1-x))
                        rows.append([1000060120,hit,probe,current,e,x,y,0,0,0,fresh,mass,fresh,0])
    if not xml:
        for current,probe in ((0,11),(0,-11),(1,14),(1,-14),(2,14),(2,-14)):
            for hit in (2212,2112):
                for mass in (.83,1.02):
                    for w in (1.25,1.65,1.75):
                        e=20.;x=.21;y=(w*w-mass*mass)/(2*mass*e*(1-x))
                        rows.append([1000180400,hit,probe,current,e,x,y,0,0,0,0,mass,0,0])
    return rows


def main(lock):
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--xml',action='store_true');args=ap.parse_args();out=args.output.resolve()
    native=DirectCampaign(out,ROOT/'out/reference/kno_dis',sources(),genie=GENIE,
        native_profile='ordinary_KNO_factory_uncached; direct_and_fresh_total_flags; no_total')
    paths=[Path(__file__),ROOT/'src/genie_diff_scanner/models/kno_dis.py',ROOT/'src/genie_diff_scanner/models/agky_kno.py',
        ROOT/'src/genie_diff_scanner/models/dis_native_total.py',ROOT/'src/genie_diff_scanner/models/dis_general.py']
    processing={str(p.relative_to(ROOT)):sha(p) for p in paths}
    grid=prepare(load(GENIE/'data/evgen/pdfs/GRV98lo_patched.LHgrid'));rows=fixtures(args.xml)
    override={'sf:PDF-Q2min':.91,'pdf:PDF-Q2min':.86} if args.xml else {}
    raw=native('KNO',rows,override);par=parameters(raw[0]);fn=predictor(grid,rows,raw)
    expected=np.asarray([[r['value'],r['bare_value'],r['join_factor']] for r in raw[1:]])
    actual=np.asarray(fn(par));atomic_json(out/'baseline.json',dict(rows=rows,parameters=par,native=expected.tolist(),standalone=actual.tolist()))
    np.testing.assert_allclose(actual,expected,rtol=5e-11,atol=1e-27)
    print(f'Uncached KNO native composition passed {len(rows)} points',flush=True)
    checks=[]
    if args.xml:
        vector,unravel=ravel_pytree(par);flat=lambda v:fn(unravel(v));jac=np.asarray(jax.jacfwd(flat)(vector));assert np.isfinite(jac).all()
        keys=[]
        for c in sorted(par):
            if c=='dis':keys += [(c,child,k) for child in sorted(par[c]) for k in sorted(par[c][child])]
            else:keys += [(c,k) for k in sorted(par[c])]
        assert len(keys)==len(vector)
        for col,path in enumerate(keys):
            fcntl.flock(lock,fcntl.LOCK_UN);time.sleep(2.)
            print('KNO XML waiting for slot: '+':'.join(path),flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
            assert processing=={k:sha(ROOT/k) for k in processing}
            if path[0]=='dis':prefix={'xsec':'top','structure':'sf','pdf':'pdf','charm':'charm'}[path[1]];origin=par[path[0]][path[1]][path[2]]
            else:prefix={'join':'join','hadronizer':'had'}[path[0]];origin=par[path[0]][path[1]]
            for fraction in (5e-5,1.25e-5):
                step=fraction*max(abs(origin),.1);pair=[]
                for sign in (-1,1):
                    rr=native('KNO',rows,{**override,prefix+':'+path[-1]:origin+sign*step});pp=parameters(rr[0]);vv=np.asarray(fn(pp));nn=np.asarray([[r['value'],r['bare_value'],r['join_factor']] for r in rr[1:]])
                    np.testing.assert_allclose(vv,nn,rtol=5e-11,atol=1e-27)
                    resolved,_=ravel_pytree(pp);wanted=np.asarray(vector).copy();wanted[col]=origin+sign*step
                    np.testing.assert_array_equal(resolved,wanted);pair.append(nn)
                fd=(pair[1]-pair[0])/(2*step)
                err=float(np.max(abs(fd-jac[:,:,col])*max(abs(origin),.1)/np.maximum(abs(expected),np.array([1e-20,1e-20,1e-10]))))
                record=dict(path=path,step=step,scaled_error=err);checks.append(record);atomic_json(out/'progress.json',checks);assert err<3e-5,record
            print('KNO native XML passed '+':'.join(path),flush=True)
        tangent=jnp.linspace(.01,.02,len(vector));cot=jnp.ones(expected.shape);_,jvp=jax.jvp(flat,(vector,),(tangent,));_,pull=jax.vjp(flat,vector)
        np.testing.assert_allclose(jnp.vdot(jvp,cot),jnp.vdot(tangent,pull(cot)[0]),rtol=1e-11,atol=1e-24)
    assert processing=={k:sha(ROOT/k) for k in processing}
    atomic_json(out/'summary.json',dict(passed=True,points=len(rows),checks=checks,sources=processing,native_identity=native.identity_hash,
        scope='Uncached differential composition with separately resolved join/hadronizer/DIS controls; cached join and moving-cut integrals separate'))


if __name__=='__main__':
    stop=threading.Event()
    def pulse():
        while not stop.wait(20):print('KNO composition campaign waiting/running; native configurations checkpointed',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            print('KNO composition waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main(lock)
    finally:stop.set()
