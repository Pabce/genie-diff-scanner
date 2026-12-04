#!/usr/bin/env python3
"""Native cached KNO join values, restart cases and live XML derivatives."""
import argparse,fcntl,threading,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
import numpy as np
from direct_native_campaign import DirectCampaign,sha
from validate_kno_dis import ROOT,GENIE,sources as uncached_sources,parameters
from genie_diff_scanner.core import Current
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.models import agky_kno,kno_cached


def source_files():
    files=[p for p in uncached_sources() if p.name not in ('kno_dis.cxx','kno_dis-build-command.json')]
    files += [ROOT/'reference/kno_cached.cxx',ROOT/'out/reference/kno_cached-build-command.json']
    files += [GENIE/'src'/p for p in ('Framework/Utils/CacheBranchFx.cxx','Framework/Utils/CacheBranchFx.h',
        'Framework/Numerical/Spline.cxx','Framework/Numerical/MathUtils.cxx')]
    return files


def fixtures():
    rows=[]
    for current in range(3):
        for hit in (2212,2112):
            for probe in ((11,-11) if current==0 else (14,-14)):
                mass=.938272081 if hit==2212 else .939565413
                for w in (1.075,1.09,1.17,1.23,1.37,1.5,1.61,1.69,1.71,1.85):
                    e=20.;x=.21;y=(w*w-mass*mass)/(2*mass*e*(1-x))
                    rows.append([1000060120,hit,probe,current,e,x,y,0,0,0,0,mass,0,0])
    return rows


def predictor(rows):
    groups={}
    for i,r in enumerate(rows):groups.setdefault((r[1],r[2],r[3]),[]).append((i,r[4],r[5],r[6]))
    compiled=[]
    for (hit,probe,current),items in groups.items():
        cc=(Current.EM,Current.CC,Current.NC)[current]
        def make(hit,probe,cc):
            def fn(par,coords):
                cache=kno_cached.build(par['join'],par['hadronizer'],hit_pdg=hit,probe_pdg=probe,current=cc)
                values=jax.vmap(lambda a:kno_cached.evaluate(cache,par['join'],*a,
                    nucleon_mass=.938272081 if hit==2212 else .939565413,current=cc))(coords)
                return values
            return jax.jit(fn)
        a=np.asarray(items);compiled.append((a[:,0].astype(int),jnp.asarray(a[:,1:]),make(hit,probe,cc)))
    def fn(par):
        result=jnp.zeros(len(rows))
        for index,coords,f in compiled:result=result.at[index].set(f(par,coords))
        return result
    return fn


def topology(par):
    result=[]
    for current in (Current.EM,Current.CC,Current.NC):
        for hit in (2212,2112):
            for probe in ((11,-11) if current==Current.EM else (14,-14)):
                cache=kno_cached.build(par['join'],par['hadronizer'],hit_pdg=hit,probe_pdg=probe,current=current)
                n=int(cache.count);xx=np.asarray(cache.spline.x)[:n]
                result.append(dict(count=n,restart=int(cache.restart_index),positive=bool(cache.has_positive),
                    nmax=np.floor(1+(xx-.939565413)/.13957018).astype(int).tolist(),suppressed=(xx<par['hadronizer']['Wcut']).tolist()))
    return result


def main(lock):
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True,type=Path);ap.add_argument('--xml',action='store_true');ap.add_argument('--reuse-native',type=Path)
    ap.add_argument('--join-wcut-fractions',nargs=2,type=float,default=(1e-5,2.5e-6))
    args=ap.parse_args();assert all(np.isfinite(f) and f>0 for f in args.join_wcut_fractions)
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    native_output=args.reuse_native.resolve() if args.reuse_native else out
    if args.reuse_native:
        import json
        assert json.loads((native_output/'summary.json').read_text())['passed'],'Only completed native profiles may be reused'
    native=DirectCampaign(native_output,ROOT/'out/reference/kno_cached',source_files(),genie=GENIE,
        native_profile='ordinary_KNO_factory_cached; fresh_process_per_configuration; no_total')
    paths=[Path(__file__),ROOT/'scripts/validate_kno_dis.py',ROOT/'src/genie_diff_scanner/models/kno_cached.py',ROOT/'src/genie_diff_scanner/models/agky_kno.py']
    processing={str(p.relative_to(ROOT)):sha(p) for p in paths};rows=fixtures();fn=predictor(rows)
    profiles=[('nominal',{})]
    if not args.xml:
        m2={f'had:DIS-HMultWgt-{sp}-{cc}-m2':0. for sp in agky_kno.SPECIES for cc in ('CC','NC','EM')}
        profiles += [('zero-m2',m2),('negative-m2',{k:-.3 for k in m2}),('negative-histogram',
            {f'had:{k}':-100. for k in agky_kno.WEIGHT_KEYS}|{'had:Wcut':2.,'join:NRB-EM-XSecScale':-1.})]
    summaries=[]
    for label,override in profiles:
        print('Cached KNO profile '+label,flush=True);raw=native('KNO',rows,override)
        full=parameters(raw[0]);par={k:full[k] for k in ('join','hadronizer')};actual=np.asarray(fn(par));expected=np.asarray([r['join_factor'] for r in raw[1:]])
        topo=topology(par)
        atomic_json(out/(label+'-values.json'),dict(rows=rows,parameters=par,native=expected.tolist(),standalone=actual.tolist(),topology=topo))
        np.testing.assert_allclose(actual,expected,rtol=5e-11,atol=3e-13)
        value=np.maximum(0.,np.asarray([r['bare_value'] for r in raw[1:]])*actual)
        np.testing.assert_allclose(value,[r['value'] for r in raw[1:]],rtol=5e-11,atol=1e-26)
        checks=[]
        if args.xml:
            vector,unravel=ravel_pytree(par);flat=lambda v:fn(unravel(v));jac=np.asarray(jax.jacfwd(flat)(vector));assert np.isfinite(jac).all()
            keys=[(c,k) for c in sorted(par) for k in sorted(par[c])]
            for col,(consumer,key) in enumerate(keys):
                fcntl.flock(lock,fcntl.LOCK_UN);time.sleep(2.);print('Cached KNO XML waiting for slot: '+consumer+':'+key,flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
                assert processing=={k:sha(ROOT/k) for k in processing};origin=par[consumer][key]
                fractions=args.join_wcut_fractions if (consumer,key)==('join','Wcut') else (1e-5,2.5e-6)
                for fraction in fractions:
                    step=fraction*max(abs(origin),.1);pair=[]
                    for sign in (-1,1):
                        name=('join:' if consumer=='join' else 'had:')+key
                        rr=native('KNO',rows,{name:origin+sign*step});pp=parameters(rr[0]);pp={k:pp[k] for k in par}
                        resolved,_=ravel_pytree(pp);wanted=np.asarray(vector).copy();wanted[col]=origin+sign*step
                        np.testing.assert_array_equal(resolved,wanted)
                        if key=='Wcut':assert topology(pp)==topo,'Native cache FD crossed knot/restart topology'
                        vv=np.asarray(fn(pp));nn=np.asarray([r['join_factor'] for r in rr[1:]])
                        np.testing.assert_allclose(vv,nn,rtol=5e-11,atol=3e-13);pair.append(nn)
                    fd=(pair[1]-pair[0])/(2*step);err=float(np.max(abs(fd-jac[:,col])*max(abs(origin),.1)/np.maximum(abs(expected),1e-8)))
                    record=dict(consumer=consumer,key=key,step=step,scaled_error=err);checks.append(record);atomic_json(out/'progress.json',checks);assert err<3e-5,record
                print('Cached KNO native XML passed '+consumer+':'+key,flush=True)
        summaries.append(dict(profile=label,points=len(rows),checks=checks,passed=True));atomic_json(out/'profile-progress.json',summaries)
        if label!=profiles[-1][0]:fcntl.flock(lock,fcntl.LOCK_UN);time.sleep(2.);fcntl.flock(lock,fcntl.LOCK_EX)
    assert processing=={k:sha(ROOT/k) for k in processing}
    atomic_json(out/'summary.json',dict(passed=True,profiles=summaries,sources=processing,join_wcut_fractions=args.join_wcut_fractions,native_identity=native.identity_hash,native_output=str(native_output),native_new=native.calls,native_reused=native.cached,
        scope='Cached KNO factors and native composition; cap-invariant cached domain; finite integrals separate'))


if __name__=='__main__':
    stop=threading.Event()
    def pulse():
        while not stop.wait(20):print('Cached KNO campaign waiting/running; native configurations checkpointed',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            print('Cached KNO waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main(lock)
    finally:stop.set()
