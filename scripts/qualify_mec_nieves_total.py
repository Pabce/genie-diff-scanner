#!/usr/bin/env python3
"""Live NSV-Q3Max domain checked by fresh native point quadrature and FD."""
import argparse,fcntl,json,math,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from validate_mec_nieves import ROOT,make_campaign,checked_native
from validate_mec_nieves_integrals import load_fixture
from direct_native_campaign import sha
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.models import mec_nieves as m,mec_nieves_integrals as integral
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre


def native_rule(bundle,profile,energy,parameters,order):
    """Independent host quadrature of the source's T/cos domain in q0/q3.

    Massless incident neutrino: q3 is the same guard and tensor coordinate.
    Transforming the source's T/cos rectangle gives these angle curves; q3max
    controls their construction and is deliberately not an inner q3 cut.
    """
    qmax=float(parameters['NSV-Q3Max']);mf=profile.final_mass
    tmin=math.sqrt(mf*mf+(energy-qmax)**2)-mf if energy>=qmax else 0.
    cmin=math.sqrt(1-(qmax/energy)**2) if energy>=qmax else -1.
    lower=float(bundle.guard.q0[0]);upper=min(energy-mf-tmin,float(bundle.guard.q0[-1]))
    shift=float(m.energy_shift(profile,parameters));rmin=float(bundle.guard.q3[0]);rmax=float(bundle.guard.q3[-1])
    radii=sorted({rmin,rmax,*[float(x) for t in (bundle.all,bundle.pn) for x in t.q3]})
    outer={lower,upper,*[float(x)+shift for t in (bundle.all,bundle.pn) for x in t.q0 if lower<float(x)+shift<upper]}
    for radius in radii:
        for cosine in (cmin,1.):
            discriminant=radius*radius-energy*energy*(1-cosine*cosine)
            if discriminant<=0:continue
            for sign in (-1,1):
                kf=energy*cosine+sign*math.sqrt(discriminant)
                if kf<0:continue
                root=energy-math.sqrt(kf*kf+mf*mf)
                if lower<root<upper:outer.add(root)
    edges=sorted(outer);nodes,weights=np.polynomial.legendre.leggauss(order);rows=[];factors=[]
    for a,b in zip(edges[:-1],edges[1:]):
        for i,n0 in enumerate(nodes):
            q0=(a+b+(b-a)*n0)/2;kf=math.sqrt((energy-q0)**2-mf*mf)
            lo=max(rmin,energy-kf);hi=min(rmax,math.sqrt(energy*energy+kf*kf-2*energy*kf*cmin))
            if hi<=lo:continue
            inside=sorted({lo,hi,*[radius for radius in radii if lo<radius<hi]})
            for c,d in zip(inside[:-1],inside[1:]):
                for j,n3 in enumerate(nodes):
                    q3=(c+d+(d-c)*n3)/2;cosine=min(1.,max(cmin,(energy*energy+kf*kf-q3*q3)/(2*energy*kf)))
                    rows.append([profile.target.pdg,profile.probe,profile.current,profile.channel,energy,energy-q0-mf,cosine,0,0])
                    factors.append(weights[i]*weights[j]*(b-a)*(d-c)/4*q3/(energy*kf))
    return rows,factors


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        while True:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:print('Nieves moving-total waiting for shared lock',flush=True);time.sleep(10)
        start=time.monotonic();native=make_campaign(args.out)
        paths=[Path(__file__),ROOT/'scripts/validate_mec_nieves_integrals.py',ROOT/'src/genie_diff_scanner/models/mec_nieves_integrals.py',ROOT/'src/genie_diff_scanner/models/mec_nieves.py',ROOT/'src/genie_diff_scanner/models/tensor_valencia.py']
        sources={str(p.relative_to(ROOT)):sha(p) for p in paths}
        fixtures=json.loads((ROOT/'audit/full-port-execution-2026-10-31/mec-general/nieves-v2/fixtures.json').read_text())['cases']
        fixture=next(f for f in fixtures if f['native']['target']==1000060120 and f['native']['probe']==14 and f['native']['current']=='CC' and f['native']['channel']=='inclusive')
        _,profile,bundle,p=load_fixture(fixture,shifter=True);p['NSV-Q3Max']=jnp.asarray(.3);energy=2.
        x,unravel=ravel_pytree(p);labels=sorted(p);values=[];derivatives=[]
        for order in (4,6):
            print(f'Nieves moving-total rule {order} and Jacobian',flush=True)
            rule=gauss_legendre(order);fn=jax.jit(lambda xx:integral.native_total(bundle,profile,unravel(xx),energy,rule).total)
            values.append(float(fn(x)));derivatives.append(np.asarray(jax.jit(jax.jacfwd(fn))(x)))
        assert np.isfinite(derivatives).all()
        def reference(xx,order):
            parameters=unravel(xx);rows,weights=native_rule(bundle,profile,energy,parameters,order)
            pars={k:v for k,v in parameters.items() if k!='NSV-Q3Max'}
            raw=checked_native(native,rows,pars,shifter=True)
            return math.fsum(r['value']*w for r,w in zip(raw[1:],weights))
        refs=[reference(x,4),reference(x,6)]
        np.testing.assert_allclose(values+refs[:1],refs[-1],rtol=1e-8,atol=1e-24)
        scale=np.maximum(abs(x),.001)
        refinement=float(np.max(abs((derivatives[0]-derivatives[1])*scale))/values[-1]);assert refinement<1e-6,refinement
        summary=dict(profile=dict(target=profile.target.pdg,probe=profile.probe,current=profile.current,channel=profile.channel,energy=energy),parameters={k:float(v) for k,v in p.items()},standalone=values,native_fixed_rule=refs,gradient_refinement_scaled=refinement,columns=[],source_hashes=sources,qualified=False)
        atomic_json(args.out/'qualification.json',summary)
        for i,key in enumerate(labels):
            checks=[]
            for fraction in (2e-4,1e-4):
                step=float(scale[i])*fraction;plus=np.asarray(x).copy();minus=plus.copy();plus[i]+=step;minus[i]-=step
                fd=(reference(plus,4)-reference(minus,4))/(2*step);error=abs((fd-derivatives[-1][i])*scale[i]/values[-1]);assert error<3e-5,(key,error)
                checks.append(dict(step=step,native_fd=fd,scaled_error=float(error)))
            summary['columns'].append(dict(parameter=key,ad=float(derivatives[-1][i]),checks=checks))
            atomic_json(args.out/'qualification.json',summary)
            print(f'Nieves moving-total {i+1}/{len(labels)}: {key} two FD steps pass',flush=True)
        assert sources=={str(p.relative_to(ROOT)):sha(p) for p in paths}
        summary.update(qualified=True,new_native=native.calls,reused_native=native.cached,seconds=time.monotonic()-start,scope='One direct CC inclusive native-domain integral; fixed-rule quadrature qualifies values and all three selected XML coordinates. No MC algorithm error claim or optional W-map integral.')
        atomic_json(args.out/'qualification.json',summary)
if __name__=='__main__':main()
