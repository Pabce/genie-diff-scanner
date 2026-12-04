#!/usr/bin/env python3
"""Bounded fresh-native moving-map integral pilot, checkpointed by configuration."""
import argparse,fcntl,json,math,time
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import CubicSpline
from jax.flatten_util import ravel_pytree
from validate_mec_nieves import ROOT,make_campaign,checked_native
from validate_mec_nieves_integrals import load_fixture
from direct_native_campaign import sha,digest
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.models import mec_nieves as m,mec_map_integrals as mapped
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre


def native_rule(bundle,profile,p,energy,bounds,order):
    """Independent host panel construction with SciPy/NumPy real roots."""
    mass=mapped.MASS;qlo,qhi,rlo,rhi=bounds;shift=float(m.energy_shift(profile,p))
    xs=np.asarray(p['MECScaleVsW-LowerLimitQ3']);ys=np.asarray(p['MECScaleVsW-LowerLimitQ0'])
    wk=np.asarray(p.get('MECScaleVsW-WValues',()));lower=CubicSpline(xs,ys)
    outer={rlo,rhi,*[float(x) for t in (bundle.guard,bundle.all,bundle.pn) for x in t.q3 if rlo<float(x)<rhi],*[float(x) for x in xs if rlo<x<rhi]}
    constants=sorted({qlo,qhi,*[float(x)+shift for t in (bundle.all,bundle.pn) for x in t.q0 if qlo<float(x)+shift<qhi],
        *[(w*w-mass*mass)/(2*mass) for w in wk if w>=0 and qlo<(w*w-mass*mass)/(2*mass)<qhi]})
    for i in range(len(xs)-1):
        a=max(rlo,xs[i]) if i else rlo;b=min(rhi,xs[i+1]) if i<len(xs)-2 else rhi
        if b<=a:continue
        c=lower.c[:,i][::-1].copy();plus=c.copy();plus[0]+=mass;square=np.convolve(plus,plus);square[:3]-=np.array([xs[i]**2,2*xs[i],1.])
        polynomials=[]
        for level in [*wk[wk>=0],0.]:
            poly=square.copy();poly[0]-=level*level;polynomials.append(poly)
        for level in constants:
            poly=c.copy();poly[0]-=level;polynomials.append(poly)
            poly=c.copy();poly[0]+=2*mass+level;polynomials.append(poly)
            poly=square.copy();poly[0]-=mass*mass+2*mass*level;polynomials.append(poly)
        for sign in (-1,1):
            poly=c.copy();poly[0]+=sign*xs[i]+(2*mass if sign==1 else 0.);poly[1]+=sign;polynomials.append(poly)
        for polynomial in polynomials:
            for z in np.polynomial.polynomial.polyroots(polynomial):
                r=xs[i]+float(np.real(z))
                if abs(np.imag(z))<1e-9 and a<r<b:outer.add(r)
    for value in constants:
        for w in wk[wk>=0]:
            square=(mass+value)**2-w*w
            if square>0 and rlo<math.sqrt(square)<rhi:outer.add(math.sqrt(square))
        for r in (value,mass+value):
            if rlo<r<rhi:outer.add(r)
    edges=sorted(outer);nodes,weights=np.polynomial.legendre.leggauss(order);rows=[];factors=[]
    for a,b in zip(edges[:-1],edges[1:]):
        for i,nr in enumerate(nodes):
            r=(a+b+(b-a)*nr)/2;l=float(lower(r))
            cuts={qlo,qhi,abs(mass+l)-mass,l+(l*l-r*r)/(2*mass),r-mass,r}
            cuts.update(float(x)+shift for t in (bundle.all,bundle.pn) for x in t.q0)
            cuts.update(math.sqrt(r*r+w*w)-mass for w in wk if w>=0)
            cuts.update((w*w-mass*mass)/(2*mass) for w in wk if w>=0)
            inner=sorted({qlo,qhi,*[x for x in cuts if qlo<x<qhi]})
            for c,d in zip(inner[:-1],inner[1:]):
                for j,nq in enumerate(nodes):
                    q=(c+d+(d-c)*nq)/2;kf=math.sqrt((energy-q)**2-profile.final_mass**2)
                    cosine=(energy*energy+kf*kf-r*r)/(2*energy*kf)
                    if not -1<=cosine<=1:raise ValueError('This bounded reference pilot requires an interior physical rectangle')
                    rows.append([profile.target.pdg,profile.probe,profile.current,profile.channel,energy,energy-q-profile.final_mass,cosine,0,0])
                    factors.append(weights[i]*weights[j]*(b-a)*(d-c)/4*r/(energy*kf))
    return rows,factors


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--profile',choices=['flat','cubic','full'],default='flat');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    paths=[Path(__file__),ROOT/'src/genie_diff_scanner/models/mec_map_integrals.py',ROOT/'src/genie_diff_scanner/models/mec_map_roots.py',ROOT/'src/genie_diff_scanner/models/mec_nieves.py',ROOT/'src/genie_diff_scanner/models/mec_controls.py']
    initial_hashes={str(p.relative_to(ROOT)):sha(p) for p in paths}
    atomic_json(args.out/'source-identity.json',dict(profile=args.profile,source_hashes=initial_hashes))
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        while True:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:print('MEC map integral waiting for shared compute lock',flush=True);time.sleep(10)
        start=time.monotonic();native=make_campaign(args.out)
        fixtures=json.loads((ROOT/'audit/full-port-execution-2026-10-31/mec-general/nieves-v3/fixtures.json').read_text())['cases']
        fixture=next(f for f in fixtures if tuple(f['native'][k] for k in ('target','probe','current','channel'))==(1000180400,14,'CC','inclusive'))
        r,profile,bundle,p=load_fixture(fixture,shifter=True);profile=replace(profile,scale_vs_w=True)
        p.update({'MECScaleVsW-LowerLimitQ3':jnp.array([.1,.9]),'MECScaleVsW-LowerLimitQ0':jnp.array([.232,.232]),'MECScaleVsW-Default-Weight':jnp.asarray(.5),
            'MECScleVsW-LowerLimit-Weight':jnp.asarray(1.),'MECScleVsW-UpperLimit-Weight':jnp.asarray(1.),'MECScaleVsW-WValues':jnp.array([]),'MECScaleVsW-Weights':jnp.array([])})
        bounds=(.2217,.2431,.4613,.4877)
        if args.profile=='cubic':
            p.update({'MECScaleVsW-LowerLimitQ3':jnp.array([.1,.4,.6,.9]),'MECScaleVsW-LowerLimitQ0':jnp.array([.02,.15,.25,.45]),
                'MECScaleVsW-WValues':jnp.array([1.019,1.06,1.13]),'MECScaleVsW-Weights':jnp.array([.8,1.2,.9]),'MECScleVsW-LowerLimit-Weight':jnp.asarray(1.4),'MECScleVsW-UpperLimit-Weight':jnp.asarray(.7)})
            bounds=(.18,.24,.44,.52)
        elif args.profile=='full':
            xml=ET.parse('/Users/pbarham/opt/genie-dev/config/MECScaleVsW.xml').getroot().find("./param_set[@name='Default']")
            for key in ('MECScaleVsW-LowerLimitQ3','MECScaleVsW-LowerLimitQ0'):
                p[key]=jnp.array([float(v) for v in xml.find(f"./param[@name='{key}']").text.split(';') if v.strip()])
            p.update({'MECScaleVsW-WValues':jnp.array([.73,.8,1.]),'MECScaleVsW-Weights':jnp.array([.8,1.2,.9]),'MECScleVsW-LowerLimit-Weight':jnp.asarray(1.4),'MECScleVsW-UpperLimit-Weight':jnp.asarray(.7)})
            bounds=(.16,.3,.84,.96)
        x,unravel=ravel_pytree(p);values=[];gradients=[]
        orders=(4,6) if args.profile=='flat' else (6,8)
        native_orders=(6,8) if args.profile=='flat' else (8,10)
        for order in orders:
            print(f'MEC map integral: rule {order} and all {len(x)} XML coordinate derivatives',flush=True)
            rule=gauss_legendre(order);prediction=jax.jit(lambda xx:mapped.integral_q0_q3(bundle,profile,unravel(xx),1.,bounds,rule,rule))
            nominal=prediction(x);assert int(nominal.value_status[0])==0 and int(nominal.gradient_status[0])==0,nominal
            fn=lambda xx:prediction(xx).total
            values.append(float(fn(x)));gradients.append(np.asarray(jax.jit(jax.jacfwd(fn))(x)))
        assert np.isfinite(gradients).all()
        def reference(xx,order):
            params=unravel(xx);rows,weights=native_rule(bundle,profile,params,1.,bounds,order)
            data=checked_native(native,rows,params,shifter=True,scaler=True)
            return math.fsum(row['value']*w for row,w in zip(data[1:],weights))
        refs=[reference(x,order) for order in native_orders];np.testing.assert_allclose(values+refs[:1],refs[-1],rtol=2e-9,atol=1e-25)
        scales=np.maximum(abs(x),.001);error=float(np.max(abs((gradients[0]-gradients[1])*scales))/values[-1]);assert error<1e-7,error
        labels=[key+(f'[{i}]' if np.ndim(value) else '') for key,value in sorted(p.items()) for i in range(np.size(value))]
        topology=jax.jit(lambda xx:mapped.map_outer_edges(bundle,profile,unravel(xx),bounds[2],bounds[3],bounds[0],bounds[1])[3])
        initial_topology=np.asarray(topology(x))
        topology_hash=digest(initial_topology.tolist())
        summary=dict(complete=False,profile=args.profile,orders=orders,native_orders=native_orders,topology_hash=topology_hash,parameters={k:np.asarray(v).tolist() for k,v in p.items()},bounds=bounds,standalone=values,native=refs,gradient_refinement_scaled=error,columns=[])
        for i,key in enumerate(labels):
            checks=[]
            geometry=key.startswith(('MECScaleVsW-LowerLimit','MECScaleVsW-WValues'))
            fractions=((2e-4,5e-5,1e-5,5e-6) if key.startswith('MECScaleVsW-WValues') else (2e-4,5e-5,2.5e-5)) if geometry else (2e-4,1e-4)
            for number,fraction in enumerate(fractions):
                step=float(scales[i])*fraction;plus=np.asarray(x).copy();minus=plus.copy();plus[i]+=step;minus[i]-=step
                same_topology=bool(np.array_equal(initial_topology,np.asarray(topology(plus))) and np.array_equal(initial_topology,np.asarray(topology(minus))))
                refplus,refminus=reference(plus,native_orders[0]),reference(minus,native_orders[0])
                for changed,expected in ((plus,refplus),(minus,refminus)):
                    result=prediction(changed);assert int(result.value_status[0])==0
                    np.testing.assert_allclose(float(result.total),expected,rtol=2e-9,atol=1e-25)
                fd=(refplus-refminus)/(2*step);error=abs((fd-gradients[-1][i])*scales[i]/values[-1])
                diagnostic=geometry and number<len(fractions)-2
                checks.append(dict(step=step,native_fd=fd,scaled_error=float(error),same_topology=same_topology,diagnostic_only=diagnostic))
                if not diagnostic:
                    assert same_topology,('FD crossed panel topology',key,step)
                    assert error<3e-5,(key,error)
            summary['columns'].append(dict(parameter=key,ad=float(gradients[-1][i]),checks=checks));atomic_json(args.out/'qualification.json',summary)
            print(f'MEC map integral {i+1}/{len(labels)}: {key} both native FD steps passed',flush=True)
        assert initial_hashes=={str(p.relative_to(ROOT)):sha(p) for p in paths},'Scientific source changed while qualification ran'
        summary.update(complete=True,new_native=native.calls,reused_native=native.cached,seconds=time.monotonic()-start,source_hashes={str(p.relative_to(ROOT)):sha(p) for p in paths},scope='Direct Ar CC finite bin for '+args.profile+' lower-spline/map profile; all present XML coordinates at two steps. This fixture is not general total or arbitrary topology qualification.')
        atomic_json(args.out/'qualification.json',summary)
if __name__=='__main__':main()
