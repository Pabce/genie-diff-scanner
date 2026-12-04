#!/usr/bin/env python3
"""Fresh native empirical-MEC shape/finite-integral pilot, no QE-total closure."""
import argparse,fcntl,json,math,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from direct_native_campaign import DirectCampaign,sha
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.models import mec_empirical as m
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')


def make_campaign(out,*,tune='G21_11a_00_000'):
    paths=[ROOT/'reference/mec_empirical.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/mec-empirical-build-command.json']
    paths += [GENIE/'src'/p for p in ['Physics/Multinucleon/XSection/EmpiricalMECPXSec2015.cxx','Framework/Utils/KineUtils.cxx','Framework/Interaction/KPhaseSpace.cxx','Framework/Interaction/Interaction.cxx','Framework/Interaction/InitialState.cxx','Framework/Conventions/Constants.h','Framework/Conventions/Controls.h']]
    return DirectCampaign(out,ROOT/'out/reference/mec_empirical',paths,genie=GENIE,tune=tune)


def checked(native,rows,p,cut=None):
    overrides={'model::'+k:float(v) for k,v in p.items()}
    if cut is not None:overrides['kinematics::EM-Q2-min']=float(cut)
    data=native('EmpiricalG18' if native.tune=='G18_10a_00_000' else 'Empirical',rows,overrides)
    for key,value in overrides.items():
        consumer,name=key.split('::');actual=data[0]['registry' if consumer=='model' else 'kinematics_registry'][name]['value'];assert actual==value,(key,value,actual)
    return data


def pure_row(p,r,cut=.02):
    options=dict(cluster_mass=r['cluster_mass'],final_mass=r['final_mass'],current=r['current'],em_q2_min=cut)
    if r['mode']==0:return m.shape_wq2(p,r['rest_energy'],r['w'],r['q2'],**options).value
    if r['mode']==1:return m.shape_tlcos(p,r['energy'],r['input_x'],r['input_y'],hit_p4_mass=r['hit_p4_mass'],incident_mass=r['incident_mass'],**options).value
    raise ValueError('Rate child closure excluded from this campaign')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    paths=[Path(__file__),ROOT/'src/genie_diff_scanner/models/mec_empirical.py',ROOT/'reference/mec_empirical.cxx']
    sources={str(p.relative_to(ROOT)):sha(p) for p in paths};atomic_json(args.out/'source-identity.json',sources)
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        while True:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:print('Empirical shape waiting for shared compute lock',flush=True);time.sleep(10)
        start=time.monotonic();native=make_campaign(args.out);rows=[]
        for current in ('CC','NC','EM'):
            for probe in ((11,-11,13,-13,15,-15) if current=='EM' else (12,-12,14,-14,16,-16)):
                energy=5. if abs(probe) in (15,16) else 1.
                for cluster in m.CLUSTERS.values():
                    for w,q in [(2.1,.1),(2.15,.3),(2.2,.8)]:rows.append([1000180400,probe,current,cluster,energy,w,q,0])
                    if abs(probe) not in (15,16):rows.append([1000180400,probe,current,cluster,energy,.6,.9,1])
        raw=checked(native,rows,{});p={k:jnp.asarray(raw[0]['registry'][k]['value'],dtype=jnp.float64) for k in sorted(m.SHAPE_KEYS)}
        cut=float(raw[0]['effective_em_q2_min'])
        fn=jax.jit(lambda pp:jnp.stack([pure_row(pp,r,cut) for r in raw[1:]]));values=np.asarray(fn(p));refs=np.array([r['value'] for r in raw[1:]])
        np.testing.assert_allclose(values,refs,rtol=2e-10,atol=1e-26)
        atomic_json(args.out/'fixtures.json',dict(meta=raw[0],parameters={k:float(v) for k,v in p.items()},rows=rows,native=raw[1:],standalone=values.tolist()))
        gradient=jax.jit(jax.jacfwd(fn))(p);columns=[]
        for key in p:
            checks=[]
            for fraction in (2e-5,1e-5):
                h=float(abs(p[key]))*fraction;a={**p,key:p[key]+h};b={**p,key:p[key]-h}
                plus=checked(native,rows,a);minus=checked(native,rows,b);fd=(np.array([r['value'] for r in plus[1:]])-np.array([r['value'] for r in minus[1:]]))/(2*h)
                error=float(np.max(abs(fd-np.asarray(gradient[key]))*abs(p[key])/np.maximum(abs(refs),1e-20)))
                assert error<2e-5,(key,error);checks.append(dict(step=h,maximum_scaled_error=error))
            columns.append(dict(parameter=key,checks=checks));atomic_json(args.out/'point-progress.json',columns);print(f'Empirical shape {len(columns)}/3 XML derivative columns passed',flush=True)
        # Interior EM box: native cut is the active lower Q² boundary. Gaussian
        # panels, W/Q² coordinates, and their weights are rebuilt independently.
        active_native=make_campaign(args.out/'active-kinematics',tune='G18_10a_00_000')
        representative=next(r for r in raw[1:] if r['probe']==11 and r['cluster']==m.CLUSTERS['pn'] and r['mode']==0)
        options=dict(cluster_mass=representative['cluster_mass'],final_mass=representative['final_mass'],current='EM')
        bounds=(2.09,2.18,.01,.2);joint={**p,'EM-Q2-min':jnp.asarray(.02)};x,unravel=ravel_pytree(joint)
        def value(xx,order):
            pp=unravel(xx);cut=pp['EM-Q2-min'];shape={k:pp[k] for k in p};rule=gauss_legendre(order)
            return m.shape_box_integral(shape,1.,bounds,rule,rule,em_q2_min=cut,**options).value
        pure=[float(jax.jit(lambda xx:value(xx,o))(x)) for o in (12,16)]
        gradients=[np.asarray(jax.jit(jax.jacfwd(lambda xx:value(xx,o)))(x)) for o in (12,16)]
        def reference(xx,order):
            pp=unravel(xx);shape={k:pp[k] for k in p};cut=float(pp['EM-Q2-min']);peak=float(pp['EmpiricalMEC-Mass']);width=float(pp['EmpiricalMEC-Width'])
            edges=sorted(set([bounds[0],bounds[1],*[max(bounds[0],min(bounds[1],peak+width*z)) for z in (-39,-8,-4,0,4,8,39)]]));nodes,weights=np.polynomial.legendre.leggauss(order);rr=[];ww=[]
            for a,b in zip(edges[:-1],edges[1:]):
                for i,node in enumerate(nodes):
                    w=(a+b+(b-a)*node)/2
                    for j,nq in enumerate(nodes):
                        q=(cut+bounds[3]+(bounds[3]-cut)*nq)/2
                        rr.append([1000180400,11,'EM',m.CLUSTERS['pn'],1.,w,q,0]);ww.append(weights[i]*weights[j]*(b-a)*(bounds[3]-cut)/4)
            result=checked(active_native,rr,shape,cut)
            assert all(r['value']>0 for r in result[1:]),'Pilot box no longer wholly inside other native supports'
            return math.fsum(r['value']*v for r,v in zip(result[1:],ww))
        native_values=[reference(x,o) for o in (16,20)];np.testing.assert_allclose(pure+native_values[:1],native_values[-1],rtol=2e-10,atol=1e-24)
        scale=np.maximum(abs(x),.001);refinement=float(np.max(abs((gradients[0]-gradients[1])*scale))/pure[-1]);assert refinement<1e-8,refinement
        integral_columns=[]
        for i,key in enumerate(sorted(joint)):
            checks=[]
            fractions=(2e-5,1e-5,5e-6) if key=='EmpiricalMEC-Mass' else (2e-5,1e-5)
            for number,fraction in enumerate(fractions):
                h=float(scale[i])*fraction;a=np.array(x);b=a.copy();a[i]+=h;b[i]-=h
                fd=(reference(a,16)-reference(b,16))/(2*h);error=float(abs((fd-gradients[-1][i])*scale[i]/pure[-1]));diagnostic=key=='EmpiricalMEC-Mass' and number==0
                if not diagnostic:assert error<2e-6,(key,error)
                checks.append(dict(step=h,scaled_error=error,diagnostic_only=diagnostic))
            integral_columns.append(dict(parameter=key,ad=float(gradients[-1][i]),checks=checks));atomic_json(args.out/'integral-progress.json',integral_columns);print(f'Empirical raw EM shape integral {i+1}/4 XML derivative columns passed',flush=True)
        assert sources=={str(p.relative_to(ROOT)):sha(p) for p in paths}
        atomic_json(args.out/'qualification.json',dict(complete=True,point_count=len(rows),point_columns=columns,integral_standalone=pure,integral_native=native_values,integral_columns=integral_columns,gradient_refinement_scaled=refinement,new_native=native.calls+active_native.calls,reused_native=native.cached+active_native.cached,point_tune=native.tune,integral_tune=active_native.tune,em_cut_source=raw[0]['em_cut_source'],seconds=time.monotonic()-start,source_hashes=sources,scope='Unnormalized native empirical shape and finite interior EM W,Q2 box, including live EM cut; excludes selected-QE normal total and MECXSec/Fast reweighting full-domain total.'))
if __name__=='__main__':main()
