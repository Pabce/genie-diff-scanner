#!/usr/bin/env python3
"""Bounded native weak RS density pilot, with explicit normalization and assets."""
import argparse,fcntl,json,os,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.models import res_weak as rs
from direct_native_campaign import DirectCampaign,sha
ROOT=Path(__file__).resolve().parents[1];GENIE=Path(os.environ.get('GENIE','/Users/pbarham/opt/genie-dev'))

def source_closure():
    sources=[ROOT/'reference/res_weak_xsec.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/res-weak-xsec-build-command.json']
    for name in ('ReinSehgalRESPXSec','ReinSehgalRESXSecFast','RSHelicityAmplModelCC','RSHelicityAmplModelNCp','RSHelicityAmplModelNCn','RSHelicityAmpl','FKR'):
        sources.extend((GENIE/'src/Physics/Resonance/XSection').glob(name+'.*'))
    for name in ('CommonParam','ReinSehgalRESPXSec','ReinSehgalRESXSecFast','RSHelicityAmplModelCC','RSHelicityAmplModelNCp','RSHelicityAmplModelNCn','master_config','ModelConfiguration'):
        sources.extend([GENIE/'config'/(name+'.xml'),GENIE/'config/G21_11a'/(name+'.xml')])
    sources.extend(GENIE/'src'/p for p in ('Framework/Conventions/Constants.h','Framework/Conventions/Controls.h','Framework/Utils/BWFunc.cxx','Framework/Utils/KineUtils.cxx','Framework/ParticleData/BaryonResUtils.cxx','Framework/Interaction/KPhaseSpace.cxx','Framework/EventGen/XSecAlgorithmI.cxx','Framework/Algorithm/Algorithm.cxx','Framework/Algorithm/AlgConfigPool.cxx','Framework/Utils/XmlParserUtils.cxx','Framework/Utils/TuneId.cxx','Framework/Numerical/Spline.cxx'))
    sources.extend((GENIE/'data/evgen/rein_sehgal/res').glob('*scaling_factors.dat'));return sources


def qualify(native,out,parameters,c,counts,tables):
    started=time.monotonic();keys=tuple(dict.fromkeys(rs.parameter_keys('CC')+rs.parameter_keys('NC')))
    p={**parameters['CC'],**parameters['NC']};vector=jnp.array([p[k] for k in keys])
    groups=[(r,cc,hit,probe) for r in range(18) for cc,hit,probe in ((0,2112,14),(0,2212,-14),(1,2212,14),(1,2112,-14))]
    coords=[(5.,w,q) for w in (1.2,1.55) for q in (.02,.2,1.)]
    points=[[r,cc,hit,probe,e,w,q,0] for r,cc,hit,probe in groups for e,w,q in coords]
    total_specs=[(0,0,2112,14,5.),(1,0,2212,-14,5.),(8,0,2212,-16,20.),(0,1,2212,14,5.),(1,1,2112,-14,5.),(8,1,2212,14,5.)]
    totals=[[r,cc,hit,probe,e,1.23,.2,1] for r,cc,hit,probe,e in total_specs];rows=points+totals
    numeric={'gsl-relative-tolerance':1e-8,'gsl-max-eval':500000}
    data=native('RS',rows,numeric);reference=np.array([r['value'] for r in data[1:]])
    e,w,q=(jnp.array([r[i] for r in coords]) for i in range(3))
    def predict(v,order=48):
        pars=dict(zip(keys,v));norms=[rs.normalization(pars,c,r,counts[r]) for r in range(18)];values=[]
        for r,cc,hit,probe in groups:
            current='NC' if cc else 'CC';allowed=rs.support(c,e,w,q,current=current,probe=probe,hit=hit)
            raw=rs._raw(pars,c,e,w,q,current=current,probe=probe,hit=hit,resonance=r,norm=norms[r],tau_table=None)
            values.append(jnp.where(allowed,raw,0.))
        for r,cc,hit,probe,energy in total_specs:
            current='NC' if cc else 'CC';pars_current={k:pars[k] for k in rs.parameter_keys(current)}
            val=rs.integral(pars_current,energy,current=current,probe=probe,hit=hit,resonance=r,counts=counts,constants=c,tau_table=tables.get(str(probe)),w_order=order,q_order=order)
            values.append(jnp.atleast_1d(val))
        return jnp.concatenate(values)
    print('Weak RS compiling joint values and XML Jacobian; native baseline checkpoint saved',flush=True)
    fn=jax.jit(predict);actual=np.asarray(fn(vector));np.testing.assert_allclose(actual[:len(points)],reference[:len(points)],rtol=3e-11,atol=1e-28)
    np.testing.assert_allclose(actual[len(points):],reference[len(points):],rtol=2e-7,atol=1e-27)
    jac=np.asarray(jax.jit(jax.jacfwd(predict))(vector));print('Weak RS joint XML Jacobian computed; refining total values/derivatives',flush=True)
    refine=jax.jit(lambda v:predict(v,80));refined=np.asarray(refine(vector));refined_jac=np.asarray(jax.jit(jax.jacfwd(lambda v:predict(v,80)))(vector))
    scale=np.maximum(abs(reference),1e-24);value_refine=float(np.max(abs(actual-refined)/scale));gradient_refine=float(np.max(abs(jac-refined_jac)/scale[:,None]))
    assert value_refine<2e-6,(value_refine,'value refinement');assert gradient_refine<2e-5,(gradient_refine,'gradient refinement')
    checks=[]
    for i,key in enumerate(keys):
        for fraction in ((5e-6,1.25e-6) if key in rs.WIDTH_KEYS else (5e-5,1.25e-5)):
            step=fraction*max(abs(p[key]),.1);changed=[]
            for sign in (-1,1):
                override={**numeric,key:p[key]+sign*step};result=native('RS',rows,override);values=np.array([r['value'] for r in result[1:]])
                prediction=np.asarray(fn(vector.at[i].add(sign*step)))
                np.testing.assert_allclose(prediction[:len(points)],values[:len(points)],rtol=3e-11,atol=1e-28)
                np.testing.assert_allclose(prediction[len(points):],values[len(points):],rtol=2e-7,atol=1e-27);changed.append(values)
            fd=(changed[1]-changed[0])/(2*step)
            point_error=float(np.max(abs(fd[:len(points)]-jac[:len(points),i])/scale[:len(points)]));total_error=float(np.max(abs(fd[len(points):]-jac[len(points):,i])/scale[len(points):]))
            assert point_error<2e-5,(key,point_error);assert total_error<3e-4,(key,total_error)
            checks.append(dict(key=key,step=step,max_scaled_point_derivative_error=point_error,max_scaled_total_derivative_error=total_error))
            atomic_json(out/'xml-progress.json',dict(state='running',completed=checks))
        print(f'Weak RS XML complete {i+1}/{len(keys)}: {key}',flush=True)
    # Flavor/mass/threshold checks are distinct from the smaller derivative grid.
    extra=[]
    for probe in (12,-12,14,-14,16,-16):
        hit=2112 if probe>0 else 2212
        for energy in (.03,.3,1.,3.,5.,20.):
            for r in (0,1,8):extra.append([r,0,hit,probe,energy,1.2,.2,0])
        extra.append([0,0,hit,probe,.05 if abs(probe)==12 else .3 if abs(probe)==14 else 5.,1.2,.2,1])
        for hit in (2212,2112):
            for energy in (.05,.3,5.):extra.append([0,1,hit,probe,energy,1.2,.02,0])
    result=native('RS',extra,numeric);extra_checks=[]
    for i,(row,record) in enumerate(zip(extra,result[1:])):
        r,cc,hit,probe,energy,w,q,total=row;current='NC' if cc else 'CC';kwargs=dict(current=current,probe=probe,hit=hit,resonance=r,counts=counts,constants=c,tau_table=tables.get(str(probe)))
        value=float(rs.integral(parameters[current],energy,**kwargs,w_order=80,q_order=80) if total else rs.density(parameters[current],energy,w,q,**kwargs))
        np.testing.assert_allclose(value,record['value'],rtol=2e-6 if total else 3e-11,atol=1e-27)
        extra_checks.append(dict(row=row,native=record['value'],standalone=value))
        if i%36==35:print(f'Weak RS flavor/threshold check {i+1}/{len(extra)}',flush=True)
    atomic_json(out/'qualification-fixtures.json',dict(rows=rows,native=reference.tolist(),standalone=actual.tolist(),parameters=parameters,constants=c._asdict(),counts=counts,tau_tables=tables,extra=extra_checks))
    summary=dict(state='passed',profile='RS_NoPauliBlock_free_CC_NC',point_count=len(points),total_count=len(totals),flavor_threshold_count=len(extra),xml_parameter_keys=keys,xml_checks=checks,
        value_refinement_max_relative=value_refine,gradient_refinement_max_scaled=gradient_refine,max_point_relative_error=float(np.max(abs(actual[:len(points)]-reference[:len(points)])/scale[:len(points)])),max_total_relative_error=float(np.max(abs(actual[len(points):]-reference[len(points):])/scale[len(points):])),
        source_identity={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'src/genie_diff_scanner/models/res_weak.py',ROOT/'src/genie_diff_scanner/models/res_weak_helicity.py',Path(__file__))},native_identity_hash=native.identity_hash,
        timing=dict(seconds=time.monotonic()-started,fresh_native_calls=native.calls,reused_native_calls=native.cached),full_P14_complete=False,
        caveats=['Fixed native Simpson count cells; reprepare counts outside cell, no two-sided derivative at count transition','RS tau reduction tables are explicit fixed assets','No nuclear folding, BSKLN massive CC, SPP routing or alternate form factors qualified by this receipt'])
    atomic_json(out/'summary.json',summary);print('Weak RS density/integral/XML qualification complete',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--qualify',action='store_true');args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    build=json.loads((ROOT/'out/reference/res-weak-xsec-build-receipt.json').read_text());assert build['source_sha256']==sha(ROOT/'reference/res_weak_xsec.cxx') and build['binary_sha256']==sha(ROOT/'out/reference/res_weak_xsec')
    native=DirectCampaign(out,ROOT/'out/reference/res_weak_xsec',source_closure(),genie=GENIE)
    rows=[[r,current,hit,probe,e,w,q,0] for r in range(18) for current,hit,probe in ((0,2112,14),(0,2212,-14),(1,2212,14),(1,2112,-14)) for e,w,q in ((5.,1.23,.2),(5.,1.6,.8))]
    rows += [[r,0,hit,probe,e,w,q,0] for r in (0,1,8) for hit,probe in ((2112,16),(2212,-16)) for e,w,q in ((3.,1.23,.2),(5.,1.23,.2),(20.,1.6,.8))]
    result=native('RS',rows);meta=result[0];reg=meta['registry'];defaults={'MaxNWidthForN0Res':6.,'MaxNWidthForGNRes':4.,'MaxNWidthForN2Res':2.}
    parameters={current:{k:reg[k]['value'] if k in reg else defaults[k] for k in rs.parameter_keys(current)} for current in ('CC','NC')}
    c=rs.Constants(**meta['constants'],masses=tuple(r['mass'] for r in meta['resonances']),widths=tuple(r['width'] for r in meta['resonances']))
    counts=rs.normalization_counts(parameters['CC'],c)
    tables={str(sign*16):np.loadtxt(GENIE/('data/evgen/rein_sehgal/res/'+('nutau' if sign>0 else 'nutaubar')+'_xsec_scaling_factors.dat')).T.tolist() for sign in (1,-1)}
    norm=np.asarray([rs.normalization(parameters['CC'],c,i,counts[i]) for i in range(18)]);normref=np.array([r['norm'] for r in meta['resonances']]);np.testing.assert_allclose(norm,normref,rtol=3e-13)
    actual=[]
    for i,row in enumerate(rows):
        r,cc,hit,probe,e,w,q,total=row;current='NC' if cc else 'CC'
        actual.append(float(rs.density(parameters[current],e,w,q,current=current,probe=probe,hit=hit,resonance=r,counts=counts,constants=c,tau_table=tables.get(str(probe)))))
        if i%36==35:print(f'Weak RS standalone pilot {i+1}/{len(rows)} rows',flush=True)
    actual=np.array(actual);reference=np.array([r['value'] for r in result[1:]])
    atomic_json(out/'pilot-values.json',dict(rows=rows,standalone=actual.tolist(),native=reference.tolist(),parameters=parameters,constants=c._asdict(),counts=counts,tau_tables=tables,meta=meta))
    np.testing.assert_allclose(actual,reference,rtol=3e-11,atol=1e-28)
    summary=dict(state='pilot_passed',profile='RS_NoPauliBlock_free_CC_NC',points=len(rows),max_relative_error=float(np.max(abs(actual-reference)/np.maximum(abs(reference),1e-28))),normalization_max_relative_error=float(np.max(abs(norm-normref)/normref)),
        source_identity={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'src/genie_diff_scanner/models/res_weak.py',ROOT/'src/genie_diff_scanner/models/res_weak_helicity.py',Path(__file__))},native_identity_hash=native.identity_hash,elapsed_seconds=time.monotonic()-started,
        gradients_qualified=False,integrals_qualified=False,full_P14_complete=False)
    atomic_json(out/'pilot.json',summary);print('Weak RS point pilot passed',flush=True)
    if args.qualify:qualify(native,out,parameters,c,counts,tables)

if __name__=='__main__':
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        print('Weak RS point pilot waiting for shared lock',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main()
