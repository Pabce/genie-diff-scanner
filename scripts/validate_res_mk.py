#!/usr/bin/env python3
"""Bounded native MK2020 pion-angle pilot; no qualification implied by pilot."""
import argparse,fcntl,json,os,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from genie_diff_scanner.models import res_mk as mk
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
ROOT=Path(__file__).resolve().parents[1];GENIE=Path(os.environ.get('GENIE','/Users/pbarham/opt/genie-dev'))

def source_closure():
    paths=[ROOT/'reference/res_mk.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/res-mk-build-command.json']
    for name in ('MKSPPPXSec2020','SPPXSec','RSHelicityAmplModelCC','RSHelicityAmplModelNCp','RSHelicityAmplModelNCn','RSHelicityAmpl','FKR'):
        paths.extend((GENIE/'src/Physics/Resonance/XSection').glob(name+'.*'))
    for name in ('MKFFCC','MKFFEM','LwlynSmithFF','LwlynSmithFFCC','GalsterELFormFactorsModel','DipoleAxialFormFactorModel','ELFormFactors','QELFormFactors','AxialFormFactor'):
        paths.extend((GENIE/'src/Physics/QuasiElastic/XSection').glob(name+'.*'))
    paths.extend(GENIE/'src'/p for p in ('Framework/Interaction/SppChannel.h','Framework/Interaction/KPhaseSpace.cxx','Framework/Interaction/ProcessInfo.cxx','Framework/ParticleData/BaryonResUtils.cxx','Framework/ParticleData/BaryonResList.cxx','Framework/Utils/BWFunc.cxx','Framework/Utils/KineUtils.cxx','Framework/Conventions/Constants.h','Framework/EventGen/XSecAlgorithmI.cxx','Framework/Algorithm/Algorithm.cxx','Framework/Algorithm/AlgConfigPool.cxx','Framework/Utils/XmlParserUtils.cxx','Framework/Utils/TuneId.cxx'))
    return paths

def inputs(meta):
    reg=meta['registry'];p={k:reg[k]['value'] if k in reg else mk.DEFAULTS[k] for k in set(mk.TOP_KEYS)|{'RES-CC-XSecScale','RES-NC-XSecScale','WeinbergAngle','CKM-Vud'}}
    for child in meta['providers'].values():
        for section in ('elastic_registry','axial_registry'):
            if section not in child:continue
            for key in mk.qel.parameter_keys('MKCC'):
                if key not in child[section]:continue
                value=child[section][key]['value']
                if key in p:assert p[key]==value,(key,p[key],value,'Consumer alias requires explicit representation')
                p[key]=value
    mass=meta['masses'];c=mk.Constants(proton_mass=mass['2212'],neutron_mass=mass['2112'],pion_mass=(mass['111']+mass['211']+mass['-211'])/3,masses=tuple(r['mass'] for r in meta['resonances']),widths=tuple(r['width'] for r in meta['resonances']))
    for i,r in enumerate(meta['resonances']):assert (r['angular_momentum']+1)//2==mk.resonance.JR[i] and r['cj']==mk.resonance.CJ[i] and r['ds']==mk.resonance.DS[i]
    return {cur:{k:p[k] for k in mk.parameter_keys(cur)} for cur in ('CC','NC')},c,tuple(r['branching'] for r in meta['resonances'])

def qualify_xml(native,out,p,c,br):
    """All named XML columns, angular values and explicit pion integration."""
    import jax.numpy as jnp
    started=time.monotonic();out.mkdir(parents=True,exist_ok=True)
    keys=tuple(sorted(set(p['CC'])|set(p['NC'])));nominal={**p['CC'],**p['NC']};vector=jnp.array([nominal[k] for k in keys])
    groups=[];rows=[]
    coords=((5.,1.2,.1,-.7,.4),(5.,1.45,.3,.2,1.3),(5.,1.8,.5,.8,2.2),(5.,1.55,.8,-.3,4.1))
    for channel in (1,2,4,6,8,9,11,13):
        probe=14 if channel<=7 else -14;start=len(rows)
        rows.extend([[channel,probe,*point,4] for point in coords])
        groups.append(dict(channel=channel,probe=probe,kind='points',start=start,stop=len(rows),coords=coords))
    xn,xw=np.polynomial.legendre.leggauss(64)
    for channel,probe,e,w,q in ((2,14,5.,1.45,.3),(4,14,5.,1.45,.3),(9,-14,5.,1.45,.3),(2,16,20.,1.45,.5)):
        start=len(rows);rows.extend([[channel,probe,e,w,q,float(x),0.,3] for x in xn])
        groups.append(dict(channel=channel,probe=probe,kind='pion_integral',start=start,stop=len(rows),point=(e,w,q)))
    data=native('NoPauliBlock',rows);ref=np.array([r['value'] for r in data[1:]])
    signature=digest(dict(native_identity=native.identity_hash,parameters=p,constants=c._asdict(),branching=br,rows=rows,source={str(f):sha(f) for f in [Path(__file__),*[ROOT/'src/genie_diff_scanner/models'/('res_mk'+suffix+'.py') for suffix in ('','_background','_resonance')]]}))
    checkpoint=out/'jax-progress.json';saved=json.loads(checkpoint.read_text()) if checkpoint.exists() else None
    if saved is not None and saved['signature']!=signature:raise ValueError('MK processing identity changed; preserve this output and choose a new directory')
    completed=0 if saved is None else saved['completed_groups']
    predictions=[] if saved is None else saved['values'];jacobians=[] if saved is None else saved['jacobian'];compressed=[] if saved is None else saved['native_reduced'];refined=[] if saved is None else saved['refinement']
    for i,g in enumerate(groups):
        if i<completed:
            print(f'MK XML resume saved JAX group {i+1}/{len(groups)}',flush=True);continue
        channel,probe=g['channel'],g['probe'];current,_=mk.channel_info(channel,probe)
        def fn(v,order=64):
            pars={key:v[keys.index(key)] for key in mk.parameter_keys(current)}
            if g['kind']=='points':
                e,w,q,ct,phi=(jnp.array([r[k] for r in g['coords']]) for k in range(5))
                return mk.density(pars,e,w,q,ct,channel=channel,probe=probe,branching=br,constants=c,phi=phi)
            return jnp.atleast_1d(mk.inclusive_density(pars,*g['point'],channel=channel,probe=probe,branching=br,constants=c,pion_order=order))
        value=np.asarray(jax.jit(fn)(vector));jac=np.asarray(jax.jit(jax.jacfwd(fn))(vector))
        native_values=ref[g['start']:g['stop']]
        expected=native_values if g['kind']=='points' else np.atleast_1d(np.dot(xw,native_values))
        np.testing.assert_allclose(value,expected,rtol=5e-10,atol=1e-27)
        if g['kind']=='pion_integral':
            coarse=np.asarray(jax.jit(lambda v:fn(v,32))(vector));coarse_jac=np.asarray(jax.jit(jax.jacfwd(lambda v:fn(v,32)))(vector));scale=np.maximum(abs(expected),1e-25)
            err=float(np.max(abs(value-coarse)/scale));derr=float(np.max(abs(jac-coarse_jac)/scale[:,None]));assert err<1e-7 and derr<1e-6,(err,derr)
            refined.append(dict(group=i,relative_value=err,scaled_gradient=derr))
        predictions.extend(value.tolist());jacobians.extend(jac.tolist());compressed.extend(expected.tolist())
        atomic_json(out/'jax-progress.json',dict(signature=signature,completed_groups=i+1,groups=groups[:i+1],values=predictions,native_reduced=compressed,jacobian=jacobians,keys=keys,refinement=refined))
        print(f'MK XML value/Jacobian group {i+1}/{len(groups)} ready',flush=True)
        jax.clear_caches()
    actual=np.array(predictions);jac=np.array(jacobians);baseline=np.array(compressed);scale=np.maximum(abs(baseline),1e-25);checks=[]
    for i,key in enumerate(keys):
        for fraction in (5e-5,1.25e-5):
            step=fraction*max(abs(nominal[key]),1e-4);values=[]
            for sign in (-1,1):
                result=native('NoPauliBlock',rows,{key:nominal[key]+sign*step});rr=np.array([r['value'] for r in result[1:]]);reduced=[]
                for g in groups:
                    vv=rr[g['start']:g['stop']];reduced.extend(vv.tolist() if g['kind']=='points' else [float(np.dot(xw,vv))])
                values.append(np.array(reduced))
            fd=(values[1]-values[0])/(2*step);error=float(np.max(abs(fd-jac[:,i])/scale));assert error<1e-4,(key,error)
            checks.append(dict(key=key,step=step,maximum_scaled_error=error,ad=jac[:,i].tolist(),native_fd=fd.tolist()))
            atomic_json(out/'xml-progress.json',dict(completed=checks))
        print(f'MK XML complete {i+1}/{len(keys)}: {key}',flush=True)
    atomic_json(out/'fixtures.json',dict(rows=rows,parameters=p,constants=c._asdict(),branching=br,native=ref.tolist(),groups=groups,values=actual.tolist(),native_reduced=baseline.tolist(),keys=keys,jacobian=jac.tolist()))
    atomic_json(out/'summary.json',dict(state='passed',angular_point_count=32,pion_integral_cases=4,xml_keys=keys,checks=checks,refinement=refined,maximum_scaled_derivative_error=max(x['maximum_scaled_error'] for x in checks),native_identity_hash=native.identity_hash,source_hashes={str(f.relative_to(ROOT)):sha(f) for f in [ROOT/'src/genie_diff_scanner/models'/('res_mk'+suffix+'.py') for suffix in ('','_background','_resonance')]},seconds=time.monotonic()-started,full_P14_complete=False,caveats=['Pointwise zero derivatives of MK-WMax and background switching endpoints are not integral/boundary qualification','No full W-Q2 total qualification in this stage']))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--xml',action='store_true');args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    build=json.loads((ROOT/'out/reference/res-mk-build-receipt.json').read_text());assert build['source_sha256']==sha(ROOT/'reference/res_mk.cxx') and build['binary_sha256']==sha(ROOT/'out/reference/res_mk')
    native=DirectCampaign(out,ROOT/'out/reference/res_mk',source_closure(),genie=GENIE)
    rows=[[channel,14 if channel<=7 else -14,5.,1.3,.3,.2,.7,dim] for channel in range(1,15) for dim in (3,4)]
    rows += [[channel,flavor if channel<=7 else -flavor,20. if flavor==16 else 5.,1.5,.4,-.3,2.,dim] for channel in (1,2,4,6,8,9,11,13) for flavor in (12,16) for dim in (3,4)]
    data=native('NoPauliBlock',rows);p,c,br=inputs(data[0]);checks=[]
    atomic_json(out/'native-fixture.json',dict(rows=rows,native=data,parameters=p,constants=c._asdict(),branching=br))
    for i,(row,r) in enumerate(zip(rows,data[1:])):
        ch,probe,e,w,q,ct,phi,dim=row;cur,_=mk.channel_info(ch,probe)
        value=float(mk.density(p[cur],e,w,q,ct,channel=ch,probe=probe,branching=br,constants=c,phi=phi if dim==4 else None))
        checks.append(dict(row=row,native=r['value'],standalone=value,relative_error=abs(value-r['value'])/max(abs(r['value']),1e-25)))
        atomic_json(out/'progress.json',dict(state='running',checks=checks))
        np.testing.assert_allclose(value,r['value'],rtol=2e-10,atol=1e-27)
        if i%4==3:print(f'MK2020 angular pilot {i+1}/{len(rows)} compared',flush=True)
    atomic_json(out/'summary.json',dict(state='pilot_passed',checks=checks,maximum_relative_error=max(x['relative_error'] for x in checks),native_identity_hash=native.identity_hash,source_hashes={str(f.relative_to(ROOT)):sha(f) for f in [ROOT/'src/genie_diff_scanner/models'/('res_mk'+suffix+'.py') for suffix in ('','_background','_resonance')]},seconds=time.monotonic()-started,full_P14_complete=False,xml_derivatives_qualified=False,integrals_qualified=False))
    print('MK2020 angular pilot passed',flush=True)
    if args.xml:qualify_xml(native,out/'xml',p,c,br)

if __name__=='__main__':
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        print('MK2020 angular pilot waiting for shared lock',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main()
