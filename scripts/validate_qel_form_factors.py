#!/usr/bin/env python3
"""Immutable native LS/MK/TE provider values and all active XML derivatives."""
import argparse,fcntl,json,os,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from direct_native_campaign import DirectCampaign,sha
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.models import qel_form_factors as qel,transverse_enhancement as te
from genie_diff_scanner.models.elastic_form_factors import elastic_form_factors,elastic_parameter_keys
ROOT=Path(__file__).resolve().parents[1];GENIE=Path(os.environ.get('GENIE','/Users/pbarham/opt/genie-dev'))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--pilot',action='store_true');args=ap.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    receipt=json.loads((ROOT/'out/reference/qel-form-factors-build-receipt.json').read_text())
    assert receipt['source_sha256']==sha(ROOT/'reference/qel_form_factors.cxx')
    assert receipt['binary_sha256']==sha(ROOT/'out/reference/qel_form_factors')
    sources=[ROOT/'reference/qel_form_factors.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/qel-form-factors-build-command.json']
    names=('LwlynSmithFF','LwlynSmithFFCC','LwlynSmithFFNC','MKFFCC','MKFFEM','BBA07ELFormFactorsModel','GalsterELFormFactorsModel','DipoleAxialFormFactorModel','TransverseEnhancementFFModel','ELFormFactors','AxialFormFactor')
    for name in names:sources.extend((GENIE/'src/Physics/QuasiElastic/XSection').glob(name+'.*'))
    for name in names+('CommonParam','master_config','ModelConfiguration'):
        sources.extend([GENIE/'config'/(name+'.xml'),GENIE/'config/G21_11a'/(name+'.xml')])
    sources.extend(GENIE/'src'/path for path in ('Framework/Utils/ConfigIsotopeMapUtils.cxx','Framework/Algorithm/Algorithm.cxx','Framework/Algorithm/AlgConfigPool.cxx','Framework/Utils/XmlParserUtils.cxx','Framework/Utils/TuneId.cxx','Framework/Interaction/Interaction.cxx','Framework/Interaction/Target.cxx','Framework/ParticleData/PDGLibrary.cxx','Framework/Conventions/Constants.h'))
    native=DirectCampaign(out,ROOT/'out/reference/qel_form_factors',sources,genie=GENIE)
    rows=[]
    for i,provider in enumerate(qel.PROVIDERS):
        for hit in (2212,2112):
            for probe in ((11,-11) if provider=='MKEM' else (12,-12,14,-14,16,-16)):
                for q in (0.,1e-4,.02,.2,1.,5.):rows.append([i,1000010010 if hit==2212 else 1000000010,hit,probe,5.,q])
    base=native('all',rows);meta=base[0];ref=np.asarray([v['value'] for v in base[1:]],float)
    params={};functions={};jacobians={};masks={};checks=[];point_error=0.
    for i,provider in enumerate(qel.PROVIDERS):
        r=meta['providers'][i];merged={**r['registry'],**r['elastic_registry'],**r.get('axial_registry',{})}
        keys=qel.parameter_keys(provider);p={k:merged[k]['value'] for k in keys};params[provider]=p
        mask=np.asarray([r[0]==i for r in rows]);masks[provider]=mask
        qq=jnp.array([r[5] for r in rows if r[0]==i]);mm=jnp.array([meta['masses'][str(r[2])] for r in rows if r[0]==i])
        fn=jax.jit(lambda vector,keys=keys,qq=qq,mm=mm,provider=provider:qel.form_factors(provider,dict(zip(keys,vector)),qq,mm,pion_mass=meta['pion_mass']))
        functions[provider]=fn;vector=jnp.array([p[k] for k in keys]);value=np.asarray(fn(vector))
        np.testing.assert_allclose(value,ref[mask],rtol=3e-12,atol=2e-13)
        point_error=max(point_error,float(np.max(abs(value-ref[mask])/np.maximum(abs(ref[mask]),1.))))
        if not args.pilot:jacobians[provider]=np.asarray(jax.jit(jax.jacfwd(fn))(vector))
    atomic_json(out/'fixtures.json',dict(meta=meta,rows=rows,native=ref.tolist(),parameters=params))
    # Default TE map plus explicit custom maps exercise actual native dispatch.
    te_rows=[[0,1000000000+z*10000+a*10,hit,14,5.,q] for a,z in ((1,0),(1,1),(11,5),(12,6),(16,8),(40,18),(208,82)) for hit in (2212,2112) for q in (0.,.02,.2,1.,5.)]
    te_base=native('TEdefault',te_rows);tp={k:v['value'] for k,v in te_base[0]['te_registry'].items() if k.startswith('MagFF_RT_')}
    ep={k:te_base[0]['base_registry'][k]['value'] for k in elastic_parameter_keys('BBA07')}
    custom=[{}, {'MagFF_RT_A@LowA=1;HighA=419':2.},
        {'MagFF_RT_A@LowA=1;HighA=419':2.,'MagFF_RT_B@LowA=1;HighA=419':0.},
        {'MagFF_RT_A@LowA=1;HighA=419':2.,'MagFF_RT_A@LowA=12;HighA=16':9.,'MagFF_RT_B@LowA=1;HighA=419':.5,'MagFF_RT_A@Pdg=1000060120':4.,'MagFF_RT_B@Pdg=1000080160':.3,'MagFF_RT_A@Pdg=1000000010':99.}]
    def te_prediction(p,selected_rows=te_rows):
        values=[]
        for row in selected_rows:
            a=(row[1]//10)%1000;z=(row[1]//10000)%1000
            ff=elastic_form_factors('BBA07',ep,row[5],meta['masses'][str(row[2])])
            values.append(te.apply(p,te.select(p,target_a=a,target_z=z),ff,row[5]).values)
        return jnp.stack(values)
    te_ref=np.asarray([r['value'] for r in te_base[1:]],float)
    np.testing.assert_allclose(te_prediction(tp),te_ref,rtol=3e-12,atol=2e-13)
    custom_fixtures=[]
    for p in custom:
        result=native('TEcustom',te_rows,p);values=np.asarray([r['value'] for r in result[1:]],float)
        np.testing.assert_allclose(te_prediction(p),values,rtol=3e-12,atol=2e-13)
        custom_fixtures.append(dict(parameters=p,native=values.tolist()))
    atomic_json(out/'te-fixtures.json',dict(rows=te_rows,parameters=tp,elastic_parameters=ep,native=te_ref.tolist(),custom=custom_fixtures))
    if args.pilot:
        atomic_json(out/'pilot.json',dict(state='passed',provider_points=len(rows),te_points=len(te_rows)*(1+len(custom)),max_scaled_point_error=point_error,elapsed_seconds=time.monotonic()-started));return
    for provider in qel.PROVIDERS:
        p=params[provider];keys=qel.parameter_keys(provider);mask=masks[provider];fn=functions[provider];vector=jnp.array([p[k] for k in keys]);jac=jacobians[provider]
        scale=np.maximum(abs(ref[mask]),1.)
        for i,key in enumerate(keys):
            for fraction in (2e-5,5e-6):
                step=fraction*max(abs(p[key]),.1);changed=[]
                for sign in (-1,1):
                    result=native('all',rows,{key:p[key]+sign*step});values=np.asarray([r['value'] for r in result[1:]],float)[mask]
                    np.testing.assert_allclose(fn(vector.at[i].add(sign*step)),values,rtol=3e-12,atol=2e-13);changed.append(values)
                fd=(changed[1]-changed[0])/(2*step);err=float(np.max(abs(fd-jac[...,i])/scale))
                assert err<3e-6,(provider,key,err)
                checks.append(dict(provider=provider,key=key,step=step,max_scaled_derivative_error=err))
                atomic_json(out/'xml-progress.json',dict(completed=checks,state='running'))
            print(f'Provider XML complete: {provider}/{key}',flush=True)
    te_checks=[]
    # Scalar rows avoid materializing hundreds of copies of interpolation in AD.
    for mode,p in [('TEdefault',tp),('TEcustom',custom[-1])]:
        for key in p:
            selected=[row for row in te_rows if key in te.select(p,target_a=(row[1]//10)%1000,target_z=(row[1]//10000)%1000).active_keys]
            if not selected:
                te_checks.append(dict(profile=mode,key=key,state='inactive_by_native_map_resolution'));continue
            fn=jax.jit(lambda v:te_prediction({**p,key:v},selected));ad=np.asarray(jax.jacfwd(fn)(float(p[key])))
            for fraction in (2e-5,5e-6):
                step=fraction*max(abs(p[key]),.1);changed=[]
                for sign in (-1,1):
                    overrides={**p,key:p[key]+sign*step} if mode=='TEcustom' else {key:p[key]+sign*step}
                    result=native(mode,selected,overrides);values=np.asarray([r['value'] for r in result[1:]],float)
                    np.testing.assert_allclose(fn(p[key]+sign*step),values,rtol=3e-12,atol=2e-13);changed.append(values)
                fd=(changed[1]-changed[0])/(2*step);error=float(np.max(abs(fd-ad)/np.maximum(abs(changed[0]),1.)))
                assert error<3e-6,(mode,key,error)
                te_checks.append(dict(profile=mode,key=key,step=step,max_scaled_derivative_error=error))
            atomic_json(out/'te-xml-progress.json',dict(completed=te_checks,state='running'))
            print(f'TE XML complete: {mode}/{key}',flush=True)
    inactive=[]
    for key,value in (('SU3-D',.9),('SU3-F',.6)):
        changed=native('all',rows,{key:value});np.testing.assert_allclose([r['value'] for r in changed[1:]],ref,rtol=0,atol=0);inactive.append(dict(key=key,value=value,state='inactive_for_nonstrange_provider_outputs'))
    summary=dict(state='passed',profile='named_G21_LS_and_MK_providers_plus_explicit_TE_maps',provider_points=len(rows),te_points=len(te_rows)*(1+len(custom)),parameters=params,xml_checks=checks,te_xml_checks=te_checks,inactive_checks=inactive,
        max_scaled_point_error=point_error,source_identity={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'src/genie_diff_scanner/models/qel_form_factors.py',ROOT/'src/genie_diff_scanner/models/transverse_enhancement.py',ROOT/'src/genie_diff_scanner/models/elastic_form_factors.py',Path(__file__))},native_identity_hash=native.identity_hash,
        timing=dict(elapsed_seconds=time.monotonic()-started,fresh_native_calls=native.calls,reused_native_calls=native.cached,native_seconds=native.native_seconds),full_P10_P11_complete=False,
        derivative_caveats=['B=0 fallback is a nonsmooth boundary, not a qualified B derivative','Q2=0 BBA07 kinematic derivatives are not qualified','Strangeness outputs and alternative elastic/axial provider configurations are outside this profile'])
    atomic_json(out/'summary.json',summary);print('Provider and TE qualification complete',flush=True)

if __name__=='__main__':
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        print('Provider campaign waiting for shared compute lock',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);print('Provider campaign acquired shared compute lock',flush=True);main()
