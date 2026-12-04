#!/usr/bin/env python3
"""Resumable bounded GVLE driver values, all seven XML stencils and raw operators.

The script never grants independent-review status. Each native vector runs in
a fresh process; checkpoints are source/runtime/namespace locked by DirectCampaign.
"""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from direct_native_campaign import DirectCampaign, sha, digest, configuration_snapshot
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.models import tune_gvle_flavors as model, ibd

ROOT=Path(__file__).resolve().parents[1]
GENIE=Path('/Users/pbarham/opt/genie-dev')
ENERGIES=[.005,.02,.08]
PROBE=-12
KEYS=['ibd:'+k for k in ibd.KEYS]+['nue:WeinbergAngle']

def pure(vector, constants, phase_space, order):
    p=({'ibd':dict(zip(ibd.KEYS,vector[:6])), 'nue':{'WeinbergAngle':vector[6]}} if PROBE==-12 else {'nue':{'WeinbergAngle':vector[0]}})
    result=model.native_totals(p,jnp.asarray(ENERGIES),constants=constants,
                              phase_space=phase_space,order=order,probe=PROBE)
    return jnp.concatenate((result.values,result.total[None,:]),axis=0).reshape(-1)

def main(out):
    out.mkdir(parents=True,exist_ok=True)
    sources=[ROOT/'reference/tune_gvle_flavors.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/tune_gvle_flavors-build-command.json']
    # This short dependency closure is additional to active XML membership,
    # loaded-library/PDG hashes and the pinned commit recorded by DirectCampaign.
    for d in ('Physics/InverseBetaDecay/XSection','Physics/NuElectron/XSection'):
        sources.extend(sorted((GENIE/'src'/d).glob('*.[ch]*')))
    for p in ('Framework/EventGen/GEVGDriver.cxx','Framework/EventGen/GEVGDriver.h',
        'Physics/Coherent/EventGen/CEvNSInteractionListGenerator.cxx',
        'Physics/InverseBetaDecay/EventGen/IBDInteractionListGenerator.cxx',
        'Physics/NuElectron/EventGen/NuEInteractionListGenerator.cxx',
        'Framework/Interaction/Target.cxx','Framework/Interaction/KPhaseSpace.cxx',
        'Physics/QuasiElastic/XSection/QELXSec.cxx','Framework/Conventions/Constants.h',
        'Framework/Conventions/Controls.h','Framework/Utils/KineUtils.cxx'):
        path=GENIE/'src'/p
        if not path.is_file():raise ValueError('Missing source closure: '+str(path))
        sources.append(path)
    native=DirectCampaign(out,ROOT/'out/reference/tune_gvle_flavors',sources,genie=GENIE,
                          tune=model.TUNE,native_profile=f'GEVGDriver_Default_probe{PROBE}_H1_integrals_and_XSecSum')
    processing=[Path(__file__),ROOT/'scripts/direct_native_campaign.py',ROOT/'src/genie_diff_scanner/models/tune_gvle_flavors.py',
        ROOT/'src/genie_diff_scanner/models/tune_gvle.py',ROOT/'src/genie_diff_scanner/models/ibd.py',ROOT/'src/genie_diff_scanner/models/leptonic.py',
        ROOT/'src/genie_diff_scanner/models/free_weak.py',ROOT/'src/genie_diff_scanner/core/contracts.py',ROOT/'scripts/tune_gvle_flavors_worker.py']
    identity={str(p.relative_to(ROOT)):sha(p) for p in processing}
    if (out/'processing-identity.json').exists():assert json.loads((out/'processing-identity.json').read_text())==identity
    atomic_json(out/'processing-identity.json',identity)
    base=native(f'GVLE:{PROBE}',[[e] for e in ENERGIES]);meta=base[0]
    def verify_metadata(changed, overrides):
        expected=copy.deepcopy(meta)
        for name,value in overrides.items():
            who,key=name.split(':');consumer='genie::StrumiaVissaniIBDPXSec/Default' if who=='ibd' else 'genie::NuElectronPXSec/Default'
            expected['consumers'][consumer][key]['value']=value
            for node in expected['graph']['instances']:
                if node['algorithm']==consumer:node['registry'][key]['value']=value
        for key in ('interactions','graph','consumers','tune','generator_list','target','probe'):
            assert changed[0][key]==expected[key],key
    def verify_end():
        assert {str(p.relative_to(ROOT)):sha(p) for p in processing}==identity
        assert configuration_snapshot(GENIE,model.TUNE)==native.identity['configuration_namespace']
        for path,expected_hash in native.identity['files'].items():assert sha(path)==expected_hash,path
        for receipt_path in native.cache.glob('*.json'):
            receipt=json.loads(receipt_path.read_text())
            assert sha(receipt_path.with_suffix('.json.gz'))==receipt['output_sha256']
            for path,expected_hash in receipt['loaded_image_hashes'].items():assert sha(path)==expected_hash,path
        atomic_json(out/'end-identity-check.json',dict(passed=True,native_identity=native.identity_hash,processing_identity=digest(identity)))
    if PROBE in (-14,-16):
        assert [i['algorithm'] for i in meta['interactions']]==['genie::IBDXSecMap/Default','genie::NuElectronPXSec/Default']
        assert [i['valid_process'] for i in meta['interactions']]==[False,True]
        instances={n['instance']:n['algorithm'] for n in meta['graph']['instances']}
        assert [instances[i] for i in meta['graph']['interaction_roots']]==[i['algorithm'] for i in meta['interactions']]
        assert {(instances[e['parent']],e['key'],instances[e['child']]) for e in meta['graph']['edges']}=={
            ('genie::IBDXSecMap/Default','IBDNucXSecModel','genie::StrumiaVissaniIBDPXSec/Default'),
            ('genie::StrumiaVissaniIBDPXSec/Default','XSec-Integrator','genie::QELXSec/Default'),
            ('genie::NuElectronPXSec/Default','XSec-Integrator','genie::NuElectronXSec/Default')}
        angle=meta['consumers']['genie::NuElectronPXSec/Default']['WeinbergAngle']['value']
        const=ibd.Constants(**meta['constants']);ps=ibd.PhaseSpace(*(meta['pdg_masses'][str(k)] for k in (2212,2112,11)),meta['q2_min'])
        prediction=model.native_totals({'nue':{'WeinbergAngle':angle}},jnp.asarray(ENERGIES),probe=PROBE,constants=const,phase_space=ps)
        assert np.all(np.asarray(prediction.value_status[0])==3) and np.isnan(prediction.total).all()
        for index,row in enumerate(base[1:]):
            assert row['components'][0]==0
            assert row['driver_total']==row['sum_clamped']==row['components'][1]
            np.testing.assert_allclose(prediction.values[1,index],row['components'][1],rtol=1e-7,atol=1e-28)
        atomic_json(out/'enumeration.json',dict(meta=meta,rows=base[1:],pure_status=np.asarray(prediction.value_status).tolist(),
            disposition='native_invalid_domain',inclusive_total_supported=False,required_IBD='UNSUPPORTED, not physical zero',
            electron_diagnostic='native electron component matches; this is not inclusive-total qualification'))
        verify_end();return
    algorithms=[i['algorithm'] for i in meta['interactions']]
    assert algorithms==(['genie::IBDXSecMap/Default','genie::NuElectronPXSec/Default'] if PROBE==-12 else ['genie::NuElectronPXSec/Default']),algorithms
    assert all(i['valid_process'] for i in meta['interactions'])
    regs=meta['consumers'];ne=regs['genie::NuElectronPXSec/Default']
    if PROBE==-12:
        sv=regs['genie::StrumiaVissaniIBDPXSec/Default']
        assert regs['genie::IBDXSecMap/Default']['IsotopesUseSameModel']['value'] is True
        assert regs['genie::IBDXSecMap/Default']['IBDNucXSecModel']['value']=={'name':'genie::StrumiaVissaniIBDPXSec','config':'Default'}
        assert sv['XSec-Integrator']['value']=={'name':'genie::QELXSec','config':'Default'}
        assert sv['EpsilonMag']['value']==10
    assert ne['XSec-Integrator']['value']=={'name':'genie::NuElectronXSec','config':'Default'}
    assert meta['native_y_epsilon']==1e-6
    expected_controls={'genie::QELXSec/Default':{'gsl-integration-type':'adaptive','gsl-max-size-of-subintervals':40000,'gsl-relative-tolerance':.001,'gsl-rule':3},
        'genie::NuElectronXSec/Default':{'gsl-integration-type':'adaptive','gsl-max-eval':40000,'gsl-relative-tolerance':.001}}
    for consumer,controls in expected_controls.items():
        if consumer not in regs:continue
        assert {k:regs[consumer][k]['value'] for k in controls}==controls
    expected_edges={('genie::IBDXSecMap/Default','IBDNucXSecModel','genie::StrumiaVissaniIBDPXSec/Default'),
        ('genie::StrumiaVissaniIBDPXSec/Default','XSec-Integrator','genie::QELXSec/Default'),
        ('genie::NuElectronPXSec/Default','XSec-Integrator','genie::NuElectronXSec/Default')}
    if PROBE!=-12:expected_edges={('genie::NuElectronPXSec/Default','XSec-Integrator','genie::NuElectronXSec/Default')}
    instances={n['instance']:n['algorithm'] for n in meta['graph']['instances']}
    assert {(instances[e['parent']],e['key'],instances[e['child']]) for e in meta['graph']['edges']}==expected_edges
    assert [instances[i] for i in meta['graph']['interaction_roots']]==algorithms
    vector=jnp.asarray(([sv[k]['value'] for k in ibd.KEYS] if PROBE==-12 else [])+[ne['WeinbergAngle']['value']])
    const=ibd.Constants(**meta['constants']);ps=ibd.PhaseSpace(*(meta['pdg_masses'][str(k)] for k in (2212,2112,11)),meta['q2_min'])
    fixture=dict(probe=PROBE,energies=ENERGIES,keys=KEYS,vector=np.asarray(vector).tolist(),constants=const._asdict(),phase_space=ps._asdict(),meta=meta)
    atomic_json(out/'fixture.json',fixture)
    def unpack(rows):
        components=np.asarray([r['components'] for r in rows[1:]]).T
        total=np.asarray([r['driver_total'] for r in rows[1:]])
        np.testing.assert_allclose(components.sum(axis=0),total,rtol=2e-14,atol=1e-30)
        np.testing.assert_allclose([r['sum_clamped'] for r in rows[1:]],total,rtol=2e-14,atol=1e-30)
        return np.concatenate((components,total[None,:]),axis=0).reshape(-1)
    reference=unpack(base);scale=np.maximum(abs(reference),1e-28)
    f=jax.jit(lambda v:pure(v,const,ps,64))
    if (out/'nominal.json').exists():
        saved=json.loads((out/'nominal.json').read_text());np.testing.assert_array_equal(saved['native'],reference)
        actual,refined,jac,jac_refined=(np.asarray(saved[k]) for k in ('pure','refined','jacobian','refined_jacobian'))
        print('GVLE nominal/refinement/Jacobian checkpoint resumed',flush=True)
    else:
        actual=np.asarray(f(vector));refined=np.asarray(jax.jit(lambda v:pure(v,const,ps,128))(vector))
        jac=np.asarray(jax.jit(jax.jacfwd(lambda v:pure(v,const,ps,64)))(vector))
        jac_refined=np.asarray(jax.jit(jax.jacfwd(lambda v:pure(v,const,ps,128)))(vector))
    np.testing.assert_allclose(actual,reference,rtol=1e-7,atol=1e-28)
    np.testing.assert_allclose(actual,refined,rtol=2e-8,atol=1e-28)
    refinement=float(np.max(abs(jac-jac_refined)/scale[:,None]));assert refinement<2e-6
    atomic_json(out/'nominal.json',dict(native=reference.tolist(),pure=actual.tolist(),refined=refined.tolist(),jacobian=jac.tolist(),refined_jacobian=jac_refined.tolist()))
    checks=[]
    for i,key in enumerate(KEYS):
        for step_scale in (5e-5,1.25e-5):
            step=step_scale*max(abs(float(vector[i])),.1);pair=[]
            for sign in (-1,1):
                changed=native(f'GVLE:{PROBE}',[[e] for e in ENERGIES],{key:float(vector[i])+sign*step})
                verify_metadata(changed,{key:float(vector[i])+sign*step})
                # Consumer-local controls must neither leak nor reset another consumer.
                changed_regs=changed[0]['consumers']
                for j,name in enumerate(KEYS):
                    who,k=name.split(':');reg=changed_regs['genie::StrumiaVissaniIBDPXSec/Default' if who=='ibd' else 'genie::NuElectronPXSec/Default']
                    assert reg[k]['value']==float(vector[j])+(sign*step if j==i else 0.)
                values=unpack(changed);np.testing.assert_allclose(np.asarray(f(vector.at[i].add(sign*step))),values,rtol=1e-7,atol=1e-28);pair.append(values)
            fd=(pair[1]-pair[0])/(2*step);err=float(np.max(abs(fd-jac[:,i])/scale))
            assert err<3e-6,(key,step,err)
            row=dict(key=key,step=step,native_fd=fd.tolist(),pure_derivative=jac[:,i].tolist(),max_error_over_nominal=err)
            atomic_json(out/f'coordinate-{i}-step-{step_scale}.json',row);checks.append(row)
            atomic_json(out/'progress.json',dict(state='native_FD',completed=len(checks),required=len(KEYS)*2,checks=checks))
            print(f'GVLE native FD checkpoint {len(checks)}/{len(KEYS)*2} {key}, error {err:.3g}',flush=True)
    inactivity=[]
    for key in (['ibd:CKM-Vud'] if PROBE==-12 else [])+['nue:FermiConstant']:
        who,k=key.split(':');consumer='genie::StrumiaVissaniIBDPXSec/Default' if who=='ibd' else 'genie::NuElectronPXSec/Default'
        original=regs[consumer][k]['value']
        for multiplier in (.8,1.2):
            changed=native(f'GVLE:{PROBE}',[[e] for e in ENERGIES],{key:original*multiplier})
            verify_metadata(changed,{key:original*multiplier})
            assert changed[0]['consumers'][consumer][k]['value']==original*multiplier
            np.testing.assert_array_equal(unpack(changed),reference)
            inactivity.append(dict(key=key,multiplier=multiplier,unchanged=True))
    atomic_json(out/'inactive-controls.json',inactivity)
    operators=[]
    for mode in ('eager','jit','jvp','vjp'):
        output=out/f'isolated-{mode}.json'
        env={'PATH':os.defpath,'HOME':os.environ['HOME'],'JAX_ENABLE_X64':'1'}
        command=[sys.executable,'-I',str(ROOT/'scripts/tune_gvle_flavors_worker.py'),str(out/'fixture.json'),str(output),mode]
        request=dict(command=command,environment=env,processing_identity=digest(identity),fixture_sha256=sha(out/'fixture.json'))
        receipt_path=out/f'isolated-{mode}-receipt.json'
        if receipt_path.exists():
            receipt=json.loads(receipt_path.read_text());assert receipt['request']==request and receipt['returncode']==0
            assert receipt['output_sha256']==sha(output)
            print('GVLE isolated '+mode+' checkpoint resumed',flush=True)
        else:
            import tempfile
            with tempfile.TemporaryDirectory(prefix='tune-gvle-') as cwd:
                result=subprocess.run(command,cwd=cwd,env=env,text=True,capture_output=True,timeout=180)
            (out/f'isolated-{mode}.stdout.log').write_text(result.stdout)
            (out/f'isolated-{mode}.stderr.log').write_text(result.stderr)
            receipt=dict(request=request,returncode=result.returncode,cwd='fresh temporary directory',
                stdout_sha256=sha(out/f'isolated-{mode}.stdout.log'),stderr_sha256=sha(out/f'isolated-{mode}.stderr.log'))
            if result.returncode:atomic_json(receipt_path.with_suffix('.failure.json'),receipt);raise RuntimeError(result.stderr)
            receipt['output_sha256']=sha(output);atomic_json(receipt_path,receipt)
        row=json.loads(output.read_text());values=np.asarray(row['values'])
        expected=jac@np.asarray(row['direction']) if mode=='jvp' else jac if mode=='vjp' else actual
        np.testing.assert_allclose(values,expected,rtol=2e-11,atol=1e-28)
        operators.append(dict(mode=mode,sha256=sha(output),max_absolute_error=float(np.max(abs(values-expected)))))
        print('GVLE isolated '+mode+' complete',flush=True)
    verify_end()
    summary=dict(state='passed_pending_independent_review',scope=f'GVLE18_01a_00_000 Default {PROBE} H1 E=.005,.02,.08 native inclusive total',
        keys=KEYS,components=model.components(PROBE),units='GeV^-2 per H1',native_identity=native.identity_hash,processing_identity=digest(identity),
        max_nominal_relative_error=float(np.max(abs(actual-reference)/scale)),max_refinement_relative_error=float(np.max(abs(actual-refined)/scale)),
        max_gradient_refinement_over_nominal=refinement,max_FD_error_over_nominal=max(c['max_error_over_nominal'] for c in checks),
        native_configurations=native.calls+native.cached,operators=operators,
        excluded=['other energies/targets/generator lists','full-tune certification','nuclear CEvNS quadrature'],
        absence_disposition=('IBD+mixed-current NuElectron' if PROBE==-12 else 'Only NuElectron; IBD structurally absent for neutrinos on H1')+'; CEvNS absent for A=1',
        controls_disposition={'continuous':KEYS,'numerical':(['SV EpsilonMag=10','QELXSec/Default adaptive rule3 reltol=.001 max40000'] if PROBE==-12 else [])+['NuElectronXSec/Default adaptive reltol=.001 maxeval40000; y epsilon=1e-6'],
            'discrete':(['IBDXSecMap IsotopesUseSameModel=true; default SV; no isotope overrides'] if PROBE==-12 else [])+['Default event-generator list; H1 A=Z=1', 'mixed current' if abs(PROBE)==12 else 'neutral current'],
            'inactive':inactivity,
            'phase_two':['compiled masses, kGF, alpha and pion mass remain explicit constants; no XML dependence invented']},
        independent_review=False,full_tune_complete=False)
    atomic_json(out/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if True:
        if args.output is None:parser.error('--output required')
        stage={'start':time.monotonic()};stop=threading.Event()
        def progress():
            while not stop.wait(25):print(f'GVLE campaign active {time.monotonic()-stage["start"]:.0f}s; native receipts and coordinate checkpoints preserved',flush=True)
        threading.Thread(target=progress,daemon=True).start()
        try:
            with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
                print('Waiting for exclusive heavy slot: bounded GVLE',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
                print('Acquired exclusive heavy slot: bounded GVLE',flush=True);
                for probe in model.PROBES:
                    PROBE=probe
                    KEYS=(['ibd:'+k for k in ibd.KEYS] if probe==-12 else [])+['nue:WeinbergAngle']
                    main(args.output.resolve()/f'probe-{probe}')
        finally:stop.set()
