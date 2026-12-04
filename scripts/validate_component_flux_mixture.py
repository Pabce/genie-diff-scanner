"""Bounded resumable native GVLE H1 component-flux profile, no tune qualification.

Every native/configuration, pure-operator and isolated-worker unit takes the
shared blocking heavy lock, releases it, then gives peers a two-second handoff.
Canonical gzip native vectors and hashbound checkpoints are the resume state.
"""
import argparse
from contextlib import contextmanager
import fcntl
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from direct_native_campaign import DirectCampaign,sha,digest,configuration_snapshot
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.core import Numerics
from genie_diff_scanner.models import ibd,tune_gvle
from genie_diff_scanner.observables.component_flux_mixture import compile_component_flux_mixture,compile_gvle_h1_native_sum

ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')
KNOTS=[.005,.02,.08];HEIGHTS=[1.,2.,.5];ABUNDANCE=3.
KEYS=['ibd:'+k for k in ibd.KEYS]+['nue:WeinbergAngle']
GATES=dict(native_relative=1e-7,value_refinement_relative=2e-8,
    full_Jacobian_refinement_over_component_nominal=2e-6,native_FD_over_component_nominal=3e-6,
    operator_relative=2e-11,absolute=1e-30)

@contextmanager
def unit(label):
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        print('Waiting for heavy slot: component flux '+label,flush=True)
        fcntl.flock(lock,fcntl.LOCK_EX)
        print('Acquired heavy slot: component flux '+label,flush=True)
        try:yield
        finally:fcntl.flock(lock,fcntl.LOCK_UN)
    print('Released heavy slot: component flux '+label+'; 2s fair handoff',flush=True);time.sleep(2)


def nodes(order):
    z,w=np.polynomial.legendre.leggauss(order);edges=np.array(KNOTS);half=np.diff(edges)/2
    e=((edges[1:]+edges[:-1])[:,None]/2+half[:,None]*z).ravel();q=(half[:,None]*w).ravel()
    hats=np.array([np.interp(e,edges,np.eye(3)[i]) for i in range(3)])
    return dict(energy=e.tolist(),quadrature=q.tolist(),hats=hats.tolist())


def build(fixture,order,exposure=False,inner_order=64):
    child=compile_gvle_h1_native_sum(ibd_spec=fixture['ibd_spec'],nue_spec=fixture['nue_spec'],numerics=Numerics(inner_order,1e-7,1e-30))
    return compile_component_flux_mixture({'H1':child},required_targets=('H1',),flux_knots=KNOTS,
        normalize_flux=not exposure,normalize_targets=not exposure,flux_units='cm^-2 GeV^-1' if exposure else None,
        numerics=Numerics(order,GATES['value_refinement_relative'],1e-30))


def parameters(obj,fixture):
    return {k:(fixture['ibd_spec']['parameters'][k[2][1]] if k[0]=='physics' and k[2][0]=='ibd' else
               fixture['nue_spec']['parameters'][k[2][1]] if k[0]=='physics' else
               HEIGHTS[k[1]] if k[0]=='flux' else ABUNDANCE) for k in obj.parameter_names}


def raw_output(obj,vector):
    values=obj.operator.kernel(dict(zip(obj.parameter_names,vector)),jnp.empty((1,0)))
    return jnp.concatenate((values,jnp.sum(values,keepdims=True)))


def integrate_native(components,node,exposure=False):
    e=np.asarray(node['energy']);q=np.asarray(node['quadrature']);h=np.asarray(node['hats'])
    moments=components@(h*q).T;area=np.diff(KNOTS)@((np.array(HEIGHTS)[1:]+np.array(HEIGHTS)[:-1])/2)
    result=moments@HEIGHTS
    if exposure:result*=ABUNDANCE
    else:result/=area
    return np.r_[result,result.sum()],moments,area


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    sources=[ROOT/'reference/tune_gvle.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/tune_gvle-build-command.json']
    for d in ('Physics/InverseBetaDecay/XSection','Physics/NuElectron/XSection'):
        sources.extend(sorted((GENIE/'src'/d).glob('*.[ch]*')))
    for p in ('Framework/EventGen/GEVGDriver.cxx','Framework/EventGen/GEVGDriver.h','Physics/Coherent/EventGen/CEvNSInteractionListGenerator.cxx',
              'Framework/Interaction/Target.cxx','Framework/Interaction/KPhaseSpace.cxx','Physics/QuasiElastic/XSection/QELXSec.cxx',
              'Framework/Conventions/Constants.h','Framework/Conventions/Controls.h','Framework/Utils/KineUtils.cxx'):
        sources.append(GENIE/'src'/p)
    processing=[Path(__file__),ROOT/'scripts/component_flux_mixture_worker.py',ROOT/'scripts/direct_native_campaign.py',
        ROOT/'src/genie_diff_scanner/observables/component_flux_mixture.py',ROOT/'src/genie_diff_scanner/observables/flux_mixture.py',
        ROOT/'src/genie_diff_scanner/core/composition.py',ROOT/'src/genie_diff_scanner/core/compiled.py',ROOT/'src/genie_diff_scanner/core/contracts.py',
        ROOT/'src/genie_diff_scanner/models/ibd.py',ROOT/'src/genie_diff_scanner/models/leptonic.py',ROOT/'src/genie_diff_scanner/models/free_weak.py',ROOT/'src/genie_diff_scanner/models/tune_gvle.py']
    production_paths=['__init__.py','observables/__init__.py','core/__init__.py','models/__init__.py','models/anomaly_gamma.py','models/elastic_form_factors.py','numerics/__init__.py','numerics/cubic.py']
    processing.extend(ROOT/'src/genie_diff_scanner'/p for p in production_paths)
    identity={str(p.relative_to(ROOT)):sha(p) for p in processing};identity_path=out/'processing-identity.json'
    checkpoint_identities={digest(identity)}
    bridge_path=out/'bookkeeping-repair-bridge.json'
    if bridge_path.exists():
        bridge=json.loads(bridge_path.read_text())
        previous=json.loads((out/'processing-identity-before-bookkeeping-repair.json').read_text())
        assert bridge['from_processing_identity']==digest(previous) and bridge['to_processing_identity']==digest(identity)
        assert bridge['changed_files']==['scripts/validate_component_flux_mixture.py']
        assert {k:v for k,v in previous.items() if k!=bridge['changed_files'][0]}=={k:v for k,v in identity.items() if k!=bridge['changed_files'][0]}
        assert sha(out/'validator-before-bookkeeping-repair.py')==previous[bridge['changed_files'][0]]
        checkpoint_identities.add(digest(previous))
        for manifest_name,expected_digest in bridge.get('additional_checkpoint_processing_manifests',{}).items():
            extra=json.loads((out/manifest_name).read_text());assert digest(extra)==expected_digest
            assert {k:v for k,v in extra.items() if k!=bridge['changed_files'][0]}=={k:v for k,v in identity.items() if k!=bridge['changed_files'][0]}
            checkpoint_identities.add(expected_digest)
    if identity_path.exists():
        assert digest(json.loads(identity_path.read_text())) in checkpoint_identities,'Use fresh output for changed processing'
    atomic_json(identity_path,identity);atomic_json(out/'predeclared-gates.json',GATES)
    native=DirectCampaign(out/'native',ROOT/'out/reference/tune_gvle',sources,genie=GENIE,tune=tune_gvle.TUNE,
        native_profile='GEVGDriver_Default_anti-nue_H1_native_totals_fixed_flux_nodes_no_events')
    grids={str(o):nodes(o) for o in (4,8,16)};atomic_json(out/'nodes.json',grids)
    energies=list(KNOTS)+[e for n in grids.values() for e in n['energy']]
    def call(overrides=None):
        with unit('native '+str(overrides or 'nominal')):rows=native('GVLE',[[e] for e in energies],overrides)
        # Successful raw attempts are redundant with verified canonical vectors.
        # Preserve failed/incomplete attempts; remove only the exact successful one.
        for receipt_path in native.cache.glob('*.json'):
            receipt=json.loads(receipt_path.read_text());archive=receipt_path.with_suffix('.json.gz')
            assert sha(archive)==receipt['output_sha256']
            attempt=(native.output/receipt['attempt']).resolve()
            assert attempt.parent==native.cache.resolve()
            if attempt.is_dir():shutil.rmtree(attempt)
        return rows
    base=call();meta=base[0];regs=meta['consumers']
    assert meta['tune']==tune_gvle.TUNE and meta['generator_list']=='Default' and meta['probe']==-12 and meta['target']==1000010010
    assert [r['algorithm'] for r in meta['interactions']]==['genie::IBDXSecMap/Default','genie::NuElectronPXSec/Default']
    assert all(r['valid_process'] for r in meta['interactions'])
    expected={'genie::IBDXSecMap/Default':{'IsotopesUseSameModel':True,'IBDNucXSecModel':{'name':'genie::StrumiaVissaniIBDPXSec','config':'Default'}},
        'genie::StrumiaVissaniIBDPXSec/Default':{'EpsilonMag':10,'XSec-Integrator':{'name':'genie::QELXSec','config':'Default'}},
        'genie::NuElectronPXSec/Default':{'XSec-Integrator':{'name':'genie::NuElectronXSec','config':'Default'}},
        'genie::QELXSec/Default':{'gsl-integration-type':'adaptive','gsl-max-size-of-subintervals':40000,'gsl-relative-tolerance':.001,'gsl-rule':3},
        'genie::NuElectronXSec/Default':{'gsl-integration-type':'adaptive','gsl-max-eval':40000,'gsl-relative-tolerance':.001}}
    for who,controls in expected.items():assert {k:regs[who][k]['value'] for k in controls}==controls
    assert meta['native_y_epsilon']==1e-6
    svp={k:regs['genie::StrumiaVissaniIBDPXSec/Default'][k]['value'] for k in ibd.KEYS};nep={'WeinbergAngle':regs['genie::NuElectronPXSec/Default']['WeinbergAngle']['value']}
    ps=dict(zip(('proton_mass','neutron_mass','electron_mass'),(meta['pdg_masses'][str(k)] for k in (2212,2112,11))));ps['q2_min']=meta['q2_min']
    common=dict(configuration='Default',reference_profile='GVLE18_01a_00_000 Default anti-nue H1 actual native registry',assets=[])
    fixture=dict(knots=KNOTS,heights=HEIGHTS,abundance=ABUNDANCE,inner_order=64,outer_order=8,
        ibd_spec=dict(common,algorithm='genie::StrumiaVissaniIBDPXSec',parameters=svp,constants=meta['constants'],phase_space=ps,numerical_assertion_epsilon=1e-10),
        nue_spec=dict(common,algorithm='genie::NuElectronPXSec',parameters=nep,constants=dict(electron_mass=meta['constants']['electron_mass'],fermi_constant=meta['constants']['gf'],final_lepton_mass=ps['electron_mass'],epsilon=meta['native_y_epsilon'])))
    obj=build(fixture,8);p=parameters(obj,fixture);vector=jnp.asarray([p[k] for k in obj.parameter_names]);fixture['parameters']=[[k,p[k]] for k in obj.parameter_names]
    fixture['direction']=(np.arange(1,len(vector)+1)*np.array([1,-1]*6)[:len(vector)]/len(vector)).tolist()
    fixture['processing_identity']=digest(identity);fixture['processing_sources']={p:h for p,h in identity.items() if p.startswith('src/')}
    fixture['processing_sources'].pop('src/genie_diff_scanner/models/tune_gvle.py')
    atomic_json(out/'fixture.json',fixture)
    def unpack(rows,perturb=None):
        assert rows[0]['interactions']==meta['interactions']
        graph=rows[0]['graph'];expected_graph=meta['graph']
        assert graph['interaction_roots']==expected_graph['interaction_roots'] and graph['edges']==expected_graph['edges']
        assert [(n['instance'],n['algorithm']) for n in graph['instances']]==[(n['instance'],n['algorithm']) for n in expected_graph['instances']]
        assert rows[0]['constants']==meta['constants'] and rows[0]['pdg_masses']==meta['pdg_masses']
        changed_regs=rows[0]['consumers']
        for who,registry in regs.items():
            for key,item in registry.items():
                desired=dict(item)
                consumer='ibd' if who=='genie::StrumiaVissaniIBDPXSec/Default' else 'nue' if who=='genie::NuElectronPXSec/Default' else None
                if perturb is not None and consumer is not None and consumer+':'+key in perturb:desired['value']=perturb[consumer+':'+key]
                assert changed_regs[who][key]==desired,(who,key)
        vals=np.maximum(np.asarray([r['components'] for r in rows[1:]]).T,0.)
        assert vals.shape==(2,len(energies))
        np.testing.assert_array_equal([r['energy'] for r in rows[1:]],energies)
        np.testing.assert_allclose(vals.sum(axis=0),[r['driver_total'] for r in rows[1:]],rtol=2e-14,atol=1e-30)
        np.testing.assert_allclose(vals.sum(axis=0),[r['sum_clamped'] for r in rows[1:]],rtol=2e-14,atol=1e-30)
        pp=dict(p)
        for k,v in (perturb or {}).items():
            consumer,key=k.split(':');pp[('physics','H1',(consumer,key))]=v
        with unit('native matched component nodes pure check'):
            for index,(child,binding) in enumerate(zip(obj.children,obj.bindings)):
                result=child.evaluate({k:pp[v] for k,v in binding.items()},np.asarray(energies)[:,None])
                assert np.isfinite(np.asarray(result.total)).all()
                np.testing.assert_allclose(result.total,vals[index],rtol=GATES['native_relative'],atol=GATES['absolute'])
        offset=3;split={}
        for order,node in grids.items():
            size=len(node['energy']);split[order]=vals[:,offset:offset+size];offset+=size
        return split
    nominal=unpack(base)
    checkpoint=out/'nominal.json'
    if checkpoint.exists():report=json.loads(checkpoint.read_text());assert report['processing_identity'] in checkpoint_identities
    else:
        report=dict(processing_identity=digest(identity),cases={},low_order_pilot={})
        for exposure in (False,True):
            case='exposure' if exposure else 'normalized';orders={}
            for order in (4,8,16):
                pure_path=out/f'{case}-outer-{order}.json'
                if pure_path.exists():
                    saved=json.loads(pure_path.read_text());assert saved['processing_identity'] in checkpoint_identities
                    value=np.asarray(saved['values']);jac=np.asarray(saved['jacobian'])
                else:
                    with unit(case+' pure value/fullJac order '+str(order)):
                        model=build(fixture,order,exposure);params=parameters(model,fixture);v=jnp.asarray([params[k] for k in model.parameter_names])
                        fn=lambda x:raw_output(model,x)
                        value=np.asarray(jax.jit(fn)(v));jac=np.asarray(jax.jit(jax.jacfwd(fn))(v))
                    atomic_json(pure_path,dict(processing_identity=digest(identity),values=value.tolist(),jacobian=jac.tolist()))
                native_value,moments,area=integrate_native(nominal[str(2*order if order<16 else 16)],grids[str(2*order if order<16 else 16)],exposure)
                # order16 is an independent 32-node pure refinement; native
                # nominal comparison for it uses the saved converged 16 rule.
                np.testing.assert_allclose(value,native_value,rtol=GATES['native_relative'],atol=GATES['absolute'])
                orders[str(order)]=dict(values=value.tolist(),jacobian=jac.tolist(),native=native_value.tolist())
            fine=np.asarray(orders['8']['values']);scale=np.maximum(abs(fine),1e-30)
            selected_jac=np.asarray(orders['8']['jacobian']);finer_jac=np.asarray(orders['16']['jacobian'])
            value_error=np.max(abs(fine-np.asarray(orders['16']['values']))/scale)
            jac_error=np.max(abs(selected_jac-finer_jac)/scale[:,None])
            assert value_error<GATES['value_refinement_relative'];assert jac_error<GATES['full_Jacobian_refinement_over_component_nominal']
            low=np.asarray(orders['4']['values']);low_j=np.asarray(orders['4']['jacobian'])
            report['low_order_pilot'][case]=dict(orders=[4,8],value_relative=float(np.max(abs(low-fine)/scale)),jacobian_over_component_nominal=float(np.max(abs(low_j-selected_jac)/scale[:,None])))
            # Independently differentiate the finite linear flux moments, no AD.
            native_value,moments,area=integrate_native(nominal['16'],grids['16'],exposure)
            areas=np.diff(KNOTS);hat_area=np.r_[areas[0]/2,(areas[0]+areas[1])/2,areas[1]/2]
            flux_j=ABUNDANCE*moments if exposure else (moments-native_value[:2,None]*hat_area)/area
            target_j=native_value[:2]/ABUNDANCE if exposure else np.zeros(2)
            algebraic=np.c_[flux_j,target_j];algebraic=np.r_[algebraic,algebraic.sum(axis=0,keepdims=True)]
            np.testing.assert_allclose(selected_jac[:,7:],algebraic,rtol=2e-10,atol=1e-30)
            if not exposure:np.testing.assert_array_equal(selected_jac[:,-1],0.)
            with unit(case+' public component and safety checks'):
                model=build(fixture,8,exposure);params=parameters(model,fixture)
                value=model.evaluate(params,[[]]);public=np.asarray(model.jacobian(params,[[]]))
                np.testing.assert_allclose(value.values[:,0],fine[:2],rtol=2e-14,atol=1e-30)
                np.testing.assert_allclose(public,selected_jac[-1:],rtol=2e-11,atol=1e-30)
            inner_path=out/f'{case}-inner-128.json'
            if inner_path.exists():
                saved=json.loads(inner_path.read_text());assert saved['processing_identity'] in checkpoint_identities
                inner_value=np.asarray(saved['values']);inner_jac=np.asarray(saved['jacobian'])
            else:
                with unit(case+' inner SV 64/128 independent refinement'):
                    stronger=build(fixture,8,exposure,128);fn=lambda v:raw_output(stronger,v)
                    inner_value=np.asarray(jax.jit(fn)(vector));inner_jac=np.asarray(jax.jit(jax.jacfwd(fn))(vector))
                atomic_json(inner_path,dict(processing_identity=digest(identity),values=inner_value.tolist(),jacobian=inner_jac.tolist()))
            inner_error=float(np.max(abs(selected_jac-inner_jac)/scale[:,None]));assert inner_error<GATES['full_Jacobian_refinement_over_component_nominal']
            report['cases'][case]=dict(orders=orders,value_refinement_relative=float(value_error),Jacobian_refinement_over_component_nominal=float(jac_error),inner_Jacobian_refinement_over_component_nominal=inner_error,
                independent_experimental_jacobian=algebraic.tolist(),measure=dict(units=model.measure.units,normalization=model.measure.normalization),native_moments=moments.tolist(),exact_flux_area=area)
        atomic_json(checkpoint,report)
    checks=[]
    baseline=[svp[k] for k in ibd.KEYS]+[nep['WeinbergAngle']]
    for i,key in enumerate(KEYS):
        for step_scale in (5e-5,1.25e-5):
            path=out/f'coordinate-{i}-step-{step_scale}.json'
            if path.exists():
                saved=json.loads(path.read_text());assert saved['processing_identity'] in checkpoint_identities;checks.append(saved);continue
            step=step_scale*max(abs(baseline[i]),.1);pair=[]
            for sign in (-1,1):
                perturb={key:baseline[i]+sign*step};pair.append(unpack(call(perturb),perturb))
            row=dict(processing_identity=digest(identity),key=key,step=step,cases={})
            for exposure in (False,True):
                case='exposure' if exposure else 'normalized';values=[integrate_native(v['16'],grids['16'],exposure)[0] for v in pair]
                fd=(values[1]-values[0])/(2*step);selected=report['cases'][case]['orders']['8'];jac=np.asarray(selected['jacobian']);scale=np.maximum(abs(np.asarray(selected['values'])),1e-30)
                err=float(np.max(abs(fd-jac[:,i])/scale));assert err<GATES['native_FD_over_component_nominal'],(key,case,err)
                row['cases'][case]=dict(native_minus=values[0].tolist(),native_plus=values[1].tolist(),native_fd=fd.tolist(),pure_derivative=jac[:,i].tolist(),max_error_over_component_nominal=err)
            atomic_json(path,row);checks.append(row)
            atomic_json(out/'progress.json',dict(state='native_FD',completed=len(checks),required=14,processing_identity=digest(identity)))
            print(f'Component flux native FD {len(checks)}/14 {key} complete',flush=True)
    operators=[]
    for mode in ('eager','jit','full_jacobian','jvp','vjp'):
        output=out/f'isolated-{mode}.json';receipt_path=out/f'isolated-{mode}-receipt.json'
        request=dict(processing_identity=digest(identity),fixture_sha256=sha(out/'fixture.json'),worker_sha256=sha(ROOT/'scripts/component_flux_mixture_worker.py'),mode=mode)
        if receipt_path.exists():
            receipt=json.loads(receipt_path.read_text());assert receipt['request']==request and receipt['returncode']==0 and sha(output)==receipt['output_sha256']
        else:
            with unit('isolated '+mode),tempfile.TemporaryDirectory(prefix='component-flux-') as cwd:
                cwd=str(Path(cwd).resolve())
                env=dict(PATH=os.defpath,HOME=cwd,TMPDIR=cwd,JAX_ENABLE_X64='1',XLA_PYTHON_CLIENT_PREALLOCATE='false')
                command=[sys.executable,'-I',str(ROOT/'scripts/component_flux_mixture_worker.py'),str(out/'fixture.json'),str(output),mode]
                result=subprocess.run(command,cwd=cwd,env=env,text=True,capture_output=True,timeout=600)
            (out/f'isolated-{mode}.stdout.log').write_text(result.stdout);(out/f'isolated-{mode}.stderr.log').write_text(result.stderr)
            receipt=dict(request=request,returncode=result.returncode,fresh_temporary_cwd_and_HOME=True,
                stdout_sha256=sha(out/f'isolated-{mode}.stdout.log'),stderr_sha256=sha(out/f'isolated-{mode}.stderr.log'))
            if result.returncode:atomic_json(receipt_path.with_suffix('.failure.json'),receipt);raise RuntimeError(result.stderr)
            receipt['output_sha256']=sha(output);atomic_json(receipt_path,receipt)
        saved=json.loads(output.read_text())
        assert not saved['forbidden_attempts'] and not saved['native_modules'] and not saved['process_events'] and not saved['forbidden_reads']
        for case,row in saved['cases'].items():
            expected=report['cases'][case]['orders']['8'];value=np.asarray(expected['values']);jac=np.asarray(expected['jacobian'])
            np.testing.assert_allclose(row['values'],value,rtol=GATES['operator_relative'],atol=1e-30)
            if 'jacobian' in row:np.testing.assert_allclose(row['jacobian'],jac,rtol=GATES['operator_relative'],atol=1e-30)
            if 'directional' in row:np.testing.assert_allclose(row['directional'],jac@fixture['direction'],rtol=GATES['operator_relative'],atol=1e-30)
        operators.append(dict(mode=mode,path=str(output.relative_to(ROOT)),sha256=sha(output)))
        print('Component flux guarded '+mode+' complete',flush=True)
    assert {str(p.relative_to(ROOT)):sha(p) for p in processing}==identity
    assert configuration_snapshot(GENIE,tune_gvle.TUNE)==native.identity['configuration_namespace']
    for path,h in native.identity['files'].items():assert sha(path)==h,path
    for rp in native.cache.glob('*.json'):
        rr=json.loads(rp.read_text());assert sha(rp.with_suffix('.json.gz'))==rr['output_sha256']
        for path,h in rr['loaded_image_hashes'].items():assert sha(path)==h,path
    atomic_json(out/'end-identity-check.json',dict(passed=True,native_identity=native.identity_hash,processing_identity=digest(identity)))
    summary=dict(state='passed_pending_independent_review',profile='GVLE18_01a_00_000 Default anti-nue H1 native component-total flux profile [.005,.02,.08] GeV',
        native_identity=native.identity_hash,processing_identity=digest(identity),native_configurations=len(list(native.cache.glob('*.json'))),
        native_rows_per_configuration=len(energies),selected_outer_orders=[8,16],additional_pure_outer_order=32,inner_orders=[64,128,256],
        coordinates=fixture['parameters'],native_two_step_checks=len(checks),operators=operators,
        max_native_FD_over_component_nominal=max(c['cases'][s]['max_error_over_component_nominal'] for c in checks for s in ('normalized','exposure')),
        full_tune_qualified=False,independent_review=False,
        exclusions=['moving support or flux knots','other probes/targets/energies/lists','native fulltotal qualification beyond separate accepted profile','rigorous numerical error bounds'],
        native_absence='A=1 excludes CEvNS from actual interaction enumeration; both IBD and native-cut mixed-current NuElectron required')
    atomic_json(out/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True,type=Path);args=parser.parse_args()
    stop=threading.Event();start=time.monotonic()
    def heartbeat():
        while not stop.wait(25):print(f'Component flux campaign active {time.monotonic()-start:.0f}s; canonical native/coordinate checkpoints preserved',flush=True)
    threading.Thread(target=heartbeat,daemon=True).start()
    try:main(args.output.resolve())
    finally:stop.set()
