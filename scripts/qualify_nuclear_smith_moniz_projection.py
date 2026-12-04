#!/usr/bin/env python3
"""Checkpointed all-XML derivative qualification of the native96 moving-momentum projection slice."""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_smith_moniz as sm,nuclear_smith_moniz_projection as projection
from genie_diff_scanner.models.nuclear_general import Target
from validate_nuclear_histogram_quadrature import slot,save
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev');BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-smith-moniz'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())


def verify_xml_namespace(root, locked):
    """Reject added/removed XML candidates before native use or cached resume."""
    root=Path(root)
    expected={str(Path(p)) for p in locked if Path(p).suffix=='.xml' and Path(p).is_relative_to(root)}
    current={str(p) for p in root.rglob('*.xml') if p.is_file()}
    if current!=expected:
        raise RuntimeError('Native XML namespace changed: added='+repr(sorted(current-expected))+' removed='+repr(sorted(expected-current)))
    return sorted(current)


def verify_guarded_files(files):
    """Accept only the explicitly preserved guard-only processor transition.

    Models/runtime/assets must still match directly. The immutable prior pilot
    identity stays intact; a new processing identity records this bridge.
    """
    bridge_path=ROOT/'audit/full-port-execution-2026-10-31/nuclear-smith-moniz/namespace-guard-v1/bridge.json'
    bridge=json.loads(bridge_path.read_text())
    for name,digest in files.items():
        if sha(name)==digest:continue
        record=bridge['processors'][str(Path(name))]
        assert digest==record['before_sha256'] and sha(name)==record['after_sha256']
        assert sha(record['snapshot'])==digest
    return True


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True,type=Path);ap.add_argument('--resume',action='store_true');args=ap.parse_args();out=args.output.resolve()
    pilot=BASE/'projection-pilot-v1';prior=read(pilot/'identity.json');assert read(pilot/'summary.json')['passed']
    assert verify_guarded_files(prior['files']) and all(sha(p)==v for p,v in prior['external'].items())
    verify_xml_namespace(GENIE/'config',prior['external'])
    native_receipt=read(pilot/'nominal.receipt.json');assert sha(pilot/'nominal.jsonl')==native_receipt['output_sha256'];assert all(sha(p)==v for p,v in native_receipt['images'].items())
    meta,*rows=[json.loads(x) for x in (pilot/'nominal.jsonl').read_text().splitlines()]
    parameters=read(pilot/'nominal-comparison.json')['parameters'];keys=list(sm.PARAMETER_KEYS)+['RFG-NucRemovalE@Pdg=1000060120'];theta=np.array([parameters[k] for k in keys[:-1]]+[.025]);scales=np.maximum(abs(theta),.1)
    cases=prior['cases'];constants=sm.Constants(*(meta[k] for k in sm.Constants._fields));reference=np.array([r['value'] for r in rows]);normalization=np.maximum(abs(reference),max(abs(reference))*1e-8)
    files={**{p:sha(p) for p in prior['files']},str(Path(__file__)):sha(__file__),str(pilot/'identity.json'):sha(pilot/'identity.json'),str(pilot/'summary.json'):sha(pilot/'summary.json'),str(pilot/'nominal.jsonl'):sha(pilot/'nominal.jsonl'),str(pilot/'nominal.receipt.json'):sha(pilot/'nominal.receipt.json'),str(pilot/'nominal-comparison.json'):sha(pilot/'nominal-comparison.json')}
    bridge_path=BASE/'namespace-guard-v1/bridge.json';files[str(bridge_path)]=sha(bridge_path)
    identity={'files':files,'external':prior['external'],'native_images':native_receipt['images'],'parameters':keys,'theta':theta.tolist(),'cases':cases,'steps':[1e-4,3e-5],'fd_scaled_gate':5e-7,'jax':jax.__version__,'scope':'Eight C12 native96 momentum-projection points BBA07/Dipole with all42 form-factor/model XML coordinates plus selected removal offset; no table-map/general target/integral qualification'}
    if out.exists():assert args.resume and read(out/'identity.json')==identity
    else:out.mkdir(parents=True);save(out/'identity.json',identity)
    def values(x,order=96):
        p=dict(zip(keys[:-1],x[:-1]));result=[]
        for row in rows:
            medium=sm.Medium(*(row[k] for k in ('initial_mass','final_mass','target_mass','lepton_mass','resolved_fermi_momentum')),x[-1])
            spec=sm.Spec(Target(row['a'],row['z'],row['probe']>0),row['probe'])
            result.append(projection.density(p,medium,spec,row['energy'],row['q2'],row['nu'],constants=constants,order=order).total)
        return jnp.stack(result)
    pure=out/'pure.json'
    if not pure.exists():
        with slot('Smith-Moniz momentum projection all43 XML analytic derivatives'):
            assert all(sha(p)==v for p,v in files.items());start=time.monotonic();v,jac=jax.jit(lambda x:(values(x),jax.jacfwd(values)(x)))(jnp.array(theta));jax.block_until_ready((v,jac));v=np.asarray(v);jac=np.asarray(jac)
            assert np.isfinite(v).all() and np.isfinite(jac).all();error=float(np.max(abs(v-reference)/normalization));assert error<2e-11
            save(pure,{'value':v.tolist(),'jacobian':jac.tolist(),'native_relative_error':error,'seconds':time.monotonic()-start})
        time.sleep(2)
    jac=np.array(read(pure)['jacobian'])
    refinement=out/'pure-refinement192.json'
    if not refinement.exists():
        with slot('Smith-Moniz momentum projection96-to192 value/all43 gradient refinement'):
            assert all(sha(p)==v for p,v in files.items());start=time.monotonic()
            value192,jac192=jax.jit(lambda x:(values(x,192),jax.jacfwd(lambda y:values(y,192))(x)))(jnp.array(theta));jax.block_until_ready((value192,jac192))
            value_error=float(np.max(abs(np.asarray(value192)-np.array(read(pure)['value']))/normalization));gradient_error=float(np.max(abs(np.asarray(jac192)-jac)*scales/normalization[:,None]))
            record={'value':np.asarray(value192).tolist(),'jacobian':np.asarray(jac192).tolist(),'value_relative_refinement':value_error,'gradient_scaled_refinement':gradient_error,'seconds':time.monotonic()-start};save(refinement,record)
        time.sleep(2)
    refined=read(refinement);assert refined['value_relative_refinement']<2e-11 and refined['gradient_scaled_refinement']<2e-10,refined
    np.testing.assert_allclose(jac[:,keys.index('QEL-CC-XSecScale')],np.array(read(pure)['value'])/parameters['QEL-CC-XSecScale'],rtol=3e-13,atol=max(normalization)*1e-14)
    binary=ROOT/'out/reference/nuclear_smith_moniz';assert sha(binary)==prior['build']['binary_sha256'];checks=[]
    for index,key in enumerate(keys):
        folder=out/f'coordinate-{index:02d}';folder.mkdir(exist_ok=True);complete=folder/'summary.json'
        if complete.exists():
            result=read(complete);assert all(sha(p)==v for p,v in result['files'].items());checks.extend(result['checks']);continue
        coordinate=[]
        with slot(f'Smith-Moniz momentum projection native XML {index+1}/{len(keys)} {key}'):
            assert all(sha(p)==v for p,v in files.items())
            for fraction in identity['steps']:
                step=fraction*scales[index];pair=[]
                for sign in (-1,1):
                    label=f'h{fraction:g}-s{sign}';request=folder/f'{label}.txt';output=folder/f'{label}.jsonl';receipt=folder/f'{label}.receipt.json'
                    content=''.join(' '.join(str(v) for v in case)+'\n' for case in cases)
                    if request.exists():assert request.read_text()==content
                    else:request.write_text(content)
                    settings={'FermiMomentumTable':'Default','RFG-UseParametrization':0,'RFG-NucRemovalE@Pdg=1000060120':.025,key:float(theta[index]+sign*step)}
                    command=[str(binary),str(request),str(output)]+[f'{k}={v}' for k,v in settings.items()]
                    if receipt.exists():
                        r=read(receipt);assert r['command']==command and r['request_sha256']==sha(request) and r['output_sha256']==sha(output);assert all(sha(p)==v for p,v in r['images'].items())
                    else:
                        assert not output.exists();start=time.monotonic()
                        with (folder/f'{label}.log').open('w') as log:r=subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT)
                        assert r.returncode==0,'Inspect retained native output';m=json.loads(output.read_text().splitlines()[0]);save(receipt,{'command':command,'request_sha256':sha(request),'output_sha256':sha(output),'seconds':time.monotonic()-start,'images':{p:sha(p) for p in m['loaded_images'] if Path(p).is_file()}})
                    m,*native=[json.loads(line) for line in output.read_text().splitlines()];assert len(native)==len(rows) and all(r['valid_process'] for r in native)
                    resolved={k:float(v['value']) for group in ('elastic_registry','axial_registry','registry','utility_registry') for k,v in m[group].items() if k==key};assert resolved[key]==settings[key]
                    assert m['utility_registry']['FermiMomentumTable']['value']=='Default' and str(m['utility_registry']['RFG-UseParametrization']['value']).lower() in ('0','false')
                    assert all(r['resolved_binding_energy']==settings['RFG-NucRemovalE@Pdg=1000060120'] for r in native)
                    assert all([r[k] for k in ('a','z','probe','energy','q2','nu','momentum','dimension')]==case for r,case in zip(native,cases))
                    vector=np.array([r['value'] for r in native],dtype=float);assert np.isfinite(vector).all();pair.append(vector)
                    print({'coordinate':index+1,'key':key,'fraction':fraction,'sign':sign,'native_vector_checkpointed':True},flush=True)
                fd=(pair[1]-pair[0])/(2*step);error=float(np.max(abs(fd-jac[:,index])*scales[index]/normalization));record={'key':key,'step':step,'native_fd':fd.tolist(),'analytic':jac[:,index].tolist(),'scaled_error':error};save(folder/f'fd-{fraction:g}.json',record);assert error<identity['fd_scaled_gate'],record;coordinate.append(record)
            result={'checks':coordinate,'files':{str(p):sha(p) for p in folder.iterdir() if p.suffix in ('.json','.jsonl','.txt')}};save(complete,result);checks.extend(coordinate)
            save(out/'progress.json',{'coordinates_completed':index+1,'required':len(keys),'maximum_fd_scaled':max(c['scaled_error'] for c in checks)});print({'coordinate_complete':index+1,'required':len(keys),'maximum_fd_scaled':max(c['scaled_error'] for c in coordinate)},flush=True)
        time.sleep(2)
    save(out/'summary.json',{'passed':True,'scope':identity['scope'],'coordinates':len(keys),'two_step_checks':len(checks),'maximum_scaled_native_fd':max(c['scaled_error'] for c in checks),'native_projection_scale_and_analytic_derivative_active_linear':True,'value_refinement_relative':refined['value_relative_refinement'],'gradient_refinement_scaled':refined['gradient_scaled_refinement'],'utility_table_derivatives_qualified':False,'momentum_projection_gradients_qualified':True,'full_total_qualified':False})
    print('Smith-Moniz momentum projection declared43-coordinate native derivative qualification complete',flush=True)
if __name__=='__main__':main()
