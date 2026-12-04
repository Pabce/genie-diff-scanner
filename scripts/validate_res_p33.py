#!/usr/bin/env python3
"""Independent native checks of an explicit completed P33 diagnostic profile.

Advertised Default remains separately failed. This observer's explicit removal
of its unused unresolved child and supplied dependencies are part of identity.
"""
import argparse,json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import res_p33 as model
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from res_mk_validation_lock import heavy

ROOT=Path(__file__).resolve().parents[1]
GENIE=Path('/Users/pbarham/opt/genie-dev')


def rows():
    result=[]
    for probe in (12,-12,14,-14,16,-16):
        for hit in (2212,2112):
            for current in (0,1):
                for e,w,q in ((2.,1.233,.2),(5.,1.1,.05),(8.,1.6,.8),(.1,1.233,.2),(2.,1.,.2)):
                    result.append([1,int(hit==2212),hit,probe,current,e,w,q,2])
    # Literal raw response independent of phase-space masks; a counted target
    # proves the native species normalization without nuclear-state folding.
    result += [[12,6,hit,14,0,2.,1.233,.2,skip] for hit in (2212,2112) for skip in (0,1)]
    result += [[1,int(hit==2212),hit,14,0,2.,w,.2,0] for hit in (2212,2112) for w in (1.233,1.)]
    return result


def evaluate(parameters,constants,states,gamma,pauli):
    values=[]
    for row in states:
        a,z,hit,probe,cc,e,w,q,skip=row
        count=1 if skip&2 else (0 if a==1 else z if hit==2212 else a-z)
        if skip&1:
            m=constants.proton_mass if hit==2212 else constants.neutron_mass
            value=model.raw(parameters,e,w,q,nucleon_mass=m,constants=constants,running_gamma=gamma,turn_on_pauli=pauli)*count
        else:
            value=model.density(parameters,e,w,q,current='NC' if cc else 'CC',probe=probe,hit=hit,
                constants=constants,running_gamma=gamma,turn_on_pauli=pauli,scattering_centers=count).value
        values.append(value)
    return jnp.stack(values)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--pilot',action='store_true',help='Point values only; resume without flag for all XML derivatives')
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    files=['src/genie_diff_scanner/models/res_p33.py','src/genie_diff_scanner/models/res_weak.py','src/genie_diff_scanner/models/free_weak.py',
           'src/genie_diff_scanner/core/contracts.py','scripts/validate_res_p33.py']
    sources={p:sha(ROOT/p) for p in files}
    paths=[ROOT/'reference/res_p33.cxx',ROOT/'out/reference/res-p33-build-command.json']
    paths += [GENIE/'src'/p for p in ('Physics/Resonance/XSection/P33PaschosLalakulichPXSec.cxx',
        'Framework/EventGen/XSecAlgorithmI.cxx','Framework/Interaction/KPhaseSpace.cxx','Framework/Utils/KineUtils.cxx',
        'Framework/ParticleData/BaryonResUtils.cxx','Physics/Resonance/XSection/RESXSec.cxx')]
    native=DirectCampaign(out,ROOT/'out/reference/res_p33',paths,genie=GENIE,timeout=120,
        native_profile='explicit_P33_Default_minus_unresolved_BaryonResData_plus_WeakInt_GF_RESXSec_Default')
    matrix=rows();profiles=[(gamma,pauli) for gamma in ('Paschos','Hagiwara','Galster') for pauli in (False,True)]
    gates=dict(native_relative=2e-10,scaled_native_fd=2e-5)
    signature=digest(dict(sources=sources,native=native.identity_hash,rows=matrix,profiles=profiles,gates=gates))
    checkpoint=out/'progress.json';saved=json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(signature=signature,profiles={})
    assert saved['signature']==signature
    for gamma,pauli in profiles:
        key=gamma+('-Pauli' if pauli else '-NoPauli');record=saved['profiles'].setdefault(key,dict(checks=[]))
        overrides={'running-gamma':gamma,'TurnOnPauliSuppr':int(pauli)}
        with heavy('P33 native values '+key):data=native('ExplicitNoLegacyChild',matrix,overrides)
        header=data[0];assert header['profile']=='ExplicitNoLegacyChild' and 'BaryonResData' not in header['registry']
        assert header['registry']['running-gamma']['value']==gamma and header['registry']['TurnOnPauliSuppr']['value']==pauli
        parameters={k:header['registry'][k]['value'] for k in model.PARAMETER_KEYS};constants=model.Constants(**header['constants'])
        expected=np.array([np.nan if r['value'] is None else r['value'] for r in data[1:]])
        for row,result in zip(matrix,data[1:]):
            a,z,hit,probe,cc,e,w,q,flags=row
            count=1 if flags&2 else (0 if a==1 else z if hit==2212 else a-z)
            assert result['species_count']==count and result['assume_free']==bool(flags&2)
        atomic_json(out/(key+'-fixture.json'),dict(rows=matrix,native=data,parameters=parameters,constants=constants._asdict()))
        vector=jnp.asarray([parameters[k] for k in model.PARAMETER_KEYS])
        def fn(v):return evaluate(dict(zip(model.PARAMETER_KEYS,v)),constants,matrix,gamma,pauli)
        if 'values' not in record:
            with heavy('P33 pure values '+key):
                # Row-wise eager staging avoids an enormous scalar-unrolled JIT;
                # every ordinary numeric operation remains a pure JAX kernel.
                values=np.asarray(fn(vector))
                np.testing.assert_array_equal(np.isfinite(values),np.isfinite(expected))
                finite=np.isfinite(values);error=np.max(np.abs(values[finite]-expected[finite])/np.maximum(np.abs(expected[finite]),1e-25))
                atomic_json(out/(key+'-latest-comparison.json'),dict(values=[float(x) if np.isfinite(x) else None for x in values],
                    expected=[float(x) if np.isfinite(x) else None for x in expected],maximum_relative=float(error)))
                assert error<gates['native_relative'],(key,error)
                record.update(values=[float(x) if np.isfinite(x) else None for x in values],native_relative=float(error),
                              native_undefined_rows=np.flatnonzero(~finite).tolist())
                atomic_json(checkpoint,saved);jax.clear_caches()
                print('P33',key,'point values passed',len(matrix),'rows, max',error,flush=True)
        if args.pilot:continue
        # Only ordinary finite positive interior rows are derivative fixtures.
        selected=[row for row,value in zip(matrix,expected) if np.isfinite(value) and value>0]
        if 'jacobian' not in record:
            def selected_fn(v):return evaluate(dict(zip(model.PARAMETER_KEYS,v)),constants,selected,gamma,pauli)
            with heavy('P33 all XML AD '+key):
                jacobian=np.asarray(jax.jacfwd(selected_fn)(vector));assert np.isfinite(jacobian).all()
                record['jacobian']=jacobian.tolist();record['derivative_rows']=selected
                atomic_json(checkpoint,saved);jax.clear_caches()
        jacobian=np.asarray(record['jacobian']);assert selected==record['derivative_rows']
        scale=np.array([abs(expected[matrix.index(row)]) for row in selected])
        for column,name in enumerate(model.PARAMETER_KEYS):
            if any(c['key']==name for c in record['checks']):continue
            checks=[]
            with heavy('P33 XML '+key+' '+name):
                for fraction in (2e-4,5e-5):
                    h=fraction*max(abs(parameters[name]),1e-8);pair=[]
                    for sign in (-1,1):
                        requested=parameters[name]+sign*h
                        changed=native('ExplicitNoLegacyChild',selected,{**overrides,name:requested})
                        assert changed[0]['registry'][name]['value']==requested
                        pair.append(np.array([r['value'] for r in changed[1:]],dtype=float))
                    fd=(pair[1]-pair[0])/(2*h)
                    error=float(np.max(abs(fd-jacobian[:,column])*max(abs(parameters[name]),1e-8)/scale))
                    latest=dict(step=h,scaled_error=error,native_fd=fd.tolist())
                    atomic_json(out/'latest-fd.json',dict(profile=key,key=name,check=latest))
                    assert np.isfinite(error) and error<gates['scaled_native_fd'],(key,name,error)
                    checks.append(latest)
                record['checks'].append(dict(key=name,steps=checks));atomic_json(checkpoint,saved)
                print('P33',key,name,'both native steps passed',flush=True)
    atomic_json(out/('pilot-summary.json' if args.pilot else 'summary.json'),dict(state='passed',pilot_only=args.pilot,
        sources=sources,native_identity_hash=native.identity_hash,gates=gates,profiles=saved['profiles'],
        scope='Explicit completed diagnostic P33 weak stationary WQ2 density, three running widths and Pauli on/off. Advertised Default, stochastic total, arbitrary input domain and geometry derivatives are not qualified.'))


if __name__=='__main__':main()
