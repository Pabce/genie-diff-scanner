#!/usr/bin/env python3
"""Native P33 stationary projection and explicitly restricted WQ2 box checks.

Per-profile rules and XML columns checkpoint independently. The generic native
full total is not called and is never substituted by these finite boxes.
"""
import argparse,json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import res_p33 as m,res_p33_observables as o
from genie_diff_scanner.models.free_weak import LEPTON_MASSES
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from res_mk_validation_lock import heavy
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')


def point_rows():
    return [[1,int(hit==2212),hit,probe,current,8. if abs(probe)==16 else 2.,0,1.233,.6 if abs(probe)==16 else .2,0.,0.,0,0,1]
            for probe in (12,-12,14,-14,16,-16) for current in (0,1) for hit in (2212,2112)]


def box_rows(order):
    cases=((1,1,2212,14,0,2.,1),(12,6,2112,-14,1,2.,0),
           (1,0,2112,16,0,5.,1),(12,6,2212,-16,0,5.,0))
    return [[a,z,hit,probe,current,e,1,1.1,1.6,.01,1.2,*order,assume]
            for a,z,hit,probe,current,e,assume in cases]


def box_values(parameters,constants,rows,gamma,pauli):
    result=[]
    for a,z,hit,probe,current,e,mode,wl,wh,ql,qh,wo,qo,assume in rows:
        count=1 if assume else (0 if a==1 else z if hit==2212 else a-z)
        result.append(o.supported_box(parameters,e,w_bounds=(wl,wh),q2_bounds=(ql,qh),
            current='NC' if current else 'CC',probe=probe,hit=hit,constants=constants,
            running_gamma=gamma,turn_on_pauli=pauli,scattering_centers=count,w_order=wo,q_order=qo).value)
    return jnp.stack(result)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--pilot',action='store_true',help='First width, both Pauli selectors, values and refinement only')
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    files=['src/genie_diff_scanner/models/res_p33.py','src/genie_diff_scanner/models/res_p33_observables.py',
           'src/genie_diff_scanner/models/res_mk_panels.py','src/genie_diff_scanner/models/res_weak.py','src/genie_diff_scanner/models/free_weak.py',
           'src/genie_diff_scanner/core/contracts.py','scripts/validate_res_p33_observables.py']
    source={p:sha(ROOT/p) for p in files}
    paths=[ROOT/'reference/res_p33_observables.cxx',ROOT/'out/reference/res-p33-observables-build-command.json']
    paths += [GENIE/'src'/p for p in ('Physics/Resonance/XSection/P33PaschosLalakulichPXSec.cxx',
        'Framework/EventGen/XSecAlgorithmI.cxx','Framework/Interaction/KPhaseSpace.cxx','Framework/Utils/KineUtils.cxx',
        'Framework/ParticleData/BaryonResUtils.cxx','Physics/Resonance/XSection/RESXSec.cxx')]
    native=DirectCampaign(out,ROOT/'out/reference/res_p33_observables',paths,genie=GENIE,timeout=120,
        native_profile='explicit_P33_completed_diagnostic_stationary_projection_and_charged_threshold_user_box')
    orders=[(24,32),(40,48)];profiles=[(g,p) for g in ('Paschos','Hagiwara','Galster') for p in (False,True)]
    gates=dict(native_relative=2e-9,inverse_geometry=2e-12,refine_value=2e-6,refine_scaled_gradient=2e-5,scaled_native_fd=2e-5)
    signature=digest(dict(source=source,native=native.identity_hash,profiles=profiles,orders=orders,
                          points=point_rows(),boxes=box_rows(orders[0]),gates=gates))
    checkpoint=out/'progress.json';saved=json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(signature=signature,profiles={})
    assert saved['signature']==signature
    for gamma,pauli in profiles:
        if args.pilot and gamma!='Paschos':continue
        key=gamma+('-Pauli' if pauli else '-NoPauli');record=saved['profiles'].setdefault(key,dict(rules=[],checks=[]))
        overrides={'running-gamma':gamma,'TurnOnPauliSuppr':int(pauli)}
        if 'points' not in record:
            with heavy('P33 projection '+key):
                data=native('ExplicitNoLegacyChild',point_rows(),overrides);header=data[0]
                parameters={k:header['registry'][k]['value'] for k in m.PARAMETER_KEYS};constants=m.Constants(**header['constants'])
                checks=[]
                for row,ref in zip(point_rows(),data[1:]):
                    a,z,hit,probe,current,e,_,w,q,*_=row
                    mass=constants.proton_mass if hit==2212 else constants.neutron_mass;ml=LEPTON_MASSES[abs(probe)] if current==0 else 0.
                    ep,cos=o.from_wq2(e,w,q,nucleon_mass=mass,final_mass=ml)
                    np.testing.assert_allclose([ep,cos],[ref['eprime'],ref['cosine']],rtol=gates['inverse_geometry'],atol=2e-14)
                    mapped=o.to_wq2(e,ep,cos,nucleon_mass=mass,final_mass=ml)
                    np.testing.assert_allclose(mapped[2],ref['jacobian'],rtol=gates['inverse_geometry'])
                    value=float(o.outgoing_density(parameters,e,ep,cos,current='NC' if current else 'CC',probe=probe,hit=hit,
                        constants=constants,running_gamma=gamma,turn_on_pauli=pauli).value)
                    error=abs(value-ref['value'])/max(abs(ref['value']),1e-25)
                    assert np.isfinite(value) and error<gates['native_relative'],(key,row,error)
                    checks.append(dict(row=row,value=value,native=ref['value'],relative=error))
                record['points']=checks;atomic_json(out/(key+'-projection-fixture.json'),dict(native=data,parameters=parameters,constants=constants._asdict()))
                atomic_json(checkpoint,saved);jax.clear_caches();print('P33 projection',key,'24 points passed',flush=True)
        for order in orders:
            if any(r['order']==list(order) for r in record['rules']):continue
            with heavy('P33 box '+key+' rule'+str(order)):
                rows=box_rows(order);data=native('ExplicitNoLegacyChild',rows,overrides);header=data[0]
                parameters={k:header['registry'][k]['value'] for k in m.PARAMETER_KEYS};constants=m.Constants(**header['constants'])
                assert header['registry']['running-gamma']['value']==gamma and header['registry']['TurnOnPauliSuppr']['value']==pauli
                vector=jnp.array([parameters[k] for k in m.PARAMETER_KEYS])
                fn=lambda v:box_values(dict(zip(m.PARAMETER_KEYS,v)),constants,rows,gamma,pauli)
                values=np.asarray(jax.jit(fn)(vector));jac=np.asarray(jax.jit(jax.jacfwd(fn))(vector))
                expected=np.array([r['value'] for r in data[1:]],float)
                assert np.isfinite(values).all() and np.isfinite(jac).all()
                errors=abs(values-expected)/np.maximum(abs(expected),1e-25)
                atomic_json(out/(key+'-latest-rule.json'),dict(order=order,values=values.tolist(),expected=expected.tolist(),errors=errors.tolist()))
                assert max(errors)<gates['native_relative'],(key,order,errors)
                record['rules'].append(dict(order=order,values=values.tolist(),gradient=jac.tolist(),native=expected.tolist(),native_relative=errors.tolist()))
                atomic_json(out/(key+'-box-fixture.json'),dict(native=data,parameters=parameters,constants=constants._asdict(),rows=rows))
                atomic_json(checkpoint,saved);jax.clear_caches();print('P33 box',key,order,'values/all4 gradients saved',flush=True)
        coarse,fine=record['rules'];scale=np.maximum(abs(np.asarray(fine['values'])),1e-25)
        fixture=json.loads((out/(key+'-box-fixture.json')).read_text());parameters=fixture['parameters']
        parameter_scale=np.array([max(abs(parameters[k]),1e-8) for k in m.PARAMETER_KEYS])
        refinement=dict(value=float(np.max(abs(np.asarray(fine['values'])-coarse['values'])/scale)),
            gradient=float(np.max(abs(np.asarray(fine['gradient'])-coarse['gradient'])*parameter_scale/scale[:,None])))
        record['refinement']=refinement;atomic_json(checkpoint,saved)
        assert refinement['value']<gates['refine_value'] and refinement['gradient']<gates['refine_scaled_gradient'],(key,refinement)
        if args.pilot:continue
        for col,name in enumerate(m.PARAMETER_KEYS):
            if any(c['key']==name for c in record['checks']):continue
            steps=[]
            with heavy('P33 observable XML '+key+' '+name):
                for fraction in (2e-4,5e-5):
                    h=fraction*parameter_scale[col];pair=[]
                    for sign in (-1,1):
                        requested=parameters[name]+sign*h;data=native('ExplicitNoLegacyChild',box_rows(orders[-1]),overrides|{name:requested})
                        assert data[0]['registry'][name]['value']==requested
                        pair.append(np.array([r['value'] for r in data[1:]],float))
                    fd=(pair[1]-pair[0])/(2*h);error=float(np.max(abs(fd-np.asarray(fine['gradient'])[:,col])*parameter_scale[col]/scale))
                    latest=dict(step=h,native_fd=fd.tolist(),scaled_error=error);atomic_json(out/'latest-fd.json',dict(profile=key,key=name,result=latest))
                    assert np.isfinite(error) and error<gates['scaled_native_fd'],(key,name,error)
                    steps.append(latest)
                record['checks'].append(dict(key=name,steps=steps));atomic_json(checkpoint,saved)
                print('P33 observable',key,name,'both native steps passed',flush=True)
    atomic_json(out/('pilot-summary.json' if args.pilot else 'summary.json'),dict(state='passed',pilot_only=args.pilot,
        source_hashes=source,native_identity_hash=native.identity_hash,gates=gates,profiles=saved['profiles'],
        scope='Explicit completed diagnostic profile only. Stationary outgoing points and declared W[1.1,1.6],Q2[.01,1.2] boxes; full native total and nuclear folding excluded. Raw general geometry gradients remain UNQUALIFIED.'))

if __name__=='__main__':main()
