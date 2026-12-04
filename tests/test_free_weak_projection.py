"""Outgoing free CCQE push-forwards, two angular branches and checked operators."""
from dataclasses import replace
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core.compiled import compile_model, Numerics
from genie_diff_scanner.core.contracts import Current, Interaction, Target, Status
from genie_diff_scanner.models import free_weak_com as com, free_weak_projection as lab

ROOT=Path(__file__).resolve().parents[1]
SPEC=json.loads((ROOT/'config/free-ccqe-com.json').read_text())
FIX=json.loads((ROOT/'audit/full-port-execution-2026-10-31/weak-com/qualified/fixtures.json').read_text())
P=SPEC['parameters']

def model(observable, probe=14, **kw):
    hit=2112 if probe>0 else 2212
    return compile_model(SPEC, interaction=Interaction(probe,Current.CC,Target(hit,1,int(hit==2212),'nucleon'),'QEL',hit), observable=observable, **kw)

def options(probe):
    return dict(probe_pdg=probe,hit_pdg=2112 if probe>0 else 2212)

@pytest.mark.parametrize('probe',[12,-12,14,-14,16,-16])
def test_native_energy_pushforward_and_full_bin(probe):
    rows=[r for r in FIX['rows'] if r['probe']==probe and r['value']>1e-22 and abs(r['cosine'])<.999]
    mi,mf,ml=com._masses(probe,options(probe)['hit_pdg'],None,None,None)
    e=np.array([r['energy'] for r in rows]);c=np.array([r['cosine'] for r in rows])
    k=com.com_kinematics(e,c,mi,mf,ml)
    actual=model('dSigma_dEprime',probe).evaluate(P,np.column_stack((e,k.lepton_energy)))
    expected=np.array([r['value'] for r in rows])*4*np.pi*mi/np.asarray(k.abs_dq2_dcosine)
    np.testing.assert_allclose(actual.total,expected,rtol=3e-10,atol=1e-24)
    assert model('dSigma_dEprime',probe).measure.units=='GeV^-3'
    totals=[r for r in FIX['totals'] if r['probe']==probe]
    bins=[[r['energy'],0.,r['energy']+2.,-1.,1.] for r in totals]
    pred=model('lepton_energy_angle_bin',probe).evaluate(P,bins)
    np.testing.assert_allclose(pred.total,[r['value'] for r in totals],rtol=2e-8,atol=1e-23)
    assert model('lepton_energy_angle_bin',probe).measure.kind=='integral'

@pytest.mark.parametrize('probe',[14,-14,16,-16])
def test_energy_and_angle_partitions(probe):
    e=5.;mi,mf,ml=com._masses(probe,options(probe)['hit_pdg'],None,None,None)
    full=model('support_split_total',probe).evaluate(P,[[e]]).total[0]
    bins=model('lepton_energy_angle_bin',probe)
    points=[[e,0.,2.8,-1.,1.],[e,2.8,7.,-1.,1.],
            [e,0.,7.,-1.,.97],[e,0.,7.,.97,1.]]
    values=bins.evaluate(P,points).total
    np.testing.assert_allclose([sum(values[:2]),sum(values[2:])],full,rtol=2e-11,atol=1e-24)
    # Independent integration coordinate: COM cosine rather than log Q².
    panel=lab.energy_panels(e,0.,7.,.97,1.,mi,mf,ml,com.NATIVE_Q2_MIN)
    independent=0.
    for lo,hi,active in zip(panel.edges[:-1],panel.edges[1:],panel.active):
        if active:
            independent+=com.com_total(P,e,order=512,coordinate='linear_cosine',
                q2_lower=lab.q2_from_energy(e,hi,mi,mf),q2_upper=lab.q2_from_energy(e,lo,mi,mf),**options(probe))
    np.testing.assert_allclose(values[3],independent,rtol=2e-11,atol=1e-24)
    if abs(probe)==16:
        assert sum(np.asarray(panel.active))==2, 'Both tau lab-angle branches must contribute'
        for lo,hi,active in zip(panel.edges[:-1],panel.edges[1:],panel.active):
            if active:
                assert float(lab.lab_cosine(e,(lo+hi)/2,mi,mf,ml))>=.97


def test_bin_status_and_selected_operators():
    names=('QEL-Ma','BBA07-Gep-a1','QEL-CC-XSecScale')
    m=model('lepton_energy_angle_bin',free_parameters=names)
    points=[[5.,2.,4.7,.7,1.],[5.,0.,7.,-.9,.2]]
    jac=m.jacobian(P,points); d=np.array([.2,-.1,.3]);w=np.array([.7,.3])
    np.testing.assert_allclose(m.jvp(P,points,d)[1],jac@d,rtol=3e-11,atol=1e-27)
    np.testing.assert_allclose(m.vjp(P,points,w)[1],jac.T@w,rtol=3e-11,atol=1e-27)
    empty=replace(m,free_parameters=())
    assert empty.jacobian(P,points).shape==(2,0)
    statuses=m.evaluate(P,[[5.,4.,2.,-1.,1.],[5.,0.,7.,1.,-1.],
                          [5.,0.,7.,-1.1,1.],[5.,9.,10.,-1.,1.],[5.,2.,2.,-1.,1.]]).value_status
    np.testing.assert_array_equal(statuses,[[2,2,2,1,1]])
    invalid=m.evaluate(dict(P,**{'AnomMagnMoment-P':0.}),[[5.,9.,10.,-1.,1.]])
    assert invalid.value_status[0,0]==Status.INVALID_INPUT
    raw=m.raw_prediction(P,points)
    assert np.all(raw.gradient_status==Status.UNQUALIFIED)
    bad=model('lepton_energy_bin',numerics=Numerics(2,1e-12,1e-40))
    assert bad.evaluate(P,[[5.,0.,7.]]).value_status[0,0]==Status.NONCONVERGED
    with pytest.raises(ValueError): bad.jacobian(P,[[5.,0.,7.]])
    spectrum=model('dSigma_dEprime')
    np.testing.assert_array_equal(spectrum.evaluate(P,[[5.,-1.],[5.,.01],[5.,8.]]).value_status,[[2,1,1]])


def test_live_geometry_derivatives_and_zero_cosine():
    mi,mf,ml=com._masses(14,2112,None,None,None)
    fn=lambda lo,hi: lab.energy_angle_bin(P,5.,lo,hi,order=64,**options(14))
    actual=jax.jacfwd(fn,argnums=(0,1))(2.,4.)
    expected=(-lab.energy_density(P,5.,2.,**options(14)),lab.energy_density(P,5.,4.,**options(14)))
    np.testing.assert_allclose(actual,expected,rtol=2e-10,atol=1e-25)
    angular=lambda c: lab.energy_angle_bin(P,5.,0.,7.,cosine_lower=c,cosine_upper=1.,order=64,**options(14))
    grad=float(jax.grad(angular)(0.))
    for h in (1e-4,3e-5):
        fd=float((angular(h)-angular(-h))/(2*h))
        np.testing.assert_allclose(grad,fd,rtol=2e-7,atol=1e-24)


def test_equal_angle_bounds_are_exact_zero_even_at_rounded_midpoint():
    mi,mf,ml=com._masses(14,2112,None,None,None)
    lo=3.;hi=np.nextafter(lo,np.inf)
    c=float(lab.lab_cosine(5.,(lo+hi)/2,mi,mf,ml))
    panels=lab.energy_panels(5.,lo,hi,c,c,mi,mf,ml,com.NATIVE_Q2_MIN)
    assert not np.any(panels.active)
    assert lab.energy_angle_bin(P,5.,lo,hi,cosine_lower=c,cosine_upper=c,**options(14))==0


@pytest.mark.parametrize(
    'probe,energy,outgoing,bin_edges,native_density,native_bin',
    [
        (14, 1., .894860256697098, (.2, .9, -.6, .95), 7.036404032190347e-11, 1.703569587831213e-11),
        (-14, 1., .8921268833310889, (.25, .85, -.4, .9), 3.2686834647795705e-11, 2.3085484028228126e-12),
        (16, 5., 4.469131516084123, (0., 7., .97, 1.), 6.721184533745034e-12, 7.903653955126018e-12),
    ],
)
def test_historical_free_projection_against_native_q2(probe, energy, outgoing, bin_edges,
                                                      native_density, native_bin):
    # Linked QELXSec/Default, including both accepted CM intervals in the tau bin.
    spec = dict(SPEC, configuration='DipoleAndOldIntegrator')
    hit = 2112 if probe > 0 else 2212
    interaction = Interaction(probe, Current.CC, Target(hit, 1, int(hit == 2212), 'nucleon'), 'QEL', hit)

    def project(observable, row):
        compiled = compile_model(spec, interaction=interaction, observable=observable)
        result = compiled.evaluate(P, [row])
        assert result.value_status[0, 0] == Status.OK
        return float(result.total[0])

    np.testing.assert_allclose(project('dSigma_dEprime', [energy, outgoing]), native_density, rtol=2e-11, atol=0.)
    np.testing.assert_allclose(project('lepton_energy_angle_bin', [energy, *bin_edges]), native_bin, rtol=2e-11, atol=0.)
    np.testing.assert_allclose(project('lepton_energy_bin', [energy, 0., energy + 2.]),
                               project('legacy_qelxsec_total', [energy]), rtol=2e-11, atol=0.)
