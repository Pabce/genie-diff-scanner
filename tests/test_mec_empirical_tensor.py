import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core.contracts import Prediction,Status
from genie_diff_scanner.models import mec_empirical_tensor as model,qel_susav2_general as susa
from genie_diff_scanner.models.nuclear_general import Target


def profiles(probe=11):
    target=Target(40,18)
    hits=(2212,2112) if probe==11 else ((2112,) if probe>0 else (2212,))
    return tuple(susa.Profile(target,probe,hit) for hit in hits)


def options(probe=11):
    return dict(profiles=profiles(probe),cluster='pn',incident_mass=0.,final_mass=.1,
                proton_mass=.938,neutron_mass=.940)


def parameters(current='EM'):
    return {'empirical':{'EmpiricalMEC-APower':1.,'EmpiricalMEC-Frac'+current+'QE':.3,
                         'EmpiricalMEC-FracPN_'+current:.8},'qe':{'amplitude':2.}}


def child(value,status=Status.OK):
    return Prediction(jnp.asarray([value]),jnp.asarray([status]),
                      jnp.asarray([Status.UNQUALIFIED]),jnp.asarray([jnp.nan]))


def test_native_double_species_weight_and_live_shared_consumer(monkeypatch):
    calls=[]
    def integral(tensor,profile,p,energy,rule,**kw):
        calls.append((profile.hit,tensor))
        return child(p['amplitude']*(profile.target.z if profile.hit==2212 else profile.target.a-profile.target.z))
    monkeypatch.setattr(model.qel_tensor_totals,'integral',integral)
    p=parameters();r=model.normal_total(p,("proton-input","neutron-input"),energy=.3,rule=None,**options())
    expected=.3*.8*2.*(18**2+22**2)/40
    np.testing.assert_allclose(r.total,expected,rtol=1e-15)
    assert r.values.shape==(1,) and r.value_status[0]==Status.OK and r.gradient_status[0]==Status.UNQUALIFIED
    assert calls==[(2212,"proton-input"),(2112,"neutron-input")] and jnp.isnan(r.errors[0])
    def fn(v):
        q=parameters();q['empirical']['EmpiricalMEC-FracEMQE']=v[0];q['qe']['amplitude']=v[1]
        return model.normal_total(q,(None,None),energy=.3,rule=None,**options()).total
    grad=jax.grad(fn)(jnp.array([.3,2.]));np.testing.assert_allclose(grad,[expected/.3,expected/2.],rtol=1e-15)


def test_zero_parent_fraction_keeps_required_child_failure(monkeypatch):
    calls=[]
    def integral(tensor,profile,p,energy,rule,**kw):
        calls.append(profile.hit)
        return child(1.) if profile.hit==2212 else child(jnp.nan,Status.MISSING_ASSET)
    monkeypatch.setattr(model.qel_tensor_totals,'integral',integral)
    p=parameters();p['empirical']['EmpiricalMEC-FracPN_EM']=0.
    r=model.normal_total(p,(None,None),energy=.3,rule=None,**options())
    assert calls==[2212,2112] and r.value_status[0]==Status.MISSING_ASSET and jnp.isnan(r.total)
    p['empirical']['EmpiricalMEC-APower']=jnp.nan
    r=model.normal_total(p,(None,None),energy=.3,rule=None,**options())
    assert r.value_status[0]==Status.INVALID_INPUT and r.gradient_status[0]==Status.INVALID_INPUT


def test_cc_sign_mass_routing_and_literal_neutron_A_scaling(monkeypatch):
    calls=[]
    def integral(tensor,profile,p,energy,rule,**kw):
        calls.append((profile.hit,kw['hit_mass'],kw['recoil_mass']))
        return child(5.)
    monkeypatch.setattr(model.qel_tensor_totals,'integral',integral)
    p=parameters('CC');p['empirical']['EmpiricalMEC-APower']=2.
    r=model.normal_total(p,(None,),energy=.3,rule=None,**options(-14))
    np.testing.assert_allclose(r.total,5*.3*.8*(22/6),rtol=1e-15)
    assert calls==[(2212,.938,.940)]
    bad=options();bad['profiles']=tuple(reversed(bad['profiles']))
    with pytest.raises(ValueError,match='proton then neutron'):model.normal_total(parameters(),(None,None),energy=.3,rule=None,**bad)


def test_nonfinite_child_or_aggregate_never_accepted(monkeypatch):
    monkeypatch.setattr(model.qel_tensor_totals,'integral',lambda *a,**kw:child(jnp.inf))
    r=model.normal_total(parameters(),(None,None),energy=.3,rule=None,**options())
    assert r.value_status[0]==Status.UNQUALIFIED and r.gradient_status[0]==Status.UNQUALIFIED


def test_species_tensor_count_is_explicit():
    with pytest.raises(ValueError,match='species tensor'):
        model.normal_total(parameters(),(None,),energy=.3,rule=None,**options())
