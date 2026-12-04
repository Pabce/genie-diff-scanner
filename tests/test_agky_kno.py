"""Analytic AGKY normalization, status and moving-boundary identities."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core import Current,Status
from genie_diff_scanner.models import agky_kno as agky,agky_integrals


def parameters():
    p=Path(__file__).resolve().parents[1]/'audit/full-port-execution-2026-10-31/dis-general/agky-xml-v1/summary.json'
    return json.loads(p.read_text())['parameters']


def options():return dict(probe_pdg=14,hit_pdg=2212,current=Current.CC)


def test_unsigned_histogram_normalization_and_tangent_identity():
    p=parameters()
    fn=lambda par:agky.multiplicity_histogram(par,1.55,low_mult_suppression=False,**options()).values
    value=np.asarray(fn(p));np.testing.assert_allclose(value.sum(),1.,rtol=0,atol=3e-16)
    derivative=jax.jacfwd(lambda par:jnp.sum(fn(par)))(p)
    np.testing.assert_allclose(list(derivative.values()),0.,atol=4e-15)


def test_two_body_branch_ignores_unused_shape_coordinates():
    p=parameters();p['KNO-Alpha-vp']=-100.;p['KNO-LevyC-vp']=-100.
    value=agky.histogram_prediction(p,1.1,**options())
    expected=np.zeros(17);expected[0]=p['DIS-HMultWgt-vp-CC-m2']
    np.testing.assert_array_equal(value.values,expected)
    np.testing.assert_array_equal(value.value_status,np.full(17,Status.OK))


def test_signed_weights_and_nonpositive_renormalization_are_preserved():
    p=parameters();p['DIS-HMultWgt-vp-CC-m2']=-2.
    result=agky.multiplicity_histogram(p,1.1,renormalize=True,**options())
    np.testing.assert_array_equal(result.values,np.r_[-2.,np.zeros(16)])
    p['DIS-HMultWgt-vp-CC-m2']=.2
    np.testing.assert_array_equal(agky.multiplicity_histogram(p,1.1,renormalize=True,**options()).values,np.r_[1.,np.zeros(16)])


def test_cap_and_arithmetic_ambiguity_do_not_become_physical_zero():
    p=parameters();r=agky.histogram_prediction(p,3.,**options())
    np.testing.assert_array_equal(r.value_status,np.full(17,Status.UNQUALIFIED));assert np.isnan(r.values).all()
    p['KNO-LevyC-vp']=1000.
    r=agky.histogram_prediction(p,1.55,**options());np.testing.assert_array_equal(r.value_status,np.full(17,Status.UNQUALIFIED))
    r=agky.histogram_prediction(p,3.,charm_event=True,**options());np.testing.assert_array_equal(r.value_status,np.full(17,Status.PHYSICAL_ZERO))


def test_integer_and_weight_cut_ties_have_undefined_derivatives():
    p=parameters()
    for w in (agky.Constants().neutron_mass+4*agky.Constants().pion_mass,p['Wcut']):
        r=agky.histogram_prediction(p,w,**options())
        np.testing.assert_array_equal(r.gradient_status,np.full(17,Status.UNDEFINED_DERIVATIVE))


def test_active_zero_sum_renormalization_is_undefined_only_when_used():
    p=parameters();p['DIS-HMultWgt-vp-CC-m2']=0.
    result=agky.histogram_prediction(p,1.1,renormalize=True,**options())
    np.testing.assert_array_equal(result.values,np.zeros(17))
    np.testing.assert_array_equal(result.value_status,np.full(17,Status.OK))
    np.testing.assert_array_equal(result.gradient_status,np.full(17,Status.UNDEFINED_DERIVATIVE))
    for extra in ({'renormalize':False},{'renormalize':True,'low_mult_suppression':False}):
        r=agky.histogram_prediction(p,1.1,**options(),**extra)
        np.testing.assert_array_equal(r.gradient_status,np.full(17,Status.OK))
    r=agky.histogram_prediction(p,1.1,renormalize=True,charm_event=True,**options())
    np.testing.assert_array_equal(r.gradient_status,np.full(17,Status.PHYSICAL_ZERO))


def test_signed_cancellation_marks_the_renormalization_branch():
    def construct(p):
        base=agky.multiplicity_histogram(p,1.25,low_mult_suppression=False,**options()).values
        p=dict(p,**{'DIS-HMultWgt-vp-CC-m2':base[1],'DIS-HMultWgt-vp-CC-m3':-base[0]})
        return agky.histogram_prediction(p,1.25,renormalize=True,**options())
    result=jax.jit(construct)(parameters())
    assert np.any(np.asarray(result.values)!=0.)
    assert np.sum(np.asarray(result.values))==0.
    np.testing.assert_array_equal(result.gradient_status,np.full(17,Status.UNDEFINED_DERIVATIVE))


def test_moving_wcut_derivative_is_histogram_jump():
    p=parameters();p['Wcut']=1.53
    fn=lambda cut:agky_integrals.histogram_integral(dict(p,Wcut=cut),(1.3,1.65),order=16,**options())
    derivative=np.asarray(jax.jit(jax.jacfwd(fn))(p['Wcut']))
    base=np.asarray(agky.multiplicity_histogram(p,p['Wcut'],low_mult_suppression=False,**options()).values)
    weights=np.ones(17);weights[:2]=[p['DIS-HMultWgt-vp-CC-m2'],p['DIS-HMultWgt-vp-CC-m3']]
    np.testing.assert_allclose(derivative,base*(weights-1),rtol=3e-10,atol=2e-12)


def test_empty_and_invalid_intervals_are_distinct():
    p=parameters();np.testing.assert_array_equal(agky_integrals.histogram_integral(p,(1.3,1.3),**options()),np.zeros(17))
    assert np.isnan(agky_integrals.histogram_integral(p,(1.4,1.3),**options())).all()
    with pytest.raises(ValueError):agky_integrals.histogram_integral(p,(1.3,1.4),order=True,**options())


def test_explicit_parameter_closure_and_probe_domain():
    p=parameters();p.pop('Wcut')
    with pytest.raises(ValueError):agky.multiplicity_histogram(p,1.5,**options())
    with pytest.raises(ValueError):agky.species(11,2212,Current.CC)
