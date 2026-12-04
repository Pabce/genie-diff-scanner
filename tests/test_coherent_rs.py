"""Analytic contracts independent of the recorded native qualification."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import coherent_rs as m


def fixture():
    c=m.Constants(1.16639e-5,.938918747,.13957018,.1349766,5.067730716,2.568189461,1e-6)
    table=m.PionTable(jnp.arange(1.,61.),jnp.arange(1.,61.)/2,-.975,.05,.1059)
    p={'COH-Ma':1.,'COH-Ro':1.,'COH-ReImAmpl':.3}
    opts=dict(mass_number=12,target_mass=11.17,lepton_mass=.1056583745,current='CC',modified_pcac=True,table=table,constants=c)
    return p,opts


def test_charged_pion_y_limit_and_neutral_pion_threshold_are_distinct():
    p,o=fixture();c=o['constants'];args=dict(target_mass=o['target_mass'],lepton_mass=0.,current='NC',constants=c)
    xl,xh,yl,yh,above,threshold=m.limits(1.,**args)
    assert float(yl)==pytest.approx(c.pion_mass+c.epsilon)
    assert float(threshold)==pytest.approx(c.neutral_pion_mass+c.neutral_pion_mass**2/(2*o['target_mass']))
    assert xl==c.epsilon and xh==1-c.epsilon


def test_native_pion_low_and_high_endpoint_rules():
    p,o=fixture();c=o['constants'];t=o['table']
    first=10**t.log10_min;momenta=jnp.array([first*.9,10**(t.log10_min+4.25*t.log10_step),10**(t.log10_min+58.1*t.log10_step)])
    ep=jnp.hypot(momenta,c.pion_mass);total,_=m.pion_cross_sections(ep,t,c)
    np.testing.assert_allclose(total/c.millibarn,[float(momenta[0])/t.low_momentum_scale,5.25,60.],rtol=2e-14)
    assert abs(first/t.low_momentum_scale-1)>1e-5  # Native first-knot jump retained.


def test_modified_pcac_switch_and_jump_are_explicit():
    p,o=fixture();e=1.;y=.4;edge=o['lepton_mass']**2/(2*o['constants'].nucleon_mass*e*(1-y))
    assert m.density(p,e,edge*.9,y,**o).value==0
    assert m.density(p,e,edge*.9,y,**dict(o,modified_pcac=False)).value>0
    assert m.density(p,e,edge*1.1,y,**o).value>0


def test_no_pcac_massless_cc_is_twice_nc():
    p,o=fixture();o=dict(o,lepton_mass=0.,modified_pcac=False)
    cc=m.density(p,2.,.03,.5,**o);nc=m.density(p,2.,.03,.5,**dict(o,current='NC'))
    assert float(cc.value)==pytest.approx(2*float(nc.value),rel=2e-14)


def test_table_values_remain_live_and_no_native_asset_is_implicit():
    p,o=fixture();table=o['table']
    fn=lambda scale:m.density(p,2.,.03,.5,**dict(o,table=table._replace(total=table.total*scale))).value
    val,grad=jax.jit(jax.value_and_grad(fn))(1.)
    assert float(grad)==pytest.approx(2*float(val),rel=2e-14)
    missing=m.density(p,2.,.03,.5,**dict(o,table=None))
    assert missing.value_status==Status.MISSING_ASSET and jnp.isnan(missing.value)


def test_below_threshold_value_and_all_xml_derivatives_are_zero():
    p,o=fixture();fn=lambda pp:m.integral(pp,.01,**o,y_order=2,x_order=2,x_panels=2).value
    value,gradient=jax.jit(jax.value_and_grad(fn))(p)
    assert value==0 and all(float(v)==0 for v in gradient.values())
    result=m.integral(p,.01,**o,y_order=2,x_order=2,x_panels=2)
    assert result.value_status==Status.PHYSICAL_ZERO and jnp.isnan(result.numerical_error)


def test_invalid_controls_cannot_hide_in_empty_support():
    p,o=fixture()
    for key in p:
        result=m.integral(dict(p,**{key:jnp.nan}),.01,**o,y_order=2,x_order=2,x_panels=2)
        assert result.value_status==Status.INVALID_INPUT and jnp.isnan(result.value)
    result=m.density(p,1.,.1,.5,**dict(o,target_mass=jnp.nan))
    assert result.value_status==Status.INVALID_INPUT


def test_duplicate_numerical_edges_preserve_continuous_measure_tangent():
    def fn(c):
        edges=m._edges(jnp.array([c,2.,0.,.8,.8]).clip(c,2.));width=edges[1:]-edges[:-1]
        return jnp.sum(jnp.where(width>0,width,0.))
    assert float(jax.jit(jax.grad(fn))(.8))==pytest.approx(-1,abs=1e-15)


def test_unsupported_discrete_model_domains_raise():
    p,o=fixture()
    with pytest.raises(NotImplementedError):m.density(p,2.,.03,.5,**dict(o,mass_number=1))
    with pytest.raises(NotImplementedError):m.density(p,2.,.03,.5,**dict(o,current='EM'))
    with pytest.raises(TypeError):m.density(p,2.,.03,.5,**dict(o,modified_pcac=1))


def test_total_endpoint_at_native_table_jump_rejects_geometry_derivative():
    p,o=fixture();o=dict(o,current='NC',lepton_mass=0.);c=o['constants'];t=o['table']
    energy=(np.hypot(c.pion_mass,10**t.log10_min)-c.pion_mass)/c.epsilon
    for e in (np.nextafter(energy,0.),energy,np.nextafter(energy,np.inf)):
        result=jax.jit(lambda en:m.integral(p,en,**o,y_order=2,x_order=2,x_panels=2))(e)
        assert result.value_status<=Status.PHYSICAL_ZERO
        assert result.gradient_status==Status.UNDEFINED_DERIVATIVE


def test_neutral_current_charged_pion_rectangle_opening_is_distinct_kink():
    p,o=fixture();o=dict(o,current='NC',lepton_mass=0.);c=o['constants']
    energy=c.pion_mass/(1-2*c.epsilon)
    *_,threshold=m.limits(energy,o['target_mass'],0.,current='NC',constants=c)
    assert energy>threshold
    for e in (np.nextafter(energy,0.),energy,np.nextafter(energy,np.inf)):
        result=jax.jit(lambda en:m.integral(p,en,**o,y_order=2,x_order=2,x_panels=2))(e)
        assert result.value_status<=Status.PHYSICAL_ZERO and result.value>=0
        assert result.gradient_status==Status.UNDEFINED_DERIVATIVE
