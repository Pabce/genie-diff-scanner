import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import dark_elastic as model
from genie_diff_scanner.core import Status

P=dict(zip(model.KEYS,(.2,.7,1.3,.8,.4,1.2,.9,.3,.6,1.1,1.03,.84,1.441,.1349766,.547862,2.793,-1.913,.827,-.38,-.0427)))
OPTS=dict(hit_pdg=2212,probe_pdg=2000010000,dark_mass=.1,mediator_mass=.3,hit_mass=.938272081)


def test_massive_elastic_limits_match_invariant_two_body_measure():
    e,m,dm=2.,OPTS['hit_mass'],OPTS['dark_mass']
    lo,hi=model.q2_limits(e,hit_mass=m,dark_mass=dm)
    np.testing.assert_allclose(hi,4*m*m*(e*e-dm*dm)/(m*m+2*m*e+dm*dm),rtol=2e-15)
    assert lo==1e-4
    assert model.free_prediction(P,e,0.,**OPTS).value_status[0]==Status.PHYSICAL_ZERO
    assert model.free_prediction(P,e,float(hi)+1e-6,**OPTS).value_status[0]==Status.PHYSICAL_ZERO
    assert model.free_prediction(P,dm,.01,**OPTS).value_status[0]==Status.PHYSICAL_ZERO


def test_invalid_parameters_remain_invalid_outside_support():
    bad={**P,'QEL-Ma':0.}
    result=model.free_prediction(bad,.01,-1.,**OPTS)
    assert result.value_status[0]==Status.INVALID_INPUT and jnp.isnan(result.values[0])


def test_charge_scaling_and_particle_antiparticle_conjugation():
    plus=model.free_prediction(P,2.,.2,**OPTS).values
    scaled=model.free_prediction({**P,'ZpCoupling':2*P['ZpCoupling']},2.,.2,**OPTS).values
    np.testing.assert_allclose(scaled,16*plus,rtol=2e-15)
    swap={**P,'DarkLeftCharge':P['DarkRightCharge'],'DarkRightCharge':P['DarkLeftCharge']}
    anti=model.free_prediction(swap,2.,.2,**{**OPTS,'probe_pdg':-2000010000}).values
    np.testing.assert_allclose(anti,plus,rtol=2e-15)
    assert np.array_equal(model.free_prediction({**P,'DMEL-Mp':17.},2.,.2,**OPTS).values,plus)


def test_all_xml_jvp_and_reverse_products_are_finite():
    vector=jnp.asarray([P[k] for k in model.KEYS]);direction=jnp.linspace(-.03,.05,20)
    for mode in (0,2):
        def fn(v):return model.free_prediction(dict(zip(model.KEYS,v)),2.,.2,velocity_mode=mode,**OPTS).values[0]
        _,jvp=jax.jvp(fn,(vector,),(direction,));vjp=jax.grad(fn)(vector)
        assert jnp.isfinite(vjp).all()
        np.testing.assert_allclose(jvp,jnp.vdot(vjp,direction),rtol=3e-14)
        h=1e-4;fd=(fn(vector-2*h*direction)-8*fn(vector-h*direction)+8*fn(vector+h*direction)-fn(vector+2*h*direction))/(12*h)
        np.testing.assert_allclose(jvp,fd,rtol=2e-8)


def test_negative_q2_is_malformed_not_a_physical_zero():
    result=model.free_prediction(P,2.,-1.,**OPTS)
    assert result.value_status[0]==Status.INVALID_INPUT and jnp.isnan(result.values[0])
