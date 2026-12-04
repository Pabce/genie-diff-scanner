import jax
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import dark_electron as m
from genie_diff_scanner.core import Target,Status

P=dict(zip(m.KEYS,(.2,.7,1.3,.8,.9,1.1)))
O=dict(dark_mass=.1,mediator_mass=.3,electron_mass=.00051099895,target=Target(1000060120,12,6))

def test_charge_conjugation_and_electron_count():
    p=dict(P,DarkLeftCharge=P['DarkRightCharge'],DarkRightCharge=P['DarkLeftCharge'])
    a=m.prediction(P,10.,.8,**O)
    b=m.prediction(p,10.,.8,probe_pdg=-2000010000,**O)
    np.testing.assert_allclose(a.values,b.values,rtol=2e-15)
    c=m.prediction(P,10.,.8,assume_free_electron=True,**O)
    np.testing.assert_allclose(a.values,6*c.values,rtol=2e-15)

def test_scalar_inactive_fermion_charges_and_zero_coupling_jvp():
    fn=jax.jit(lambda x:m.prediction(dict(P,DarkLeftCharge=x),10.,.8,velocity_mode=2,**O).values)
    np.testing.assert_array_equal(jax.jvp(fn,(jnp.asarray(.7),),(jnp.asarray(1.),))[1],0.)
    zero=lambda x:m.prediction(dict(P,ZpCoupling=x),10.,.8,**O).values
    value,tangent=jax.jvp(jax.jit(zero),(jnp.asarray(0.),),(jnp.asarray(1.),))
    np.testing.assert_array_equal(value,0.);np.testing.assert_array_equal(tangent,0.)

def test_empty_invalid_and_signed_native_cases():
    empty=m.y_integral(P,10.,.8,.8,**O)
    assert empty.value_status[0]==Status.PHYSICAL_ZERO and empty.values[0]==0
    invalid=m.y_integral(dict(P,ZpCoupling=jnp.nan),10.,.8,.8,**O)
    assert invalid.value_status[0]==Status.INVALID_INPUT and jnp.isnan(invalid.values[0])
    signed=m.prediction(P,1.,0.,velocity_mode=2,**O)
    assert signed.values[0]<0 and signed.value_status[0]==Status.UNQUALIFIED

def test_finite_node_values_cannot_hide_integral_overflow():
    p={k:1. for k in m.KEYS};p['ZpCoupling']=1e53
    opts=dict(dark_mass=1.,mediator_mass=1.,electron_mass=.001,target=O['target'],assume_free_electron=True)
    nodes=np.polynomial.legendre.leggauss(8)[0]*1e100
    density=m.prediction(p,2.,jnp.asarray(nodes),**opts)
    assert np.isfinite(density.values).all() and np.all(density.value_status==Status.OK)
    result=m.y_integral(p,2.,-1e100,1e100,order=8,**opts)
    assert result.value_status[0]==Status.UNQUALIFIED and jnp.isnan(result.values[0])
