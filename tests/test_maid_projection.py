import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import maid_projection as m,maid_xsec as point

P={'RES-EM-XSecScale':1.,'Wcut':1.7,'PionMass':.13957,'EtaNMass':.547}
RES=point.ResonanceParameters(1.535,.1,.4,.2,.4,.5)
C=point.Constants(1/137.,.938272081,.939565413)
COEFF=jnp.asarray([[20.,.3,0.,0.,.2],[0.,0.,0.,0.,0.],[10.,.2,0.,0.,.1]])
ARGS=dict(resonance='S11(1535)',orbital=0,hit=2212,probe=11,incident_mass=.000511,
          final_mass=.000511,constants=C,coefficients=COEFF)


def test_inverse_and_independent_massive_determinant():
    args=dict(mass=.94,incident_mass=.106,final_mass=.106)
    e,ep,c=4.,2.9,.97
    w,q,jac=m.to_wq2(e,ep,c,**args)
    actual=m.from_wq2(e,w,q,**args)
    np.testing.assert_allclose(actual,[ep,c],rtol=2e-14)
    derivative=jax.jacfwd(lambda x:jnp.stack(m.to_wq2(e,x[0],x[1],**args)[:2]))(jnp.asarray([ep,c]))
    np.testing.assert_allclose(abs(jnp.linalg.det(derivative)),jac,rtol=2e-14)


def test_live_scale_and_geometry_against_separate_point():
    ep,c=m.from_wq2(4.,1.535,.3,mass=C.proton_mass,incident_mass=.000511,final_mass=.000511)
    fn=lambda scale:m.outgoing_density(P|{'RES-EM-XSecScale':scale},RES,{},4.,ep,c,**ARGS)
    projected=fn(1.)
    density=point.density(P,RES,{},4.,1.535,.3,resonance='S11(1535)',orbital=0,
        hit=2212,probe=11,lepton_mass=.000511,constants=C,coefficients=COEFF)
    pi=np.sqrt(4.**2-.000511**2);pf=np.sqrt(float(ep)**2-.000511**2)
    np.testing.assert_allclose(projected.value,density.value*2*C.proton_mass*pi*pf/1.535,rtol=2e-14)
    np.testing.assert_allclose(jax.grad(lambda scale:fn(scale).value)(1.),projected.value,rtol=2e-14)
    assert projected.gradient_status==Status.UNQUALIFIED


def test_child_failure_and_momentum_endpoint_stay_distinct_from_zero():
    ep,c=m.from_wq2(4.,1.535,.3,mass=C.proton_mass,incident_mass=.000511,final_mass=.000511)
    huge=COEFF.at[0,0].set(1e200).at[2,0].set(1e200)
    failure=m.outgoing_density(P,RES._replace(width=1e200),{},4.,ep,c,**(ARGS|{'coefficients':huge}))
    assert failure.value_status==Status.UNQUALIFIED and jnp.isnan(failure.value)
    invalid=m.outgoing_density(P,RES,{},4.,.000511,c,**ARGS)
    assert invalid.value_status==Status.INVALID_INPUT and jnp.isnan(invalid.value)
    missing=m.outgoing_density(P,RES,{},4.,ep,c,**(ARGS|{'resonance':'P31(1910)','coefficients':None}))
    assert missing.value_status==Status.PHYSICAL_ZERO and missing.value==0
