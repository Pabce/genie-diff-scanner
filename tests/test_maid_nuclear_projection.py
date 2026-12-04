import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core.contracts import Target,Status
from genie_diff_scanner.models import maid_nuclear_projection as nuclear,maid_projection as geometry,maid_rs_xsec as point
from test_maid_rs_projection import P,H,R,C


def test_neutron_count_and_massive_map_transpose():
    e,w,q,ml=10.,1.5,.7,1.77686
    ep,cosine=geometry.from_wq2(e,w,q,mass=C.neutron_mass,incident_mass=ml,final_mass=ml)
    args=dict(target=Target(1000180400,40,18),hit=2112,probe=-15,resonance='P33(1232)',orbital=1,constants=C,
              incident_mass=ml,final_mass=ml,rs_source='RSOriginal',pole_mass=1.233)
    fn=lambda scale:nuclear.outgoing_density(P|{'RES-EM-XSecScale':scale},R,H,e,ep,cosine,**args).value
    child=point.density(P,R,H,e,w,q,resonance='P33(1232)',orbital=1,hit=2112,probe=-15,lepton_mass=ml,constants=C,source='RSOriginal',pole_mass=1.233)
    expected=22*child.value*2*C.neutron_mass*np.sqrt(e*e-ml*ml)*np.sqrt(float(ep)**2-ml*ml)/w
    np.testing.assert_allclose(fn(1.),expected,rtol=3e-13)
    _,forward=jax.jvp(fn,(1.,),(.3,));_,pull=jax.vjp(fn,1.)
    np.testing.assert_allclose(forward,.3*expected,rtol=3e-13);np.testing.assert_allclose(pull(.7)[0],.7*expected,rtol=3e-13)


def test_nuclear_projection_statuses_and_static_target_contract():
    args=dict(target=Target(1000260560,56,26),hit=2212,probe=11,resonance='D13(1520)',orbital=2,constants=C,
              incident_mass=.000511,final_mass=.000511,rs_source='RSOriginalP33',pole_mass=1.52)
    ep,c=geometry.from_wq2(4.,1.5,.3,mass=C.proton_mass,incident_mass=.000511,final_mass=.000511)
    missing=nuclear.outgoing_density(P,R,H,4.,ep,c,**args)
    bad=nuclear.outgoing_density(P,R,H,4.,.000511,c,**args)
    assert missing.value==0 and missing.value_status==Status.PHYSICAL_ZERO
    assert bad.value_status==Status.INVALID_INPUT and jnp.isnan(bad.value)
    with pytest.raises(ValueError):nuclear.outgoing_density(P,R,H,4.,ep,c,**(args|{'target':Target(2212,1,1,'nucleon')}))
