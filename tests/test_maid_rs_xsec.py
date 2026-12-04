import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import maid_rs_xsec as m

P=dict(DeltaMass=1.232,RSVectorMass=.84,**{'RES-Omega':1.05,'RES-Zeta':.76338,'RSOriginalPhase':-1.})
MODEL={'RES-EM-XSecScale':1.,'Wcut':1.7,'PionMass':.13957,'EtaNMass':.547}
RES=m.ResonanceParameters(1.232,.12,1.,0.,0.,.3)
C=m.Constants(1/137.,.938272081,.939565413)
ARGS=dict(resonance='P33(1232)',orbital=1,hit=2212,probe=11,lepton_mass=.000511,
          constants=C,source='RSOriginalP33',pole_mass=1.233)


def test_native_bridge_keeps_provider_and_model_pole_masses_distinct():
    provider=P|{'DeltaMass':1.29}
    direct=m.density(MODEL,RES,provider,4.,1.5,.3,**ARGS)
    bridge=m.density(MODEL,RES,provider,4.,1.5,.3,options=m.Options(route='RSFBridge'),**ARGS)
    assert direct.value_status==bridge.value_status==Status.OK
    # Independently cancel the AS normalization against the RSF prefactor.
    # Provider normalization uses CM k_gamma, density uses the lab k_gamma.
    mp=provider['DeltaMass'];mr=RES.mass;mass=C.proton_mass
    expected=mr**2*(mp**2-mass**2)/(mp**2*(mr**2-mass**2))
    np.testing.assert_allclose(bridge.value/direct.value,expected,rtol=2e-14)
    assert direct.longitudinal==bridge.longitudinal==0.


def test_qstar_density_ratio_and_phase_derivative():
    fn=lambda phase:m.density(MODEL,RES,P|{'RSOriginalPhase':phase},4.,1.5,.3,**ARGS).value
    lab=fn(-1.)
    star=m.density(MODEL,RES,P,4.,1.5,.3,q_convention='QStar',**ARGS).value
    np.testing.assert_allclose(star/lab,(C.proton_mass/1.5)**2,rtol=2e-14)
    np.testing.assert_allclose(jax.grad(fn)(-1.),-2*lab,rtol=2e-14)


def test_missing_provider_physical_zero_and_malformed_input():
    missing=m.density(MODEL,RES,P,4.,1.5,.3,**(ARGS|{'resonance':'D13(1520)'}))
    assert missing.value_status==Status.PHYSICAL_ZERO and missing.value==0
    bad=m.density(MODEL,RES,P|{'RSVectorMass':-1.},4.,1.5,.3,**ARGS)
    assert bad.value_status==Status.INVALID_INPUT and jnp.isnan(bad.value)
    cut=m.density(MODEL,RES,P,4.,1.7,.3,**ARGS)
    assert cut.value_status==Status.PHYSICAL_ZERO and cut.value==0


def test_full_rs_provider_scale_derivative_and_unqualified_raw_gradient():
    fn=lambda scale:m.density(MODEL|{'RES-EM-XSecScale':scale},RES,P,4.,1.5,.3,
                             **(ARGS|{'source':'RSOriginal','resonance':'D13(1520)'}))
    result=fn(1.)
    assert result.value_status==Status.OK and result.gradient_status==Status.UNQUALIFIED
    np.testing.assert_allclose(jax.grad(lambda scale:fn(scale).value)(1.),result.value,rtol=2e-14)
