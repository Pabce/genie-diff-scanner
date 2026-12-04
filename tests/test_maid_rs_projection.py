import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import maid_projection as projection,maid_rs_xsec as point

P={'RES-EM-XSecScale':1.,'Wcut':1.7,'PionMass':.13957,'EtaNMass':.547}
H=dict(DeltaMass=1.29,RSVectorMass=.84,**{'RES-Omega':1.05,'RES-Zeta':.76338,'RSOriginalPhase':-1.})
R=point.ResonanceParameters(1.232,.12,1.,0.,0.,.3)
C=point.Constants(1/137.,.938272081,.939565413)

def test_rs_projection_preserves_separate_mass_and_live_provider():
 ml=.1056583745;e=4.;w=1.5;q=.3
 ep,cos=projection.from_wq2(e,w,q,mass=C.proton_mass,incident_mass=ml,final_mass=ml)
 args=dict(resonance='P33(1232)',orbital=1,hit=2212,probe=-13,constants=C,options=point.Options(route='RSFBridge'),pole_mass=1.233,q_convention='QStar')
 fn=lambda phase:projection.outgoing_density(P,R,H|{'RSOriginalPhase':phase},e,ep,cos,incident_mass=ml,final_mass=ml,rs_source='RSOriginalP33',**args).value
 child=point.density(P,R,H,e,w,q,lepton_mass=ml,source='RSOriginalP33',**args)
 jac=2*C.proton_mass*np.sqrt(e*e-ml*ml)*np.sqrt(float(ep)**2-ml*ml)/w
 np.testing.assert_allclose(fn(-1.),child.value*jac,rtol=3e-13)
 np.testing.assert_allclose(jax.grad(fn)(-1.),-2*fn(-1.),rtol=3e-13)

def test_rs_projection_missing_provider_and_explicit_pole():
 ep,cos=projection.from_wq2(4.,1.5,.3,mass=C.proton_mass,incident_mass=.000511,final_mass=.000511)
 args=dict(resonance='D13(1520)',orbital=2,hit=2212,probe=11,constants=C,incident_mass=.000511,final_mass=.000511,rs_source='RSOriginalP33')
 with pytest.raises(ValueError):projection.outgoing_density(P,R,H,4.,ep,cos,**args)
 value=projection.outgoing_density(P,R,H,4.,ep,cos,pole_mass=1.52,**args)
 assert value.value_status==Status.PHYSICAL_ZERO and value.value==0
 bad=projection.outgoing_density(P,R,H,4.,.000511,cos,pole_mass=1.52,**args)
 assert bad.value_status==Status.INVALID_INPUT and jnp.isnan(bad.value)
