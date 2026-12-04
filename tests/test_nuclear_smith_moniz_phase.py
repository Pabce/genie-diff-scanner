import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models.nuclear_smith_moniz import Medium
from genie_diff_scanner.models import nuclear_smith_moniz_phase as phase


def state():return Medium(.94,.939,11.17,.105,.22,.025)


def test_fermi_transfer_surfaces_satisfy_unsquared_on_shell_equation():
    m=state();s=phase.transfer_surfaces(m,10.25,2.,.5);assert s.valid
    initial=(m.initial_mass*m.initial_mass+m.fermi_momentum*m.fermi_momentum)**.5-m.binding_energy
    for v,cosine in ((s.fermi_low,-1.),(s.fermi_high,1.)):
        q3=jnp.sqrt(v*v+.5)
        final_mass2=(initial+v)**2-(m.fermi_momentum**2+q3*q3+2*m.fermi_momentum*q3*cosine)
        np.testing.assert_allclose(final_mass2,m.final_mass**2,rtol=3e-14)
    invariant=m.target_mass*m.target_mass+2*m.target_mass*s.nuclear_low-.5
    np.testing.assert_allclose(invariant,(10.25+m.final_mass)**2,rtol=3e-14)


def test_lepton_surface_and_energy_derivative_are_kinematic_endpoint():
    m=state();q=.5;e=2.
    fn=lambda energy:phase.transfer_surfaces(m,10.25,energy,q).lepton_high
    v,derivative=jax.jit(jax.value_and_grad(fn))(e);ep=e-v;pl=jnp.sqrt(ep*ep-m.lepton_mass*m.lepton_mass)
    # The cosine ratio is ill-conditioned near pprime=0. Test the equivalent
    # on-shell polynomial with a roundoff scale from its uncancelled terms.
    total=q+m.lepton_mass*m.lepton_mass
    residual=(2*e*ep-total)**2-4*e*e*(ep*ep-m.lepton_mass*m.lepton_mass)
    scale=(2*e*ep)**2+total*total+4*e*e*(ep*ep+m.lepton_mass*m.lepton_mass)
    assert abs(residual)<64*np.finfo(float).eps*scale
    expected=q/(q+m.lepton_mass**2)+(q+m.lepton_mass**2)/(4*e*e)
    np.testing.assert_allclose(derivative,expected,rtol=3e-14)


def test_empty_interval_collapses_but_invalid_does_not_become_zero():
    m=state();s=phase.transfer_surfaces(m,10.25,.1,.5);b=phase.transfer_bounds(m,10.25,.1,.5)
    assert b.valid and b.empty and b.low==b.high
    expected=.5*(max(s.nuclear_low,s.fermi_low)+min(s.lepton_high,s.fermi_high))
    np.testing.assert_allclose(b.low,expected,rtol=2e-14)
    for bad in (m._replace(fermi_momentum=jnp.inf),m._replace(binding_energy=2.)):
        r=phase.transfer_bounds(bad,10.25,2.,.5)
        assert not r.valid and not r.empty and np.isnan(r.low)
