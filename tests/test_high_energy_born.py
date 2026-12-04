import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import high_energy_born as m


def test_massless_two_body_invariants():
    s=jnp.asarray([3.,10.,1e5]);c=jnp.asarray([-.8,0.,.7])
    t=m.t_invariant(0.,0.,s,c)
    np.testing.assert_allclose(t,s*(c-1.)/2.,rtol=3e-15)
    np.testing.assert_allclose(s+t+m.u_invariant(0.,0.,s,t),0.,atol=1e-12)


def test_equal_mass_neutrino_fraction_bounds():
    mi=.000511;e=jnp.asarray([1.,100.,1e6]);lo,hi=m.phase_bounds(mi,mi,e)
    np.testing.assert_allclose(lo,mi/(mi+2.*e));assert hi.shape==e.shape
    np.testing.assert_array_equal(hi,jnp.ones_like(e))
    assert not np.any(m.in_phase_space(mi,mi,e,jnp.zeros_like(e)))
    assert np.all(m.in_phase_space(mi,mi,e,e))
    assert not np.any(m.in_phase_space(mi,mi,e,1.01*e))


def test_fermi_scaling_is_quadratic_in_all_amplitudes():
    c=m.Constants(1.16639e-5,80.385,91.1876,2.,2.5)
    fn=lambda gf:m.matrix_elements(1e4,-2e3,.000511,.106,constants=c._replace(fermi_constant=gf))
    values=fn(c.fermi_constant);d=jax.jacfwd(fn)(c.fermi_constant)
    np.testing.assert_allclose(d*c.fermi_constant,2*values,rtol=4e-15)
