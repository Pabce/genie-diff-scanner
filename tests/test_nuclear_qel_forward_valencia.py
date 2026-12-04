"""Independent contact roots for the regular native Valencia binding branch."""
from types import SimpleNamespace
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np

from genie_diff_scanner.models import free_weak as weak,nuclear_general as nuclear
from genie_diff_scanner.models import nuclear_qel_com as com,nuclear_qel_forward as forward

MI=.939565413
MF=.938272081
ML=.1056583745
E=.8
STATE=com.State(jnp.zeros(3),0.,11.1748631,10.2540193,11.1916902,.221,.221,0.)
SPEC=com.Spec(nuclear.Target(12,6,True),14,'ValenciaStyleQValue',True)
RADIAL=SimpleNamespace(momentum_dependent=False,force_positive=False)


def boundary(state,cap=.79):
    return forward.forward_recoil(state,SPEC,RADIAL,E,0.,cap,
        initial_mass=MI,final_mass=MF,lepton_mass=ML)


def exact_q0_root(k):
    # On the q0 recoil floor, Eon cancels. Squaring the remaining
    # one-dimensional on-shell lepton condition gives this closed root.
    avg=(weak.PROTON_MASS+weak.NEUTRON_MASS)/2
    delta=STATE.isobar_mass-STATE.nucleus_mass-jnp.hypot(avg,k[1])+jnp.hypot(avg,k[0])
    difference=E-jnp.sqrt((E-delta)**2-ML**2)
    return ((MI-MF)*(MI+MF)-difference**2)/(2*difference)


def test_valencia_q0_contact_and_both_fermi_derivatives_match_closed_form():
    k=jnp.array([.221,.221])
    def actual(k):return boundary(STATE._replace(kf_initial=k[0],kf_final=k[1])).root
    result=boundary(STATE)
    assert result.certified and result.has_root and not result.degenerate
    np.testing.assert_allclose(result.root,exact_q0_root(k),rtol=2e-12)
    # Independently reconstructed from linked native BindHitNucleon in the
    # 6D C12 Valencia p8 CDF observer, retained in its profile momentum_edges.
    np.testing.assert_allclose(result.root,.03863102808594193,rtol=2e-12)
    np.testing.assert_allclose(jax.jit(jax.jacfwd(actual))(k),
                               jax.jacfwd(exact_q0_root)(k),rtol=2e-11)


def test_valencia_pauli_contacts_match_independent_linked_native_roots():
    for kf,root in [(.2686249160576742,.2377974056381852),
                    (.2688835442411249,.23804566228846513)]:
        result=jax.jit(boundary)(STATE._replace(pauli_kf=kf))
        assert result.certified and result.has_root and result.root<result.join
        np.testing.assert_allclose(result.root,root,rtol=3e-12)


def test_valencia_clamped_remnant_has_no_regular_branch_certificate():
    result=boundary(STATE._replace(isobar_mass=1.5),cap=.79)
    assert not result.certified
