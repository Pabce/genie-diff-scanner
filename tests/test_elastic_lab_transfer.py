import math

import jax
import jax.numpy as jnp
import numpy as np

from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import elastic_lab_transfer, nuclear_elastic, nuclear_general
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre


jax.config.update('jax_enable_x64', True)


def test_ground_remnant_faces_include_all_three_contact_types():
    beam, outgoing, p = 1.2, 1.12, .3
    nucleus, remnant, mass = 11.1748631, 10.2540193, .939565413
    system = beam+nucleus-math.hypot(remnant,p)
    recoil = math.sqrt((system-outgoing)**2-mass**2)
    cosine = (beam**2+outgoing**2-(p+recoil)**2)/(2*beam*outgoing)
    other_face = p+.01
    opening = beam+nucleus-math.hypot(remnant,other_face)-mass

    def roots():
        return elastic_lab_transfer.outgoing_contacts(beam,outgoing-.02,opening+.02,
            (-1.,cosine),jnp.array([0.,p,other_face,.7]),jnp.array([recoil]),
            nucleus_mass=nucleus,remnant_mass=remnant,recoil_mass=mass,floor=1e-4)

    contacts = np.asarray(jax.jit(roots)())
    np.testing.assert_allclose(contacts[np.argmin(abs(contacts-outgoing))],outgoing,rtol=0.,atol=2e-13)
    np.testing.assert_allclose(contacts[np.argmin(abs(contacts-opening))],opening,rtol=0.,atol=2e-13)
    # The target energy is both a Pauli level at the grid face and an
    # interior Pauli/angle contact. The latter survives removing that face.
    remaining = elastic_lab_transfer.outgoing_contacts(beam,outgoing-.02,opening+.02,
        (-1.,cosine),jnp.array([0.,other_face,.7]),jnp.array([recoil]),
        nucleus_mass=nucleus,remnant_mass=remnant,recoil_mass=mass,floor=1e-4)
    assert np.min(abs(np.asarray(remaining)-outgoing)) < 2e-13


def test_ahrens_lab_transfer_keeps_separate_empty_and_invalid_status():
    profile = nuclear_elastic.Profile(nuclear_general.Target(12,6,True),
        14,'none',.939565413,0.,1e-4,1.16639e-5,assume_free=True)
    p=.38
    hit_energy=11.1748631-math.hypot(10.2540193,p)
    values=dict(zip(('WeinbergAngle','EL-Axial-Eta','QEL-FA0','QEL-Ma','QEL-Mv',
        'AnomMagnMoment-P','AnomMagnMoment-N'),
        (.501716712132,.12,-1.267,.99,.84,2.793,-1.913042),strict=True))
    angle=gauss_legendre(12)
    q=gauss_legendre(20)

    def evaluate(momentum,cosines,*,fixed_phase=False):
        return elastic_lab_transfer.density(values,profile,1.2,1.15,momentum,hit_energy,1.2,
            cosine_limits=cosines,transfer_rule=q,azimuth_rule=angle,fixed_phase=fixed_phase)

    result = evaluate(p,(.78,.97))
    assert result.value_status == Status.OK
    np.testing.assert_allclose(result.value,5.516044240451845e-12,rtol=1e-10,atol=0.)
    assert evaluate(p,(-1.,-.95)).value_status == Status.PHYSICAL_ZERO
    assert evaluate(0.,(.78,.97)).value_status == Status.INVALID_INPUT
    assert evaluate(p,(.97,.78)).value_status == Status.INVALID_INPUT
    contact = evaluate(p,(.90,.90))
    assert contact.value_status == Status.PHYSICAL_ZERO
    assert contact.gradient_status == Status.UNDEFINED_DERIVATIVE
    fixed = evaluate(p,(.90,.90),fixed_phase=True)
    assert fixed.value_status == fixed.gradient_status == Status.PHYSICAL_ZERO
    assert evaluate(p,(.97,.78),fixed_phase=True).gradient_status == Status.INVALID_INPUT


def test_named_pauli_momentum_contact_tracks_moving_recoil_threshold():
    beam, momentum, kf = 1.65, .31, .228
    nucleus, remnant, mass = 11.1748631, 10.2540193, .939565413
    outgoing = beam+nucleus-math.hypot(remnant,momentum)-math.hypot(mass,kf)
    transfer = momentum + kf
    cosine = (beam**2+outgoing**2-transfer**2)/(2.*beam*outgoing)
    assert -1. < cosine < 1.

    def selected(k):
        roots = elastic_lab_transfer.fixed_pauli_momentum_contacts(
            beam, (cosine,.99),.652,k,nucleus_mass=nucleus,remnant_mass=remnant,
            recoil_mass=mass,floor=1e-4)
        return roots[jnp.argmin(jnp.abs(roots-momentum))]

    evaluate=jax.jit(selected)
    np.testing.assert_allclose(evaluate(kf),momentum,rtol=0.,atol=2e-13)
    expected=(evaluate(kf+1e-6)-evaluate(kf-1e-6))/(2e-6)
    for mode in (jax.jacfwd,jax.jacrev):
        np.testing.assert_allclose(jax.jit(mode(selected))(kf),expected,rtol=3e-7,atol=3e-10)
