import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.models import elastic_lab_transfer


jax.config.update('jax_enable_x64', True)


def test_held_bound_energy_contacts_and_live_hit_energy():
    beam, outgoing, p = 1.65, 1.275, .19
    nucleus, remnant, mass = 11.1748631, 10.2540193, .939565413
    hit = mass - .0317 - p**2 / (2. * remnant)
    recoil = math.sqrt((beam + hit - outgoing)**2 - mass**2)
    cosine = (beam**2 + outgoing**2 - (p + recoil)**2) / (2. * beam * outgoing)
    opening = beam + hit - mass

    def roots(energy, recoil_levels=()):
        return elastic_lab_transfer.outgoing_contacts(
            beam, outgoing - .05, opening + .02, (cosine, 1.),
            jnp.array([p]), jnp.asarray(recoil_levels), nucleus_mass=nucleus,
            remnant_mass=remnant, recoil_mass=mass, floor=1e-4,
            hit_energies=jnp.atleast_1d(energy))

    evaluate = jax.jit(roots)
    contacts = np.asarray(evaluate(hit))
    np.testing.assert_allclose(contacts[np.argmin(abs(contacts - outgoing))],
                               outgoing, rtol=0., atol=2e-13)
    opening_index = np.argmin(abs(contacts - opening))
    np.testing.assert_allclose(contacts[opening_index], opening, rtol=0., atol=2e-13)
    difference = (evaluate(hit + 1e-6) - evaluate(hit - 1e-6)) / 2e-6
    for mode in (jax.jacfwd, jax.jacrev):
        derivative = jax.jit(mode(roots))(hit)
        np.testing.assert_allclose(derivative, difference, rtol=3e-7, atol=2e-10)
        np.testing.assert_allclose(derivative[opening_index], 1., rtol=0., atol=2e-13)
    with pytest.raises(ValueError, match='ground-remnant contact energies'):
        roots(hit, (recoil,))
