"""Coherent pion production (COH-CC-PION, COH-NC-PION) with genie::ReinSehgalCOHPiPXSec/Default.

The original Rein-Sehgal model on a nucleus at rest. GENIE's COHXSec integrates
d2sigma/dx dy over the whole kinematic x,y rectangle for this algorithm (the t
integral is analytic inside the density), so COH-Q2-min, COH-Q2-max and
COH-t-max play no role. The density, the pion-nucleon cross-section
interpolation and the quadrature are ``models.coherent_rs.integral``.

Continuous parameters: COH-Ma, COH-Ro, COH-ReImAmpl. COH-UseModifiedPCAC is a
selection: it switches the lepton-mass correction of the charged current
(Rein and Sehgal, hep-ph/0606185) and has no effect on the neutral current.
"""
from __future__ import annotations

import dataclasses
import json
from functools import lru_cache

import jax
import jax.numpy as jnp

from ...core import coherent_rs as core
from ...models import coherent_rs as model
from ..api import Unsupported
from . import small

ALGORITHM = 'genie::ReinSehgalCOHPiPXSec'
# The 60-point pion-nucleon total and inelastic cross sections compiled into
# ReinSehgalCOHPiPXSec.cxx, as exported from GENIE for the library's own kernel tests.
PION_TABLE = small.REPO/'audit/full-port-execution-2026-10-31/coherent-rs/pilot-v3/fixture.json'
Y_ORDERS = (6, 8, 12)        # Gauss-Legendre nodes per pion-momentum panel; x uses four more on 8 panels


@lru_cache(maxsize=None)
def _assets():
    table = json.loads(PION_TABLE.read_text())['header']['table']
    return (model.PionTable(**{key: jnp.asarray(value, dtype=jnp.float64) for key, value in table.items()}),
            json.loads(small.ION_MASSES.read_text())['masses'])


@lru_cache(maxsize=None)
def _kernel(current, mass_number, target_mass, lepton_mass, modified_pcac, order):
    options = dict(mass_number=mass_number, target_mass=target_mass, lepton_mass=lepton_mass, current=current,
                   modified_pcac=modified_pcac, table=_assets()[0], constants=core.CONSTANTS,
                   y_order=order, x_order=order + 4, x_panels=8)

    def value(theta, energy):
        parameters = {'COH-Ma': theta[0], 'COH-Ro': theta[1], 'COH-ReImAmpl': theta[2]}
        return model.integral(parameters, energy, **options).value
    return jax.jit(value)


@lru_cache(maxsize=None)
def _points(current, mass_number, target_mass, lepton_mass, modified_pcac):
    """Compiled (theta, energy, E' array, cos array) -> d2sigma/dE' dcos, GeV^-3 per nucleus."""
    options = dict(mass_number=mass_number, target_mass=target_mass, lepton_mass=lepton_mass, current=current,
                   modified_pcac=modified_pcac, table=_assets()[0], constants=core.CONSTANTS)
    nucleon = core.CONSTANTS.nucleon_mass

    def one(theta, energy, eprime, cosine):
        inside = (eprime > lepton_mass) & (eprime < energy) & (jnp.abs(cosine) <= 1)
        safe = jnp.where(inside, eprime, 0.5 * (energy + lepton_mass))
        momentum = jnp.sqrt(safe * safe - lepton_mass * lepton_mass)
        q2 = 2 * energy * (safe - momentum * jnp.where(inside, cosine, 1.0)) - lepton_mass * lepton_mass
        y = (energy - safe) / energy
        x = q2 / (2 * nucleon * energy * y)                    # the model's x, with the nucleon mass
        inside &= (x > 0) & (x < 1)
        value = model.density({'COH-Ma': theta[0], 'COH-Ro': theta[1], 'COH-ReImAmpl': theta[2]}, energy,
                              jnp.where(inside, x, 0.1), jnp.where(inside, y, 0.5), **options).value
        return jnp.where(inside, value * momentum / (nucleon * energy * y), 0.0)     # dx dy = p' dE' dcos / (M E y)

    return jax.jit(lambda theta, energy, eprime, cosine: jax.lax.map(
        lambda item: one(theta, energy, item[0], item[1]), (eprime, cosine), batch_size=16))


def build(tune, generator, probe, target, *, accuracy=1e-3):
    if generator not in ('COH-CC-PION', 'COH-NC-PION'):
        raise Unsupported(f'{generator} is not a coherent pion generator')
    current = 'CC' if generator == 'COH-CC-PION' else 'NC'
    if abs(probe) not in small.LEPTON_MASS:
        return None
    mass_number, _ = small._ion(target)
    if mass_number < 2:
        return None                                   # GENIE: coherent scattering needs a nucleus
    settings = small._require_model(tune, generator, ALGORITHM)
    small._require(settings, ALGORITHM, 'XSec-Integrator', 'genie::COHXSec/Default')
    modified_pcac = settings.get('COH-UseModifiedPCAC')
    if not isinstance(modified_pcac, bool):
        raise Unsupported(f'{ALGORITHM}: COH-UseModifiedPCAC={modified_pcac!r} is not a switch')
    masses = _assets()[1]
    if str(target) not in masses:
        raise Unsupported(f'{generator}: no ion mass for target {target}')
    owner = f'{ALGORITHM}/Default'
    names, values = zip(*(small._read(tune, owner, key) for key in ('COH-Ma', 'COH-Ro', 'COH-ReImAmpl')))
    lepton_mass = small.LEPTON_MASS[abs(probe)] if current == 'CC' else 0.
    kernel = _kernel(current, mass_number, float(masses[str(target)]), lepton_mass, modified_pcac,
                     Y_ORDERS[small._level(accuracy)])
    notes = ['COHXSec integrates this algorithm over the full x,y rectangle; COH-Q2-min, COH-Q2-max and '
             'COH-t-max are not used by it',
             'identical for neutrinos and antineutrinos',
             f'COH-UseModifiedPCAC is {modified_pcac}' + ('' if modified_pcac or current == 'NC' else
                                                           '; this setting has not been compared with a GENIE spline')]
    channel = small._channel(generator, probe, target, ALGORITHM, names, values, kernel, notes)

    # Lepton spectrum (docs/SPECTRA.md): the nucleus is at rest, so (x, y) fix the lepton.
    points = _points(current, mass_number, float(masses[str(target)]), lepton_mass, modified_pcac)

    def spectrum(parameters, energy, eprime, cosine):
        theta = jnp.stack([jnp.asarray(parameters[name], dtype=jnp.float64) for name in names])
        eprime, cosine = jnp.broadcast_arrays(jnp.asarray(eprime, jnp.float64), jnp.asarray(cosine, jnp.float64))
        return points(theta, jnp.asarray(energy, jnp.float64), eprime.ravel(), cosine.ravel()).reshape(eprime.shape)

    return dataclasses.replace(channel, spectrum=spectrum, notes=channel.notes + (
        "Spectrum: d2sigma/dx dy times p' / (M_N E y) at y = 1 - E'/E and x = Q2 / (2 M_N E y), "
        "Q2 = 2 E (E' - p' cos) - m^2. The model's x, y rectangle, which the total integrates whole, holds points no "
        "lepton (E', cos) reaches: Q2 above the largest the lepton has at that y, whatever its mass and in the neutral "
        "current too (1.7% of the total at 0.5 GeV on carbon, 7e-5 at 3 GeV), and for a massive lepton Q2 below the "
        "smallest (0.3% for a muon at 1 GeV). The integral of the spectrum over the lepton plane is the total less "
        "that part.",))
