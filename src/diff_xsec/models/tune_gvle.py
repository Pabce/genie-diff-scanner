"""Bounded GVLE18 default-list free-H anti-nue total composition.

This explicit recipe consumes the two ordinary native total measures. It is
not a general tune resolver: other probes/targets/lists require their own
enumerated manifests. GENIE's GEVGDriver clamps each finite child total at zero
before summing. All seven continuous XML coordinates remain consumer-specific.
"""
import jax
import jax.numpy as jnp
from ..core.contracts import Prediction, Status
from . import ibd, leptonic

TUNE = 'GVLE18_01a_00_000'
COMPONENTS = ('IBDXSecMap/Default:StrumiaVissaniIBDPXSec/Default',
              'NuElectronPXSec/Default')


def native_totals(parameters, energy, *, target=1000010010, probe=-12,
                  constants=ibd.Constants(), phase_space=ibd.PhaseSpace(),
                  ibd_epsilon=1e-10, nue_epsilon=1e-6, order=64):
    """Component-first native-measure totals in GeV^-2 per H1 target.

    Numerical errors and general derivatives are unassessed by this raw fixed
    rule. A sealed profile/refinement certificate is required for acceptance.
    Malformed shared or child inputs remain invalid even where a child vanishes.
    """
    if target != 1000010010 or probe != -12:
        raise ValueError('This enumerated recipe is only anti-nue on H1 ion 1000010010')
    if set(parameters) != {'ibd', 'nue'} or set(parameters['ibd']) != set(ibd.KEYS) or set(parameters['nue']) != {'WeinbergAngle'}:
        raise ValueError('Exactly six IBD and one NuElectron consumer coordinates are required')
    e = jnp.asarray(energy, dtype=jnp.float64)
    p, n = parameters['ibd'], parameters['nue']
    controls = jnp.asarray([p[k] for k in ibd.KEYS] + [n['WeinbergAngle']])
    if controls.ndim != 1:
        raise ValueError('Each XML coordinate must be a scalar')
    valid = (jnp.all(jnp.isfinite(controls)) & (p['QEL-Ma'] != 0) & (p['QEL-Mv'] != 0)
             & jnp.all(jnp.isfinite(jnp.asarray(constants))) & jnp.all(jnp.asarray(constants) > 0)
             & jnp.all(jnp.isfinite(jnp.asarray(phase_space))) & jnp.all(jnp.asarray(phase_space) > 0)
             & jnp.isfinite(ibd_epsilon) & (ibd_epsilon > 0)
             & jnp.isfinite(nue_epsilon) & (nue_epsilon >= 0))

    def one(en):
        first = ibd.strumia_vissani_integral(p, en, probe=-12, hit=2212,
                    constants=constants, phase_space=phase_space,
                    epsilon=ibd_epsilon, order=order)
        second = leptonic.nu_electron_native_total(n, en, probe=-12, electrons=1,
                    final_lepton_mass=phase_space.electron_mass,
                    electron_mass=constants.electron_mass, fermi_constant=constants.gf,
                    epsilon=nue_epsilon)
        raw = jnp.stack((first, second))
        value = jnp.maximum(raw, 0.)
        input_ok = valid & jnp.isfinite(en) & (en > 0)
        status = jnp.where(~input_ok, Status.INVALID_INPUT,
                 jnp.where(~jnp.isfinite(raw), Status.UNQUALIFIED,
                 jnp.where(value == 0, Status.PHYSICAL_ZERO, Status.OK)))
        accepted = status <= Status.PHYSICAL_ZERO
        gradient = jnp.where(accepted, Status.UNQUALIFIED, status)
        return Prediction(jnp.where(accepted, value, jnp.nan), status, gradient,
                          jnp.full_like(value, jnp.nan))

    rows = jax.vmap(one)(e.reshape(-1))
    return Prediction(*(jnp.moveaxis(x, -1, 0).reshape((2,) + e.shape) for x in rows))
