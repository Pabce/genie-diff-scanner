"""Enumerated GVLE Default H1 flavor recipes; rejected native roots stay unsupported."""
import jax
import jax.numpy as jnp
from ..core.contracts import Prediction, Status
from . import ibd, leptonic, tune_gvle

TUNE = tune_gvle.TUNE
PROBES = (12, -12, 14, -14, 16, -16)
SUPPORTED_TOTAL_PROBES = (12, -12, 14, 16)


def components(probe):
    if probe not in PROBES:
        raise ValueError('Expected a signed neutrino flavor')
    return tune_gvle.COMPONENTS if probe < 0 else (tune_gvle.COMPONENTS[1],)


def native_totals(parameters, energy, *, target=1000010010, probe=-12,
                  constants=ibd.Constants(), phase_space=ibd.PhaseSpace(),
                  ibd_epsilon=1e-10, nue_epsilon=1e-6, order=64):
    """GeV^-2 per H1, component-first; -14/-16 totals are unsupported.

    Only -12 consumes IBD coordinates. Other flavors accept exactly the active
    electron consumer. For -14/-16 the enumerated IBD root rejects its native
    process: its unknown value/derivative cannot become a supported zero.
    """
    components(probe)
    if target != 1000010010:
        raise ValueError('This enumerated recipe requires H1 ion 1000010010')
    if probe == -12:
        return tune_gvle.native_totals(parameters, energy, target=target, probe=probe,
            constants=constants, phase_space=phase_space, ibd_epsilon=ibd_epsilon,
            nue_epsilon=nue_epsilon, order=order)
    if set(parameters) != {'nue'} or set(parameters['nue']) != {'WeinbergAngle'}:
        raise ValueError('Exactly the active NuElectron consumer coordinate is required')
    angle = jnp.asarray(parameters['nue']['WeinbergAngle'], dtype=jnp.float64)
    if angle.ndim:
        raise ValueError('Each XML coordinate must be a scalar')
    e = jnp.asarray(energy, dtype=jnp.float64)
    valid = (jnp.isfinite(angle) & jnp.all(jnp.isfinite(jnp.asarray(constants)))
        & jnp.all(jnp.asarray(constants) > 0)
        & jnp.all(jnp.isfinite(jnp.asarray(phase_space)))
        & jnp.all(jnp.asarray(phase_space) > 0)
        & jnp.isfinite(nue_epsilon) & (nue_epsilon >= 0))
    def one(en):
        raw = leptonic.nu_electron_native_total(parameters['nue'], en, probe=probe,
            electrons=1, final_lepton_mass=phase_space.electron_mass,
            electron_mass=constants.electron_mass, fermi_constant=constants.gf,
            epsilon=nue_epsilon)
        value = jnp.maximum(raw, 0.)
        status = jnp.where(~(valid & jnp.isfinite(en) & (en > 0)), Status.INVALID_INPUT,
            jnp.where(~jnp.isfinite(raw), Status.UNQUALIFIED,
            jnp.where(value == 0, Status.PHYSICAL_ZERO, Status.OK)))
        values = jnp.where(status <= Status.PHYSICAL_ZERO, value, jnp.nan)[None]
        statuses = status[None]
        if probe < 0:
            values = jnp.concatenate((jnp.asarray([jnp.nan]), values))
            statuses = jnp.concatenate((jnp.asarray([Status.UNSUPPORTED]), statuses))
        gradients = jnp.where(statuses <= Status.PHYSICAL_ZERO, Status.UNQUALIFIED, statuses)
        return Prediction(values, statuses, gradients, jnp.full_like(values, jnp.nan))
    rows = jax.vmap(one)(e.reshape(-1))
    return Prediction(*(jnp.moveaxis(x, -1, 0).reshape((len(components(probe)),) + e.shape) for x in rows))
