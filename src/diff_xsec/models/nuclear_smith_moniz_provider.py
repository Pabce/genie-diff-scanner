"""Portable SmithMonizUtils configuration and a typed owning total."""
from typing import NamedTuple

import jax.numpy as jnp

from ..core.contracts import Prediction, Status
from . import nuclear_smith_moniz_projection as projection
from . import nuclear_smith_moniz as sm
from . import nuclear_smith_moniz_light as light
from . import nuclear_smith_moniz_total as heavy


class MediumSelection(NamedTuple):
    medium: sm.Medium
    residual_mass: object
    fermi_table_key: int | None
    removal_key: str


def resolve_medium(spec, *, initial_mass, final_mass, target_mass, lepton_mass,
                   residual_mass, table=None, removal_registry,
                   use_parametrization=False):
    """Resolve the active utility route while retaining selected XML values.

    Masses come from the target, recoil and residual PDG entries. The selected
    kF cell and first removal override by charge remain live JAX inputs.
    A<6 uses the native table route even with parametrization enabled.
    """
    if not isinstance(spec, sm.Spec):
        raise TypeError('Resolve an A>=4 Smith–Moniz Spec')
    if not isinstance(use_parametrization, bool):
        raise TypeError('RFG-UseParametrization is a static selector')
    if residual_mass is None:
        raise ValueError('Missing native residual isotope mass asset')
    selected = projection.resolve_utility(removal_registry, table, spec.target,
        use_parametrization=use_parametrization)
    cell = selected.fermi_source if isinstance(selected.fermi_source,int) else None
    return MediumSelection(sm.Medium(initial_mass, final_mass, target_mass,
        lepton_mass, selected.fermi_momentum, selected.binding_energy),
        residual_mass, cell, selected.removal_source)


def q2_nu_from_lepton(energy, lepton_mass, lepton_energy, cosine):
    """Lab E' and cos(theta) to native (Q²,nu), with its absolute Jacobian."""
    good = (jnp.isfinite(lepton_energy) & (lepton_energy >= lepton_mass)
            & jnp.isfinite(cosine) & (jnp.abs(cosine) <= 1))
    pl2 = lepton_energy**2 - lepton_mass**2
    momentum = jnp.where(pl2 > 0, jnp.sqrt(jnp.where(pl2 > 0, pl2, 1.)), 0.)
    jacobian = 2*energy*momentum
    q2 = 2*energy*lepton_energy - jacobian*cosine - lepton_mass**2
    return q2, energy-lepton_energy, jacobian, good


def lepton_differential(parameters, spec, selected, energy, lepton_energy, cosine, **options):
    """Raw per-unit-cosine laboratory density for the heavy native branch."""
    medium = selected.medium
    q2, nu, jacobian, good = q2_nu_from_lepton(energy, medium.lepton_mass, lepton_energy, cosine)
    physical = good & (q2 > 0) & (nu >= 0) & (jacobian > 0)
    sample = projection.density(parameters, medium, spec, energy,
        jnp.where(physical, q2, .3), jnp.where(physical, nu, .15), **options)
    invalid = (~jnp.isfinite(lepton_energy)|(lepton_energy<0.)|
               ~jnp.isfinite(cosine)|(jnp.abs(cosine)>1.))
    invalid |= sample.value_status[0] == Status.INVALID_INPUT
    values = jnp.where(physical, sample.values[0]*jacobian, 0.)
    status = jnp.where(invalid, Status.INVALID_INPUT,
                       jnp.where(physical, sample.value_status[0], Status.PHYSICAL_ZERO))
    gradient = jnp.where(invalid, Status.INVALID_INPUT,
                         jnp.where(physical, sample.gradient_status[0], Status.UNQUALIFIED))
    return Prediction(jnp.expand_dims(jnp.where(invalid, jnp.nan, values), 0),
                      jnp.expand_dims(status, 0), jnp.expand_dims(gradient, 0), sample.errors)


def checked_integral(parameters, spec, energy, *, selected=None, **options):
    """Dispatch the native A<4 Q² or A>=4 Q²/nu owning integral equation."""
    if isinstance(spec, light.Spec):
        if selected is not None:
            raise ValueError('The native light owning integral uses hit-rest kinematics')
        return light.checked_integral(parameters, spec, energy, **options)
    if not isinstance(spec, sm.Spec) or not isinstance(selected, MediumSelection):
        raise TypeError('Heavy Smith–Moniz integral requires resolved utility state')
    return heavy.checked_integral(parameters, selected.medium, spec, energy,
                                  selected.residual_mass, **options)
