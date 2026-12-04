"""Lab-transfer phase space after integrating one isotropic hit direction."""
from typing import NamedTuple

import jax.numpy as jnp

from .free_weak_com import _positive_sqrt
from .nuclear_qel_angular_integral import _polynomial_roots


class TransferRange(NamedTuple):
    lower: object
    upper: object
    lepton_momentum: object
    recoil_momentum: object


def transfer_range(lepton_energy, energy, system_energy, momentum, lepton_mass, recoil_mass):
    """Intersect the beam-lepton and hit-recoil triangles at fixed lab energy."""
    pl = _positive_sqrt((lepton_energy-lepton_mass)*(lepton_energy+lepton_mass))
    er = system_energy-lepton_energy
    pr = _positive_sqrt((er-recoil_mass)*(er+recoil_mass))
    return TransferRange(jnp.maximum(jnp.abs(energy-pl),jnp.abs(momentum-pr)),
                         jnp.minimum(energy+pl,momentum+pr),pl,pr)


def _squared_linear_roots(slope, intercept, center, subtract, multiplier):
    """Roots of (slope*x+intercept)^2=multiplier*((x-center)^2-subtract)."""
    return _polynomial_roots(jnp.array((
        slope*slope-multiplier,
        2*(slope*intercept+multiplier*center),
        intercept*intercept-multiplier*(center*center-subtract),
    )))


def lepton_energy_edges(energy, system_energy, momentum, lepton_mass, recoil_mass,
                        *, transfer_floors=()):
    """Collect triangle and sqrt((El-center)^2+offset) contact candidates.

    Squaring introduces harmless split candidates. The consuming integrand
    still intersects the physical intervals and applies all live vetoes.
    """
    e,c,p,ml,mr = energy,system_energy,momentum,lepton_mass,recoil_mass
    roots = [c-jnp.hypot(mr,p), jnp.hypot(ml,e)]
    for a in (e-p,e+p):
        roots.extend(_squared_linear_roots(-2*c,c*c-mr*mr+ml*ml-a*a,0.,ml*ml,4*a*a))
    for center, floor in transfer_floors:
        roots.extend(_squared_linear_roots(
            -2*(c-center),c*c-mr*mr-center*center-floor-p*p,center,-floor,4*p*p))
        roots.extend(_squared_linear_roots(
            2*center,e*e-ml*ml-center*center-floor,0.,ml*ml,4*e*e))
    return jnp.stack(roots)


class TransferVectors(NamedTuple):
    probe: object
    lepton: object
    initial_on_shell: object


def vectors(energy, lepton_energy, transfer, momentum, on_shell_energy,
            lepton_mass, recoil_momentum, azimuth):
    """Energy-first vectors in the transfer frame, with the beam in xz."""
    d = transfer
    beam_z = (d*d+(energy-lepton_energy)*(energy+lepton_energy)+lepton_mass**2)/(2*d)
    beam_x = _positive_sqrt((energy-beam_z)*(energy+beam_z))
    probe = jnp.array((energy,beam_x,0.,beam_z))
    lepton = jnp.array((lepton_energy,beam_x,0.,beam_z-d))
    hit_z = ((recoil_momentum-momentum)*(recoil_momentum+momentum)-d*d)/(2*d)
    hit_transverse = _positive_sqrt((momentum-hit_z)*(momentum+hit_z))
    hit = jnp.array((on_shell_energy,hit_transverse*jnp.cos(azimuth),
                     hit_transverse*jnp.sin(azimuth),hit_z))
    return TransferVectors(probe,lepton,hit)


def phase_weight(momentum, energy):
    """Weight of dEl dd with a normalized remaining azimuthal average.

    Integrating the energy delta over the hit direction gives Er/(p*d);
    the outgoing lab-cosine Jacobian cancels d and the lepton momentum.
    The common azimuth and original isotropic probability leave pi/(p*E).
    This chart requires strictly positive momentum and beam energy.
    """
    return jnp.pi/(momentum*energy)
