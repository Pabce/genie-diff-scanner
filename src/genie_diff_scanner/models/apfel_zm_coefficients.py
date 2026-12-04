"""Massless NLO DIS coefficient functions for the APFEL3.1.1 profile.

Mathematical expressions are the regular, singular and local distribution
pieces in APFEL's ZeroMassCoefficientFunctions.f, expanding in alpha_s/(4pi).
These are not cross-section densities and must be combined with the matching
plus-distribution convolution. No NLO observable qualification is implied.
The pinned source's rounded zeta2 literal is preserved as a numerical input.
"""
from typing import NamedTuple
import jax.numpy as jnp


class Constants(NamedTuple):
    cf: float = 4./3.
    tr: float = .5
    zeta2: float = 1.644934067


KEYS = ('C2NS1A', 'C2NS1B', 'C2NS1C', 'C2G1A', 'CLNS1A', 'CLG1A',
        'C3NS1A', 'C3NS1B', 'C3NS1C')


def coefficients(x, *, constants=Constants()):
    """All nine coefficients on strict 0<x<1; nonfinite/outside is NaN."""
    x = jnp.asarray(x)
    valid = (jnp.isfinite(x) & (x > 0) & (x < 1)
             & jnp.all(jnp.isfinite(jnp.asarray(constants))))
    z = jnp.where(valid, x, .5)
    cf, tr, zeta2 = constants
    lx, l1 = jnp.log(z), jnp.log(1-z)
    common = -(1+z)*l1-(1+z*z)*lx/(1-z)
    c2a = 2*cf*(common+3+2*z)
    singular = 2*cf*(2*l1-1.5)/(1-z)
    local = 2*cf*(l1*l1-1.5*l1-(2*zeta2+4.5))
    c2g = 4*tr*(((1-z)**2+z*z)*jnp.log((1-z)/z)-8*z*z+8*z-1)
    cla, clg = 4*cf*z, 16*tr*z*(1-z)
    c3a = 2*cf*(common+2+z)
    values = jnp.stack((c2a, singular, local, c2g, cla, clg, c3a, singular, local), axis=-1)
    return jnp.where(valid[..., None], values, jnp.nan)
