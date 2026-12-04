"""Unqualified continuous pre-storage massless NLO coefficient convolutions.

This evaluates the APFEL3.1.1 mathematical R/S/L construction before its real
(single-precision) table assignments. It is not the literal rounded SC/Op map,
not an evolved structure function and not an NLO cross section. All grid knots,
cell boundaries and coefficient evaluations remain live. Numerical refinement
and native-reference qualification are pending; no convergence bound is supplied.
"""
import jax
import jax.numpy as jnp
import numpy as np
from .apfel_grid import weight
from .apfel_zm_coefficients import coefficients, Constants

KEYS = ('C2ns', 'C2g', 'CLns', 'CLg', 'C3ns')


def _entry(grid, step, degree, alpha, z, weights, constants):
    x = grid[0]
    lower = jnp.maximum(x, x/grid[alpha+1])
    bound = jnp.maximum(alpha-degree, 0)
    upper = jnp.minimum(1., x/grid[bound])
    # Reversed interpolation knots are ascending y=x0/z boundaries. Duplicate
    # endpoints share exactly the same expression/tangent; zero panels vanish.
    indices = jnp.maximum(alpha+1-jnp.arange(degree+2), 0)
    edges = jnp.clip(x/grid[indices], lower, upper)
    widths = edges[1:]-edges[:-1]
    # A cubic endpoint map makes the logarithmic y=1 endpoint integrable with
    # a fixed interior Gauss rule; the upper endpoint is never sampled.
    y = edges[1:, None]-widths[:, None]*z[None, :]**3
    jacobian = 3*widths[:, None]*z[None, :]**2*weights[None, :]
    active = widths[:, None] > 0
    safe_y = jnp.where(active, y, .5)
    regular_weight = weight(grid, step, degree, alpha, x/safe_y)
    local_weight = jnp.asarray(alpha == 0, dtype=grid.dtype)
    singular_weight = regular_weight-local_weight
    c = coefficients(safe_y, constants=constants)
    values = jnp.stack((c[...,0]*regular_weight+c[...,1]*singular_weight,
                        c[...,3]*regular_weight, c[...,4]*regular_weight,
                        c[...,5]*regular_weight,
                        c[...,6]*regular_weight+c[...,7]*singular_weight), axis=-1)
    integral = jnp.sum(jnp.where(active[..., None], values*jacobian[..., None], 0.), axis=(0,1))
    local = coefficients(lower, constants=constants)
    return integral+local_weight*jnp.array([local[2], 0., 0., 0., local[8]])


def first_row(grid, step, degree: int, *, order=48, constants=Constants()):
    """Five unrounded coefficient entries per native first-row alpha<n.

    Columns are C2ns,C2g,CLns,CLg,C3ns in the alpha_s/(4pi) convention;
    singlet-zero and ns-plus/minus duplication are deliberately not expanded.
    Only the HEDIS internal grid degrees3/5 are supported. This raw numerical
    kernel has no derivative or accuracy qualification yet.
    """
    if degree not in (3,5) or type(order) is not int or not 2 <= order <= 128:
        raise ValueError('HEDIS degree3/5 and static order2..128 required')
    grid = jnp.asarray(grid)
    n = len(grid)-degree-1
    if n < 1:
        raise ValueError('Grid must include physical and extended knots')
    z, w = np.polynomial.legendre.leggauss(order)
    z, w = jnp.asarray((z+1)/2), jnp.asarray(w/2)
    fn = lambda alpha:_entry(grid,step,degree,alpha,z,w,constants)
    values = jax.vmap(fn)(jnp.arange(n))
    valid = (jnp.all(jnp.isfinite(grid)) & jnp.all(grid > 0)
             & jnp.all(jnp.diff(grid) > 0) & (grid[n] == 1.)
             & jnp.isfinite(step) & (step > 0))
    return jnp.where(valid,values,jnp.nan)
