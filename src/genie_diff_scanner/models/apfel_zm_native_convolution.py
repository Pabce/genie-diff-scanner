"""Unqualified unrounded RSL coefficients using native unsplit DGAUSS policy.

This compatibility path intentionally differs from the cell-split converged
profile. It retains the APFEL NLO tolerance1e-5 and reports bounded controller
status. No coefficient storage, derivative or structure-function claim is made.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.numerics.apfel_dgauss import integrate
from .apfel_grid import weight
from .apfel_zm_coefficients import coefficients, Constants


class Row(NamedTuple):
    value: object
    accepted: object
    iterations: object
    panels: object
    failure: object
    gradient_defined: object


def first_row(grid, step, degree, *, tolerance=1e-5, max_iterations=4096,
              constants=Constants()):
    if degree not in (3,5):
        raise ValueError('HEDIS internal degree3/5 required')
    n = len(grid)-degree-1
    if n < 1:
        raise ValueError('Physical and extended knots required')
    valid = (jnp.all(jnp.isfinite(grid)) & jnp.all(grid>0)
             & jnp.all(jnp.diff(grid)>0) & (grid[n]==1.)
             & jnp.isfinite(step) & (step>0))

    def entry(alpha):
        x = grid[0]
        lower = jnp.maximum(x,x/grid[alpha+1])
        upper = jnp.minimum(1.,x/grid[jnp.maximum(alpha-degree,0)])
        local_weight = jnp.asarray(alpha==0,dtype=grid.dtype)

        def part(index):
            def integrand(y):
                regular = weight(grid,step,degree,alpha,x/y)
                singular = regular-local_weight
                c = coefficients(y,constants=constants)
                return jnp.stack((c[0]*regular+c[1]*singular,c[3]*regular,
                                  c[4]*regular,c[5]*regular,
                                  c[6]*regular+c[7]*singular))[index]
            return integrate(integrand,lower,upper,tolerance=tolerance,
                             max_iterations=max_iterations)
        result = jax.vmap(part)(jnp.arange(5))
        local = coefficients(lower,constants=constants)
        values = result.value+local_weight*jnp.array((local[2],0.,0.,0.,local[8]))
        return Row(jnp.where(valid,values,jnp.nan),valid&result.accepted,
                   result.iterations,result.panels,jnp.where(valid,result.failure,1),
                   jnp.asarray(False))
    return jax.vmap(entry)(jnp.arange(n))
