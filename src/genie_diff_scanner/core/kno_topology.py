"""Local derivative topology for native KNO restart and interpolation."""
import jax
import jax.numpy as jnp

from ..models import agky_kno


def cache_boundary(cache, top, had, w, *, probe, hit, current, moves_nodes, moves_child_cut,
                   moves_histogram, moves_m2, moves_m3):
    """Identify selected controls that touch native cache branch boundaries.

    Fixed structural-zero histogram samples can remain zero when only shape
    controls act on disabled multiplicity bins. A zero at a live restart test,
    a moving sample on a native cutoff, and a moving knot query use explicit
    derivative-boundary status. The raw cache itself supplies finite/cap checks.
    """
    c = agky_kno.Constants()
    low = c.neutron_mass+c.pion_mass+.001
    high = top['Wcut']+.1
    base = low+jnp.arange(300)*(high-low)/299
    active = jnp.arange(cache.spline.x.size) < cache.count
    knots = jnp.where(active, cache.spline.x, low)
    has_threshold = (c.proton_mass+c.neutron_mass)/2+c.pion_mass
    limits = jnp.concatenate((jnp.array([has_threshold]), c.neutron_mass+jnp.arange(1, 18)*c.pion_mass))

    def equals(a, b):
        return jnp.abs(a-b) <= 8*jnp.finfo(jnp.float64).eps*jnp.maximum(1., jnp.abs(b))

    def moving_sample(samples, live):
        threshold_tie = moves_nodes & jnp.any(equals(samples[:, None], limits), axis=1)
        weight_tie = (moves_child_cut or moves_nodes) & equals(samples, had['Wcut'])
        return jnp.any(live & (threshold_tie | weight_tie))

    boundary = moving_sample(base, jnp.ones(base.shape, dtype=bool)) | moving_sample(knots, active)
    if moves_nodes:
        boundary |= jnp.any(active & equals(w[..., None], knots), axis=-1)
    if moves_histogram or moves_nodes or moves_child_cut:
        def reduction(q):
            histogram = agky_kno.multiplicity_histogram(had, q, probe_pdg=probe, hit_pdg=hit, current=current)
            return jnp.where(histogram.has_histogram, jnp.sum(histogram.values), 1.)
        original = jax.vmap(reduction)(base)
        species = agky_kno.species(probe, hit, current)
        prefix = f'DIS-HMultWgt-{species}-{current.value}-'
        m2_zero = (had[prefix+'m2'] == 0) & (not moves_m2)
        m3_zero = (had[prefix+'m3'] == 0) & (not moves_m3)
        nmax = jnp.floor(1+(base-c.neutron_mass)/c.pion_mass)
        structurally_zero = (base < had['Wcut']) & m2_zero & ((nmax == 2) | ((nmax == 3) & m3_zero))
        boundary |= jnp.any((original == 0) & ~structurally_zero)
        spline_zero = .001*jnp.finfo(jnp.float64).eps
        boundary |= jnp.any(active & (jnp.abs(cache.spline.y) == spline_zero))
    return boundary
