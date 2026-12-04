"""Raw HEDIS LO finite W,Q² bins with live interpolation-cell panels.

This is a numerical density projection, not native HEDIS's cached total. The
declared initial profile requires the active bin to be wholly inside native
kinematic support; bins crossing any other phase-space boundary return NaN.
The XML W minimum and both table axes remain live. No global convergence or
derivative certificate, nuclear motion average, or NLO calculation is implied.
"""
import jax
import jax.numpy as jnp
import numpy as np
from . import hedis_lo as he, hedis_lo_xsec as xs
from .dis_integrals import _ordered_edges


def _rule(order):
    if type(order) is not int or order < 2:
        raise ValueError('Static Gauss order >=2 required')
    z, w = np.polynomial.legendre.leggauss(order)
    return jnp.asarray((z+1)/2), jnp.asarray(w/2)


def panel_edges(parameters, tables, mass, *, w_bounds, q2_bounds):
    """Outer W edges at all intersections of live x and Q² table cells."""
    low, high = jnp.asarray(w_bounds)
    qa, qb = jnp.asarray(q2_bounds)
    valid = (tables.defined & jnp.isfinite(mass) & (mass > 0)
             & jnp.all(jnp.isfinite(jnp.asarray(w_bounds))) & (low >= mass) & (high >= low)
             & jnp.all(jnp.isfinite(jnp.asarray(q2_bounds))) & (qa > 0) & (qb >= qa)
             & jnp.isfinite(parameters['Xsec-Wmin']))
    lower = jnp.minimum(high, jnp.maximum(low, parameters['Xsec-Wmin']))
    qcuts = jnp.concatenate((jnp.array([qa, qb]), jnp.clip(tables.q2, qa, qb)))
    crossings = jnp.sqrt(mass*mass+qcuts[:, None]*(1/tables.x[None, :]-1))
    edges = _ordered_edges(jnp.concatenate((jnp.array([lower, high]), jnp.clip(crossings.ravel(), lower, high))))
    return edges, valid


def panel_nodes(tables, mass, bounds, *, q2_bounds, order):
    """Return x,Q² nodes and dx dQ² weights in one smooth W panel."""
    z, weight = _rule(order)
    width = bounds[1]-bounds[0]
    w = bounds[0]+width*z
    qa, qb = jnp.asarray(q2_bounds)
    # Q²=x(W²-M²)/(1-x): crossing a physical-x interpolation knot.
    xcross = (w[:, None]**2-mass*mass)*tables.x[None, :]/(1-tables.x[None, :])
    cuts = jnp.concatenate((jnp.broadcast_to(jnp.array([qa, qb]), (order, 2)),
                            jnp.broadcast_to(tables.q2, (order, len(tables.q2))), xcross), axis=1)
    edges = jax.vmap(_ordered_edges)(jnp.clip(cuts, qa, qb))
    qwidth = edges[:, 1:]-edges[:, :-1]
    q = edges[:, :-1, None]+qwidth[..., None]*z
    ww = jnp.broadcast_to(w[:, None, None], q.shape)
    x = q/(q+ww*ww-mass*mass)
    jac = 2*ww*q/(q+ww*ww-mass*mass)**2
    weights = width*weight[:, None, None]*qwidth[..., None]*weight[None, None, :]*jac
    return x.ravel(), q.ravel(), weights.ravel()


def nodes(parameters, tables, mass, *, w_bounds, q2_bounds, order=4):
    """Dense fixed-shape geometry for oracle comparisons; filter zero weights there."""
    edges, valid = panel_edges(parameters, tables, mass, w_bounds=w_bounds, q2_bounds=q2_bounds)
    fn = lambda bounds: panel_nodes(tables, mass, bounds, q2_bounds=q2_bounds, order=order)
    x, q, weights = jax.vmap(fn)(jnp.stack((edges[:-1], edges[1:]), axis=1))
    return x.ravel(), q.ravel(), weights.ravel(), valid


def rectangle_supported(parameters, channel, energy, mass, lepton_mass, *, w_bounds,
                        q2_bounds, phase_space=xs.phase.Constants()):
    """Certify whole nonempty rectangle support for the native weak kinematics.

    For physical E,M>0 and W <= sqrt(s)-ml, b=s+ml²-W² is positive.
    b-sqrt(b²-4sml²) increases with W; b+sqrt(...) decreases. Thus Q²lo
    is largest and Q²hi smallest at the upper W edge. The lower W threshold
    and global energy threshold must also hold. An empty active bin is separate.
    """
    low, high = jnp.asarray(w_bounds)
    qa, qb = jnp.asarray(q2_bounds)
    low = jnp.maximum(low, parameters['Xsec-Wmin'])
    current = xs.Current.CC if channel.current == 'CC' else xs.Current.NC
    wlo, whi, qlo, qhi, above = xs.phase.dis_limits(energy, mass, lepton_mass, high,
                                                  current=current, constants=phase_space)
    empty = (high <= low) | (qb <= qa)
    contained = (above & (wlo >= 0) & (whi >= wlo) & (low >= wlo) & (high <= whi)
                 & (qlo >= 0) & (qhi >= qlo) & (qa >= qlo) & (qb <= qhi))
    return empty | contained


def integral(parameters, pdf, channel, energy, *, w_bounds, q2_bounds, order=4,
             nx=16, nq2=16, threshold=0, serialization='continuous',
             constants=he.Constants(), **options):
    """GeV^-2 finite-bin channel rate; all active nodes must have native support."""
    if set(parameters) != set(xs.KEYS):
        raise ValueError('Complete HEDIS XML closure required')
    xs._check_target(options['target'])
    table = he.structure_tables({k: parameters[k] for k in he.KEYS}, pdf, (channel,), nx=nx, nq2=nq2,
                                threshold=threshold, serialization=serialization, constants=constants)
    mass = constants.proton_mass if channel.hit == 2212 else constants.neutron_mass
    edges, valid = panel_edges(parameters, table, mass, w_bounds=w_bounds, q2_bounds=q2_bounds)
    phase_space = options.get('phase_space', xs.phase.Constants())
    lepton_mass = options['lepton_mass']
    fermi_constant = options.get('fermi_constant', xs.FERMI_CONSTANT)
    valid = (valid & jnp.isfinite(lepton_mass) & (lepton_mass >= 0)
             & jnp.isfinite(fermi_constant) & (fermi_constant > 0)
             & jnp.all(jnp.isfinite(jnp.asarray(tuple(phase_space))))
             & ((parameters['Rho'] != 1) if channel.current == 'NC' else True))
    valid &= rectangle_supported(parameters, channel, energy, mass, lepton_mass,
                                  w_bounds=w_bounds, q2_bounds=q2_bounds, phase_space=phase_space)
    def compute(bounds):
        x, q, weight = panel_nodes(table, mass, bounds, q2_bounds=q2_bounds, order=order)
        active = weight > 0
        supported = xs._supported(parameters, channel, energy, x, q, options['lepton_mass'], constants, phase_space)
        values = xs.from_tables(parameters, table, channel, energy, x, q, constants=constants, **options)
        answer = jnp.sum(jnp.where(active, weight*values, 0.))
        return jnp.where(jnp.all(~active | (supported & jnp.isfinite(values))), answer, jnp.nan)
    def one(bounds):
        return jax.lax.cond(bounds[1] > bounds[0], jax.checkpoint(compute), lambda _: jnp.asarray(0.), bounds)
    values = jax.lax.map(one, jnp.stack((edges[:-1], edges[1:]), axis=1))
    return jnp.where(valid & jnp.isfinite(energy) & (energy > 0), jnp.sum(values), jnp.nan)
