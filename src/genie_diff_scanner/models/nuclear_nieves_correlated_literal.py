"""Exact accepted native uniform bins, with live response-face subdivisions.

The complete accepted mass survives each separate response-face subdivision.
"""
import jax
import jax.numpy as jnp
from . import nuclear_general as nuclear,nuclear_measure as measure
from ..numerics.moving_boundary import gauss_legendre


def state_rule(child,radius,*,initial_mass,hbarc,order,contacts=()):
    if child.selection.algorithm.name!='genie::LocalFGM' or not child.flags['momentum_dependent'] or not child.flags['force_positive']:
        raise ValueError('Expected deterministic correlated ForcePositive LocalFGM')
    p=child.parameters
    kf=nuclear.local_fermi_momentum(radius,child.target,hbarc=hbarc)
    source=nuclear.local_histogram(p.momentum,kf,child.spec)
    empty=nuclear.local_empty_histogram(p.momentum,kf,child.spec)
    numeric=(jnp.isfinite(radius)&(radius>=0)&jnp.isfinite(initial_mass)&(initial_mass>0)&jnp.isfinite(hbarc)&(hbarc>0)&jnp.isfinite(p.removal)&nuclear.local_sampler_configuration_valid(p.momentum.src_fraction,p.src_removal_sigma))
    contacts=jnp.asarray(contacts)
    size=child.spec.nbins*(1+contacts.size)*order
    def continuous():
        lo,hi,mass,acceptance=nuclear.positive_removal_histogram(source,kf,initial_mass,p.removal,momentum_dependent=True)
        edges=jnp.sort(jnp.concatenate((lo[:,None],jnp.clip(contacts[None,:],lo[:,None],hi[:,None]),hi[:,None]),axis=1),axis=1)
        width=hi-lo
        divided=edges[:,1:]-edges[:,:-1]
        gauss=gauss_legendre(order)
        nodes=edges[:,:-1,None]+divided[:,:,None]*gauss.nodes
        density=mass/jnp.where(width>0,width,1.)
        weights=density[:,None,None]*divided[:,:,None]*gauss.weights
        nodes=nodes.ravel();weights=weights.ravel()
        removal=nuclear.local_removal_energy(nodes,kf,initial_mass,p.removal,momentum_dependent=True)
        valid=numeric&source.valid&(acceptance>0)&jnp.isfinite(acceptance)&(jnp.abs(jnp.sum(weights)-1)<5e-14)&jnp.all(weights>=0)
        return measure.StateRule(nodes,removal,weights,acceptance,valid)
    def atom():
        return measure.local_empty_rule(p.removal,kf,initial_mass,momentum_dependent=True,force_positive=True,size=size,valid=numeric)
    return jax.lax.cond(empty,atom,continuous)


def refined_vertex(child, controls, config, mass, *, ordinary_order, central_order, panel_indices):
    """Replace chosen finite radial panels by a higher rule before normalization."""
    from . import nuclear_nieves_local_shape as shape
    from . import nuclear_radial as radial
    from . import nuclear_vertex_policy as vertex_policy

    target = child.target
    hbarc = controls.coulomb_parameters.hbarc
    settings = radial.RadialSpec(child.spec, config.vertex_method, True, True)
    parameters = radial.RadialParameters(controls.vertex_r0, child.parameters.removal)
    source_edges = radial.radial_partition(child.parameters.momentum, parameters, target, mass,
        settings, hbarc=hbarc, split_removal_zero=child.flags['use_mb'])
    # The untriggered clipped-rule layout includes ten zeros from the two
    # plateau placeholders and the inactive density-tail subdivisions.
    edges = jnp.sort(jnp.concatenate((source_edges, jnp.zeros(10))))
    indices = jnp.asarray(panel_indices, dtype=jnp.int32)
    lo, hi = edges[indices], edges[indices+1]
    extra = gauss_legendre(ordinary_order+1)
    radius = lo[:, None] + (hi-lo)[:, None]*extra.nodes
    weights = (hi-lo)[:, None]*extra.weights*radius**2*nuclear.density(radius, target)
    baseline = shape.refined_vertex_rule(child, controls, config, mass,
        regular_order=ordinary_order, first_order=central_order)
    # The multi-point base enters through measure.vertex_rule, which
    # inserts a second zero boundary and endpoint. That extra leading
    # zero shifts every positive ordinary shell by one slot.
    base_indices = indices + int(ordinary_order>1)
    drop = central_order + base_indices[:, None]*ordinary_order + jnp.arange(ordinary_order)
    original = (baseline.weights*baseline.normalization).at[drop.ravel()].set(0.)
    before_first = jnp.min(jnp.where(edges>0., edges, jnp.inf))
    envelopes = vertex_policy.realistic_envelope(controls.vertex_r0, target)
    original_nodes = baseline.radius[drop]
    same_panels = jnp.all((original_nodes>lo[:,None]) & (original_nodes<hi[:,None]))
    regular = baseline.valid & ~envelopes.clipped & same_panels & jnp.all((hi>lo)&(lo>=before_first))
    raw = jnp.concatenate((original, weights.ravel()))
    mass_sum = jnp.sum(raw)
    valid = regular & jnp.isfinite(mass_sum) & (mass_sum>0.)
    return measure.VertexRule(jnp.concatenate((baseline.radius, radius.ravel())),
        jnp.where(valid, raw/mass_sum, jnp.nan), mass_sum, valid, baseline.derivative_boundary)
