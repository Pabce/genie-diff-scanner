"""Initial-direction panels for a vertex-averaged local Pauli condition."""
from dataclasses import replace
import jax.numpy as jnp
from . import nuclear_qel_local as local
from ..numerics.moving_boundary import gauss_legendre


def rule(initial,momentum,spec,energy,measure,*,order=8,**geometry):
    """Integrate the original dc/2 law over the union of physical joins.

    A CDF corner at a given recoil momentum has the same kinematic entry,
    exit and Q2-cut intersections as a Pauli ceiling at that momentum. Those
    extra boundaries split the direction integral; they do not veto states.
    The actual CDF remains inside the outgoing angular response.
    """
    base=local.orientation_rule_for_state(initial,momentum,spec,energy,
        order=order,**geometry)
    edges=[base.edges];valid=base.valid;degenerate=base.degenerate
    for recoil in measure.recoil_boundaries():
        extra=local.orientation_rule_for_state(initial._replace(pauli_kf=recoil),
            momentum,replace(spec,do_pauli=True),energy,order=2,**geometry)
        edges.append(extra.edges);valid &= extra.valid;degenerate |= extra.degenerate
    edges=jnp.sort(jnp.concatenate(edges));left=edges[:-1,None];width=jnp.diff(edges)[:,None]
    quadrature=gauss_legendre(order);u=quadrature.nodes
    # The cubic map has an exactly integrated Jacobian already at order two.
    # No observed cross-section or accepted fraction rescales these weights.
    t=u*u*(3-2*u);jacobian=6*u*(1-u)
    cosine=jnp.where(width>0,left+width*t,0.)
    weights=width/2*quadrature.weights*jacobian
    return base._replace(cosine=jnp.where(valid,cosine.ravel(),jnp.nan),
        weights=jnp.where(valid,weights.ravel(),jnp.nan),valid=valid,
        degenerate=degenerate,edges=jnp.where(valid,edges,jnp.nan))
