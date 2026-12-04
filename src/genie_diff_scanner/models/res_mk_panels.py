"""MK panels with derivative-safe artificial resolution knots.

Fixed resonance knots improve numerical resolution, but carry no model
boundary. At coincidence with a live boundary they must be redundant, rather
than creating a zero-width panel with independently moving endpoints. This
does not define derivatives at coincident physical discontinuities.
"""
import jax.numpy as jnp


def continuous_panels(lower,upper,moving,fixed):
    """Sorted panels, continuous across artificial knots, with live boundaries.

    Absent cuts are placed at the lower endpoint with that endpoint's tangent.
    Strict interior selection avoids the half-tangent of clip at equality.
    A fixed artificial cut equal to a moving cut is removed exactly; no
    neighborhood is smoothed and no physical boundary is detached. Integrands
    may jump across retained moving physical cuts; continuity is required only
    across removable artificial fixed knots.
    """
    moving=jnp.atleast_1d(moving);fixed=jnp.atleast_1d(fixed)
    live_moving=jnp.where((moving>lower)&(moving<upper),moving,lower)
    keep_fixed=(fixed>lower)&(fixed<upper)&~jnp.any(fixed[:,None]==moving[None,:],axis=1)
    live_fixed=jnp.where(keep_fixed,fixed,lower)
    return jnp.sort(jnp.concatenate((jnp.array([lower,upper]),live_moving,live_fixed)))
