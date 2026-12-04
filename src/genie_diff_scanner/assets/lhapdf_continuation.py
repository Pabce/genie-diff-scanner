"""Optional LHAPDF 6.5.4 continuation, separate from strict in-grid readers.

Implements the mathematical branch rules of LHAPDF's
ContinuationExtrapolator (LHAPDF Collaboration, MSTW/G. Watt continuation).
Raw interpolation precedes the public PDF positivity policy. Tables, their
axes and interpolation coefficients stay live. This is not PDF evolution.
"""
import jax.numpy as jnp
from . import lhagrid, lhagrid_multi


def _extend(coordinate, low, high, left, right):
    fraction = (jnp.log(coordinate)-jnp.log(low))/(jnp.log(high)-jnp.log(low))
    positive = (left > 1e-3) & (right > 1e-3)
    safe_left = jnp.where(positive, left, 1.)
    safe_right = jnp.where(positive, right, 1.)
    logarithmic = jnp.exp(jnp.log(safe_left)+fraction[..., None]*jnp.log(safe_right/safe_left))
    linear = left+fraction[..., None]*(right-left)
    return jnp.where(positive, logarithmic, linear)


def evaluate_raw(grid, x, q2):
    """Unclamped stored flavours for finite 0<x<=x_max, Q²>=0; invalid -> NaN.

    Native branch switches can be nondifferentiable. At Q²=0 the low-Q²
    expression uses its continuous value and finite first derivative.
    """
    multi = isinstance(grid, lhagrid_multi.Grid)
    blocks = grid.blocks if multi else (grid,)
    first, last = blocks[0], blocks[-1]
    raw_blocks = tuple(block._replace(force_positive=jnp.asarray(0)) for block in blocks)
    raw_grid = lhagrid_multi.Grid(raw_blocks) if multi else raw_blocks[0]
    interpolate = lhagrid_multi.evaluate if multi else lhagrid.evaluate
    raw = lambda a,b: interpolate(raw_grid, a, b)
    xmin, xnext, xmax = first.x[0], first.x[1], first.x[-1]
    qmin, qprevious, qmax = first.q2[0], last.q2[-2], last.q2[-1]
    x,q2 = jnp.broadcast_arrays(jnp.asarray(x), jnp.asarray(q2))
    valid = jnp.isfinite(x)&jnp.isfinite(q2)&(x>0)&(x<=xmax)&(q2>=0)&(1.01*qmin<=qmax)
    sx = jnp.where(jnp.isfinite(x)&(x>0), x, xmin)
    sq = jnp.where(jnp.isfinite(q2)&(q2>=0), q2, qmin)
    ix,iq = jnp.clip(sx,xmin,xmax), jnp.clip(sq,qmin,qmax)
    # Keep inactive candidates in their own domains; avoid irrelevant overflow
    # contaminating reverse mode. Every selected branch uses the original input.
    ex,eq = jnp.minimum(sx,xmin), jnp.maximum(sq,qmax)
    low_x = _extend(ex,xmin,xnext,raw(xmin,iq),raw(xnext,iq))
    high_q = _extend(eq,qmax,qprevious,raw(ix,qmax),raw(ix,qprevious))
    high_at_min = _extend(eq,qmax,qprevious,raw(xmin,qmax),raw(xmin,qprevious))
    high_at_next = _extend(eq,qmax,qprevious,raw(xnext,qmax),raw(xnext,qprevious))
    both_high = _extend(ex,xmin,xnext,high_at_min,high_at_next)
    base = jnp.where((sx<xmin)[...,None],
                    _extend(ex,xmin,xnext,raw(xmin,qmin),raw(xnext,qmin)),raw(ix,qmin))
    above = jnp.where((sx<xmin)[...,None],
                     _extend(ex,xmin,xnext,raw(xmin,1.01*qmin),raw(xnext,1.01*qmin)),raw(ix,1.01*qmin))
    sizeable = jnp.abs(base)>=1e-5
    anomalous = jnp.where(sizeable,jnp.maximum(-2.5,(above-base)/jnp.where(sizeable,base,1.)/.01),1.)
    ratio = jnp.minimum(sq,qmin)/qmin
    rlogr = ratio*jnp.log(jnp.where(ratio>0,ratio,1.))
    low_q = base*ratio[...,None]*jnp.exp((anomalous-1)*rlogr[...,None])
    value = jnp.where((sx<xmin)[...,None],low_x,raw(ix,iq))
    value = jnp.where((sq>qmax)[...,None],jnp.where((sx<xmin)[...,None],both_high,high_q),value)
    value = jnp.where((sq<qmin)[...,None],low_q,value)
    return jnp.where(valid[...,None],value,jnp.nan)


def evaluate(grid, x, q2):
    """All stored flavours with the public scalar ForcePositive policy."""
    first = grid.blocks[0] if isinstance(grid,lhagrid_multi.Grid) else grid
    value = evaluate_raw(grid,x,q2)
    value = jnp.where(first.force_positive==1,jnp.maximum(value,0.),value)
    return jnp.where(first.force_positive==2,jnp.maximum(value,1e-10),value)


def all_pdfs(grid, x, q2):
    """GENIE/LHAPDF vector route in native -6..6 order, index6 is gluon.

    The native vector overload bypasses ForcePositive. Missing stored flavours
    are physical zeros; invalid input coordinates remain invalid for the vector.
    """
    first = grid.blocks[0] if isinstance(grid,lhagrid_multi.Grid) else grid
    value = evaluate_raw(grid,x,q2)
    pids = jnp.arange(-6,7)
    pids = jnp.where(pids==0,21,pids)
    matches = pids[:,None]==first.flavors[None,:]
    result = jnp.sum(jnp.where(matches,value[...,None,:],0.),axis=-1)
    return jnp.where(jnp.all(jnp.isfinite(value),axis=-1)[...,None],result,jnp.nan)


def xfx_q2(grid, flavor, x, q2):
    """PID0 aliases the gluon. Absent flavours are zero in the physical domain."""
    first = grid.blocks[0] if isinstance(grid,lhagrid_multi.Grid) else grid
    pid = jnp.where(jnp.asarray(flavor)==0,21,flavor)
    match = first.flavors==pid[...,None]
    value = jnp.sum(jnp.where(match,evaluate(grid,x,q2),0.),axis=-1)
    physical = jnp.isfinite(x)&jnp.isfinite(q2)&(x>=0)&(x<=1)&(q2>=0)
    # LHAPDF checks physical coordinates before returning zero for absent PID.
    value = jnp.where(jnp.any(match,axis=-1),value,0.)
    return jnp.where(physical,value,jnp.nan)
