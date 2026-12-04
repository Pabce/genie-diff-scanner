"""Numerical compatibility for the pinned ROOT/GSL adaptive Patton Default.

The embedded Gauss–Kronrod abscissae and weights are mathematical constants.
This implementation retains the native acceptance scale and discrete panel
decisions while differentiating accepted panels in the active XML direction.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .nuclear_general import density

# 31-point Kronrod extension of Gauss-15, ordered from the center outward.
NODES = (0., .1011420669187174990, .2011940939974345223, .2991800071531688122,
         .3941513470775633699, .4850818636402396807, .5709721726085388475,
         .6509967412974169705, .7244177313601700474, .7904185014424659330,
         .8482065834104272162, .8972645323440819009, .9372733924007059043,
         .9677390756791391343, .9879925180204854285, .9980022986933970603)
KRONROD = (.1013300070147915490, .1007698455238755950, .0991735987217919593,
           .0966427269836236785, .0931265981708253212, .0885644430562117706,
           .0830805028231330210, .0768496807577203789, .0698541213187282587,
           .0620095678006706403, .0534815246909280873, .0445897513247648766,
           .0353463607913758462, .0254608473267153202, .0150079473293161225,
           .0053774798729233490)
GAUSS = (.2025782419255612729, .1984314853271115765, .1861610000155622110,
         .1662692058169939336, .1395706779261543144, .1071592204671719350,
         .0703660474881081247, .0307532419961172684)


class Adaptive(NamedTuple):
    value: object
    error: object
    panels: object
    converged: object
    regular: object


class Panel(NamedTuple):
    value: object
    error: object
    saturated: object
    tie: object
    roundoff_floor: object


def _panel(fn, lower, upper):
    half = (upper-lower)/2
    center = lower+half
    offset = half*jnp.asarray(NODES[1:])
    f0, left, right = fn(center), fn(center-offset), fn(center+offset)
    pair = left+right
    kronrod, gauss = jnp.asarray(KRONROD), jnp.asarray(GAUSS)
    high = kronrod[0]*f0+jnp.dot(kronrod[1:],pair)
    low = gauss[0]*f0+jnp.dot(gauss[1:],pair[1::2])
    mean = high/2
    asc = kronrod[0]*jnp.abs(f0-mean)+jnp.dot(kronrod[1:],jnp.abs(left-mean)+jnp.abs(right-mean))
    magnitude = kronrod[0]*jnp.abs(f0)+jnp.dot(kronrod[1:],jnp.abs(left)+jnp.abs(right))
    discrepancy = jnp.abs(high-low)
    ratio = 200*discrepancy/jnp.where(asc>0,asc,1.)
    error = jnp.where((asc>0)&(discrepancy>0),asc*jnp.minimum(1.,ratio**1.5),discrepancy)
    precision=jnp.finfo(jnp.float64)
    error = jnp.maximum(error,50*precision.eps*magnitude)
    # Equality is the rule's saturation indicator, including the rare case
    # where the roundoff floor itself equals the absolute deviation.
    saturated=(half*error==half*asc)
    tie=(asc>0)&(jnp.abs(ratio-1)<=64*precision.eps)
    return Panel(half*high,half*error,saturated,tie,half*(50*precision.eps*magnitude))


def adaptive_gk31(fn, lower, upper, atol, rtol, max_panels):
    """Integrate an ordered interval with the native Default panel policy."""
    first=_panel(fn,lower,upper)
    lows = jnp.zeros(max_panels).at[0].set(lower)
    highs = jnp.zeros(max_panels).at[0].set(upper)
    values = jnp.zeros(max_panels).at[0].set(first.value)
    errors = jnp.full(max_panels,-jnp.inf).at[0].set(first.error)
    precision=jnp.finfo(jnp.float64)
    eps=64*precision.eps

    def tolerance(value):
        return jnp.maximum(atol,rtol*jnp.abs(value))

    def accepted(count,value,error):
        return (error==0) | ((error<=tolerance(value))&((count>1)|~first.saturated))

    def near(a,b):
        scale=jnp.maximum(jnp.abs(a),jnp.abs(b))
        return (scale>0)&(jnp.abs(a-b)<=eps*scale)

    def step(state):
        count,lo,hi,values,errors,value,error,regular,stall,growth,blocked=state
        i=jnp.argmax(errors)
        mid=(lo[i]+hi[i])/2
        left=_panel(fn,lo[i],mid)
        right=_panel(fn,mid,hi[i])
        combined_error=left.error+right.error
        combined_value=left.value+right.value
        informative=~(left.saturated|right.saturated)
        motion=jnp.abs(combined_value-values[i])
        stalled=(motion<=1e-5*jnp.abs(combined_value))&(combined_error>=.99*errors[i])
        grew=(count>=10)&(combined_error>errors[i])
        stall=stall+(informative&stalled)
        growth=growth+(informative&grew)
        rank_tie=jnp.any((jnp.arange(max_panels)!=i)&near(errors,errors[i])&jnp.isfinite(errors))
        counter_tie=(left.tie|right.tie|near(combined_error,.99*errors[i])
                     |near(motion,1e-5*jnp.abs(combined_value))
                     |((count>=10)&near(combined_error,errors[i])))
        regular &= ~rank_tie & ~near(error,tolerance(value)) & ~counter_tie
        value=value+(combined_value-values[i])
        error=error+(combined_error-errors[i])
        resolution=(1+100*precision.eps)*(jnp.abs(mid)+1000*precision.tiny)
        tiny_interval=(jnp.maximum(jnp.abs(lo[i]),jnp.abs(hi[i]))<=resolution)
        blocked=(error>tolerance(value))&((stall>=6)|(growth>=20)|tiny_interval)
        values=values.at[i].set(left.value).at[count].set(right.value)
        errors=errors.at[i].set(left.error).at[count].set(right.error)
        lo=lo.at[count].set(mid)
        hi=hi.at[count].set(hi[i]).at[i].set(mid)
        return count+1,lo,hi,values,errors,value,error,regular,stall,growth,blocked

    def continuing(state):
        count,_,_,_,_,value,error,_,_,_,blocked=state
        return ((count<max_panels)&~blocked&jnp.isfinite(value)&jnp.isfinite(error)
                &~accepted(count,value,error))

    first_tolerance=tolerance(first.value)
    blocked=(first.error>first_tolerance)&(first.error<=first.roundoff_floor)
    initial_regular=~(first.tie&(first.error<=first_tolerance))
    seed=(jnp.int32(1),lows,highs,values,errors,first.value,first.error,initial_regular,
          jnp.int32(0),jnp.int32(0),blocked)
    count,_,_,values,_,value,error,regular,_,_,blocked=jax.lax.while_loop(continuing,step,seed)
    return Adaptive(jnp.sum(values),error,count,
                    ~blocked&jnp.isfinite(value)&jnp.isfinite(error)&accepted(count,value,error),
                    regular&~near(error,tolerance(value)))


def loose_moments(p, target, max_panels):
    """Actual Patton Default numerical moment profile, before 2π scaling."""
    high=p.upper_multiplier*p.radius_coefficient*target.a**.3333333
    results = tuple(adaptive_gk31(lambda r: density(r,target)*r**k, 0., high, 1., 1e-3, max_panels)
                    for k in (0,2,4,6))
    return Adaptive(2*jnp.pi*jnp.stack([r.value for r in results]),
                    jnp.stack([r.error for r in results]),
                    jnp.stack([r.panels for r in results]),
                    jnp.all(jnp.stack([r.converged for r in results])),
                    jnp.all(jnp.stack([r.regular for r in results])))
