"""Bounded pure implementation of APFEL3.1.1's DGAUSS execution policy.

This follows the published APFEL core/dgauss.f 8/16-point controller, including
its local tolerance and restart on the entire remaining interval. Acceptance
is not an accuracy bound. APFEL is GPLv3; source identity and attribution are
recorded in docs/HEDIS_NLO_PRIMITIVES.md. This raw compatibility kernel has no
derivative qualification. Failed native zero returns are exposed as invalid
NaN, not a physical zero integral; the failure reason is retained.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp

_W = (.1012285362903762591525313543, .2223810344533744705443559944,
      .3137066458778872873379622020, .3626837833783619829651504493,
      .0271524594117540948517805725, .0622535239386478928628438370,
      .0951585116824927848099251076, .1246289712555338720524762822,
      .1495959888165767320815017305, .1691565193950025381893120790,
      .1826034150449235888667636680, .1894506104550684962853967232)
_X = (.9602898564975362316835608686, .7966664774136267395915539365,
      .5255324099163289858177390492, .1834346424956498049394761424,
      .9894009349916499325961541735, .9445750230732325760779884155,
      .8656312023878317438804678977, .7554044083550030338951011948,
      .6178762444026437484466717640, .4580167776572273863424194430,
      .2816035507792589132304605015, .0950125098376374401853193354)


class Result(NamedTuple):
    value: object
    accepted: object
    panels: object
    iterations: object
    failure: object
    gradient_defined: object


def integrate(function, a, b, *, tolerance=1e-5, max_iterations=4096):
    """Scalar integral with native local decisions and a finite work cap.

    Failure codes:0 accepted,1 invalid input,2 nonfinite rule,3 work cap,
    4 native minimum interval. ``accepted`` means controller completion only.
    Reverse-mode differentiation through this dynamic controller is unsupported.
    """
    if type(max_iterations) is not int or max_iterations < 1:
        raise ValueError('Positive static max_iterations required')
    a,b,eps = jnp.asarray(a),jnp.asarray(b),jnp.asarray(tolerance)
    valid = jnp.isfinite(a)&jnp.isfinite(b)&jnp.isfinite(eps)&(eps>0)
    delta = 1e-25*jnp.abs(a-b)
    zero = jnp.zeros_like(a+b+eps)
    # aa, remaining trial width, accumulated value, finished, failure, calls, panels
    initial = (a,b-a,zero,(a==b)|~valid,jnp.where(valid,0,1),jnp.int32(0),jnp.int32(0))
    nodes,weights = jnp.array(_X),jnp.array(_W)

    def condition(state):
        return ~state[3] & (state[4]==0) & (state[5]<max_iterations)

    def advance(state):
        aa,y,total,_,failure,calls,panels = state
        bb = aa+y
        center = .5*(aa+bb)
        half = center-aa
        values = jax.vmap(lambda x:function(center+x*half)+function(center-x*half))(nodes)
        def add(acc,item):
            return acc+item,None
        s8 = jax.lax.scan(add,zero,weights[:4]*values[:4])[0]*half
        s16 = jax.lax.scan(add,zero,weights[4:]*values[4:])[0]*half
        finite = jnp.isfinite(s8)&jnp.isfinite(s16)
        accept = finite & (jnp.abs(s16-s8)<=eps*(1+jnp.abs(s16)))
        next_aa = jnp.where(accept,bb,aa)
        next_y = jnp.where(accept,b-next_aa,.5*y)
        too_small = ~accept & (jnp.abs(next_y)<=delta)
        failure = jnp.where(~finite,2,jnp.where(too_small,4,0))
        done = accept & (jnp.abs(next_y)<=delta)
        return (next_aa,next_y,total+jnp.where(accept,s16,zero),done,
                failure,calls+1,panels+accept.astype(jnp.int32))

    state = jax.lax.while_loop(condition,advance,initial)
    failure = jnp.where((state[4]==0)&~state[3],3,state[4])
    accepted = failure==0
    return Result(jnp.where(accepted,state[2],jnp.nan),accepted,state[6],state[5],
                  failure,jnp.asarray(False))
