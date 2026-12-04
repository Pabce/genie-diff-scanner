"""Developing supported free Bosted density integrals, not native Integral.

Every XML coefficient and configured cut remains live. This raw deterministic
rule has no error or ordinary-gradient qualification by construction.
"""
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from . import bosted_christy as response,bosted_christy_xsec as point
from .res_mk_panels import continuous_panels


def _panels(parameters,lower,upper):
    p=lambda k:jnp.asarray(parameters[response.PREFIX+k]);mp=p('MP')
    edges=continuous_panels(lower,upper,jnp.stack((mp+p('Meta'),mp+2*p('Mpi0'))),p('ResMass'))
    # Distinct fit resonances can coincide as artificial resolution knots.
    # Share exact duplicate edge tangents; do not smooth a neighborhood.
    for i in range(1,edges.size):
        edges=edges.at[i].set(jnp.where(edges[i]==edges[i-1],edges[i-1],edges[i]))
    return edges


def supported_box(parameters,energy,*,target_z,probe,constants,w_bounds,q2_bounds,w_order=24,q_order=32):
    """Raw ∫dW dQ² density, GeV^-2 per declared A=1 target.

    User boxes must lie above the source's uninitialized free-W region and
    the fit's pion threshold, with positive Q². Active support must have
    positive internal Eprime throughout. General fit singularities and all
    physical topology coincidences remain outside qualification.
    """
    if jnp.ndim(energy)!=0 or jnp.shape(w_bounds)!=(2,) or jnp.shape(q2_bounds)!=(2,):raise ValueError('Scalar energy and two explicit box endpoints required')
    ux,uw=gauss_legendre(w_order);vx,vw=gauss_legendre(q_order)
    e=jnp.asarray(energy);wl0,wh0=map(jnp.asarray,w_bounds);ql0,qh0=map(jnp.asarray,q2_bounds)
    p=lambda k:jnp.asarray(parameters[response.PREFIX+k]);c=constants
    preflight=point.density(parameters,e,1.232,.3,target_z=target_z,probe=probe,constants=c)
    valid=(preflight.value_status!=Status.INVALID_INPUT)&jnp.isfinite(e)&(e>0)
    valid &= jnp.all(jnp.isfinite(jnp.stack((wl0,wh0,ql0,qh0))))&(wh0>=wl0)&(qh0>=ql0)
    declared=(wl0*wl0>c.free_w2_floor)&(wl0>p('MP')+p('Mpi0'))&(ql0>0)
    wl=jnp.maximum(wl0,p('Wmin'));wh=jnp.minimum(wh0,p('Wmax'))
    ql=jnp.maximum(ql0,p('Q2min'));qh=jnp.minimum(qh0,p('Q2max'));nonempty=(wh>wl)&(qh>ql)
    numax=(wh*wh-p('PM')**2+qh)/(2*jnp.where(p('PM')>0,p('PM'),1.))
    domain=declared&(~nonempty|(e>numax))
    work=valid&domain&nonempty
    low=jnp.where(work,wl,1.2);high=jnp.where(work,wh,1.8)
    qlow=jnp.where(work,ql,.1);qhigh=jnp.where(work,qh,1.5)
    logwidth=jnp.log(qhigh/qlow);q=qlow*jnp.exp(logwidth*vx);qw=vw*q*logwidth
    edges=_panels(parameters,low,high)
    def panel(pair):
        a,b=pair;width=b-a
        def calculate(_):
            w=a+width*ux*ux;ww=uw*2*width*ux
            result=point.density(parameters,e,w[:,None],q[None,:],target_z=target_z,probe=probe,constants=c)
            values=result.value
            return jnp.sum(ww[:,None]*qw[None,:]*values),jnp.all(result.value_status<=Status.PHYSICAL_ZERO),jnp.any(result.value_status==Status.INVALID_INPUT)
        return jax.lax.cond(width>0,calculate,lambda _:(jnp.asarray(0.,dtype=jnp.float64),jnp.asarray(True),jnp.asarray(False)),None)
    def calculate(_):
        values,good_children,invalid_children=jax.lax.map(jax.checkpoint(panel),jnp.stack((edges[:-1],edges[1:]),axis=1))
        return jnp.sum(values),jnp.all(good_children),jnp.any(invalid_children)
    value,good_children,invalid_children=jax.lax.cond(work,calculate,lambda _:(jnp.asarray(0.,dtype=jnp.float64),jnp.asarray(True),jnp.asarray(False)),None)
    value=jnp.where(domain,value,jnp.nan)
    status=jnp.where(~valid|invalid_children,Status.INVALID_INPUT,jnp.where(~jnp.isfinite(value)|(value<0)|~good_children,Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    return point.Result(jnp.where(valid&~invalid_children,value,jnp.nan),status,jnp.where(status>1,status,Status.UNQUALIFIED),jnp.nan)
