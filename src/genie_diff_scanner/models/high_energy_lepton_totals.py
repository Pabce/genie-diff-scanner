"""Developing finite-n1/full regular-domain radiative projections.

The inner integral remains separately frozen. This outer rule uses q=-t with
its exact linear n1 Jacobian, retains the positive-radiator cut and native
fresh-integrator energy threshold, and differentiates every limit/partition.
No native stochastic-total or convergence certificate is implied.
"""
import jax
import jax.numpy as jnp
import numpy as np
from . import high_energy_born as born,high_energy_lepton_integrals as inner
from .dis_integrals import _ordered_edges
from .high_energy_lepton import pion_proxy,valid_direct_channel
from ..core.contracts import Prediction,Status



def _root_on_interval(function,lo,hi):
    """Find one crossing on a proven monotone interval in log q."""
    a,b=function(lo),function(hi)
    active=(hi>lo)&((a<0)&(b>0)|(a>0)&(b<0))
    def bisect(_,pair):
        left,right=pair
        mid=(left+right)/2
        same=(function(mid)>0)==(a>0)
        return jnp.where(same,mid,left),jnp.where(same,right,mid)
    left,right=jax.lax.fori_loop(0,48,bisect,(lo,hi))
    return jnp.where(active,(left+right)/2,lo)


def _bin_crossings(n2_bounds,qlo,qhi,q0,alpha,s,sr,phase,e,mi):
    """Partition q at fixed n2 edges and their native support crossings.

    With z=log(q/q0), u=K/z and loss 1-exp(-u), the sign of the derivative
    of q*loss equals the sign of K*(expm1(u)/u²)-1. The bracket function
    has one minimum at u=u*, solving exp(u)*(u-2)+2=0. Splitting there
    allows two derivative zeros and up to three monotone phase brackets.
    """
    bounds=jnp.asarray(n2_bounds)
    zl,zr=jnp.log(qlo/q0),jnp.log(qhi/q0)
    zl=jnp.maximum(zl,0.)
    zr=jnp.maximum(zr,zl)
    def edge(n):
        enabled=(n>0)&(n<1)&(zr>zl)
        k=-jnp.log(jnp.where(enabled,n,.5))/(alpha/jnp.pi)
        y=jnp.clip(sr/s,0.,1.)
        ordinary=(y>0)&(y<1)
        denom=-jnp.log1p(-jnp.where(ordinary,y,.5))
        z_born=k/denom
        q_born=q0*jnp.exp(jnp.clip(z_born,zl,zr))
        q_born=jnp.where(enabled&ordinary,q_born,qlo)
        def fraction(z):
            return -jnp.expm1(-k/jnp.maximum(z,jnp.finfo(jnp.float64).tiny))
        def turning(z):
            u=k/jnp.maximum(z,jnp.finfo(jnp.float64).tiny)
            # Derivative of q*f(z), divided by q.
            return fraction(z)-jnp.where(u>700,0.,jnp.exp(-u)*u/jnp.maximum(z,jnp.finfo(jnp.float64).tiny))
        # The nonzero stationary point of expm1(u)/u² is an immutable
        # mathematical constant. Extra splits are harmless at a double tie.
        critical=jnp.clip(k/1.59362426004004,zl,zr)
        t1=_root_on_interval(turning,zl,critical)
        t2=_root_on_interval(turning,critical,zr)
        def phase_edges(bound):
            x=2*mi*e*bound-mi*mi
            f=lambda z:q0*jnp.exp(z)*fraction(z)-x
            return jnp.asarray([_root_on_interval(f,zl,t1),_root_on_interval(f,t1,t2),
                                _root_on_interval(f,t2,zr)])
        roots=q0*jnp.exp(jax.vmap(phase_edges)(phase).ravel())
        return jnp.where(enabled,jnp.concatenate((q_born,roots,q0*jnp.exp(jnp.asarray([t1,critical,t2])))),qlo)
    return jax.vmap(edge)(bounds).ravel()

def outer_nodes(parameters,channel,energy,*,constants,electron_mass,outgoing_mass,
                n1_bounds=(-1.,1.),order=16,log_panels=16,n2_bounds=None,resolve_exchange=False,allow_direct=False):
    """Live Gauss nodes in log(-t); weights include dn1=d(-t)/slope."""
    if type(order) is not int or order<2 or type(log_panels) is not int or log_panels<1:
        raise ValueError('Static positive panel count and order>=2 required')
    if jnp.asarray(n1_bounds).shape!=(2,):raise ValueError('Two n1 bounds required')
    if channel not in inner.density.channels() and not (allow_direct and valid_direct_channel(channel)):
        raise NotImplementedError('Explicit native electron channel required')
    keys={'Xsec-Wmin'} if channel.model=='GLRES' else set()
    if set(parameters)!=keys:raise ValueError('Exact active XML closure required')
    e=jnp.asarray(energy);mi=jnp.asarray(electron_mass);mo=jnp.asarray(outgoing_mass)
    if e.ndim!=0:raise ValueError('Scalar energy required; use vmap for batches')
    bb=jnp.asarray(n1_bounds)
    valid=(jnp.isfinite(e)&(e>0)&jnp.isfinite(mi)&(mi>0)&jnp.isfinite(mo)&(mo>=0)
        &jnp.all(jnp.isfinite(bb))&(bb[0]>=-1)&(bb[1]<=1)&(bb[1]>=bb[0]))
    cc=jnp.asarray(tuple(constants));valid &= jnp.all(jnp.isfinite(cc))&jnp.all(cc>0)
    if keys:valid &= jnp.isfinite(parameters['Xsec-Wmin'])&(parameters['Xsec-Wmin']>=0)
    es=jnp.where(valid,e,1e4);mis=jnp.where(valid,mi,.000511);mos=jnp.where(valid,mo,.1)
    s=born.s_invariant(mis,es);a=born.t_invariant(mis,mos,s,0.)
    # Direct native Kallen expression; the physical threshold fixes its branch.
    slope=jnp.sqrt(born.triangle(s,0.,mis*mis)*born.triangle(s,mos*mos,0.))/(2*s)
    alpha=jnp.real(born.couplings(constants).alpha)
    supported=jnp.isfinite(alpha)&(alpha>0)&jnp.isfinite(a)&jnp.isfinite(slope)
    above=es>jnp.maximum(0.,(mos*mos-mis*mis)/(2*mis))
    nonempty=valid&supported&above&(slope>0)&(bb[1]>bb[0])
    bs=jnp.where(slope>0,slope,1.)
    q_at_upper=-(a+bs*bb[1]);q_at_lower=-(a+bs*bb[0])
    qlo=jnp.maximum(q_at_upper,jnp.e*mis*mis)
    qhi=q_at_lower;nonempty &= qhi>qlo
    qlo=jnp.where(nonempty,qlo,1.);qhi=jnp.where(nonempty,qhi,1.)
    logedges=jnp.geomspace(qlo,qhi,log_panels+1)
    lower,upper=born.phase_bounds(mis,mos,es)
    # Each inner bound changes clipping branch when Eout at a panel edge
    # crosses one of the native energy limits. Include every such surface.
    sr=[s,mis*mis,mos*mos]
    if channel.model=='GLRES':
        offsets=jnp.asarray([-64.,-16.,-4.,-1.,0.,1.,4.,16.,64.])
        sr.extend(constants.mass_w**2+offsets*constants.mass_w*constants.width_w)
    if pion_proxy(channel):sr.append(parameters['Xsec-Wmin']**2)
    sr=jnp.asarray(sr);safe_sr=jnp.where(sr>0,sr,1.)
    crossings=(2*mis*es*jnp.asarray([lower,upper])[:,None]-mis*mis)*s/safe_sr[None,:]
    crossings=jnp.where(sr[None,:]>0,crossings,qlo)
    sections=(logedges,crossings.ravel())
    if resolve_exchange:
        ts,us=inner.exchange_scales(channel,constants,mis,mos)
        sections+=(ts,s-us)
    if n2_bounds is not None:
        sections+=(_bin_crossings(n2_bounds,qlo,qhi,jnp.e*mis*mis,alpha,s,sr,
                                  jnp.asarray([lower,upper]),es,mis),)
    edges=_ordered_edges(jnp.clip(jnp.concatenate(sections),qlo,qhi))
    z,w=np.polynomial.legendre.leggauss(order);z=jnp.asarray((z+1)/2);w=jnp.asarray(w/2)
    # Preserve even sub-ULP-relative positive panels. Normalized expm1 places
    # live nodes between exact panel endpoints without clamping or detaching.
    delta=edges[1:]-edges[:-1];width=jnp.log1p(delta/edges[:-1])
    denominator=jnp.where(width>0,jnp.expm1(width),1.)
    fraction=jnp.expm1(width[:,None]*z)/denominator[:,None]
    q=edges[:-1,None]+delta[:,None]*fraction
    # Algebraically identical inverse, anchored at the nearer exact n1 edge:
    # avoid subtracting large invariants to reconstruct a boundary such as -1.
    from_lower=bb[0]+(q_at_lower-q)/bs
    from_upper=bb[1]-(q-q_at_upper)/bs
    n1=jnp.where(q>(q_at_lower+q_at_upper)/2,from_lower,from_upper)
    weights=q*width[:,None]*w/bs
    weights=jnp.where(nonempty,weights,0.)
    # Only empty panels use a harmless interior state. Live nodes are unchanged.
    n1=jnp.where(weights!=0,n1,0.)
    return n1.ravel(),weights.ravel(),valid,supported


def prediction(parameters,channel,energy,*,constants,electron_mass,outgoing_mass,
               target,assume_free_electron=False,n1_bounds=(-1.,1.),n2_bounds=(0.,1.),
               outer_order=16,inner_order=128,log_panels=16,split_n2=False,resolve_exchange=False,allow_direct=False):
    """Raw regular radiative projection in GeV^-2, with unknown quadrature error.

    The explicit free-electron bit applies to the density. Native total-provider
    Interaction-copy behavior and cached splines are separate reference profiles.
    """
    nodes,weights,valid,supported=outer_nodes(parameters,channel,energy,
        constants=constants,electron_mass=electron_mass,outgoing_mass=outgoing_mass,
        n1_bounds=n1_bounds,order=outer_order,log_panels=log_panels,
        n2_bounds=n2_bounds if split_n2 else None,resolve_exchange=resolve_exchange,allow_direct=allow_direct)
    b2=jnp.asarray(n2_bounds)
    if b2.shape!=(2,):raise ValueError('Two n2 bounds required')
    valid &= jnp.all(jnp.isfinite(b2))&(b2[0]>=0)&(b2[1]<=1)&(b2[1]>=b2[0])
    def evaluate(n1):
        r=inner.n2_prediction(parameters,channel,energy,n1,constants=constants,
            electron_mass=electron_mass,outgoing_mass=outgoing_mass,target=target,
            assume_free_electron=assume_free_electron,n2_bounds=n2_bounds,order=inner_order,
            resolve_exchange=resolve_exchange,allow_direct=allow_direct)
        return r.values[0],r.value_status[0]
    values,statuses=jax.lax.map(jax.checkpoint(evaluate),nodes,batch_size=16)
    active=weights!=0
    status=jnp.max(jnp.where(active,statuses,Status.OK))
    status=jnp.where(jnp.any(active&(statuses==Status.INVALID_INPUT)),Status.INVALID_INPUT,status)
    value=jnp.sum(jnp.where(active,values*weights,0.))
    status=jnp.where(~supported,Status.UNSUPPORTED,status)
    status=jnp.where(~valid,Status.INVALID_INPUT,status)
    status=jnp.where((status<=Status.PHYSICAL_ZERO)&~jnp.isfinite(value),Status.UNQUALIFIED,status)
    status=jnp.where(status<=Status.PHYSICAL_ZERO,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK),status)
    return Prediction(jnp.where(status<=Status.PHYSICAL_ZERO,value,jnp.nan)[None],status[None],
        jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status)[None],jnp.asarray([jnp.nan]))
