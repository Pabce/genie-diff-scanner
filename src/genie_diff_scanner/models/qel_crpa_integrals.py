"""Unqualified finite weak guard-transfer bins for microscopic/hybrid QE.

All selected table knots, native unshifted q0 routing cuts and live blend/shift
boundaries enter the rule. This is a density projection, not MECXSec::Integral.
The declared profile has massless incident neutrinos and explicit final mass.
"""
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status,Measure
from . import qel_crpa_hybrid as point
from .qel_susav2_integrals import _ordered_edges

MEASURE=Measure((),'GeV^-2','per_nucleus',kind='integral',support_description='finite weak native guard-q0/q3 rectangle')


def integral(tensors,profile,parameters,energy,bounds,rule,*,final_mass,
             alpha=1/137.03599976,fermi_constant=1.16639e-5):
    """Raw scalar GeV^-2 projection; all numerical/AD acceptance is external.

    Every low/medium/high asset is required for a microscopic profile; hybrids
    additionally require their blend asset. Empty finite boxes are zero only
    after unconditional parameter/asset validity. Rule nodes lie inside [0,1].
    """
    if set(parameters)!=point.parameter_keys(profile,parameters):raise ValueError('Exactly the selected active XML parameters required')
    if len(bounds)!=4:raise ValueError('Expected q0lower,q0upper,q3lower,q3upper')
    assets=list(tensors[:3]) if profile.needs_microscopic else []
    if profile.needs_blend:assets.append(tensors.blend)
    nodes,weights=map(jnp.asarray,rule)
    if nodes.ndim!=1 or nodes.size==0 or weights.shape!=nodes.shape:raise ValueError('Nonempty matching scalar rule required')
    b0,b1,r0,r1=map(jnp.asarray,bounds);energy=jnp.asarray(energy);mf=jnp.asarray(final_mass)
    inputs=(parameters,energy,bounds,nodes,weights,mf,alpha,fermi_constant)
    valid=jnp.all(jnp.stack([jnp.all(jnp.isfinite(jnp.asarray(x))) for x in jax.tree_util.tree_leaves(inputs)]))
    valid&=(energy>0)&(mf>=0)&(b0>=0)&(b1>=b0)&(r0>=0)&(r1>=r0)&(alpha>0)&(fermi_constant>0)
    valid&=jnp.all((nodes>0)&(nodes<1))&jnp.all(weights>0)
    for k in parameters:
        if k.startswith('FermiMomentumTable::'):valid&=parameters[k]>0
    regular=jnp.asarray(True)
    if profile.hybrid:regular=jnp.asarray(parameters['q0-Blend-Start']!=parameters['q0-Blend-End'] if profile.blend_mode==1 else parameters['q-Blend-del']!=0)
    if any(t is None for t in assets):
        status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~regular,Status.UNSUPPORTED,Status.MISSING_ASSET))
        return point.susa._prediction(jnp.nan,status)
    valid&=jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for t in assets for x in t]))
    valid&=jnp.all(jnp.stack([jnp.all(jnp.diff(axis)>0) for t in assets for axis in (t.q0,t.q3)]))
    shift=point.energy_shift(profile,parameters);qmin=1e-4
    def calculate(_):
        lower=b0;upper=jnp.maximum(lower,jnp.minimum(b1,energy-mf))
        q0knots=jnp.concatenate([t.q0+shift for t in assets]);q3knots=jnp.concatenate([t.q3 for t in assets]);radii=jnp.concatenate((jnp.asarray([r0,r1]),q3knots))
        positive_sqrt=lambda x:jnp.sqrt(jnp.where(x>0,x,1.))
        disc=radii*radii-qmin;crossings=jnp.where(disc>0,positive_sqrt(disc),lower)
        kf=energy+radii[:,None]*jnp.asarray([-1.,1.]);triangle=(energy-jnp.sqrt(kf*kf+mf*mf)).ravel()
        d=(qmin+mf*mf)/(2*energy);forward=energy-(mf*mf+d*d)/(2*d)
        physical=jnp.asarray([.060,.150]) if profile.needs_microscopic else jnp.empty((0,))
        if profile.hybrid and profile.blend_mode==1:physical=jnp.concatenate((physical,jnp.asarray([parameters['q0-Blend-Start'],parameters['q0-Blend-End']])))
        edges=_ordered_edges(jnp.concatenate((jnp.asarray([lower,upper]),jnp.clip(physical,lower,upper),jnp.clip(q0knots,lower,upper),jnp.clip(crossings,lower,upper),jnp.clip(triangle,lower,upper),jnp.asarray([jnp.clip(forward,lower,upper)]))))
        def at_q0(q0):
            kinetic=energy-q0-mf;kf=jnp.sqrt(kinetic*kinetic+2*mf*kinetic)
            lo=jnp.maximum(r0,jnp.maximum(jnp.abs(energy-kf),jnp.sqrt(q0*q0+qmin)));hi=jnp.minimum(r1,energy+kf)
            def nonempty(_):
                inner=_ordered_edges(jnp.concatenate((jnp.asarray([lo,hi]),jnp.clip(q3knots,lo,hi))))
                widths=jnp.diff(inner);q3=inner[:-1,None]+widths[:,None]*nodes;q3=jnp.where(widths[:,None]>0,q3,(lo+hi)/2)
                def density(q):
                    cosine=(energy*energy+kf*kf-q*q)/(2*energy*kf)
                    return point.differential(tensors,profile,parameters,energy,kinetic,cosine,incident_mass=0.,final_mass=mf,alpha=alpha,fermi_constant=fermi_constant).total*q/(energy*kf)
                values=jax.vmap(density)(q3.ravel()).reshape(q3.shape)
                return jnp.einsum('i,j,ij->',widths,weights,values)
            return jax.lax.cond(hi>lo,nonempty,lambda _:jnp.asarray(0.),None)
        def panel(pair):
            a,b=pair
            return jax.lax.cond(b>a,lambda _:(b-a)*jnp.dot(weights,jax.vmap(at_q0)(a+(b-a)*nodes)),lambda _:jnp.asarray(0.),None)
        return jnp.sum(jax.lax.map(jax.checkpoint(panel),jnp.stack((edges[:-1],edges[1:]),axis=-1)))
    value=jax.lax.cond(valid&regular,calculate,lambda _:jnp.asarray(jnp.nan),None)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~regular,Status.UNSUPPORTED,jnp.where(~jnp.isfinite(value),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK))))
    return point.susa._prediction(jnp.where(status<=1,value,jnp.nan),status)
