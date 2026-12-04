"""Developing live finite guard-(q0,q3) projections of named SuSAv2 QE.

This deterministic density measure is separate from the native MECXSec total.
All raw quadrature and derivative results remain unqualified. No asset content,
XML-dependent translation, kF normalization or boundary is detached from AD.
"""
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Prediction,Status,Measure
from . import qel_susav2_general as model

MEASURE=Measure((),'GeV^-2','per_nucleus',kind='integral',support_description='finite native guard-q0/q3 rectangle')


def _ordered_edges(edges):
    """Stable exact-tie numerical edges share the first edge's tangent.

    Boundaries enter before redundant grid/kinematic partition candidates. No
    nearby distinct points are merged; physical coincidence remains unqualified.
    """
    ordered=jnp.sort(edges,stable=True)
    def one(previous,current):
        value=jnp.where(current==previous,previous,current)
        return value,value
    return jnp.concatenate((ordered[:1],jax.lax.scan(one,ordered[0],ordered[1:])[1]))


def integral(tensor,profile,parameters,energy,bounds,rule,*,incident_mass,final_mass,
             alpha=1/137.03599976,fermi_constant=1.16639e-5):
    """GeV^-2 per nucleus in an ordered nonnegative q0,q3 rectangle.

    Native guard q3 is computed with incoming momentum E even for electrons;
    tensor interpolation uses sqrt(E²-mi²). Their knot maps are kept distinct.
    ``rule`` uses interior [0,1] Gauss nodes. An empty valid box is physical zero.
    """
    if tensor is None:return model._prediction(jnp.nan,Status.MISSING_ASSET)
    if set(parameters)!=model.parameter_keys(profile,parameters):raise ValueError('Exactly the active selected QE XML parameters required')
    if len(bounds)!=4:raise ValueError('Bounds are q0_lower,q0_upper,q3_lower,q3_upper')
    nodes,weights=map(jnp.asarray,rule)
    if nodes.ndim!=1 or nodes.size==0 or weights.shape!=nodes.shape:raise ValueError('Matching nonempty 1D rule required')
    b0,b1,r0,r1=map(jnp.asarray,bounds);energy=jnp.asarray(energy);mi=incident_mass;mf=final_mass
    qmin=parameters['EM-Q2-min'] if profile.em else 1e-4
    shift=model.energy_shift(profile,parameters)
    values=(tensor,parameters,energy,bounds,nodes,weights,mi,mf,alpha,fermi_constant)
    valid=jnp.all(jnp.stack([jnp.all(jnp.isfinite(jnp.asarray(x))) for x in jax.tree_util.tree_leaves(values)]))
    valid &= (energy>mi)&(mi>=0)&(mf>=0)&(b0>=0)&(b1>=b0)&(r0>=0)&(r1>=r0)&(qmin>0)&(alpha>0)&(fermi_constant>0)
    valid &= jnp.all((nodes>0)&(nodes<1))&jnp.all(weights>0)&jnp.all(jnp.diff(tensor.q0)>0)&jnp.all(jnp.diff(tensor.q3)>0)
    for key in parameters:
        if key.startswith('FermiMomentumTable::'):valid &= parameters[key]>0
    def calculate(_):
        ki=jnp.sqrt(energy*energy-mi*mi)
        lo=jnp.maximum(b0,jnp.maximum(0.,shift+tensor.q0[0]))
        hi=jnp.maximum(lo,jnp.minimum(b1,jnp.minimum(energy-mf,shift+tensor.q0[-1])))
        sqrt_positive=lambda x:jnp.sqrt(jnp.where(x>0,x,1.))
        radii=jnp.asarray([r0,r1,tensor.q3[0],tensor.q3[-1]])
        def crossings(momentum,rs):
            kf=momentum+rs[:,None]*jnp.asarray([-1.,1.])
            return (energy-jnp.sqrt(kf*kf+mf*mf)).ravel()
        disc=radii*radii-qmin
        cut_crossings=jnp.where(disc>0,sqrt_positive(disc),lo)
        tensor_disc=tensor.q3**2+(1-ki/energy)*mf*mf-ki/energy*qmin
        tensor_cut=energy-ki+jnp.asarray([-1.,1.])*sqrt_positive(tensor_disc)[:,None]
        tensor_cut=jnp.where(tensor_disc[:,None]>0,tensor_cut,lo)
        d=(qmin+mf*mf)/(2*energy)
        forward_cut=energy-(mf*mf+d*d)/(2*d)
        candidates=jnp.concatenate((crossings(energy,radii),crossings(ki,tensor.q3),cut_crossings,tensor_cut.ravel(),jnp.asarray([forward_cut])))
        edges=_ordered_edges(jnp.concatenate((jnp.asarray([lo,hi]),jnp.clip(shift+tensor.q0,lo,hi),jnp.clip(candidates,lo,hi))))
        def at_q0(q0):
            kinetic=energy-q0-mf;kf=jnp.sqrt(kinetic*kinetic+2*mf*kinetic)
            lower=jnp.maximum(jnp.maximum(r0,tensor.q3[0]),jnp.maximum(jnp.abs(energy-kf),jnp.sqrt(q0*q0+qmin)))
            upper=jnp.minimum(jnp.minimum(r1,tensor.q3[-1]),energy+kf)
            def nonempty(_):
                transformed=energy/ki*tensor.q3**2+energy*energy+kf*kf-energy/ki*(ki*ki+kf*kf)
                knots=jnp.where(transformed>0,sqrt_positive(transformed),lower)
                inner=_ordered_edges(jnp.concatenate((jnp.asarray([lower,upper]),jnp.clip(knots,lower,upper))))
                widths=jnp.diff(inner);q3=inner[:-1,None]+widths[:,None]*nodes
                q3=jnp.where(widths[:,None]>0,q3,(lower+upper)/2)
                def point(q):
                    cosine=(energy*energy+kf*kf-q*q)/(2*energy*kf)
                    value=model.differential(tensor,profile,parameters,energy,kinetic,cosine,incident_mass=mi,final_mass=mf,alpha=alpha,fermi_constant=fermi_constant).total
                    return value*q/(energy*kf)
                density=jax.vmap(point)(q3.ravel()).reshape(q3.shape)
                return jnp.einsum('i,j,ij->',widths,weights,density)
            return jax.lax.cond(upper>lower,nonempty,lambda _:jnp.asarray(0.),operand=None)
        def panel(pair):
            left,right=pair
            return jax.lax.cond(right>left,lambda _:(right-left)*jnp.dot(weights,jax.vmap(at_q0)(left+(right-left)*nodes)),lambda _:jnp.asarray(0.),operand=None)
        return jnp.sum(jax.lax.map(jax.checkpoint(panel),jnp.stack((edges[:-1],edges[1:]),axis=-1)))
    value=jax.lax.cond(valid,calculate,lambda _:jnp.asarray(jnp.nan),operand=None)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~jnp.isfinite(value),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    return model._prediction(jnp.where(status<=Status.PHYSICAL_ZERO,value,jnp.nan),status)
