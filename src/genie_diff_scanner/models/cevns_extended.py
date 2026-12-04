"""Full target Patton density, live recoil support and separate native numerics."""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import cevns as c
from .cevns_native_numerics import adaptive_gk31, loose_moments
from .nuclear_general import density_parameters
from ..core.contracts import Status

FLOOR_ENERGY_FACTOR = .5
OWNING_UNIT = 1e-38*(.01/(.1973269804e-15))**2


class Moments(NamedTuple):
    value: object
    converged: object
    regular: object


def compact_moments(p, target, rule):
    """Integrate the full live radius interval in a compact tail chart."""
    kind, (size, shape) = density_parameters(target)
    rmax=p.upper_multiplier*p.radius_coefficient*target.a**.3333333
    endpoint=1/(1+size/rmax)
    t=endpoint*rule.nodes
    r=size*t/(1-t)
    if kind=='woods_saxon':
        density=3/(4*jnp.pi*size**3)/(1+(jnp.pi*shape/size)**2)*jax.nn.sigmoid((size-r)/shape)
    else:
        u=(r/size)**2
        density=(1+shape*u)*jnp.exp(-u)/((5.568+8.353*shape)*size**3)
    radial=2*jnp.pi*endpoint*size*rule.weights*density/(1-t)**2
    value=jnp.sum(radial[:,None]*r[:,None]**jnp.asarray((0,2,4,6)),axis=0)
    good=jnp.all(jnp.isfinite(value)&(value>0)) & jnp.isfinite(rmax) & (rmax>0)
    return Moments(value,good,jnp.asarray(True))


def native_moments(p,target,max_panels):
    result=loose_moments(p,target,max_panels)
    good=result.converged & jnp.all(jnp.isfinite(result.value)&(result.value>0))
    return Moments(result.value,good,result.regular)


def positive_root(coeff):
    """Solve in x = coefficient[0]*Q² to avoid a dimensional Cauchy bound."""
    a,b,d=coeff
    scaled=jnp.asarray([1.,(b/a)/a,((d/a)/a)/a])
    return c.form_factor_root(scaled)/a


def recoil(q, energy, mass):
    denominator=2*mass+q/energy
    return q/denominator


def _density(p,target,mass,energy,q,coeff,transfer):
    """Stable kinematic term near 4E² without altering the positive parts."""
    ratio=q/energy
    denominator=2*mass+ratio
    fraction=ratio/denominator
    kin=mass*((mass/denominator)*((4*energy*energy-q)/energy)/energy+fraction*fraction)
    fn=c.neutron_form_factor(q,target,coeff)
    result=p.gf*p.gf/(8*jnp.pi)*jnp.maximum(0.,kin)*fn*fn
    return (result*2*mass/denominator**2 if transfer=='Q2' else result),kin


def point(p,target,mass,energy,coord,coeff,observable):
    is_recoil=observable=='dSigma_dTA'
    q=coord if not is_recoil else 2*mass*coord/(1-coord/energy)
    valid=jnp.isfinite(energy)&(energy>0)&jnp.isfinite(coord)&(coord>=0)
    if is_recoil:
        valid &= coord<energy
    safe_e=jnp.where(valid,energy,1.)
    safe_q=jnp.where(valid,q,0.)
    transfer='Q2' if observable=='dSigma_dQ2' else 'TA'
    value,kin=_density(p,target,mass,safe_e,safe_q,coeff,transfer)
    value=jnp.where(safe_q==0,0.,value)
    status=jnp.where(~valid,Status.INVALID_INPUT,
            jnp.where(~jnp.isfinite(value)|~jnp.isfinite(safe_q),Status.NONCONVERGED,
            jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    # Preserve the common point chart's existing boundary markers.
    gradient=jnp.where(status>1,status,jnp.where((safe_q==0)|(kin==0),Status.UNDEFINED_DERIVATIVE,status))
    return c._prediction(jnp.where(valid,value,jnp.nan),status,gradient)


def limits(p,energy,mass,row,observable):
    maximum=4*energy*energy
    if observable=='support_split_total':
        return p.q2_min,maximum,jnp.asarray(True)
    lower,upper=row
    valid=(lower>=0)&(upper>=lower)&jnp.isfinite(lower)&jnp.isfinite(upper)
    if observable=='recoil_bin':
        tmax=recoil(maximum,energy,mass)
        # Avoid a round trip at the exact native endpoint.
        a=jnp.minimum(lower,tmax)
        b=jnp.minimum(upper,tmax)
        lower=jnp.where(lower>=tmax,maximum,2*mass*a/(1-a/energy))
        upper=jnp.where(upper>=tmax,maximum,2*mass*b/(1-b/energy))
    return jnp.maximum(p.q2_min,lower),jnp.minimum(maximum,upper),valid


def integrated(p,target,mass,energy,row,coeff,rule,observable):
    valid_energy=jnp.isfinite(energy)&(energy>0)&jnp.isfinite(4*energy*energy)
    energy=jnp.where(valid_energy,energy,1.)
    lo,hi,valid=limits(p,energy,mass,row,observable)
    valid &= valid_energy & (4*energy*energy>p.q2_min)
    root=positive_root(coeff)
    hi=jnp.minimum(hi,root)
    width=jnp.maximum(0.,hi-lo)
    q=jnp.where(valid&(width>0),lo+width*rule.nodes,p.q2_min)
    values,_=_density(p,target,mass,energy,q,coeff,'Q2')
    value=jnp.where(width>0,width*jnp.dot(rule.weights,values),0.)
    status=jnp.where(~valid,Status.INVALID_INPUT,
            jnp.where(~jnp.isfinite(value)|~jnp.isfinite(root),Status.NONCONVERGED,
            jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    # A squared simple root contributes O(width³) at a closing cell. XML
    # derivative is continuous as the form-factor edge meets a fixed boundary.
    return c._prediction(jnp.where(valid,value,jnp.nan),status,status)


def owning_integral(p,target,mass,energy,coeff,max_panels):
    """Actual native Default adaptive total, with an unsplit transfer interval."""
    hi=4*energy*energy
    valid=jnp.isfinite(energy)&(energy>0)&jnp.isfinite(hi)&(hi>p.q2_min)
    safe_e=jnp.where(valid,energy,1.)
    safe_hi=jnp.where(valid,hi,1.)
    def integrand(q):
        return _density(p,target,mass,safe_e,q,coeff,'Q2')[0]/OWNING_UNIT
    result=adaptive_gk31(integrand,p.q2_min,safe_hi,1.,.01,max_panels)
    # A successful native error estimate can come from all sampled values
    # being zero despite a positive open interval above the floor.
    a,b,d=coeff
    monotonic=(b*b<3*a*d)
    floor_value=integrand(p.q2_min)
    missed=(result.value==0)&(target.a>target.z)&((floor_value>0)|~monotonic)
    status=jnp.where(~valid,Status.INVALID_INPUT,
            jnp.where(~result.converged|missed,Status.NONCONVERGED,
            jnp.where(result.value==0,Status.PHYSICAL_ZERO,Status.OK)))
    gradient=jnp.where((status<=Status.PHYSICAL_ZERO)&~result.regular,Status.UNDEFINED_DERIVATIVE,status)
    return c._prediction(jnp.where(valid,OWNING_UNIT*result.value,jnp.nan),status,gradient)._replace(
        errors=jnp.asarray([jnp.where(valid,OWNING_UNIT*result.error,jnp.nan)]))


def flux_integral(p,target,mass,row,coeff,q_rule,e_rule,observable,knots,heights,normalize):
    """Piecewise linear flux, split at every transfer-support energy crossing."""
    floor_energy=FLOOR_ENERGY_FACTOR*jnp.sqrt(p.q2_min)
    root=positive_root(coeff)
    crossings=[floor_energy,.5*jnp.sqrt(root)]
    if observable=='Q2_bin':
        crossings.extend(.5*jnp.sqrt(jnp.maximum(0.,v)) for v in row)
    if observable=='recoil_bin':
        for t in row:
            t=jnp.maximum(0.,t)
            crossings.append((t+jnp.sqrt(t*t+2*mass*t))/2)
            for q in (p.q2_min,root):
                den=q-2*mass*t
                crossings.append(jnp.where(den>0,q*t/jnp.where(den>0,den,1.),knots[-1]))
    edges=jnp.sort(jnp.concatenate((knots,jnp.clip(jnp.stack(crossings),knots[0],knots[-1]))))
    width=edges[1:]-edges[:-1]
    energies=edges[:-1,None]+width[:,None]*e_rule.nodes
    active=(energies>floor_energy)&(width[:,None]>0)
    safe=jnp.where(active,energies,1.)
    def value(energy):
        return integrated(p,target,mass,energy,row,coeff,q_rule,observable).values[0]
    values=jax.vmap(value)(safe.ravel()).reshape(safe.shape)
    flux=jnp.interp(energies,knots,heights)
    total=jnp.sum(width*jnp.sum(e_rule.weights*jnp.where(active,values*flux,0.),axis=1))
    if normalize:
        total=total/jnp.sum(jnp.diff(knots)*(heights[1:]+heights[:-1])/2)
    valid=jnp.all(jnp.isfinite(row)&(row>=0))
    if len(row):
        valid &= row[1]>=row[0]
    status=jnp.where(~valid,Status.INVALID_INPUT,
            jnp.where(~jnp.isfinite(total),Status.NONCONVERGED,
            jnp.where(total==0,Status.PHYSICAL_ZERO,Status.OK)))
    return c._prediction(jnp.where(valid,total,jnp.nan),status,status)
