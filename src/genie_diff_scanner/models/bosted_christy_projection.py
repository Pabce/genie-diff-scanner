"""Stationary massive-electron projection of the named free Bosted density.

The coordinate map follows GENIE b230cbdd KineUtils::Jacobian's WQ2/Tlctl
branch. Physical hit/incident/final masses are explicit and distinct from
fit XML masses PM/MP. No moving-target or finite-bin assertion is implied.
"""
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status
from . import bosted_christy_xsec as point


def to_wq2(energy,eprime,cosine,*,mass,incident_mass,final_mass):
    """W,Q², |d(W,Q²)/d(Eprime,cosine)| on the invertible physical map."""
    e,ep,c,m,mi,ml=jnp.broadcast_arrays(*map(jnp.asarray,(energy,eprime,cosine,mass,incident_mass,final_mass)))
    valid=jnp.isfinite(e)&jnp.isfinite(ep)&jnp.isfinite(c)&jnp.isfinite(m)&jnp.isfinite(mi)&jnp.isfinite(ml)
    valid &= (m>0)&(mi>=0)&(ml>=0)&(e>mi)&(ep>ml)&(jnp.abs(c)<=1)
    pi=jnp.sqrt(jnp.where(e>mi,e*e-mi*mi,1.));pf=jnp.sqrt(jnp.where(ep>ml,ep*ep-ml*ml,1.))
    q=2*(e*ep-pi*pf*c)-mi*mi-ml*ml;w2=m*m+2*m*(e-ep)-q
    w=jnp.sqrt(jnp.where(w2>0,w2,1.));valid &= w2>0
    return tuple(jnp.where(valid,v,jnp.nan) for v in (w,q,2*m*pi*pf/w))


def from_wq2(energy,w,q2,*,mass,incident_mass,final_mass):
    """Inverse stationary map. Cosines outside [-1,1] remain visible."""
    e,w,q,m,mi,ml=jnp.broadcast_arrays(*map(jnp.asarray,(energy,w,q2,mass,incident_mass,final_mass)))
    valid=jnp.isfinite(e)&jnp.isfinite(w)&jnp.isfinite(q)&jnp.isfinite(m)&jnp.isfinite(mi)&jnp.isfinite(ml)
    valid &= (m>0)&(mi>=0)&(ml>=0)&(e>mi)&(w>0)
    ep=e-(w*w-m*m+q)/(2*jnp.where(m>0,m,1.));valid &= ep>ml
    pi=jnp.sqrt(jnp.where(e>mi,e*e-mi*mi,1.));pf=jnp.sqrt(jnp.where(ep>ml,ep*ep-ml*ml,1.))
    c=(2*e*ep-q-mi*mi-ml*ml)/(2*pi*pf)
    return jnp.where(valid,ep,jnp.nan),jnp.where(valid,c,jnp.nan)


def outgoing_density(parameters,energy,eprime,cosine,*,target_z,probe,constants,mass,incident_mass,final_mass):
    """Raw d²sigma/dEprime dcos(theta), GeV^-3 per A=1 target.

    Divide by2pi for per-steradian density. Singular lepton momentum endpoints
    are excluded. A finite point without a positive-W image is physical zero;
    native low-W/fit arithmetic failures and malformed inputs remain distinct.
    Geometry uses the explicit physical masses, never XML PM or MP.
    """
    e,ep,c,m,mi,ml=jnp.broadcast_arrays(*map(jnp.asarray,(energy,eprime,cosine,mass,incident_mass,final_mass)))
    valid=jnp.isfinite(e)&jnp.isfinite(ep)&jnp.isfinite(c)&jnp.isfinite(m)&jnp.isfinite(mi)&jnp.isfinite(ml)
    valid &= (m>0)&(mi>=0)&(ml>=0)&(e>mi)&(ep>ml)&(jnp.abs(c)<=1)
    w,q,jac=to_wq2(e,ep,c,mass=m,incident_mass=mi,final_mass=ml)
    mapped=valid&jnp.isfinite(w)&jnp.isfinite(q)&(q>=0)
    result=point.density(parameters,jnp.where(mapped,e,10.),jnp.where(mapped,w,1.232),jnp.where(mapped,q,.3),target_z=target_z,probe=probe,constants=constants)
    valid &= result.value_status!=Status.INVALID_INPUT
    value=jnp.where(mapped,result.value*jnp.where(mapped,jac,1.),0.)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    return point.Result(jnp.where(valid,value,jnp.nan),status,jnp.where(status>1,status,Status.UNQUALIFIED),jnp.nan)
