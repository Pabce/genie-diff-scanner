"""Stationary outgoing-lepton projection of explicit named MAID densities.

GENIE b230cbdd MAIDRESPXSec::XSec and KineUtils::Jacobian WQ2/Tlctl.
Physical incident/final/hit masses are distinct from MAID resonance and
provider masses. No moving target, angular bin or nuclear fold is implied.
"""
from typing import NamedTuple
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status,Measure
from . import maid_xsec,maid_rs_xsec

MEASURE=Measure(('Eprime','costheta_l'),'GeV^-3','per_nucleon')

class Result(NamedTuple):
    value: object
    value_status: object
    gradient_status: object
    error: object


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


def outgoing_density(parameters,res,provider,energy,eprime,cosine,*,resonance,
                     orbital,hit,probe,incident_mass,final_mass,constants,
                     options=maid_xsec.Options(),coefficients=None,has=(True,True,True),
                     apply_width_scale=False,apply_p33_width_scale=False,selected=True,
                     rs_source=None,pole_mass=None,q_convention='RSLab'):
    """Raw d²sigma/dEprime dcos, GeV^-3 per free selected nucleon.

    Divide by2pi for per-steradian density. Singular momentum endpoints are
    invalid. Native missing-provider zeros and arithmetic failures retain their
    point status. RS selection is static and requires an explicit pole mass.
    """
    if hit not in (2212,2112):raise ValueError('Explicit stationary p/n hit required')
    if rs_source is not None and pole_mass is None:raise ValueError('RS provider requires explicit pole mass')
    e,ep,c,mi,ml=jnp.broadcast_arrays(*map(jnp.asarray,(energy,eprime,cosine,incident_mass,final_mass)))
    mass=jnp.asarray(constants.proton_mass if hit==2212 else constants.neutron_mass)
    valid=jnp.isfinite(e)&jnp.isfinite(ep)&jnp.isfinite(c)&jnp.isfinite(mi)&jnp.isfinite(ml)&jnp.isfinite(mass)
    valid &= (mass>0)&(mi>=0)&(ml>=0)&(e>mi)&(ep>ml)&(jnp.abs(c)<=1)
    w,q,jac=to_wq2(e,ep,c,mass=mass,incident_mass=mi,final_mass=ml)
    mapped=valid&jnp.isfinite(w)&jnp.isfinite(q)&(q>=0)
    args=dict(resonance=resonance,orbital=orbital,hit=hit,probe=probe,lepton_mass=ml,
              constants=constants,options=options,selected=selected)
    point=maid_xsec if rs_source is None else maid_rs_xsec
    if rs_source is None:
        args.update(coefficients=coefficients,has=has,apply_width_scale=apply_width_scale,
                    apply_p33_width_scale=apply_p33_width_scale)
    else:args.update(source=rs_source,pole_mass=pole_mass,q_convention=q_convention)
    child=point.density(parameters,res,provider,jnp.where(mapped,e,10.),
                        jnp.where(mapped,w,1.4),jnp.where(mapped,q,.3),**args)
    valid &= child.value_status!=Status.INVALID_INPUT
    value=jnp.where(mapped,child.value*jnp.where(mapped,jac,1.),0.)
    child_failed=mapped&(child.value_status>Status.PHYSICAL_ZERO)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(child_failed,child.value_status,
        jnp.where(~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,
                  jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK))))
    accepted=status<=Status.PHYSICAL_ZERO
    return Result(jnp.where(accepted,value,jnp.nan),status,
                  jnp.where(accepted,Status.UNQUALIFIED,status),jnp.full_like(value,jnp.nan))
