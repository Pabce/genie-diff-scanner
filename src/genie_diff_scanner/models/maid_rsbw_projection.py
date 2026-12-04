"""Stationary outgoing projection of named MAID RSOriginal-width densities.

GENIE b230cbdd MAIDRESPXSec::XSec and KineUtils::Jacobian WQ2/Tlctl
(GENIE Collaboration). Physical masses and map are independent of the live
MAID/provider controls and the separately configured RS normalization.
"""
import jax.numpy as jnp
from ..core.contracts import Status
from . import maid_xsec, maid_rsbw, maid_projection

MEASURE=maid_projection.MEASURE
Result=maid_projection.Result
to_wq2=maid_projection.to_wq2
from_wq2=maid_projection.from_wq2


def outgoing_density(parameters,res,provider,width_parameters,energy,eprime,cosine,
                     *,resonance,orbital,hit,probe,incident_mass,final_mass,
                     constants,line_constants,count,
                     options=maid_xsec.Options(correction='LinearToW2RSNativeMatch'),
                     coefficients=None,has=(True,True,True),apply_width_scale=False,
                     apply_p33_width_scale=False,selected=True,rs_source=None,
                     pole_mass=None,q_convention='RSLab',apply_cap=True):
    """Raw d²sigma/dEprime dcos, GeV^-3 per free hit nucleon.

    The positive physical Jacobian multiplies the complete owning child once.
    Native width/cap and provider failure statuses remain visible. Singular
    physical momentum endpoints are invalid; native normalization count and
    interface-cell qualification is inherited only through explicit receipts.
    """
    if hit not in (2212,2112): raise ValueError('Explicit stationary p/n hit required')
    e,ep,c,mi,ml=jnp.broadcast_arrays(*map(jnp.asarray,(energy,eprime,cosine,incident_mass,final_mass)))
    mass=jnp.asarray(constants.proton_mass if hit==2212 else constants.neutron_mass)
    valid=jnp.isfinite(e)&jnp.isfinite(ep)&jnp.isfinite(c)&jnp.isfinite(mi)&jnp.isfinite(ml)&jnp.isfinite(mass)
    valid &= (mass>0)&(mi>=0)&(ml>=0)&(e>mi)&(ep>ml)&(jnp.abs(c)<=1)
    # Keep arithmetic failure distinct from a finite point outside support.
    # The shared map masks W²<=0 and nonfinite W² alike; inspect the unmasked
    # invariants before deciding whether that absence is a physical zero.
    pi2=e*e-mi*mi;pf2=ep*ep-ml*ml
    pi=jnp.sqrt(jnp.where(valid,pi2,1.));pf=jnp.sqrt(jnp.where(valid,pf2,1.))
    raw_q=2*(e*ep-pi*pf*c)-mi*mi-ml*ml
    raw_w2=mass*mass+2*mass*(e-ep)-raw_q
    finite_map=jnp.isfinite(pi2)&jnp.isfinite(pf2)&jnp.isfinite(raw_q)&jnp.isfinite(raw_w2)
    w,q,jac=to_wq2(e,ep,c,mass=mass,incident_mass=mi,final_mass=ml)
    mapped=valid&jnp.isfinite(w)&jnp.isfinite(q)&(q>=0)
    child=maid_rsbw.density(parameters,res,provider,width_parameters,
        jnp.where(mapped,e,10.),jnp.where(mapped,w,1.4),jnp.where(mapped,q,.3),
        resonance=resonance,orbital=orbital,hit=hit,probe=probe,lepton_mass=ml,
        constants=constants,line_constants=line_constants,count=count,options=options,
        coefficients=coefficients,has=has,apply_width_scale=apply_width_scale,
        apply_p33_width_scale=apply_p33_width_scale,selected=selected,rs_source=rs_source,
        pole_mass=pole_mass,q_convention=q_convention,apply_cap=apply_cap)
    valid &= child.value_status!=Status.INVALID_INPUT
    value=jnp.where(mapped,child.value*jnp.where(mapped,jac,1.),0.)
    failed=mapped&(child.value_status>Status.PHYSICAL_ZERO)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~finite_map,Status.UNQUALIFIED,jnp.where(failed,child.value_status,
        jnp.where(~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,
                  jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))))
    accepted=status<=Status.PHYSICAL_ZERO
    gradient=jnp.where(accepted,jnp.where(mapped,child.gradient_status,Status.UNQUALIFIED),status)
    return Result(jnp.where(accepted,value,jnp.nan),status,gradient,jnp.full_like(value,jnp.nan))
