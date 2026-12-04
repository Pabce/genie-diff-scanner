"""Developing stationary physical-mass projection of nuclear Bosted density.

GENIE b230cbdd BostedChristyEMPXSec plus KineUtils::Jacobian WQ2/Tlctl.
The physical stationary hit mass is independent of the explicit fit masses.
No nuclear motion average, outgoing bin or native total is supplied here.
"""
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status
from . import bosted_christy_projection as geometry
from . import bosted_christy_nuclear_xsec as point
from .bosted_christy_xsec import Result


def outgoing_density(parameters,energy,eprime,cosine,*,mass_number,charge,
                     probe,use_mec,constants,tables,mass,incident_mass,final_mass):
    """Raw d²sigma/dEprime dcos(theta), GeV^-3 per nucleus.

    Divide by2pi for per-steradian density. The native fit already includes
    the per-nucleus composition. Geometry uses the physical stationary hit
    mass; native XML PM/MP/AM/MD remain independent fit parameters.
    """
    e,ep,c,m,mi,ml=jnp.broadcast_arrays(*map(jnp.asarray,(energy,eprime,cosine,mass,incident_mass,final_mass)))
    valid=jnp.isfinite(e)&jnp.isfinite(ep)&jnp.isfinite(c)&jnp.isfinite(m)&jnp.isfinite(mi)&jnp.isfinite(ml)
    valid &= (m>0)&(mi>=0)&(ml>=0)&(e>mi)&(ep>ml)&(jnp.abs(c)<=1)
    w,q,jac=geometry.to_wq2(e,ep,c,mass=m,incident_mass=mi,final_mass=ml)
    mapped=valid&jnp.isfinite(w)&jnp.isfinite(q)&(q>=0)
    result=point.density(parameters,jnp.where(mapped,e,10.),jnp.where(mapped,w,1.3),jnp.where(mapped,q,.7),mass_number=mass_number,charge=charge,probe=probe,use_mec=use_mec,constants=constants,tables=tables)
    valid &= result.value_status!=Status.INVALID_INPUT
    value=jnp.where(mapped,result.value*jnp.where(mapped,jac,1.),0.)
    local=jnp.where(~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK))
    # Preserve a child's explicit unsupported disposition even for a finite
    # positive value; a coordinate change does not certify that child.
    local=jnp.where(mapped&(result.value_status>1),result.value_status,local)
    status=jnp.where(~valid,Status.INVALID_INPUT,local)
    return Result(jnp.where(valid,value,jnp.nan),status,jnp.where(status>1,status,Status.UNQUALIFIED),jnp.nan)
