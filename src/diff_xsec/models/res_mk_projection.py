"""Free MK outgoing-lepton projection using native SPP isospin-mean masses.

GENIE b230cbdd SPPEventGenerator.cxx temporarily puts the struck nucleon on
the isospin-mean mass shell, then boosts the isobar final state to its rest
frame. The measure here is dEprime dcos(theta_l), with pion angles integrated.
No nuclear boosts, event-sampling normalization or optional energy cache.
"""
import jax.numpy as jnp
from . import res_mk as mk


def to_wq2(energy,eprime,cosine,*,final_mass,constants=mk.Constants()):
    """Return W, Q² and |d(W,Q²)/d(Eprime,cosine)|; open pprime>0 domain."""
    e,ep,c=jnp.asarray(energy),jnp.asarray(eprime),jnp.asarray(cosine)
    m=(constants.proton_mass+constants.neutron_mass)/2
    p2=ep*ep-final_mass*final_mass
    momentum=jnp.sqrt(jnp.where(p2>0,p2,1.))
    q2=2*e*(ep-momentum*c)-final_mass*final_mass
    w2=m*m+2*m*(e-ep)-q2
    w=jnp.sqrt(jnp.where(w2>0,w2,1.))
    valid=jnp.isfinite(e)&jnp.isfinite(ep)&jnp.isfinite(c)&jnp.isfinite(final_mass)&(e>0)&(ep>final_mass)&(final_mass>=0)&(jnp.abs(c)<=1)&(w2>0)
    valid &= jnp.isfinite(m)&(m>0)
    return tuple(jnp.where(valid,x,jnp.nan) for x in (w,q2,2*m*e*momentum/w))


def from_wq2(energy,w,q2,*,final_mass,constants=mk.Constants()):
    """Inverse mean-mass kinematics, returning outgoing energy and cosine."""
    e,w,q=jnp.asarray(energy),jnp.asarray(w),jnp.asarray(q2)
    m=(constants.proton_mass+constants.neutron_mass)/2
    ep=e-(w*w-m*m+q)/(2*m);p2=ep*ep-final_mass*final_mass
    momentum=jnp.sqrt(jnp.where(p2>0,p2,1.));cosine=(2*e*ep-q-final_mass*final_mass)/(2*jnp.where(e>0,e,1.)*momentum)
    valid=jnp.isfinite(e)&jnp.isfinite(w)&jnp.isfinite(q)&jnp.isfinite(final_mass)&jnp.isfinite(m)&(e>0)&(w>0)&(m>0)&(final_mass>=0)&(ep>final_mass)
    return jnp.where(valid,ep,jnp.nan),jnp.where(valid,cosine,jnp.nan)


def density(parameters,energy,eprime,cosine,*,channel,probe,branching,constants=mk.Constants(),pion_order=32,resonances=tuple(range(18)),author_code=False):
    """d²σ/dEprime dcos(theta_l), GeV^-3 per free hit nucleon.

    Finite points outside physical support are zero. The noninvertible
    pprime=0 surface is excluded (NaN), as are malformed inputs. A per-sr
    density is obtained by dividing this azimuth-inclusive result by 2π.
    """
    current,_=mk.channel_info(channel,probe);mf=mk.LEPTON_MASSES[abs(probe)] if current=='CC' else 0.
    e,ep,c=jnp.asarray(energy),jnp.asarray(eprime),jnp.asarray(cosine)
    valid=jnp.isfinite(e)&jnp.isfinite(ep)&jnp.isfinite(c)&(e>0)&(ep>=0)&(jnp.abs(c)<=1)&(ep!=mf)
    check=mk.density(parameters,20.,1.4,.3,0.,channel=channel,probe=probe,branching=branching,constants=constants,resonances=resonances,author_code=author_code)
    valid &= jnp.isfinite(check)
    w,q,jac=to_wq2(e,ep,c,final_mass=mf,constants=constants)
    mapped=valid&(ep>mf)&jnp.isfinite(w)&jnp.isfinite(q)&(q>=0)
    result=mk.inclusive_density(parameters,jnp.where(mapped,e,20.),jnp.where(mapped,w,1.4),jnp.where(mapped,q,.3),channel=channel,probe=probe,branching=branching,constants=constants,pion_order=pion_order,resonances=resonances,author_code=author_code)
    result=result*jnp.where(mapped,jac,1.)
    return jnp.where(valid,jnp.where(mapped,result,0.),jnp.nan)
