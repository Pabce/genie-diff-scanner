"""Developing free MAID -> literal RS fallback composition.

GENIE b230cbdd MAIDRESPXSec::XSec: the fallback is returned directly after
owning process/phase/W-cut checks, before MAID flux, scale or multiplicity.
No numerical qualification follows merely from either child implementation.
"""
from typing import NamedTuple
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status
from . import maid_xsec,maid_helicity,res_rs_em,res_em

MEASURE=maid_xsec.MEASURE

class Result(NamedTuple):
    value:object
    value_status:object
    gradient_status:object
    used_fallback:object


def density(parameters,res,provider,fallback_parameters,energy,w,q2,*,resonance,
            orbital,hit,probe,lepton_mass,counts,constants=res_rs_em.Constants(),
            options=maid_xsec.Options(),fallback_options=res_rs_em.Options(),
            coefficients=None,has=(True,True,True),apply_width_scale=False,
            apply_p33_width_scale=False,selected=True):
    """Raw free MAIDW2/no-native-cap density with explicit ordinary provider.

    Parent and fallback XML namespaces are independent. Literal physical
    constants are shared, as in the native binary. No nuclear-fold, optional
    RSOriginal-BW parent, RS-provider parent or cached-total profile is implied.
    """
    if resonance not in res_em.NAMES:raise ValueError('Known static resonance required')
    c=maid_xsec.Constants(*(getattr(constants,k) for k in maid_xsec.Constants._fields))
    kwargs=dict(resonance=resonance,orbital=orbital,hit=hit,probe=probe,lepton_mass=lepton_mass,
                constants=c,options=options,coefficients=coefficients,has=has,
                apply_width_scale=apply_width_scale,apply_p33_width_scale=apply_p33_width_scale,selected=selected)
    parent=maid_xsec.density(parameters,res,provider,energy,w,q2,**kwargs)
    e,w,q=jnp.broadcast_arrays(*map(jnp.asarray,(energy,w,q2)));mass=c.proton_mass if hit==2212 else c.neutron_mass
    owner_support=maid_xsec.support(c,e,w,q,mass=mass,lepton_mass=lepton_mass)&(q>0)&selected
    if options.use_join:owner_support &= w<parameters['Wcut']
    ws=jnp.where(owner_support,w,1.4);qs=jnp.where(owner_support,q,.2)
    amp=maid_helicity.compute(provider,ws,qs,mass,resonance=resonance,coefficients=coefficients,has=has,
            alpha=c.alpha,apply_width_scale=apply_width_scale,apply_p33_width_scale=apply_p33_width_scale)
    dispatch=owner_support&(~amp.native_valid|((options.route=='RSFBridge')&(resonance!='P33(1232)')))
    child=res_rs_em.density(fallback_parameters,e,w,q,hit=hit,probe=probe,lepton_mass=lepton_mass,
            resonance=res_em.NAMES.index(resonance),counts=counts,constants=constants,options=fallback_options)
    status=jnp.where(parent.value_status==Status.INVALID_INPUT,Status.INVALID_INPUT,jnp.where(dispatch,child.value_status,parent.value_status))
    value=jnp.where(dispatch,child.value,parent.value)
    gradient=jnp.where(status>1,status,jnp.where(dispatch,child.gradient_status,parent.gradient_status))
    return Result(jnp.where(status<=1,value,jnp.nan),status,gradient,dispatch&(status!=Status.INVALID_INPUT))
