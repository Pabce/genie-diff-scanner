"""Developing literal named MAID density with separate RS/P33 providers.

GENIE b230cbdd MAIDRESPXSec and MAIDHelicityAmplModelEMp; GENIE Collaboration.
The frozen MAIDW2 width, support and response helpers retain their source
identities; this module adds only explicit alternative provider composition.
No ordinary-provider source or historical longitudinal convention is changed.
"""
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status
from . import maid_rs_helicity as helicity
from .maid_xsec import (MEASURE,ResonanceParameters,Constants,Options,Result,
                        support,breit_wigner,widths)


def density(parameters,res,provider,energy,w,q2,*,resonance,orbital,hit,probe,
            lepton_mass,constants,source,pole_mass,q_convention="RSLab",
            options=Options(),selected=True):
    """MAIDW2 response composed with explicit RSOriginal or P33 provider.

    The response/width/support arithmetic is copied exactly from maid_xsec's
    frozen named MAIDW2 profile; only the provider invocation differs. Static
    source and q_convention select separately qualified provider constructions.
    Native RSOriginal BW, fallback and width caps are separate unfinished paths.
    """
    if set(parameters)!= {'RES-EM-XSecScale','Wcut','PionMass','EtaNMass'}:
        raise ValueError('Four explicit resolved MAID density controls required')
    if hit not in (2212,2112) or probe not in (11,-11,13,-13,15,-15):
        raise ValueError('Explicit stationary charged-lepton p/n profile required')
    if type(orbital) is not int or orbital<0 or type(selected) is not bool:
        raise ValueError('Static nonnegative orbital and resonance selection required')
    if not isinstance(res,ResonanceParameters) or not isinstance(options,Options):
        raise TypeError('Explicit resonance parameters and selectors required')
    p={key:jnp.asarray(value) for key,value in parameters.items()}
    c=Constants(*map(jnp.asarray,constants));res=ResonanceParameters(*map(jnp.asarray,res))
    m=c.proton_mass if hit==2212 else c.neutron_mass
    e,w,q=jnp.broadcast_arrays(*map(jnp.asarray,(energy,w,q2)))
    valid=jnp.isfinite(e)&(e>0)&jnp.isfinite(w)&(w>0)&jnp.isfinite(q)&(q>=0)
    valid &= jnp.all(jnp.isfinite(jnp.asarray(c)))&jnp.all(jnp.asarray(c)>0)
    valid &= jnp.isfinite(lepton_mass)&(lepton_mass>=0)&jnp.all(jnp.isfinite(jnp.asarray(list(p.values()))))
    valid &= (p['RES-EM-XSecScale']>=0)&(p['PionMass']>0)&(p['EtaNMass']>0)
    valid &= jnp.all(jnp.isfinite(jnp.asarray(res)))&(res.mass>0)&(res.width>0)
    active=support(c,e,w,q,mass=m,lepton_mass=lepton_mass)&(q>0)&selected
    if options.use_join:active &= w<p['Wcut']
    if options.route=='RSFBridge' and resonance!='P33(1232)':active &= False
    ws=jnp.where(active,w,1.4);qs=jnp.where(active,q,.2);es=jnp.where(active,e,10.)
    amplitudes=helicity.compute(provider,ws,qs,m,resonance=resonance,neutron=hit==2112,
        source=source,pole_mass=pole_mass,alpha=c.alpha,q_convention=q_convention)
    valid &= amplitudes.value_status!=Status.INVALID_INPUT
    active &= amplitudes.native_valid
    mr=res.mass;kg=(ws*ws-m*m)/(2*m);kr=(mr*mr-m*m)/(2*m)
    qr2=((mr*mr-m*m+qs)/(2*m))**2+qs
    bw=breit_wigner(res,ws,m,orbital=orbital,pion_mass=p['PionMass'],eta_mass=p['EtaNMass'],options=options) if options.weight_bw else 1.
    a=amplitudes.values
    if options.route=='DirectAS':
        common=jnp.pi*(kr/kg)*2*m*bw
        sigt=common*(a[...,0]**2+a[...,1]**2)
        sigl=2*common*qs/qr2*(mr*mr/(m*m))*a[...,2]**2
        response_on=(kg>0)&(kr>0)&(qr2>0)
    else:
        pref=jnp.pi*(mr/m)*bw/kg
        left=.5*pref*(a[...,6]**2+a[...,4]**2)
        right=.5*pref*(a[...,5]**2+a[...,3]**2)
        scalar=.5*pref*qr2/qs*m*m/(mr*mr)*(a[...,8]**2+a[...,7]**2)
        bridge=4*jnp.pi*c.alpha*mr
        sigt=bridge*(left+right);sigl=bridge*2*scalar
        response_on=(kg>0)&(qr2>0)
    # Numeric failure is distinct from a missing native provider. Preserve it
    # before NaN comparisons can mask both responses as a physical zero.
    response_bad=active&response_on&((amplitudes.value_status==Status.UNQUALIFIED)
                                   |~jnp.isfinite(sigt)|~jnp.isfinite(sigl))
    active &= response_on&((sigt>0)|(sigl>0))
    nu=(ws*ws-m*m+qs)/(2*m);ep=es-nu
    sin2=qs/(4*es*jnp.where(ep>0,ep,1.))
    angle=(sin2>0)&(sin2<1)&(ep>0)
    tan2=sin2/jnp.where(angle,1-sin2,1.)
    epsilon=1/(1+2*(nu*nu+qs)/qs*tan2)
    flux=c.alpha/(2*jnp.pi**2)*(ep/es)*kg/(qs*jnp.where(epsilon<1,1-epsilon,1.))
    rate=flux*(sigt+epsilon*sigl)*ws*jnp.pi/(es*jnp.where(ep>0,ep,1.)*m)
    rate=jnp.maximum(0.,rate)*p['RES-EM-XSecScale']
    active &= angle&(epsilon<1)&(kg>0)
    finite=jnp.isfinite(rate)&jnp.isfinite(sigt)&jnp.isfinite(sigl)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(response_bad|(active&~finite),Status.UNQUALIFIED,
        jnp.where(~active|(rate==0),Status.PHYSICAL_ZERO,Status.OK)))
    accepted=(status==Status.OK)|(status==Status.PHYSICAL_ZERO)
    return Result(jnp.where(accepted,jnp.where(active,rate,0.),jnp.nan),
        jnp.where(response_on,sigt,0.),jnp.where(response_on,sigl,0.),status,
        jnp.where(status==Status.INVALID_INPUT,status,Status.UNQUALIFIED))
