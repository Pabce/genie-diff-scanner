"""MAID density with the separately configured native RS line shape.

GENIE b230cbdd MAIDRESPXSec::BreitWignerRSOriginal/PassRSNativeWCut,
BaryonResUtils::BWNorm and BWFunc (GENIE Collaboration). The native first-use
normalization cache is represented by a fresh-configuration calculation;
its discrete Simpson count remains explicit. No cache-history equivalence.
"""
from dataclasses import replace
from typing import NamedTuple
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status
from . import maid_xsec,maid_rs_xsec,res_weak,res_em

WIDTH_KEYS=res_weak.WIDTH_KEYS
MEASURE=maid_xsec.MEASURE

class LineShape(NamedTuple):
    value: object
    normalization: object
    cap: object
    value_status: object
    gradient_status: object


def line_shape(width_parameters,w,maid_mass,*,resonance,count,constants,
               correction='LinearToW2RSNativeMatch',apply_cap=True):
    """Fresh native BWL/BWLGamma divided by its live ordinary-BWL norm.

    BaryonResUtils pole masses and widths enter the line shape and cap. The
    independent MAID resonance mass enters the convention correction only.
    Delta radiative widths always use pion exponent3, while the normalization
    uses the resonance's ordinary orbital exponent. Width-count cell crossings
    and exact cap ties are not ordinary derivative domains.
    """
    if set(width_parameters)!=set(WIDTH_KEYS):raise ValueError('Three explicit RS width controls required')
    if type(resonance) is not int or not 0<=resonance<18:raise ValueError('Static native resonance index required')
    if type(count) is not int or count<3 or count%2!=1:raise ValueError('Odd native Simpson count required')
    if type(apply_cap) is not bool:raise TypeError('Static cap selector required')
    allowed=('None','W2ToLinear2MDelta','LinearToW2OneOver2MDelta','W2ToLinear2W','LinearToW2OneOver2W','LinearToW2RSNativeMatch')
    if correction not in allowed:raise ValueError('Unknown line-shape correction')
    p={k:jnp.asarray(v) for k,v in width_parameters.items()};c=constants;w,mr=jnp.broadcast_arrays(*map(jnp.asarray,(w,maid_mass)))
    mass=c.masses[resonance];width=c.widths[resonance];mean=(c.proton_mass+c.neutron_mass)/2
    valid=jnp.isfinite(w)&(w>0)&jnp.isfinite(mr)&(mr>0)
    valid &= jnp.all(jnp.isfinite(jnp.asarray(list(p.values()))))&jnp.all(jnp.asarray(list(p.values()))>0)
    valid &= jnp.all(jnp.isfinite(jnp.asarray((mass,width,c.proton_mass,c.neutron_mass,c.neutral_pion_mass))))
    valid &= (width>0)&(c.proton_mass>0)&(c.neutron_mass>0)&(c.neutral_pion_mass>0)&(mass>mean+c.neutral_pion_mass)
    safe_w=jnp.where(valid,w,1.4);safe_mr=jnp.where(valid,mr,1.4)
    norm=res_weak.normalization(p,c,resonance,count)
    raw=res_weak.radiative_delta_line_shape(safe_w,mass,width,c) if res_weak.DELTA[resonance] else res_em.line_shape(safe_w,mass,width,res_em.ORBITAL[resonance],c)
    factor={'None':1.,'W2ToLinear2MDelta':2*safe_mr,'LinearToW2OneOver2MDelta':1/(2*safe_mr),'W2ToLinear2W':2*safe_w,'LinearToW2OneOver2W':1/(2*safe_w),'LinearToW2RSNativeMatch':safe_w/(2*safe_mr*safe_mr)}[correction]
    # MAID uses mutually exclusive IR branches. Do not import the distinct RS
    # XSec else-chain's extra general-width cap on IR0/IR2.
    cap=mass+p[WIDTH_KEYS[res_em.INDEX[resonance]]]*width
    value=raw*factor/norm
    supported=(w<=cap) if apply_cap else jnp.ones_like(w,dtype=bool)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~jnp.isfinite(norm)|(norm<=0)|~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,jnp.where(~supported|(value==0),Status.PHYSICAL_ZERO,Status.OK)))
    count_position=(cap-.001)/width+.5
    tie=(count_position==jnp.floor(count_position))|((w==cap)&apply_cap)
    gradient=jnp.where(status>1,status,jnp.where(tie,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED))
    return LineShape(jnp.where(status<=1,jnp.where(supported,value,0.),jnp.nan),norm,cap,status,gradient)


def density(parameters,res,provider,width_parameters,energy,w,q2,*,resonance,
            orbital,hit,probe,lepton_mass,constants,line_constants,count,
            options=maid_xsec.Options(correction='LinearToW2RSNativeMatch'),
            coefficients=None,has=(True,True,True),apply_width_scale=False,
            apply_p33_width_scale=False,selected=True,rs_source=None,pole_mass=None,
            q_convention='RSLab',apply_cap=True):
    """Raw named RSOriginal-BW MAID d²sigma/dW dQ², GeV^-5 per hit.

    The unchanged unweighted MAID response is multiplied by the live native
    RS line shape. The provider and MAID resonance namespaces stay separate.
    No RS fallback, nuclear fold or normalization-cache history is implied.
    """
    if not options.weight_bw:raise ValueError('This profile requires BreitWignerWeight')
    if resonance not in res_em.NAMES:raise ValueError('Unknown native resonance')
    if rs_source is not None and pole_mass is None:raise ValueError('RS provider requires explicit pole mass')
    index=res_em.NAMES.index(resonance)
    if orbital!=res_em.ORBITAL[index]:raise ValueError('Native orbital label mismatch')
    line=line_shape(width_parameters,w,res.mass,resonance=index,count=count,constants=line_constants,correction=options.correction,apply_cap=apply_cap)
    kwargs=dict(resonance=resonance,orbital=orbital,hit=hit,probe=probe,lepton_mass=lepton_mass,constants=constants,options=replace(options,weight_bw=False),selected=selected)
    point=maid_xsec if rs_source is None else maid_rs_xsec
    if rs_source is None:kwargs.update(coefficients=coefficients,has=has,apply_width_scale=apply_width_scale,apply_p33_width_scale=apply_p33_width_scale)
    else:kwargs.update(source=rs_source,pole_mass=pole_mass,q_convention=q_convention)
    child=point.density(parameters,res,provider,energy,w,q2,**kwargs)
    outside=(jnp.asarray(w)>line.cap)&apply_cap
    status=jnp.where((line.value_status==Status.INVALID_INPUT)|(child.value_status==Status.INVALID_INPUT),Status.INVALID_INPUT,
        jnp.where(line.value_status>1,line.value_status,jnp.where(outside,Status.PHYSICAL_ZERO,child.value_status)))
    value=child.value*line.value;transverse=child.transverse*line.value;longitudinal=child.longitudinal*line.value
    status=jnp.where((status<=1)&~jnp.isfinite(value)&~outside,Status.UNQUALIFIED,status)
    status=jnp.where((status<=1)&((value==0)|outside),Status.PHYSICAL_ZERO,status)
    value=jnp.where(outside,0.,value);accepted=status<=1
    gradient=jnp.where(accepted,jnp.where(line.gradient_status==Status.UNDEFINED_DERIVATIVE,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED),status)
    return maid_xsec.Result(jnp.where(accepted,value,jnp.nan),jnp.where(outside,0.,transverse),jnp.where(outside,0.,longitudinal),status,gradient)
