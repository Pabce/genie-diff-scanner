"""Developing fresh MAIDW2 total on an explicit regular stationary domain.

GENIE b230cbdd MAIDRESXSecFast::IntegrateDirect integrates the owning WQ2
density. This rule retains that measure and its live model Wcut; native cache,
BreitWignerNorm caps and adaptive-integrator numerics are separate profiles.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status,Measure
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from . import maid_xsec,maid_rs_xsec
from .res_mk_panels import continuous_panels

MEASURE=Measure((),'GeV^-2','per_nucleon',kind='integral',support_description='regular fresh MAIDW2 WQ2 density integral')

class Result(NamedTuple):
    value: object
    value_status: object
    gradient_status: object
    error: object


def _q2_bounds(energy,w,mass,lepton_mass):
    """Literal stationary native EM limits, before the configured Q2 floor."""
    ml2=lepton_mass*lepton_mass;s=mass*mass+2*mass*energy+ml2
    a=s+ml2-w*w;rad=a*a-4*s*ml2
    b=jnp.where(rad>0,jnp.sqrt(jnp.where(rad>0,rad,1.)),0.)
    aux=mass*energy/jnp.where(s>0,s,1.)
    return jnp.maximum(0.,-ml2+aux*(a-b)),jnp.maximum(0.,-ml2+aux*(a+b))


def regular_total(parameters,res,provider,energy,*,resonance,orbital,hit,probe,
                  lepton_mass,constants,options=maid_xsec.Options(),coefficients=None,
                  has=(True,True,True),apply_width_scale=False,apply_p33_width_scale=False,
                  selected=True,rs_source=None,pole_mass=None,q_convention='RSLab',
                  w_order=24,q_order=32):
    """Raw fresh per-resonance integral, GeV^-2 on a checked regular domain.

    Requires weighted MAIDW2/PionOnly, active DR join, pole above the physical
    pion threshold, pion threshold above native Wmin, Wcut below native Wmax,
    and the configured Q2 floor strictly above the largest kinematic lower
    bound. These sufficient conditions define the current numerical profile.
    The literal pion pseudothreshold must also lie at or below native Wmin,
    including when the high-W branch is empty. An empty valid support is zero;
    an unsupported domain is NaN with
    UNQUALIFIED status. No numerical error or gradient certificate is implied.
    """
    if not options.weight_bw or not options.use_join or options.total_width!='PionOnly':
        raise NotImplementedError('Regular total requires weighted PionOnly MAIDW2 with DR join')
    if hit not in (2212,2112):raise ValueError('Explicit stationary p/n hit required')
    if rs_source is not None and pole_mass is None:raise ValueError('RS provider requires an explicit pole mass')
    if jnp.ndim(energy)!=0 or jnp.ndim(lepton_mass)!=0:raise ValueError('Scalar energy and lepton mass required')
    ux,uw=gauss_legendre(w_order);vx,vw=gauss_legendre(q_order)
    e=jnp.asarray(energy);ml=jnp.asarray(lepton_mass)
    c=maid_xsec.Constants(*map(jnp.asarray,constants));res=maid_xsec.ResonanceParameters(*map(jnp.asarray,res))
    m=c.proton_mass if hit==2212 else c.neutron_mass
    p={key:jnp.asarray(value) for key,value in parameters.items()}
    args=dict(resonance=resonance,orbital=orbital,hit=hit,probe=probe,lepton_mass=ml,
              constants=c,options=options,selected=selected)
    point=maid_xsec if rs_source is None else maid_rs_xsec
    if rs_source is None:args.update(coefficients=coefficients,has=has,apply_width_scale=apply_width_scale,apply_p33_width_scale=apply_p33_width_scale)
    else:args.update(source=rs_source,pole_mass=pole_mass,q_convention=q_convention)
    preflight=point.density(p,res,provider,e,1.4,.3,**args)
    valid=(preflight.value_status!=Status.INVALID_INPUT)&jnp.isfinite(e)&(e>0)&jnp.isfinite(ml)&(ml>=0)
    valid &= jnp.all(jnp.isfinite(jnp.asarray(c)))&jnp.all(jnp.asarray(c)>0)
    valid &= jnp.all(jnp.isfinite(jnp.asarray(res)))&(res.mass>0)&(res.width>0)
    valid &= jnp.all(jnp.isfinite(jnp.asarray(list(p.values()))))&(p['PionMass']>0)
    low=m+p['PionMass'];high=p['Wcut'];nonempty=high>low
    s=m*m+2*m*e+ml*ml
    wmax=jnp.sqrt(jnp.where(s>0,s,1.))-ml-c.small_number
    qlo_edge,qhi_edge=_q2_bounds(e,high,m,ml)
    hand_edge=2*e*(2*m*e-high*high+m*m)/(m+2*e)
    threshold=jnp.maximum(0.,(((c.proton_mass+c.neutron_mass)/2+c.photon_test+ml)**2-m*m)/(2*m))
    no_pseudothreshold_overlap=jnp.abs(m-p['PionMass'])<=c.neutron_mass+c.photon_test+c.small_number
    domain=no_pseudothreshold_overlap&((~nonempty)|((low>c.neutron_mass+c.photon_test+c.small_number)&(res.mass>low)
        &(high<wmax)&(e>threshold)&(qlo_edge<c.q2_min)&(jnp.minimum(qhi_edge,hand_edge)>c.q2_min)))
    work=valid&domain&nonempty
    wl=jnp.where(work,low,1.1);wh=jnp.where(work,high,1.7)
    resolution=res.mass+res.width*jnp.asarray([-4.,-2.,-1.,0.,1.,2.,4.])
    edges=continuous_panels(wl,wh,jnp.empty(0),resolution)
    def panel(pair):
        a,b=pair;width=b-a
        def calculate(_):
            w=a+width*ux*ux;ww=2*width*ux*uw
            _,native_hi=_q2_bounds(e,w,m,ml)
            hand_hi=2*e*(2*m*e-w*w+m*m)/(m+2*e)
            qhi=jnp.minimum(native_hi,hand_hi);logwidth=jnp.log(qhi/c.q2_min)
            q=c.q2_min*jnp.exp(logwidth[:,None]*vx[None,:]);qw=vw[None,:]*q*logwidth[:,None]
            child=point.density(p,res,provider,e,w[:,None],q,**args)
            return jnp.sum(ww[:,None]*qw*child.value),jnp.all(child.value_status<=Status.PHYSICAL_ZERO),jnp.any(child.value_status==Status.INVALID_INPUT)
        return jax.lax.cond(width>0,calculate,lambda _:(jnp.asarray(0.),jnp.asarray(True),jnp.asarray(False)),None)
    def calculate(_):
        values,good,invalid=jax.lax.map(jax.checkpoint(panel),jnp.stack((edges[:-1],edges[1:]),axis=1))
        return jnp.sum(values),jnp.all(good),jnp.any(invalid)
    value,good,invalid=jax.lax.cond(work,calculate,lambda _:(jnp.asarray(0.),jnp.asarray(True),jnp.asarray(False)),None)
    status=jnp.where(~valid|invalid,Status.INVALID_INPUT,jnp.where(~domain|~good|~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    return Result(jnp.where(status<=Status.PHYSICAL_ZERO,value,jnp.nan),status,jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status),jnp.asarray(jnp.nan))
