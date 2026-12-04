"""Developing fresh stationary MAID RSOriginal-width density integral.

GENIE b230cbdd MAIDRESPXSec and MAIDRESXSecFast (GENIE Collaboration).
Unlike MAIDW2, the Delta radiative line is nonzero below pion threshold. The
lower endpoint is the owning native W limit, without a pion-threshold trim.
The native normalization count/cache and a fresh deterministic total are
explicit separate inputs/profiles; no default adaptive/cache equivalence.
"""
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status,Measure
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from . import maid_rsbw,maid_xsec,res_em
from .maid_integrals import Result,_q2_bounds
from .res_mk_panels import continuous_panels

MEASURE=Measure((),'GeV^-2','per_nucleon',kind='integral',support_description='regular fresh stationary MAID RSOriginal width WQ2 integral')


def regular_total(parameters,res,provider,width_parameters,energy,*,resonance,
                  orbital,hit,probe,lepton_mass,constants,line_constants,count,
                  options=maid_xsec.Options(correction='LinearToW2RSNativeMatch'),
                  coefficients=None,has=(True,True,True),apply_width_scale=False,
                  apply_p33_width_scale=False,selected=True,rs_source=None,
                  pole_mass=None,q_convention='RSLab',apply_cap=True,
                  w_order=24,q_order=32):
    """Raw dW dQ² integral on a sufficient regular stationary chart.

    The live upper endpoint is min(Wcut, native RS width cap). Both endpoints
    must lie in the ordinary native physical W support; the configured Q²
    floor must dominate the kinematic lower limit throughout this interval.
    Count changes, width-cap/Wcut ties, empty-support openings and unsupported
    charts do not receive an ordinary derivative qualification. General raw
    gradients and numerical errors remain unqualified/NaN.
    """
    if not options.weight_bw or not options.use_join:
        raise NotImplementedError('Regular fresh RS BW total requires weighted line and active DR join')
    if type(apply_cap) is not bool:raise TypeError('Static native cap selector required')
    if resonance not in res_em.NAMES:raise ValueError('Explicit native resonance required')
    if jnp.ndim(energy)!=0 or jnp.ndim(lepton_mass)!=0:raise ValueError('Scalar energy/lepton mass required')
    ux,uw=gauss_legendre(w_order);vx,vw=gauss_legendre(q_order)
    e=jnp.asarray(energy);ml=jnp.asarray(lepton_mass)
    c=maid_xsec.Constants(*map(jnp.asarray,constants));res=maid_xsec.ResonanceParameters(*map(jnp.asarray,res))
    p={k:jnp.asarray(v) for k,v in parameters.items()};wp={k:jnp.asarray(v) for k,v in width_parameters.items()}
    args=dict(resonance=resonance,orbital=orbital,hit=hit,probe=probe,lepton_mass=ml,
              constants=c,line_constants=line_constants,count=count,options=options,
              coefficients=coefficients,has=has,apply_width_scale=apply_width_scale,
              apply_p33_width_scale=apply_p33_width_scale,selected=selected,
              rs_source=rs_source,pole_mass=pole_mass,q_convention=q_convention,apply_cap=apply_cap)
    preflight=maid_rsbw.density(p,res,provider,wp,e,1.4,.3,**args)
    valid=(preflight.value_status!=Status.INVALID_INPUT)&jnp.isfinite(e)&(e>0)&jnp.isfinite(ml)&(ml>=0)
    valid &= jnp.all(jnp.isfinite(jnp.asarray(c)))&jnp.all(jnp.asarray(c)>0)
    valid &= jnp.all(jnp.isfinite(jnp.asarray(list(p.values()))))&jnp.all(jnp.isfinite(jnp.asarray(list(wp.values()))))
    m=c.proton_mass if hit==2212 else c.neutron_mass;index=res_em.NAMES.index(resonance)
    pole=line_constants.masses[index];width=line_constants.widths[index]
    cap=pole+wp[maid_rsbw.WIDTH_KEYS[res_em.INDEX[index]]]*width
    low=c.neutron_mass+c.photon_test+c.small_number
    high=jnp.minimum(p['Wcut'],cap) if apply_cap else p['Wcut']
    nonempty=high>low;s=m*m+2*m*e+ml*ml
    wmax=jnp.sqrt(jnp.where(s>0,s,1.))-ml-c.small_number
    qlow,qhigh=_q2_bounds(e,high,m,ml)
    hand=2*e*(2*m*e-high*high+m*m)/(m+2*e)
    threshold=jnp.maximum(0.,(((c.proton_mass+c.neutron_mass)/2+c.photon_test+ml)**2-m*m)/(2*m))
    finite_geometry=jnp.all(jnp.isfinite(jnp.asarray((low,high,cap,s,wmax,qlow,qhigh,hand,threshold))))
    domain=finite_geometry&(preflight.value_status<=Status.PHYSICAL_ZERO)&((~nonempty)|((low>m)&(high<wmax)&(e>threshold)&(qlow<c.q2_min)&(jnp.minimum(qhigh,hand)>c.q2_min)))
    work=valid&domain&nonempty
    wl=jnp.where(work,low,1.);wh=jnp.where(work,high,1.7)
    mean=(line_constants.proton_mass+line_constants.neutron_mass)/2
    resolution=jnp.concatenate((pole+width*jnp.asarray([-4.,-2.,-1.,0.,1.,2.,4.]),jnp.asarray([mean,mean+line_constants.neutral_pion_mass])))
    edges=continuous_panels(wl,wh,jnp.empty(0),resolution)
    def panel(pair):
        a,b=pair;span=b-a
        def calculate(_):
            w=a+span*ux*ux;ww=2*span*ux*uw
            _,native_hi=_q2_bounds(e,w,m,ml)
            hand_hi=2*e*(2*m*e-w*w+m*m)/(m+2*e)
            qhi=jnp.minimum(native_hi,hand_hi);logwidth=jnp.log(qhi/c.q2_min)
            q=c.q2_min*jnp.exp(logwidth[:,None]*vx[None,:]);qw=q*logwidth[:,None]*vw[None,:]
            child=maid_rsbw.density(p,res,provider,wp,e,w[:,None],q,**args)
            return jnp.sum(ww[:,None]*qw*child.value),jnp.all(child.value_status<=Status.PHYSICAL_ZERO),jnp.any(child.value_status==Status.INVALID_INPUT)
        return jax.lax.cond(span>0,calculate,lambda _:(jnp.asarray(0.),jnp.asarray(True),jnp.asarray(False)),None)
    def calculate(_):
        values,good,bad=jax.lax.map(jax.checkpoint(panel),jnp.stack((edges[:-1],edges[1:]),axis=1))
        return jnp.sum(values),jnp.all(good),jnp.any(bad)
    value,good,bad=jax.lax.cond(work,calculate,lambda _:(jnp.asarray(0.),jnp.asarray(True),jnp.asarray(False)),None)
    status=jnp.where(~valid|bad,Status.INVALID_INPUT,jnp.where(~domain|~good|~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    count_position=(cap-.001)/width+.5
    tie=(count_position==jnp.floor(count_position))|(high==low)|((p['Wcut']==cap)&apply_cap)
    gradient=jnp.where(status<=1,jnp.where(tie,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED),status)
    return Result(jnp.where(status<=1,value,jnp.nan),status,gradient,jnp.asarray(jnp.nan))
