"""Developing named MAID electromagnetic resonance density, pure JAX.

Source: pinned GENIE b230cbdd MAIDRESPXSec, GENIE Collaboration. This module
retains its DirectAS/RSFBridge longitudinal convention and literal MAIDW2
widths. Resolved helicity inputs and resonance parameters are explicit;
native RS fallback/RSOriginal BW and owning total are separate profiles.
"""
from dataclasses import dataclass
from typing import NamedTuple
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status, Measure
from . import maid_helicity as helicity

MEASURE = Measure(('W', 'Q2'), 'GeV^-5', 'per_nucleon',
                  support_description='Stationary free named MAID RES EM density')


class ResonanceParameters(NamedTuple):
    mass: object
    width: object
    pion_branch: object
    two_pion_branch: object
    eta_branch: object
    damping: object


class Constants(NamedTuple):
    alpha: object
    proton_mass: object
    neutron_mass: object
    photon_test: object = 1e-6
    small_number: object = 1e-6
    q2_min: object = .02


@dataclass(frozen=True)
class Options:
    route: str = 'DirectAS'
    weight_bw: bool = True
    running_width: str = 'RSOriginal'
    total_width: str = 'PionOnly'
    correction: str = 'None'
    pion_numerator: bool = False
    use_two_pion: bool = False
    use_eta: bool = False
    eta_damping: bool = False
    eta_mass_over_w: bool = True
    use_join: bool = True

    def __post_init__(self):
        if self.route not in ('DirectAS', 'RSFBridge'):
            raise NotImplementedError('Explicit DirectAS or RSFBridge profile required')
        if self.running_width not in ('RSOriginal', 'MAID2007'):
            raise NotImplementedError('Unsupported MAIDW2 running-width selector')
        if self.total_width not in ('PionOnly', 'FullMAID'):
            raise NotImplementedError('Unsupported total-width selector')
        if self.correction not in ('None', 'W2ToLinear2MDelta', 'LinearToW2OneOver2MDelta',
                'W2ToLinear2W', 'LinearToW2OneOver2W', 'LinearToW2RSNativeMatch'):
            raise NotImplementedError('Unknown BW convention')
        for key in ('weight_bw', 'pion_numerator', 'use_two_pion', 'use_eta',
                    'eta_damping', 'eta_mass_over_w', 'use_join'):
            if type(getattr(self, key)) is not bool:
                raise TypeError('Native boolean selectors must be static bools')


class Result(NamedTuple):
    value: object
    transverse: object
    longitudinal: object
    value_status: object
    gradient_status: object


def _sqrt_positive(x):
    return jnp.where(x > 0, jnp.sqrt(jnp.where(x > 0, x, 1.)), 0.)


def meson_momentum(w, mass, meson_mass):
    """Literal native Kallen expression, including its subthreshold branch."""
    w2=w*w; m2=mass*mass; p2=meson_mass*meson_mass
    rad=w2*w2+m2*m2+p2*p2-2*(w2*m2+w2*p2+m2*p2)
    allowed=(w>0)&(mass>0)&(meson_mass>0)
    return jnp.where(allowed, _sqrt_positive(rad)/(2*jnp.where(w>0,w,1.)), 0.)


def widths(res, w, mass, *, orbital, pion_mass, eta_mass, options):
    """Owning GammaRunning/Pi/2Pi/Eta/Total, before the line-shape numerator."""
    mr,wr,bp,b2,be,xr=res
    qp=meson_momentum(w,mass,pion_mass);qpr=meson_momentum(mr,mass,pion_mass)
    on=(w>0)&(mr>0)&(wr>0)&(qp>0)&(qpr>0)
    ratio=qp/jnp.where(qpr>0,qpr,1.)
    running=wr*ratio**(2*orbital+1)
    if options.running_width=='MAID2007':
        barrier=jnp.where(xr>0,((qpr*qpr+xr*xr)/jnp.where(qp*qp+xr*xr>0,qp*qp+xr*xr,1.))**orbital,1.) if orbital>0 else 1.
        running=running*mr/jnp.where(w>0,w,1.)*barrier
    running=jnp.where(on,running,0.)
    pi=jnp.where((bp>0)&(running>0),bp*running,0.)
    q2=meson_momentum(w,mass,2*pion_mass);q2r=meson_momentum(mr,mass,2*pion_mass)
    two_on=(b2>0)&(w>0)&(mr>0)&(wr>0)&(q2>0)&(q2r>0)
    barrier=jnp.where(xr>0,((q2r*q2r+xr*xr)/jnp.where(q2*q2+xr*xr>0,q2*q2+xr*xr,1.))**(orbital+2),1.)
    two=b2*wr*(q2/jnp.where(q2r>0,q2r,1.))**(2*orbital+4)*barrier
    two=jnp.where(two_on,two,0.)
    qe=meson_momentum(w,mass,eta_mass);qer=meson_momentum(mr,mass,eta_mass)
    eta_on=(be>0)&(w>0)&(mr>0)&(wr>0)&(qe>0)&(qer>0)
    eta=be*wr*(qe/jnp.where(qer>0,qer,1.))**(2*orbital+1)
    if options.eta_damping and orbital>0:
        eta=eta*jnp.where(xr>0,((qer*qer+xr*xr)/jnp.where(qe*qe+xr*xr>0,qe*qe+xr*xr,1.))**orbital,1.)
    if options.eta_mass_over_w:eta=eta*mr/jnp.where(w>0,w,1.)
    eta=jnp.where(eta_on,eta,0.)
    total=running if options.total_width=='PionOnly' else pi+(two if options.use_two_pion else 0.)+(eta if options.use_eta else 0.)
    return running,pi,two,eta,total


def breit_wigner(res,w,mass,*,orbital,pion_mass,eta_mass,options):
    _,pi,_,_,total=widths(res,w,mass,orbital=orbital,pion_mass=pion_mass,eta_mass=eta_mass,options=options)
    numerator=pi if options.pion_numerator else total
    active=(numerator>0)&(total>0);mr=res.mass
    denom=(w*w-mr*mr)**2+mr*mr*total*total
    value=jnp.where(active,mr*numerator/(jnp.pi*jnp.where(active,denom,1.)),0.)
    correction={'None':1.,'W2ToLinear2MDelta':2*mr,'LinearToW2OneOver2MDelta':1/(2*mr),
                'W2ToLinear2W':2*w,'LinearToW2OneOver2W':1/(2*w),
                'LinearToW2RSNativeMatch':w/(2*mr*mr)}[options.correction]
    return value*correction


def support(constants,energy,w,q2,*,mass,lepton_mass):
    """Native stationary EM KPhaseSpace support; not a repaired massive flux."""
    c=constants;ml2=lepton_mass*lepton_mass;s=mass*mass+2*mass*energy+ml2
    root=_sqrt_positive(s);wmin=c.neutron_mass+c.photon_test
    wmax=root-lepton_mass
    aux=.5*(s-mass*mass-ml2)/jnp.where(s>0,s,1.)
    a=s+ml2-w*w;b=_sqrt_positive(a*a-4*s*ml2)
    high=jnp.maximum(0.,-ml2+aux*(a+b));low=jnp.maximum(c.q2_min,jnp.maximum(0.,-ml2+aux*(a-b)))
    threshold=jnp.maximum(0.,(((c.proton_mass+c.neutron_mass)/2+c.photon_test+lepton_mass)**2-mass*mass)/(2*mass))
    return (energy>threshold)&(wmax>wmin)&(w>=wmin+c.small_number)&(w<=wmax-c.small_number)&(high>=low)&(q2>=low)&(q2<=high)


def density(parameters,res,provider,energy,w,q2,*,resonance,orbital,hit,probe,
            lepton_mass,constants,options=Options(),coefficients=None,
            has=(True,True,True),apply_width_scale=False,apply_p33_width_scale=False,
            selected=True):
    """Raw per-hit d²sigma/dW dQ², all derivative statuses unqualified.

    First profile uses MAIDW2, no RS-native cap and no fallback. ``selected``
    represents the actual static resonance-name list. Missing helicity input
    gives the native no-fallback zero, distinct from malformed coefficients.
    Model parameters are RES-EM-XSecScale, Wcut, PionMass and EtaNMass;
    ``res`` contains the six actual resolved per-resonance values. Provider
    DeltaMass is a separate XML namespace and must not be silently aliased.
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
    amplitudes=helicity.compute(provider,ws,qs,m,resonance=resonance,coefficients=coefficients,
        has=has,alpha=c.alpha,apply_width_scale=apply_width_scale,apply_p33_width_scale=apply_p33_width_scale)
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
