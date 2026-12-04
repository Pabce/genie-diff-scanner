"""Standalone PattonCEvNS native-compatible recoil kernel and integrals.

GENIE b230cbdd Physics/Coherent/XSection/{PattonCEvNSPXSec,
NuclDensityMomentIntegrand,CEvNSXSec}.cxx defines this profile. In particular,
moments are integrals of rho*r^k dr, without an extra radial-volume r^2 factor;
and the native Radius(A) numeric value is used unchanged as an fm limit.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.models.nuclear_general import Target, density
from genie_diff_scanner.core.contracts import Measure, Prediction, Status


class Parameters(NamedTuple):
    upper_multiplier: float = 10.
    gf: float = 1.16639e-5
    hbarc: float = .1973269804
    # Native constants::kNucRo = 1.2 fm expressed in GeV^-1.
    radius_coefficient: float = 1.2/.1973269804
    q2_min: float = 1e-12


TA_MEASURE=Measure(('TA',),'GeV^-3','per_nucleus',support_description='Native recoil coordinate TA=Q2*E/(2*E*M+Q2)')
Q2_MEASURE=Measure(('Q2',),'GeV^-4','per_nucleus',support_description='Native kernel requires Q2>0; native total integrates [1e-12,4E^2]')
TOTAL_MEASURE=Measure((),'GeV^-2','per_nucleus',kind='total')


def _prediction(value,status,gradient):
    """One explicit component axis, preserving any trailing point axes."""
    values=jnp.asarray(value)[None,...]
    # A caller-supplied fixed rule has no a posteriori error estimate. Status
    # marks the input/physics domain only; convergence needs separate evidence.
    return Prediction(values,jnp.broadcast_to(status,values.shape),jnp.broadcast_to(gradient,values.shape),jnp.full_like(values,jnp.nan))


def density_moments(p,target,rule):
    """Four native 2*pi*integral rho*r^k dr moments for k=0,2,4,6."""
    rmax=p.upper_multiplier*p.radius_coefficient*target.a**.3333333
    r=rmax*rule.nodes
    powers=jnp.array([0,2,4,6])
    return 2*jnp.pi*rmax*jnp.sum(rule.weights[:,None]*density(r,target)[:,None]*r[:,None]**powers[None,:],axis=0)


def coefficients(p,moments):
    r2,r4,r6=moments[1:]/moments[0]
    return jnp.array([r2/(6*p.hbarc**2),r4/(120*p.hbarc**4),r6/(5040*p.hbarc**6)])


def neutron_form_factor(q2,target,coeff):
    a,b,c=coeff
    return (target.a-target.z)*jnp.maximum(0.,1-q2*a+q2*q2*b-q2*q2*q2*c)


def recoil_from_q2(energy,q2,mass):
    return q2*energy/(2*energy*mass+q2)


def q2_from_recoil(energy,recoil,mass):
    return 2*energy*mass*recoil/(energy-recoil)


def recoil_jacobian(energy,q2,mass):
    return 2*energy*energy*mass/(2*energy*mass+q2)**2


def _dta(p,target,mass,energy,q2,coeff):
    ta=recoil_from_q2(energy,q2,mass)
    kin=jnp.maximum(0.,mass*(2-2*ta/energy+(ta/energy)**2-mass*ta/energy**2))
    f=neutron_form_factor(q2,target,coeff)
    return p.gf*p.gf/(8*jnp.pi)*kin*f*f


def _valid(p,mass,energy,q2):
    return (jnp.all(jnp.isfinite(jnp.asarray(p)))&(p.upper_multiplier>0)&(p.gf>0)&(p.hbarc>0)&(p.radius_coefficient>0)&(p.q2_min>0)&jnp.isfinite(mass)&(mass>0)&jnp.isfinite(energy)&(energy>0)&jnp.isfinite(q2)&(q2>=0))


def differential(p,target,mass,energy,q2,rule,*,coordinate='Q2',probe_pdg=14):
    """Native checked kernel. q2=0 is native kinematic zero; negative is invalid.

    GENIE's CEvNS IsAllowed checks Q2>0, not its total-integral upper bound.
    This function therefore does not silently add Q2<=4E^2 to the native kernel.
    Fixed-rule numerical convergence is unassessed; errors are NaN, not zero.
    """
    if probe_pdg not in (12,-12,14,-14,16,-16):raise NotImplementedError('This CEvNS profile supports the six neutrino/antineutrino probes')
    if coordinate not in ('TA','Q2'):raise NotImplementedError('Native Patton coordinates are TA and Q2')
    m=density_moments(p,target,rule);c=coefficients(p,m)
    raw=_dta(p,target,mass,energy,q2,c)
    if coordinate=='Q2':raw=raw*recoil_jacobian(energy,q2,mass)
    valid=_valid(p,mass,energy,q2)&jnp.all(jnp.isfinite(m))&(m[0]>0)
    value=jnp.where(valid,jnp.where(q2>0,raw,0.),jnp.nan)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK))
    ta=recoil_from_q2(energy,q2,mass)
    kin=mass*(2-2*ta/energy+(ta/energy)**2-mass*ta/energy**2)
    # F_+^2 is C1 at its zero; the kinematic positive-part itself is not.
    gradient=jnp.where(~valid,Status.INVALID_INPUT,jnp.where((q2==0)|(kin==0),Status.UNDEFINED_DERIVATIVE,Status.OK))
    return _prediction(value,status,gradient)


@jax.custom_jvp
def form_factor_root(coeff):
    """Unique positive root of native moment polynomial; implicit derivative."""
    a,b,c=coeff
    hi=1+jnp.maximum(1/c,jnp.maximum(a/c,b/c))
    def step(_,bounds):
        lo,hi=bounds;mid=(lo+hi)/2;positive=1-a*mid+b*mid**2-c*mid**3>0
        return jnp.where(positive,mid,lo),jnp.where(positive,hi,mid)
    lo,hi=jax.lax.fori_loop(0,80,step,(jnp.asarray(0.),hi))
    return (lo+hi)/2


@form_factor_root.defjvp
def _root_jvp(primals,tangents):
    coeff,=primals;dc,=tangents;a,b,c=coeff;q=form_factor_root(coeff)
    dq=(q*dc[0]-q*q*dc[1]+q**3*dc[2])/(-a+2*b*q-3*c*q*q)
    return q,dq


def integral(p,target,mass,energy,moment_rule,q_rule,*,lower=None,upper=None):
    """Native Q2 total or finite Q2 bin, splitting at moving form-factor zero.

    A bin is intersected with the native total domain. The parameter-dependent
    root and integration endpoints remain inside AD. No form-factor smoothing.
    Fixed-rule numerical convergence is unassessed; errors are NaN, not zero.
    """
    moments=density_moments(p,target,moment_rule);coeff=coefficients(p,moments)
    lo=p.q2_min if lower is None else jnp.maximum(p.q2_min,lower)
    hi=4*energy*energy if upper is None else jnp.minimum(4*energy*energy,upper)
    hi=jnp.minimum(hi,form_factor_root(coeff));width=jnp.maximum(0.,hi-lo)
    q=lo+width*q_rule.nodes
    raw=width*jnp.dot(q_rule.weights,_dta(p,target,mass,energy,q,coeff)*recoil_jacobian(energy,q,mass))
    # CEvNSXSec::Integrate asserts a nonempty [q2_min,4E^2] interval.
    valid=_valid(p,mass,energy,p.q2_min)&(4*energy*energy>p.q2_min)&jnp.all(jnp.isfinite(moments))&(moments[0]>0)
    if lower is not None:valid=valid&jnp.isfinite(lower)&(lower>=0)
    if upper is not None:valid=valid&jnp.isfinite(upper)&(upper>=0)
    if lower is not None and upper is not None:valid=valid&(upper>=lower)
    value=jnp.where(valid,raw,jnp.nan)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK))
    gradient=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(hi==lo,Status.UNDEFINED_DERIVATIVE,Status.OK))
    return _prediction(value,status,gradient)


def recoil_bin(p,target,mass,energy,lower,upper,moment_rule,q_rule):
    """Finite native TA bin with analytic TA/Q2 transformation."""
    tmax=recoil_from_q2(energy,4*energy*energy,mass)
    a=jnp.clip(lower,0.,tmax);b=jnp.clip(upper,0.,tmax)
    result=integral(p,target,mass,energy,moment_rule,q_rule,lower=q2_from_recoil(energy,a,mass),upper=q2_from_recoil(energy,b,mass))
    valid=(lower>=0)&(upper>=lower)&jnp.isfinite(lower)&jnp.isfinite(upper)
    return Prediction(jnp.where(valid,result.values,jnp.nan),jnp.where(valid,result.value_status,Status.INVALID_INPUT),jnp.where(valid,result.gradient_status,Status.INVALID_INPUT),result.errors)


PARAMETER_DISPOSITIONS={
 'nuclear-density-moment-gsl-upper-limit':'active; changes every density moment and their ratios',
 'WeinbergAngle':'inactive_in_profile: native Fp=0 identically',
 'nuclear-density-moment-gsl-rel-tol':'numerical convergence control',
 'nuclear-density-moment-gsl-abs-tol':'numerical convergence control',
 'nuclear-density-moment-gsl-max-eval':'numerical convergence control',
 'XSec-Integrator':'discrete native total-integrator selector',
 'gsl-relative-tolerance':'numerical total convergence control',
 'gsl-integration-type':'discrete numerical integration method',
 'gsl-max-eval':'numerical integration budget',
 'gsl-min-eval':'native read but unused by CEvNSXSec::Integrate',
}


def require_xml_derivatives(names):
    for name in names:
        if name!='nuclear-density-moment-gsl-upper-limit':
            raise NotImplementedError(name+': '+PARAMETER_DISPOSITIONS.get(name,'unsupported dependency'))
    return tuple('upper_multiplier' for _ in names)
