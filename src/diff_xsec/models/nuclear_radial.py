"""Joint LocalFGM radius/momentum/removal measure with moving radial shells.

Native VertexGenerator method1 samples r²Density on [0,3*R0*A^(1/3)];
method0 samples uniform volume on [0,R0*A^(1/3)]. ForcePositiveErmv resamples
momentum at fixed radius, so acceptance never reweights the radial measure.
This normalized-histogram interface rejects empty histograms. The distinct
accepted-sampler interface in nuclear_measure preserves the native p=0 atom.
Fixed rules report no numerical acceptance; qualify by independent refinement.
"""
from dataclasses import dataclass
from typing import NamedTuple
import math
import jax
import jax.numpy as jnp
from . import nuclear_general as n
from . import nuclear_vertex_policy as vertex


class RadialParameters(NamedTuple):
    r0: float = 1.4
    removal: float = .025


@dataclass(frozen=True)
class RadialSpec:
    histogram: n.HistogramSpec
    method: str = 'density'
    momentum_dependent: bool = False
    force_positive: bool = False

    def __post_init__(self):
        if self.method not in ('density','uniform_volume'):
            raise ValueError('Coherent/leptonic surface vertices are separate from this volume measure')


STATISTICS=('normalization','p','p2','r2','removal','p2_removal','r2_p2')


class RadialIntegral(NamedTuple):
    values: object
    partial_values: object
    invalid_radial_probability: object
    mean_precondition_acceptance: object
    radial_normalization: object
    valid: object
    errors: object


class ConditionalRule(NamedTuple):
    momentum: object
    removal: object
    weights: object
    acceptance: object
    valid: object


def conditional_rule(local,radial,target,mass,radius,spec,rule,*,hbarc=.1973269804):
    """Momentum/removal nodes at one radius, for a downstream nuclear fold.

    Flattened bin × quadrature nodes carry dimensionless conditional weights.
    Momentum direction is independently isotropic; species multiplicity belongs
    to the consuming interaction, not this unit-normalized state measure.
    """
    kf=n.local_fermi_momentum(radius,target,hbarc=hbarc)
    histogram=n.local_histogram(local,kf,spec.histogram)
    low,high=histogram.edges[:-1],histogram.edges[1:]
    probability=histogram.masses;acceptance=jnp.asarray(1.)
    if spec.force_positive:
        low,high,probability,acceptance=n.positive_removal_histogram(
            histogram,kf,mass,radial.removal,momentum_dependent=spec.momentum_dependent)
    momentum=low[:,None]+(high-low)[:,None]*rule.nodes
    removal=n.local_removal_energy(momentum,kf,mass,radial.removal,momentum_dependent=spec.momentum_dependent)
    valid=histogram.valid&jnp.isfinite(acceptance)&(acceptance>0)
    valid=valid&jnp.isfinite(radial.removal)&jnp.isfinite(radius)&(radius>=0)
    valid=valid&jnp.isfinite(mass)&(mass>0)&jnp.isfinite(hbarc)&(hbarc>0)
    weights=jnp.where(valid,probability[:,None]*rule.weights,jnp.nan)
    return ConditionalRule(momentum.reshape(-1),removal.reshape(-1),weights.reshape(-1),acceptance,valid)


@jax.custom_jvp
def _outer_mho(logt,alpha):
    lo=jnp.zeros_like(logt)+jnp.maximum(0.,1-1/jnp.where(alpha>0,alpha,1.))
    hi=jnp.full_like(logt,2048.)
    def step(_,v):
        low,high=v;mid=(low+high)/2;above=jnp.log1p(alpha*mid)-mid>logt
        return jnp.where(above,mid,low),jnp.where(above,high,mid)
    low,high=jax.lax.fori_loop(0,80,step,(lo,hi));return (low+high)/2


@_outer_mho.defjvp
def _outer_jvp(primal,tangent):
    logt,alpha=primal;dt,da=tangent;u=_outer_mho(logt,alpha)
    return u,(dt-u*da/(1+alpha*u))/(alpha/(1+alpha*u)-1)


@jax.custom_jvp
def _inner_mho(logt,alpha):
    lo=jnp.zeros_like(logt);hi=lo+1-1/alpha
    def step(_,v):
        low,high=v;mid=(low+high)/2;below=jnp.log1p(alpha*mid)-mid<logt
        return jnp.where(below,mid,low),jnp.where(below,high,mid)
    low,high=jax.lax.fori_loop(0,80,step,(lo,hi));return (low+high)/2


@_inner_mho.defjvp
def _inner_jvp(primal,tangent):
    logt,alpha=primal;dt,da=tangent;u=_inner_mho(logt,alpha)
    return u,(dt-u*da/(1+alpha*u))/(alpha/(1+alpha*u)-1)


def radius_limit(radial,target,spec):
    return radial.r0*target.a**(1/3)*(3 if spec.method=='density' else 1)


def fermi_crossings(k,target,rmax,*,hbarc=.1973269804):
    """Two clipped radius roots per kF level; inactive roots are regular zeros.

    Includes both MHO roots when the native density has a central depression.
    Hardcoded density coefficients are not introduced as XML controls.
    """
    k=jnp.asarray(k);safe_k=jnp.where(k>0,k,1.)
    kind,(a,b)=n.density_parameters(target)
    if kind=='woods_saxon':
        normalization=3/(4*jnp.pi*a**3)/(1+(jnp.pi*b/a)**2)
        ratio=normalization*3*jnp.pi**2*target.count*(hbarc/safe_k)**3
        active=(k>0)&(ratio>1)
        root=a+b*jnp.log(jnp.where(active,ratio-1,1.))
        outer=jnp.where(active,jnp.clip(root,0.,rmax),0.)
        return jnp.stack((jnp.zeros_like(outer),outer))
    logt=3*jnp.log(safe_k/hbarc)+jnp.log((5.568+8.353*b)*a**3/(3*jnp.pi**2*target.count))
    peak=max(0.,1-1/b) if b>0 else 0.
    logpeak=math.log1p(b*peak)-peak
    active=(k>0)&(logt<logpeak)
    outer=a*jnp.sqrt(_outer_mho(jnp.where(active,logt,logpeak-1.),jnp.asarray(b)))
    outer=jnp.where(active,jnp.minimum(outer,rmax),0.)
    if b>1:
        ascending=active&(logt>0)
        inner=a*jnp.sqrt(_inner_mho(jnp.where(ascending,logt,logpeak/2),jnp.asarray(b)))
        inner=jnp.where(ascending,jnp.minimum(inner,rmax),0.)
    else:inner=jnp.zeros_like(outer)
    return jnp.stack((inner,outer))


def radial_partition(local,radial,target,mass,spec,*,hbarc=.1973269804,split_removal_zero=False):
    """All moving histogram-activation and positive-removal clipping shells."""
    rmax=radius_limit(radial,target,spec)
    fills=n._native_fill_grid(jnp.asarray(local.pmax),spec.histogram)
    boundaries=[jnp.array([0.,rmax]),fermi_crossings(fills[1:],target,rmax,hbarc=hbarc).reshape(-1)]
    if (spec.force_positive or split_removal_zero) and spec.momentum_dependent:
        edges=jnp.arange(1,spec.histogram.nbins+1)*local.pmax/spec.histogram.nbins
        energy=jnp.sqrt(mass*mass+edges*edges)-radial.removal
        active=energy>mass
        k=jnp.sqrt(jnp.where(active,energy*energy-mass*mass,1.))
        k=jnp.where(active,k,0.)
        boundaries.append(fermi_crossings(k,target,rmax,hbarc=hbarc).reshape(-1))
    return jnp.sort(jnp.concatenate(boundaries))


def radial_rule(local,radial,target,mass,spec,rule,*,hbarc=.1973269804,
                split_removal_zero=False,native_vertex=None,extra_boundaries=None):
    bounds=radial_partition(local,radial,target,mass,spec,hbarc=hbarc,
                            split_removal_zero=split_removal_zero)
    if extra_boundaries is not None:
        bounds=jnp.sort(jnp.concatenate((bounds,extra_boundaries)))
    if native_vertex is not None:
        return vertex.clipped_rule(bounds, target, rule, native_vertex)
    width=bounds[1:]-bounds[:-1]
    r=bounds[:-1,None]+width[:,None]*rule.nodes
    w=width[:,None]*rule.weights*r*r
    if spec.method=='density':w=w*n.density(r,target)
    norm=jnp.sum(w)
    return r.reshape(-1),(w/jnp.where(norm>0,norm,1.)).reshape(-1),norm


def _bin_statistics(low,high,kf,mass,removal,momentum_dependent):
    """Exact uniform-bin p, p² and deterministic removal correlations."""
    p=(low+high)/2;p2=(low*low+low*high+high*high)/3
    if momentum_dependent:
        def primitive(x):
            s=jnp.sqrt(x*x+mass*mass);a=jnp.arcsinh(x/mass)
            return .5*(x*s+mass*mass*a),(x*s*(2*x*x+mass*mass)-mass**4*a)/8
        a,b=primitive(low);c,d=primitive(high);width=jnp.where(high>low,high-low,1.)
        ef=jnp.sqrt(mass*mass+kf*kf)+removal
        er=ef-(c-a)/width;p2er=ef*p2-(d-b)/width
    else:er=jnp.zeros_like(p)+removal;p2er=p2*removal
    return p,p2,er,p2er


def joint_statistics(local,radial,target,mass,spec,rule,*,hbarc=.1973269804):
    """Integrate named joint moments, preserving per-radius conditioning.

    Invalid radial probability is reported separately. Any positive missing
    measure makes accepted values NaN; partial values are diagnostic only.
    This function's fixed-rule errors are unknown, never fabricated zeros.
    """
    radii,weights,radial_norm=radial_rule(local,radial,target,mass,spec,rule,hbarc=hbarc)
    def step(carry,rw):
        radius,weight=rw
        def evaluate(_):
            kf=n.local_fermi_momentum(radius,target,hbarc=hbarc)
            hist=n.local_histogram(local,kf,spec.histogram)
            low,high=hist.edges[:-1],hist.edges[1:];prob=hist.masses;accept=jnp.asarray(1.);valid=hist.valid
            if spec.force_positive:
                low,high,prob,accept=n.positive_removal_histogram(hist,kf,mass,radial.removal,momentum_dependent=spec.momentum_dependent)
                valid=valid&jnp.isfinite(accept)&(accept>0)
            prob=jnp.where(valid,prob,0.)
            p,p2,er,p2er=_bin_statistics(low,high,kf,mass,radial.removal,spec.momentum_dependent)
            vals=jnp.array([jnp.sum(prob),jnp.dot(prob,p),jnp.dot(prob,p2),radius**2*jnp.sum(prob),jnp.dot(prob,er),jnp.dot(prob,p2er),radius**2*jnp.dot(prob,p2)])
            return weight*jnp.concatenate((jnp.where(valid,vals,0.),jnp.array([jnp.where(valid,0.,1.),jnp.where(valid,accept,0.)])))
        addition=jax.lax.cond(weight>0,evaluate,lambda _:jnp.zeros(9),operand=None)
        return carry+addition,None
    result,_=jax.lax.scan(jax.checkpoint(step),jnp.zeros(9),(radii,weights))
    finite=jnp.all(jnp.isfinite(jnp.asarray((*local,*radial,mass,hbarc))))
    valid=finite&(radial.r0>0)&(mass>0)&(hbarc>0)&(radial_norm>0)&(result[7]==0)&jnp.all(jnp.isfinite(result))
    return RadialIntegral(jnp.where(valid,result[:7],jnp.nan),result[:7],result[7],result[8],radial_norm,valid,jnp.full((7,),jnp.nan))


def checked_statistics(local,radial,target,mass,spec,coarse_rule,fine_rule,*,rtol=1e-8,atol=1e-12,hbarc=.1973269804):
    """Two-rule acceptance; differences are diagnostics, not rigorous bounds.

    Both rules keep all moving shells live. A failed comparison returns NaN
    accepted values while retaining the refined partial diagnostic and error.
    Rules must have different orders; repeated identical estimates are not a
    convergence assessment. Callers choose budgets in each moment's units.
    """
    if len(fine_rule.nodes)<=len(coarse_rule.nodes):
        raise ValueError('Refinement requires a larger independent rule order')
    coarse=joint_statistics(local,radial,target,mass,spec,coarse_rule,hbarc=hbarc)
    fine=joint_statistics(local,radial,target,mass,spec,fine_rule,hbarc=hbarc)
    errors=jnp.abs(coarse.partial_values-fine.partial_values)
    valid=fine.valid&coarse.valid&jnp.all(errors<=atol+rtol*jnp.abs(fine.values))
    valid=valid&jnp.all(jnp.isfinite(jnp.asarray(atol)))&jnp.all(jnp.asarray(atol)>=0)&jnp.isfinite(rtol)&(rtol>=0)
    return fine._replace(values=jnp.where(valid,fine.values,jnp.nan),valid=valid,errors=errors)


def derivative_domain(local,radial,target,mass,spec,names,*,hbarc=.1973269804,
                      measure_profile='conditional_histogram'):
    """Check source topology; numerical convergence remains a consumer gate.

    The legacy conditional-histogram profile rejects empty radii. The explicit
    accepted-state profile permits ROOT's zero-momentum atom, retaining its
    moving first-fill shell and negative-removal rejection checks.
    """
    if measure_profile not in ('conditional_histogram','native_accepted_state'):
        raise ValueError('Unknown LocalFGM radial measure profile')
    accepted = measure_profile == 'native_accepted_state'
    allowed={'pmax','cutoff','src_fraction','r0','removal'}
    if set(names)-allowed:raise NotImplementedError('Unsupported radial dependencies: '+','.join(sorted(set(names)-allowed)))
    if not all(math.isfinite(v) for v in (*local,*radial,mass,hbarc)) or min(radial.r0,mass,hbarc)<=0:
        raise ValueError('Invalid radial measure inputs')
    if int(1000*local.pmax)!=spec.histogram.nbins:
        raise ValueError('Native histogram topology mismatch')
    if local.cutoff>local.pmax or not 0<=local.src_fraction<=1:
        raise ValueError('Invalid LocalFGM parameters')
    if 'pmax' in names and abs(local.pmax*1000-round(local.pmax*1000))<1e-9:
        raise ValueError('Native integer histogram-topology boundary')
    if 'pmax' in names:
        kind,(a,b)=n.density_parameters(target);peak=a*math.sqrt(max(0.,1-1/b)) if kind=='mho' and b>0 else 0.
        maxkf=float(n.local_fermi_momentum(peak,target,hbarc=hbarc))
        if maxkf>=local.pmax or (local.src_fraction>0 and local.cutoff==local.pmax):
            raise ValueError('Final-fill rounding can carry mass; pmax derivative unqualified')
    if set(names)&{'pmax','cutoff'} and local.src_fraction>0:
        fills=[i*(local.pmax/(spec.histogram.nbins-1)) for i in range(1,spec.histogram.nbins)]
        if min(abs(local.cutoff-x) for x in fills)<1e-12:raise ValueError('Cutoff is on a native histogram fill crossing')
    if 'cutoff' in names and local.cutoff==local.pmax:
        raise ValueError('Cutoff is at its native configuration boundary')
    if 'src_fraction' in names and local.src_fraction in (0.,1.):
        raise ValueError('SRC endpoint needs a one-sided derivative contract')
    rmax=float(radius_limit(radial,target,spec))
    endpoint_kf=float(n.local_fermi_momentum(rmax,target,hbarc=hbarc))
    first_fill=local.pmax/(spec.histogram.nbins-1)
    if not accepted and endpoint_kf<=first_fill and (local.src_fraction==0 or local.cutoff<=first_fill):
        raise ValueError('Empty native histogram has nonzero radial probability')
    fills=[i*first_fill for i in range(1,spec.histogram.nbins)]
    kind,(a,b)=n.density_parameters(target)
    peak=a*math.sqrt(max(0.,1-1/b)) if kind=='mho' and b>0 else 0.
    maxkf=float(n.local_fermi_momentum(peak,target,hbarc=hbarc))
    for kf in (endpoint_kf,maxkf):
        histogram=n.local_histogram(local,kf,spec.histogram)
        if accepted and bool(n.local_empty_histogram(local,kf,spec.histogram)):
            removal = float(n.local_removal_energy(0.,kf,mass,radial.removal,
                                                   momentum_dependent=spec.momentum_dependent))
            if spec.force_positive and removal < 0:
                raise ValueError('Native empty-histogram atom is rejected indefinitely')
            continue
        if not bool(histogram.valid):
            raise ValueError('Invalid conditional histogram in radial domain')
        if spec.force_positive:
            acceptance=n.positive_removal_histogram(histogram,kf,mass,radial.removal,momentum_dependent=spec.momentum_dependent)[3]
            if not math.isfinite(float(acceptance)) or float(acceptance)<=0:
                raise ValueError('Empty positive-removal conditional measure')
    if set(names)&{'pmax','r0'} and min(abs(v-f) for v in (maxkf,endpoint_kf) for f in fills)<1e-12:
        raise ValueError('Moving shell coincides with radial endpoint or density maximum')
    if spec.force_positive and spec.momentum_dependent and set(names)&{'pmax','r0','removal'}:
        for kf in (endpoint_kf,maxkf):
            cap=math.sqrt((math.sqrt(mass*mass+kf**2)+radial.removal)**2-mass*mass)
            if min(abs(cap-i*local.pmax/spec.histogram.nbins) for i in range(1,spec.histogram.nbins+1))<1e-12:
                raise ValueError('Positive-removal shell coincides with radial endpoint or density maximum')
    return 'moving_shells_inside_AD; exact threshold coincidences unqualified'
