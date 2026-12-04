"""Developing Smith--Moniz utility resolution and momentum projection.

Source: GENIE b230cbdd SmithMonizUtils::{LoadConfig,SetInteraction,kFQES_SM_lim}
and SmithMonizQELCCPXSec::d2sQES_dQ2dv_SM. The fixed 96-point Gauss rule is
part of the native numerical profile, not an error estimate or convergence
claim. All physical parameters and momentum limits remain live.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Measure,Prediction,Status
from genie_diff_scanner.models import nuclear_general as nuclear
from genie_diff_scanner.models import nuclear_smith_moniz as smith
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre

MEASURE=Measure(('Q2','nu'),'GeV^-5','per_nucleus')


class Utility(NamedTuple):
    fermi_momentum: object
    binding_energy: object
    fermi_source: object
    removal_source: str


def resolve_utility(registry,table,target,*,use_parametrization=False):
    """Resolve the live utility values from an inherited registry/portable table.

    Static target/selector dispatch follows the native A<6 exception. Sorted
    registry first insertion by Z and the nonnegative removal clamp match the
    BR resolver; no LocalFGM isotope-filter rule is used here. Table values and
    the selected removal value remain differentiable. Actual runtime selection
    and imported table provenance must be independently established by callers.
    """
    if target.a<4:raise NotImplementedError('A<4 Smith-Moniz branch is outside this projection')
    if type(use_parametrization) is not bool:raise TypeError('Static utility selector required')
    if use_parametrization and target.a>=6:
        kf=nuclear.parameterized_fermi_momentum(target)
        source='NuclearUtils::FermiMomentumForIsoscalarNucleonParametrization'
    else:kf,source=nuclear.table_fermi_momentum(table,target)
    binding,key=nuclear.resolve_removal_energy(registry,target,model='br',use_parametrization=use_parametrization)
    return Utility(kf,binding,source,key)


class MomentumBounds(NamedTuple):
    low: object
    high: object
    valid: object
    tie: object


def _edge_momentum_bounds(medium,q,v):
    """Literal momentum selection near the source division by 1-c_f²."""
    from .he_native_arithmetic import fused
    rounded = jax.lax.optimization_barrier
    mi,mf,_,_,kf,er=medium
    mi2,mf2=rounded(mi*mi),rounded(mf*mf)
    mag=jnp.sqrt(fused(v,v,q))
    safe_mag=jnp.where(mag>0.,mag,1.)
    c=rounded(v-er)/safe_mag
    numerator=rounded(rounded(rounded(fused(er,er,rounded(-er*(v+v)))-q)+mi2)-mf2)
    d=numerator/rounded((safe_mag+safe_mag)*mi)
    den=fused(-c,c,1.)
    rad=fused(d,d,den)
    root=jnp.where(rad>0.,jnp.sqrt(jnp.where(rad>0.,rad,1.)),0.)
    top=mi*fused(c,d,root)
    occupancy=rounded(jnp.sqrt(fused(kf,kf,mi2))-v)
    # TMath::Max(angular,occupancy) takes occupancy for unordered angular
    # values and for negative infinity. Positive infinity gives infinite
    # momentum bounds, so the fixed-rule projection is nonfinite.
    comparable=(mag>0.)&(rad>=0.)&(den!=0.)
    angular=top/jnp.where(den!=0.,den,1.)
    use_angular=comparable&(angular>=occupancy)
    ef=jnp.where(use_angular,angular,occupancy)
    p2=fused(ef,ef,-mi2)
    lower=jnp.where(p2>0.,jnp.sqrt(jnp.where(p2>0.,p2,1.)),0.)
    midpoint=(lower+kf)*.5
    lo=jnp.where(lower<=kf,lower,midpoint)
    hi=jnp.where(lower<=kf,kf,midpoint)
    infinite=(mag>0.)&(rad>=0.)&(den==0.)&(top>0.)
    valid=~infinite&jnp.isfinite(lo)&jnp.isfinite(hi)
    tie=((comparable & (angular==occupancy))|(use_angular & (rad==0.))|
         ((mag>0.) & (den==0.))|(lower==kf)|(p2==0.))
    return MomentumBounds(jnp.where(valid,lo,jnp.nan),jnp.where(valid,hi,jnp.nan),valid,tie)


def momentum_bounds(medium,q2,nu):
    """Literal native moving momentum interval; an empty interval is collapsed.

    The native angular and occupation tests select the lower limit, including
    at the sign change of 1-c_f². Infinite native endpoints are unqualified.
    """
    mi,mf,mt,ml,kf,binding=medium;q,v=jnp.broadcast_arrays(jnp.asarray(q2),jnp.asarray(nu))
    valid=jnp.all(jnp.isfinite(jnp.asarray(medium)))&(mi>0)&(mf>0)&(mt>0)&(ml>=0)&(kf>0)&(mi>binding)
    valid &= jnp.isfinite(q)&(q>0)&jnp.isfinite(v)
    q3=jnp.sqrt(jnp.where(valid,v*v+q,1.))
    cf=(v-binding)/q3;df=(binding*binding-2*v*binding-q+mi*mi-mf*mf)/(2*q3*mi)
    denominator=1-cf*cf;radicand=denominator+df*df
    angular=mi*(cf*df+jnp.sqrt(jnp.where(radicand>0,radicand,1.)))/jnp.where(denominator>0,denominator,1.)
    occupancy=jnp.sqrt(kf*kf+mi*mi)-v
    minimum=jnp.maximum(angular,occupancy);p2=minimum*minimum-mi*mi
    lower=jnp.where(p2>0,jnp.sqrt(jnp.where(p2>0,p2,1.)),0.)
    midpoint=.5*(lower+kf);low=jnp.where(lower<=kf,lower,midpoint);high=jnp.where(lower<=kf,kf,midpoint)
    valid &= (denominator>0)&(radicand>0)&jnp.isfinite(low)&jnp.isfinite(high)
    tie=(angular==occupancy)|(p2==0)|(lower==kf)
    ordinary=MomentumBounds(jnp.where(valid,low,jnp.nan),jnp.where(valid,high,jnp.nan),valid,tie)
    inputs=(jnp.all(jnp.isfinite(jnp.asarray(medium)))&(mi>0)&(mf>0)&(mt>0)&(ml>=0)&
            (kf>0)&(mi>binding)&jnp.isfinite(q)&(q>=0)&jnp.isfinite(v))
    # At the zero of 1-c_f², one rounding changes the ordered native maximum.
    # Use the pinned contraction order when subtraction loses half the
    # significand, at Q²=0, or when the regular expression has no real root.
    edge=inputs&(~valid|(denominator<=jnp.sqrt(jnp.finfo(q3.dtype).eps))|(q==0.))
    def recover(_):
        native=_edge_momentum_bounds(medium,jnp.where(edge,q,.2),jnp.where(edge,v,.1))
        return MomentumBounds(*(jnp.where(edge,a,b) for a,b in zip(native,ordinary)))
    return jax.lax.cond(jnp.any(edge),recover,lambda _:ordinary,None)


def density(parameters,medium,spec,energy,q2,nu,*,constants=smith.Constants(),order=96):
    """Raw d²sigma/dQ²/dnu, including native species count and XML scale.

    Default order 96 matches the source's fixed Gaussian numerical profile.
    Other orders are explicit refinement profiles. No threshold minimization,
    energy-transfer integration, full total or quadrature acceptance is implied.
    """
    if type(order) is not int or order<2:raise ValueError('Static Gaussian order >=2 required')
    bounds=momentum_bounds(medium,q2,nu);x,w=gauss_legendre(order)
    # A nonfinite native interval is a numerical failure of valid inputs.
    # A finite placeholder prevents invalid child coordinates obscuring it.
    lo=jnp.where(bounds.valid,bounds.low,medium.fermi_momentum)
    hi=jnp.where(bounds.valid,bounds.high,medium.fermi_momentum)
    p=lo[...,None]+(hi-lo)[...,None]*x
    e,q,v=jnp.broadcast_arrays(jnp.asarray(energy),jnp.asarray(q2),jnp.asarray(nu))
    child=smith.density(parameters,medium,spec,e[...,None],q[...,None],v[...,None],p,
                        constants=constants,interior_quadrature=True)
    # Keep native evaluations even for a collapsed interval. Invalid active
    # child arithmetic cannot disappear merely because its width is zero.
    value=jnp.sum(child.values[0]*w,axis=-1)*(bounds.high-bounds.low)*spec.target.count*parameters['QEL-CC-XSecScale']
    input_invalid=jnp.any(child.value_status[0]==Status.INVALID_INPUT,axis=-1)
    valid=bounds.valid&(~input_invalid)&jnp.all(child.value_status[0]<=Status.PHYSICAL_ZERO,axis=-1)&jnp.isfinite(value)
    status=jnp.where(input_invalid,Status.INVALID_INPUT,jnp.where(~valid|(value<0),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    tie=bounds.tie
    for cut in spec.form_factors.transfer_cuts(parameters):
        tie |= (q==cut) & (value>0.)
    derivative=jnp.where(status>1,status,jnp.where(tie,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED))
    value=jnp.where(valid,value,jnp.nan)
    return Prediction(value[None,...],status[None,...],derivative[None,...],jnp.full_like(value[None,...],jnp.nan))
