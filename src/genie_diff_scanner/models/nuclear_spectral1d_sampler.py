"""Explicit conditional law of GENIE's SF1d rejection sampler.

This compatibility profile retains the source's underestimated rejection
ceiling. It is distinct from the normalized public spectral shape. Immutable
asset preparation splits every polynomial crossing of zero and of the ceiling;
the XML cutoff and removal energy remain live in the numerical rule.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import nuclear_spectral1d as source
from ..numerics.moving_boundary import gauss_legendre


class Assets(NamedTuple):
    source: object
    boundaries: object
    ceiling: object
    removal_bounds: object
    continuous_removal: object


class BindingDomain(NamedTuple):
    has_spacelike_support: object
    touches_lightcone: object
    certified: object
    valid: object
    upper_momentum: object
    maximum_violation: object


class Rule(NamedTuple):
    momentum: object
    removal: object
    weights: object
    normalization: object
    proposal_acceptance: object
    valid: object


class ProposalAcceptance(NamedTuple):
    probability: object
    valid: object


def _knot_limits(asset):
    """Exact left/right limits of the native zero-neighbor spline wrapper."""
    y=asset.values
    zero=jnp.abs(y)<.001*jnp.finfo(jnp.float64).eps
    left=jnp.concatenate((jnp.zeros(1),jnp.where(zero[1:],
        jnp.where(zero[:-1],0.,y[:-1]),y[1:])))
    right=jnp.concatenate((jnp.where(zero[:-1]|zero[1:],0.,y[:-1]),jnp.zeros(1)))
    return left,right


def cutoff_boundary(assets, parameters, spec, *, include_removal=True):
    """A moving cutoff at a jump in the accepted joint state law.

    Ordinary continuous cubic knots and ceiling crossings have a well-defined
    first cutoff derivative. Native reversed zero-neighbor ramps can jump at
    either end. Removal-spline jumps matter when the consumer reads the
    correlated removal, which is the conservative default.
    """
    if not spec.use_rfg_cutoff:
        return jnp.asarray(False)
    momentum=assets.source.momentum
    left,right=_knot_limits(momentum)
    left,right=(jnp.clip(x,0.,assets.ceiling) for x in (left,right))
    tied=jnp.any((parameters.cutoff==momentum.spline.knots)&(left!=right))
    if include_removal and not spec.use_rfg_removal:
        removal=assets.source.removal
        left,right=_knot_limits(removal)
        # Detect whether momentum has positive density at either side of the
        # removal knot, including its own possible jump there.
        knots=removal.spline.knots
        density_left=source.spline_value(momentum,jnp.nextafter(knots,-jnp.inf))
        density_right=source.spline_value(momentum,jnp.nextafter(knots,jnp.inf))
        active=(density_left>0)|(density_right>0)
        tied |= jnp.any((parameters.cutoff==knots)&(left!=right)&active)
    return tied


def derivative_domain(assets, parameters, spec, names, *, include_removal=True):
    """Host guard for selected live XML coordinates in the accepted profile."""
    if set(names)-{'cutoff','removal'}:
        raise NotImplementedError('Unknown SF1d accepted-law coordinate')
    if 'cutoff' in names:
        if not spec.use_rfg_cutoff:
            raise ValueError('SF1d cutoff is inactive for this source selector')
        if not np.isfinite(float(parameters.cutoff)) or parameters.cutoff<=0:
            raise ValueError('Invalid SF1d cutoff')
        if bool(cutoff_boundary(assets,parameters,spec,include_removal=include_removal)):
            raise ValueError('SF1d cutoff lies on a native joint-law jump')
    if 'removal' in names:
        if not spec.use_rfg_removal:
            raise ValueError('SF1d constant removal is inactive for this source selector')
        if not np.isfinite(float(parameters.removal)) or parameters.removal<=0:
            raise ValueError('SF1d removal lies on or outside its nonnegative fallback boundary')
    return 'native accepted-success law on the selected smooth XML cell'


def prepare(assets):
    """Prepare fixed table geometry outside JIT; no XML controls are consumed.

    The caller supplies the strict hash-checked SF1d assets. This function does
    not promote a newly constructed table to a qualified physical asset.
    """
    knots = np.asarray(assets.momentum.spline.knots, dtype=float)
    values = np.asarray(assets.momentum.values, dtype=float)
    coefficients = np.asarray(assets.momentum.spline.coefficients, dtype=float)
    if not bool(assets.momentum.spline.valid) or not bool(assets.removal.spline.valid):
        raise ValueError('Invalid SF1d spline')
    # Source: pmin + i*dp, i=0,...,99; this grid is independent of XML cutoff.
    grid = np.array([i * .010 for i in range(100)])
    ceiling = max(0., float(np.max(source.spline_value(assets.momentum, grid))))
    if not np.isfinite(ceiling) or ceiling <= 0:
        raise ValueError('SF1d sampler has no positive finite rejection ceiling')
    edges = list(knots) + list(np.asarray(assets.removal.spline.knots)) + [0., 1.]
    tiny = .001 * np.finfo(np.float64).eps
    for i, (low, high) in enumerate(zip(knots[:-1], knots[1:])):
        c = coefficients[i].copy()
        zl, zr = abs(values[i]) < tiny, abs(values[i+1]) < tiny
        if zl or zr:
            c[:] = 0.
            if not (zl and zr):
                c[1] = (values[i+1] if zl else values[i]) / (high-low)
        for level in (0., ceiling):
            poly = c.copy()
            poly[0] -= level
            poly = np.trim_zeros(poly, 'b')
            if len(poly) <= 1:
                continue
            for root in np.polynomial.polynomial.polyroots(poly):
                if abs(root.imag) <= 1e-11 and 0 < root.real < high-low:
                    edges.append(low + float(root.real))
    # Exact extrema of each removal cubic and its quadratic first derivative.
    # The pinned positive-knot tables do not enter Spline's discontinuous
    # zero-neighbor wrapper. Keep that condition explicit in the certificate.
    wknots=np.asarray(assets.removal.spline.knots,dtype=float)
    wcoefficients=np.asarray(assets.removal.spline.coefficients,dtype=float)
    wvalues=[];slopes=[]
    for i,c in enumerate(wcoefficients):
        width=wknots[i+1]-wknots[i]
        derivative=np.polynomial.polynomial.polyder(c)
        points=[0.,width]
        for root in np.polynomial.polynomial.polyroots(derivative):
            if abs(root.imag)<1e-12 and 0<root.real<width:points.append(float(root.real))
        wvalues.extend(np.polynomial.polynomial.polyval(points,c))
        points=[0.,width]
        for root in np.polynomial.polynomial.polyroots(np.polynomial.polynomial.polyder(derivative)):
            if abs(root.imag)<1e-12 and 0<root.real<width:points.append(float(root.real))
        slopes.extend(np.polynomial.polynomial.polyval(points,derivative))
    continuous=(np.all(np.abs(np.asarray(assets.removal.values))>tiny) and
                wknots[0]<=knots[0] and wknots[-1]>=knots[-1])
    return Assets(assets,jnp.asarray(sorted(set(edges))),jnp.asarray(ceiling),
                  jnp.array([min(wvalues),max(wvalues),min(slopes)]),jnp.asarray(continuous))


def remnant_binding_domain(assets, parameters, spec, nucleus_mass, hit_mass):
    """Certified full-support NewQEL UseNuclearModel timelike condition.

    For positive remnant mass, EN>p iff
    F(p)=2*MA*p+(MA+w(p)-m)^2-MA^2<0. The exact cubic extrema bound F' from
    below. When that proves monotonicity, its support supremum gives both a
    safe-domain certificate and a positive-measure spacelike witness. No state
    is discarded or renormalized. An unproved monotonicity is explicit.
    """
    upper=parameters.cutoff if spec.use_rfg_cutoff else jnp.asarray(1.)
    edges=jnp.clip(assets.boundaries,0.,upper)
    mid=(edges[:-1]+edges[1:])/2
    active=(edges[1:]>edges[:-1])&(source.spline_value(assets.source.momentum,mid)>0)
    pmax=jnp.max(jnp.where(active,edges[1:],0.))
    if spec.use_rfg_removal:
        wmin=wmax=parameters.removal;slope=jnp.asarray(0.);continuous=jnp.asarray(True)
    else:
        wmin,wmax,slope=assets.removal_bounds;continuous=assets.continuous_removal
    ma,mi=nucleus_mass,hit_mass
    valid=(jnp.isfinite(upper)&(upper>0)&jnp.any(active)&jnp.isfinite(ma)&jnp.isfinite(mi)&
           (ma>pmax)&(mi>0)&jnp.isfinite(wmin)&jnp.isfinite(wmax)&(ma+wmin-mi>0))
    certified=continuous&((slope>=0)|(2*ma+2*(ma+wmax-mi)*slope>0))
    w=source.removal_energy(assets.source,parameters,pmax,spec)
    violation=2*ma*pmax+(ma+w-mi)**2-ma*ma
    tied=jnp.abs(violation)<=64*jnp.finfo(jnp.float64).eps*jnp.maximum(ma*ma,1.)
    return BindingDomain(valid&certified&(violation>0),valid&certified&tied,certified,valid,pmax,violation)


def _split_right_limit(asset, nodes, sampled, zero_width):
    """Keep the endpoint flux when an extra break coalesces with a native knot."""
    knots = asset.spline.knots
    index = jnp.minimum(jnp.searchsorted(knots,nodes,side='left'),len(knots)-1)
    _,right = _knot_limits(asset)
    return jnp.where(zero_width[:,None] & (nodes==knots[index]),right[index],sampled)


def _proposal_rule(assets, parameters, spec, gauss, boundaries=None):
    upper = parameters.cutoff if spec.use_rfg_cutoff else jnp.asarray(1.)
    edges = jnp.clip(assets.boundaries,0.,upper)
    valid_boundaries = jnp.asarray(True)
    if boundaries is not None:
        extra = jnp.asarray(boundaries,dtype=edges.dtype)
        if extra.ndim != 1:
            raise ValueError('Provide a one-dimensional SF1d momentum break list')
        valid_boundaries = jnp.all(jnp.isfinite(extra))
        # The immutable knots precede their coincident extra boundaries. After
        # sorting, a coalesced internal piece therefore uses the right limit.
        edges = jax.lax.optimization_barrier(jnp.sort(
            jnp.concatenate((edges,jnp.clip(extra,0.,upper)))))
    widths = jnp.diff(edges)
    momentum = edges[:-1,None]+widths[:,None]*gauss.nodes
    density = source.spline_value(assets.source.momentum,momentum)
    if boundaries is not None:
        density = _split_right_limit(assets.source.momentum,momentum,density,widths==0.)
    density = jnp.clip(density,0.,assets.ceiling)
    raw = widths[:, None] * gauss.weights * density
    normalization = jnp.sum(raw)
    valid = (valid_boundaries & jnp.isfinite(upper) & (upper > 0) & jnp.isfinite(normalization) &
             jnp.isfinite(assets.ceiling) & (assets.ceiling>0.) &
             jnp.all(jnp.isfinite(raw) & (raw >= 0)))
    denominator = assets.ceiling*upper
    acceptance = normalization / jnp.where(valid,denominator,1.)
    if boundaries is None:
        valid &= jnp.isfinite(acceptance) & (acceptance>=0.) & (acceptance<=1.)
    return momentum,raw,normalization,acceptance,valid,widths==0.


def proposal_acceptance(assets, parameters, spec):
    """Per-attempt success probability before sampling removal or direction.

    The prepared cells split all clipping transitions, so two Gauss nodes
    integrate each remaining cubic exactly. A positive finite proposal span
    with no accepted measure returns valid probability zero.
    """
    _,_,_,acceptance,valid,_ = _proposal_rule(assets,parameters,spec,gauss_legendre(2))
    return ProposalAcceptance(jnp.where(valid,acceptance,jnp.nan),valid)


def accepted_rule(assets, parameters, spec, gauss, *, measure_profile, boundaries=None):
    """Native accepted state conditional on a successful rejection draw.

    Finite-retry failures can leave stale native state. This conditional rule
    is not an assertion of equivalence to those failures or to event samples.
    proposal_acceptance allows the consuming oracle to assess that separately.
    Optional live momentum breaks refine the same globally normalized accepted
    law. Keep endpoint weights and their tangents when contracting a split rule.
    """
    if measure_profile != 'native_accepted_sampler':
        raise ValueError('The saturated native sampler profile must be explicit')
    momentum,raw,normalization,acceptance,valid,zero_width = _proposal_rule(
        assets,parameters,spec,gauss,boundaries)
    removal = source.removal_energy(assets.source,parameters,momentum,spec)
    if boundaries is not None:
        # Retrying is governed by the sampler proposal, not by a consumer's
        # additional response contacts or the rounding of their panel sum.
        proposal = proposal_acceptance(assets,parameters,spec)
        acceptance = proposal.probability
        valid &= proposal.valid
        if not spec.use_rfg_removal:
            removal = _split_right_limit(assets.source.removal,momentum,removal,zero_width)
    valid &= (acceptance>0.) & (normalization>0.) & jnp.all(jnp.isfinite(removal))
    weights = raw / jnp.where(valid, normalization, 1.)
    return Rule(jnp.where(valid, momentum.ravel(), jnp.nan),
                jnp.where(valid, removal.ravel(), jnp.nan),
                jnp.where(valid, weights.ravel(), jnp.nan),
                jnp.where(valid, normalization, jnp.nan),
                jnp.where(valid, acceptance, jnp.nan), valid)
