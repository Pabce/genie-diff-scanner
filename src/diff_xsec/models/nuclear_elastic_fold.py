"""Explicit initial-state folds of fixed-state Rosenbluth or Ahrens rates.

The native owning QELXSec total holds its input state fixed. These folds
instead apply the source-resolved FermiMover and vertex measures to a declared
fixed-state integrand. They do not implement reaction reselection or rescale
the folded result to a native owning total.
"""
from dataclasses import dataclass, replace
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..core.contracts import Prediction, Status
from ..numerics.moving_boundary import gauss_legendre
from . import elastic_lab_transfer, elastic_outgoing, elastic_quadratic_binding_contacts as quadratic_contacts
from . import elastic_polynomial_binding_contacts as polynomial_contacts
from . import nuclear_binding_domain, nuclear_elastic as elastic
from . import nuclear_effective, nuclear_general, nuclear_measure, nuclear_radial
from . import nuclear_sampler_history, nuclear_spectral, nuclear_spectral1d, nuclear_spectral1d_sampler
from . import nuclear_vertex_cdf, nuclear_qel_radial_boundary, nuclear_elastic_vertex_total
from .nuclear_qel_general import _average


@dataclass(frozen=True)
class Rule:
    radius: int = 6
    momentum: int = 4
    direction: int = 8
    transfer: int = 24
    removal: int = 6


class Medium(NamedTuple):
    nucleus_mass: object
    remnant_mass: object
    other_mass: object
    deuteron_mass: object
    hbarc: object = .1973269804


def _prediction(result):
    return Prediction(jnp.atleast_1d(result.value), jnp.atleast_1d(result.value_status),
                      jnp.atleast_1d(result.gradient_status), jnp.full((1,), jnp.nan))


def integrate_energy_density(response, lower, upper, quadrature, *, boundaries=(), valid=True, affine=False):
    """Finite outgoing bin from a checked source-resolved energy-density chart."""
    valid = (jnp.asarray(valid) & jnp.isfinite(lower) & jnp.isfinite(upper) &
             (lower>=0.) & (lower<=upper))
    high = jnp.maximum(lower,upper)
    edges = jnp.sort(jnp.concatenate((jnp.stack((lower,high)),jnp.clip(jnp.asarray(boundaries),lower,high))))
    widths = jnp.diff(edges)
    if affine:
        location = quadrature.nodes
        weights = widths[:,None]*quadrature.weights
    else:
        theta = jnp.pi*quadrature.nodes
        location = (1.-jnp.cos(theta))/2.
        weights = widths[:,None]*(jnp.pi/2.)*jnp.sin(theta)*quadrature.weights
    nodes = edges[:-1,None]+widths[:,None]*location
    return _average(weights.ravel(),nodes.ravel(),response,valid=valid)


def spectral_binding_support(grid, medium, hit_mass, *, keep_on_shell, momentum_dependent):
    """Prove the timelike FermiMover domain over active native triangles.

    Each binding residual p − E_hit is convex on a triangle. A positive
    maximum at a vertex implies an open spacelike subset even if density
    vanishes at that vertex. The native accepted measure is never conditioned
    onto the remaining timelike region.
    """
    triangles = nuclear_spectral._triangles(grid)
    momentum, removal, density = (triangles[..., i] for i in range(3))
    active = jnp.any(density > 0., axis=-1)
    valid = (jnp.all(jnp.isfinite(triangles)) & jnp.all(momentum >= 0.) &
             jnp.all(density >= 0.) & jnp.any(active) & jnp.isfinite(hit_mass) & (hit_mass > 0.))
    if momentum_dependent:
        denominator = medium.nucleus_mass - hit_mass
        medium_valid = jnp.isfinite(denominator) & (denominator > 0.)
        residual = (momentum + removal + momentum**2/(2*jnp.where(medium_valid,denominator,1.)) - hit_mass)
    elif keep_on_shell:
        residual = -jnp.ones_like(momentum)
        medium_valid = True
    else:
        medium_valid = (jnp.isfinite(medium.nucleus_mass) & jnp.isfinite(medium.remnant_mass) &
                        (medium.nucleus_mass > medium.remnant_mass) & (medium.remnant_mass > 0.))
        residual = momentum + jnp.hypot(medium.remnant_mass,momentum) - medium.nucleus_mass
    maximum = jnp.max(residual, axis=-1)
    return valid & medium_valid & ~jnp.any(active & (maximum > 0.)), jnp.any(active & (maximum == 0.))




def _polynomial_maximum(coefficients, lower, upper):
    """Supremum of a cubic on each closed segment, including stationary roots."""
    c0,c1,c2,c3 = jnp.moveaxis(coefficients,-1,0)
    a,b,c = 3*c3,2*c2,c1
    disc = b*b-4*a*c
    root = _safe_positive_sqrt(disc)
    h = -.5*(b+jnp.copysign(root,b))
    real = (a != 0.) & (disc >= 0.)
    linear = (a == 0.) & (b != 0.)
    x1 = jnp.where(real,h/jnp.where(real,a,1.),
                   jnp.where(linear,-c/jnp.where(linear,b,1.),lower))
    x2 = jnp.where(real & (h != 0.),c/jnp.where(h != 0.,h,1.),lower)
    points = jnp.clip(jnp.stack((lower,upper,x1,x2),axis=-1),lower[...,None],upper[...,None])
    values = c0[...,None]+points*(c1[...,None]+points*(c2[...,None]+points*c3[...,None]))
    return jnp.max(values,axis=-1)


def _safe_positive_sqrt(value):
    return jnp.where(value>0.,jnp.sqrt(jnp.where(value>0.,value,1.)),0.)


def _sf1d_removal_cells(child, assets):
    """Native removal polynomials on the accepted clipped momentum partition."""
    cutoff = child.parameters.cutoff if child.spec.use_rfg_cutoff else 1.
    edges = jnp.clip(assets.boundaries,0.,cutoff)
    low,high = edges[:-1],edges[1:]
    middle = (low+high)/2
    active = (high>low) & (nuclear_spectral1d.spline_value(assets.source.momentum,middle)>0.)
    local = assets.source.removal
    knots = local.spline.knots
    indexes = jnp.clip(jnp.searchsorted(knots,middle)-1,0,len(knots)-2)
    origin = knots[indexes]
    left,right = local.values[indexes],local.values[indexes+1]
    zero_left = jnp.abs(left)<.001*jnp.finfo(jnp.float64).eps
    zero_right = jnp.abs(right)<.001*jnp.finfo(jnp.float64).eps
    slopes = jnp.where(zero_left,right,left)/(knots[indexes+1]-origin)
    ramp = jnp.zeros((len(middle),4)).at[:,1].set(jnp.where(zero_left & zero_right,0.,slopes))
    coefficients = jnp.where((zero_left | zero_right)[:,None],ramp,local.spline.coefficients[indexes])
    in_removal_support = (middle>=knots[0]) & (middle<=knots[-1])
    coefficients = jnp.where(in_removal_support[:,None],coefficients,0.)
    return low,high,origin,coefficients,active


def sf1d_momentum_binding_margin(child, assets, medium, hit_mass):
    """Maximum FermiMover lightcone residual on positive SF1d spline pieces."""
    low,high,origin,coefficients,active = _sf1d_removal_cells(child,assets)
    remnant = medium.nucleus_mass-hit_mass
    valid = jnp.isfinite(remnant) & (remnant>0.) & jnp.any(active)
    divisor = jnp.where(valid,remnant,1.)
    # Write p+p²/(2D)-m in each removal spline's local coordinate p=x+origin.
    residual = jnp.stack((origin+origin**2/(2*divisor)-hit_mass,
                          1.+origin/divisor,jnp.full_like(origin,1./(2*divisor)),
                          jnp.zeros_like(origin)),axis=-1)
    extrema = _polynomial_maximum(coefficients+residual,low-origin,high-origin)
    maximum = jnp.max(jnp.where(active,extrema,-jnp.inf))
    return maximum, valid & jnp.isfinite(maximum)


def _sf1d_hit_energy_cells(child, assets, medium, mass):
    lower,upper,origin,removal,active = _sf1d_removal_cells(child,assets)
    half = (upper-lower)/2.
    center = (upper+lower)/2.
    x = center-origin
    c0,c1,c2,c3 = removal.T
    coefficients = jnp.stack((c0+x*(c1+x*(c2+x*c3)),
                             half*(c1+x*(2*c2+3*c3*x)),
                             half**2*(c2+3*c3*x),half**3*c3),axis=-1)
    denominator = 2*(medium.nucleus_mass-mass)
    baseline = jnp.stack((mass-center**2/denominator,-2*center*half/denominator,
                          -half**2/denominator,jnp.zeros_like(center)),axis=-1)
    return baseline-coefficients,lower,jnp.where(active,upper,lower)


def _outgoing_transfer_contacts(energy,outgoing,lepton_mass,floor,additional):
    low,high = elastic_outgoing.lab_transfer_at_cosine(
        energy,outgoing,lepton_mass,jnp.array([1.,-1.]))
    minimum = jnp.maximum(low,floor)
    values = jnp.concatenate((jnp.stack((minimum,high)),jnp.asarray(additional)))
    return values,(outgoing>lepton_mass)&(values>=minimum)&(values<=high)


def nonlocal_binding_support(child, medium, hit_mass, *, table=None, assets=None,
                             keep_on_shell=False, momentum_dependent=False):
    """Prove timelike support for each nonlocal FermiMover binding profile."""
    model = child.selection.algorithm.name
    spectral_reset=child.flags.get('native_missing_target_reset',False)
    if model == 'genie::SpectralFunc' and not spectral_reset:
        return spectral_binding_support(assets,medium,hit_mass,keep_on_shell=keep_on_shell,
                                        momentum_dependent=momentum_dependent)
    support = nuclear_binding_domain.momentum_support(child,table=table,assets=assets)
    p = support.upper
    valid = support.valid & jnp.isfinite(hit_mass) & (hit_mass>0.)
    if model == 'genie::EffectiveSF':
        weights = nuclear_effective.channel_weights(child.parameters,child.spec)
        energies = nuclear_effective.initial_energies(child.parameters,p,hit_mass,medium.other_mass,
            medium.nucleus_mass,medium.deuteron_mass,force_momentum_dependent=momentum_dependent)
        # Each p-E(p) is increasing for its entire positive momentum law.
        valid &= jnp.all(jnp.isfinite(weights) & (weights>=0.)) & jnp.all(jnp.isfinite(energies))
        maximum = jnp.max(jnp.where(weights>0.,p-energies,-jnp.inf))
    elif momentum_dependent:
        if spectral_reset:
            # Missing native spectral data reset both generated coordinates.
            valid &= jnp.isfinite(medium.nucleus_mass) & (medium.nucleus_mass>hit_mass)
            maximum = -hit_mass
        elif model == 'genie::SpectralFunc1d' and not child.spec.use_rfg_removal:
            maximum, proved = sf1d_momentum_binding_margin(child,assets,medium,hit_mass)
            valid &= proved
        else:
            # Constant removal gives an increasing FermiMover residual.
            remnant = medium.nucleus_mass-hit_mass
            valid &= jnp.isfinite(remnant) & (remnant>0.)
            maximum = p+child.parameters.removal+p*p/(2*jnp.where(valid,remnant,1.))-hit_mass
    elif keep_on_shell:
        maximum = -hit_mass**2/(jnp.hypot(hit_mass,p)+p)
    else:
        valid &= jnp.isfinite(medium.nucleus_mass) & jnp.isfinite(medium.remnant_mass)
        valid &= (medium.nucleus_mass>medium.remnant_mass) & (medium.remnant_mass>0.)
        maximum = p+jnp.hypot(medium.remnant_mass,p)-medium.nucleus_mass
    valid &= jnp.isfinite(maximum)
    return valid & (maximum<=0.), valid & (maximum==0.)



def effective_massless_nc_joins(child, medium, profile, energy, *, momentum_dependent):
    """Split the forward angular-support onset of each EffectiveSF channel."""
    histogram = nuclear_effective.histogram(child.parameters,child.spec)
    cap = jnp.max(jnp.where(histogram.masses>0.,histogram.edges[1:],0.))
    zero = jnp.zeros_like(cap)
    weights = nuclear_effective.channel_weights(child.parameters,child.spec)
    mass = profile.pdg_mass

    def gap(momentum, channel):
        e = nuclear_effective.initial_energies(child.parameters,momentum,mass,medium.other_mass,
            medium.nucleus_mass,medium.deuteron_mass,force_momentum_dependent=momentum_dependent)[channel]
        invariant = (e-momentum)*(e+momentum)
        delta = mass**2 + profile.q2_min - invariant
        required = (jnp.hypot(delta-2*profile.q2_min,2*mass*jnp.sqrt(profile.q2_min))+delta)/4.
        return energy*(e-momentum)-required

    def join(channel):
        def residual(p):
            return gap(p,channel)

        # Positive-state energies are nonincreasing in momentum. The required
        # beam-hit product decreases as invariant mass increases (recoil > 0).
        # Consequently this forward gap is strictly decreasing for p>=0.
        start,end = residual(zero),residual(cap)

        def solve():
            def bisect(function, _):
                def step(_, bracket):
                    lo,hi = bracket
                    mid=(lo+hi)/2
                    go_right=function(mid)>0.
                    return jnp.where(go_right,mid,lo),jnp.where(go_right,hi,mid)
                lo,hi=jax.lax.fori_loop(0,56,step,(zero,cap))
                return (lo+hi)/2.

            return jax.lax.custom_root(residual,cap/2.,bisect,
                                       lambda linear, value: value/linear(jnp.ones_like(value)))

        active = jnp.sum(weights)>0. if momentum_dependent else weights[channel]>0.
        inside = active & (start>0.) & (end<0.)
        root=jax.lax.cond(inside,solve,lambda:zero)
        endpoint=active & ((start==0.) | (end==0.))
        fill_tie=inside & jnp.any(root==histogram.edges)
        return root,endpoint | fill_tie

    if momentum_dependent:
        first,first_tie=join(0)
        return jnp.stack((first,)),first_tie
    first,first_tie=join(0)
    second,second_tie=join(1)
    return jnp.stack((first,second)),first_tie | second_tie


def local_binding_support(child, medium, hit_mass, vertex_r0, radial_spec, *,
                          keep_on_shell=False, momentum_dependent=False):
    """Check the full accepted LocalFGM law against the FermiMover lightcone."""
    controls = child.parameters
    h = controls.momentum
    rmax = nuclear_radial.radius_limit(nuclear_radial.RadialParameters(vertex_r0,controls.removal),
                                       child.target,radial_spec)
    kind,(a,b) = nuclear_general.density_parameters(child.target)
    peak = a*(max(0.,1.-1./b)**.5) if kind=='mho' and b>0. else 0.
    radii = jnp.array([0.,rmax,jnp.minimum(rmax,peak)])
    kf = nuclear_general.local_fermi_momentum(radii,child.target,hbarc=medium.hbarc)
    kmin,kmax = jnp.minimum(kf[0],kf[1]),jnp.max(kf)
    fills = nuclear_general._native_fill_grid(h.pmax,child.spec)
    bins = jnp.arange(child.spec.nbins+1)*h.pmax/child.spec.nbins
    lo,hi = bins[:-1],bins[1:]
    retained = (fills>0.) & (fills<h.pmax)
    # A native fill contributes only where its branch is active at nonzero
    # radial measure. The closure of each branch supplies its extremal kF.
    native_core = (fills<kmax) | ((kmin==kmax) & (fills<=kmax))
    core = retained & (h.src_fraction<1.) & native_core
    tail = retained & (h.src_fraction>0.) & (fills<h.cutoff) & (fills>kmin)
    active = jnp.stack((core,tail))
    kgl = jnp.stack((jnp.maximum(kmin,fills),jnp.full_like(fills,kmin)))
    kgh = jnp.stack((jnp.full_like(fills,kmax),jnp.minimum(kmax,fills)))
    lo,hi = jnp.broadcast_to(lo,kgl.shape),jnp.broadcast_to(hi,kgl.shape)
    correlated = child.flags['momentum_dependent']
    force_positive = child.flags['force_positive']
    replace_mb = child.flags['use_mb'] and not force_positive
    cap = (lambda k:nuclear_general.positive_removal_cap(k,hit_mass,controls.removal)) if correlated else (
        lambda k:jnp.where(controls.removal>=0.,h.pmax,0.)+jnp.zeros_like(k))
    clipped = jnp.minimum(hi,cap(kgh)) if force_positive or replace_mb else hi
    deterministic_active = active & (clipped>lo)
    # Removal decreases with momentum and increases with kF. Its strict
    # endpoint sign identifies a positive-measure replacement region without
    # roundoff from inverting the zero-removal surface.
    minimum_original = nuclear_general.local_removal_energy(
        hi, kgl, hit_mass, controls.removal, momentum_dependent=correlated)
    active_mb = active & (minimum_original < 0.) if replace_mb else jnp.zeros_like(active)

    # The empty-histogram atom exists in the interval where both lists of
    # positive fills are absent. Native XML makes its removal nonnegative.
    first_core = jnp.min(jnp.where(retained,fills,jnp.inf))
    last_tail = jnp.max(jnp.where(retained & (fills<h.cutoff),fills,0.))
    atom_low = jnp.maximum(kmin,jnp.where(h.src_fraction>0.,last_tail,0.))
    atom_high = jnp.minimum(kmax,jnp.where(h.src_fraction<1.,first_core,jnp.inf))
    atom = ((atom_high>atom_low) | ((kmin==kmax) & (atom_high==atom_low) &
            ((h.src_fraction==1.) | (kmax<first_core))))
    atom_er = nuclear_general.local_removal_energy(0.,atom_high,hit_mass,controls.removal,
                                                    momentum_dependent=correlated)
    hits = jnp.any(deterministic_active) | jnp.any(active_mb) | atom
    ma = medium.nucleus_mass
    valid = (jnp.isfinite(ma) & (ma>0.) & jnp.isfinite(hit_mass) & (hit_mass>0.) &
             jnp.isfinite(kmin) & jnp.isfinite(kmax) & (kmin>0.) & hits)
    if replace_mb:
        mb_active = jnp.any(active_mb) | (atom & (atom_er<0.))
        mb_valid = (jnp.isfinite(controls.src_removal_center) &
                    jnp.isfinite(controls.src_removal_sigma) & (controls.src_removal_sigma>0.))
        valid &= ~mb_active | mb_valid
        valid &= jnp.all(~active_mb | ((ma*ma-2*ma*hi)>=0.))
    if momentum_dependent:
        delta = ma-hit_mass
        valid &= delta>0.
        safe_delta = jnp.where(delta>0.,delta,1.)
        w = nuclear_general.local_removal_energy(clipped,kgh,hit_mass,controls.removal,
                                                  momentum_dependent=correlated)
        deterministic = clipped+w+clipped**2/(2*safe_delta)-hit_mass
        maximum = jnp.max(jnp.where(deterministic_active,deterministic,-jnp.inf))
        maximum = jnp.maximum(maximum,jnp.where(atom,atom_er-hit_mass,-jnp.inf))
        if replace_mb:
            # Every positive-p continuous MB interval has spacelike support in this
            # binding convention. Let D=MA-m and B=m-m²/(2MA). At p<=B the
            # residual at w_max is p²(1/(2D)-1/(MA-p+sqrt(MA²-2MAp)))>0,
            # since the denominator of the second term exceeds 2D.
            # At p>=B the reversed interval's upper endpoint is w=0. Its
            # residual is increasing and equals m⁴/(8D MA²)>0 already at B.
            valid &= ~jnp.any(active_mb)
            # A defensive raw negative-removal atom at p=0 only touches
            # the lightcone at the end of its replacement interval.
            maximum = jnp.where(atom & (atom_er<0.),jnp.maximum(maximum,0.),maximum)
    elif keep_on_shell:
        maximum = -hit_mass
    else:
        remnant = medium.remnant_mass
        valid &= jnp.isfinite(remnant) & (ma>remnant) & (remnant>0.)
        p = jnp.max(jnp.where(active_mb,hi,jnp.where(deterministic_active,clipped,0.)))
        maximum = p+jnp.hypot(remnant,p)-ma
    valid &= jnp.isfinite(maximum)
    return valid & (maximum<=0.), valid & (maximum==0.)

def _nonnegative_constant_removal(child):
    """Prove the sign for every rebind of this LocalFGM removal source."""
    if child.flags['momentum_dependent']:
        return False
    key = child.keys['removal']
    if key == 'NuclearUtils::BindEnergyPerNucleon':
        return nuclear_general.binding_energy_per_nucleon(child.target) >= 0.
    return key is not None and key.startswith('RFG-NucRemovalE@Pdg=')


def local_massless_pauli_total(child, profile, vertex_method, local_pauli,
                               keep_on_shell, momentum_dependent):
    """Whether the generated total uses the massless local recoil-sphere partition."""
    return (child.selection.algorithm.name == 'genie::LocalFGM' and local_pauli
            and profile.assume_free and profile.elastic_model is None and profile.lepton_mass == 0.
            and vertex_method in ('uniform_volume', 'density')
            and (not momentum_dependent or not child.flags['use_mb']
                 or (child.flags['momentum_dependent'] and child.flags['force_positive'])
                 or _nonnegative_constant_removal(child)))


def local_massive_pauli_total(child, profile, vertex_method, local_pauli,
                                             keep_on_shell, momentum_dependent):
    """Use exact massive recoil contacts at the common LocalFGM radius."""
    return (child.selection.algorithm.name == 'genie::LocalFGM' and local_pauli
            and profile.assume_free and profile.elastic_model is not None and profile.lepton_mass > 0.
            and vertex_method in ('uniform_volume','density')
            and (not momentum_dependent or not child.flags['use_mb']
                 or child.flags['force_positive'] or _nonnegative_constant_removal(child)))


def _physical_massive_transfer_threshold(initial, recoil, lepton, floor):
    """First rest-frame energy with a physical COM interval above Q² floor."""
    production = jnp.maximum(lepton,((recoil+lepton)**2-initial**2)/(2*initial))
    s = initial**2+lepton**2+2*initial*production
    root_s = jnp.sqrt(s)
    first = (s+lepton**2-initial**2)/(2*root_s)
    final = (s+lepton**2-recoil**2)/(2*root_s)
    maximum = 2*(first*final-lepton**2+
        _safe_positive_sqrt((first-lepton)*(first+lepton)*(final-lepton)*(final+lepton)))
    omega = (recoil**2-initial**2+floor)/(2*initial)
    q = jnp.hypot(omega,jnp.sqrt(floor))
    crossing = (omega+q*jnp.sqrt(1.+4*lepton**2/floor))/2
    return jnp.where(maximum<floor,jnp.maximum(production,crossing),production)


def expectation(parameters, energy, profile, child, medium, *,
                rule=Rule(), vertex_r0=1.4, method='density', radial_boundaries=None,
                table=None, assets=None, keep_on_shell=False, momentum_dependent=False,
                energy_bin=None, angle_bin=None, outgoing_energy=None, pauli_momentum=None,
                pauli_radius_dependent=True, pauli_hbarc=None, spectral_prior=None, exact_density_radius=False, lab_transfer=False,
                fixed_lab_phase=False, state_outgoing_order=None, local_pauli_total_cdf=False,
                varying_vertex_radius=True, varying_generated_recoil=True, exact_uniform_radius=False, **rate_options):
    """Per-species total, outgoing density or bin over generated hit states.

    The initial state stays normalized even where the response is kinematically
    zero. An optional final-state Pauli veto requires an assume-free elementary
    rate, because the analytic native suppression already incorporates blocking.
    The explicit veto preserves rejected states as zeros without conditioning.
    A supplied spectral prior contains Cartesian momentum and removal energy
    before the single native generation call. The supported-target default
    uses the conditional accepted law.
    """
    if child.target != profile.target:
        raise ValueError('Initial-state child target must match the fixed-state rate target')
    if profile.cc_recoil_mass is not None:
        raise ValueError('Use the separate legacy LS owner for CC')
    if angle_bin is not None and energy_bin is None and outgoing_energy is None:
        raise ValueError('The angle bin requires an explicit outgoing energy or window')
    if outgoing_energy is not None and energy_bin is not None:
        raise ValueError('Choose an outgoing density or an energy bin')
    if pauli_momentum is not None and not profile.assume_free:
        raise ValueError('Final-state Pauli veto requires the unsuppressed elementary rate profile')
    model = child.selection.algorithm.name
    local_total = pauli_momentum is not None and energy_bin is None and outgoing_energy is None
    pauli_arguments = (child, profile, method, pauli_radius_dependent, keep_on_shell, momentum_dependent)
    massless_local_phase = local_total and local_massless_pauli_total(*pauli_arguments)
    massive_local_phase = local_total and local_massive_pauli_total(*pauli_arguments)
    if type(local_pauli_total_cdf) is not bool:
        raise TypeError('The radius-independent local-Pauli total contract is static')
    if local_pauli_total_cdf and (not nuclear_elastic_vertex_total.eligible(
            child,profile,method,pauli_radius_dependent) or pauli_momentum is None or
            pauli_hbarc is None or energy_bin is not None or outgoing_energy is not None or lab_transfer):
        raise ValueError('CDF total requires a radius-independent initial law and native local recoil veto')
    sampling_child = child
    if (massless_local_phase and momentum_dependent and child.flags['use_mb']
            and not child.flags['force_positive'] and _nonnegative_constant_removal(child)):
        # No accepted state can enter replacement. Keep the complete histogram
        # and sigma validation while omitting its unused removal quadrature.
        sampling_child = replace(child, flags={**child.flags, 'use_mb': False})
    if state_outgoing_order is not None:
        local = model=='genie::LocalFGM'
        named = (model=='genie::FGMBodekRitchie' and pauli_momentum is not None and
                 not pauli_radius_dependent and profile.assume_free)
        bound = (pauli_momentum is None and (model=='genie::EffectiveSF' or
                 (model=='genie::FGMBodekRitchie' and momentum_dependent)))
        if (not lab_transfer or energy_bin is None or not (bound or ((local or named) and not momentum_dependent))
                or keep_on_shell or profile.lepton_mass!=0. or profile.elastic_model is not None):
            raise ValueError('Held-state lab transfer needs a supported bound massless Ahrens bin')
    if exact_density_radius:
        density_args = (child,profile,method,pauli_radius_dependent,keep_on_shell,momentum_dependent)
        if (method != 'density' or energy_bin is not None or outgoing_energy is not None
                or pauli_momentum is None or not (local_massless_pauli_total(*density_args)
                    or local_massive_pauli_total(*density_args))):
            raise ValueError('The continuous radius column requires a same-local density-vertex Pauli total')
        original_r0 = vertex_r0
        # All local nuclear and Pauli states depend on physical radius. On
        # each smooth branch R0 moves the upper endpoint and may also move
        # the sampled envelope height. Other XML leaves retain their live shells.
        vertex_r0 = jax.lax.stop_gradient(original_r0)
    if exact_uniform_radius:
        if (method != 'uniform_volume' or energy_bin is not None or outgoing_energy is not None or pauli_momentum is None
                or not local_massive_pauli_total(
                    child, profile, method, pauli_radius_dependent, keep_on_shell, momentum_dependent)):
            raise ValueError('The uniform shell requires a same-Local massive radical-binding Pauli total')
        original_r0 = vertex_r0
        # The absolute radial nodes depend on R0 only through the upper limit.
        vertex_r0 = jax.lax.stop_gradient(original_r0)
    if model == 'genie::LocalFGM':
        settings = nuclear_radial.RadialSpec(child.spec, method=method,
            momentum_dependent=child.flags['momentum_dependent'], force_positive=child.flags['force_positive'])
        parameters_at_radius = nuclear_radial.RadialParameters(vertex_r0, child.parameters.removal)
        boundaries = nuclear_radial.radial_partition(child.parameters.momentum, parameters_at_radius,
            child.target, profile.pdg_mass, settings, hbarc=medium.hbarc,
            split_removal_zero=child.flags['use_mb'])
        radial_boundaries = (boundaries if radial_boundaries is None else
                             jnp.concatenate((boundaries, radial_boundaries)))
    spectral_reset=child.flags.get('native_missing_target_reset',False)
    use_spectral_marginal = model=='genie::SpectralFunc' and not (momentum_dependent or spectral_reset)
    if model in ('genie::SpectralFunc','genie::SpectralFunc1d') and assets is None and not spectral_reset:
        raise ValueError('Spectral FermiMover requires its verified native assets')
    if model == 'genie::LocalFGM':
        domain_valid,touches_lightcone = local_binding_support(child,medium,profile.pdg_mass,
            vertex_r0,settings,keep_on_shell=keep_on_shell,momentum_dependent=momentum_dependent)
    else:
        domain_valid,touches_lightcone = nonlocal_binding_support(child,medium,profile.pdg_mass,
            table=table,assets=assets,keep_on_shell=keep_on_shell,momentum_dependent=momentum_dependent)
    history = None
    prior_hit = None
    if spectral_prior is not None:
        if model not in ('genie::SpectralFunc1d','genie::SpectralFunc'):
            raise ValueError('An explicit FermiMover history requires a spectral model')
        spectral_prior = jnp.asarray(spectral_prior,dtype=jnp.float64)
        if spectral_prior.shape != (4,):
            raise ValueError('Provide the prior model momentum (px,py,pz) and removal energy')
        if not spectral_reset:
            if model == 'genie::SpectralFunc1d':
                proposal = nuclear_spectral1d_sampler.proposal_acceptance(assets,child.parameters,child.spec)
                history = nuclear_sampler_history.sf1d_state_mixture(proposal.probability,1)
            else:
                proposal = nuclear_sampler_history.sf2d_proposal_acceptance(assets)
                history = nuclear_sampler_history.sf2d_state_mixture(proposal.probability,1)
            p3,removal = spectral_prior[:3],spectral_prior[3]
            prior_p = jnp.linalg.norm(p3)
            unit = nuclear_measure.StateRule(jnp.atleast_1d(prior_p),jnp.atleast_1d(removal),
                jnp.ones(1),jnp.asarray(1.),jnp.all(jnp.isfinite(spectral_prior)))
            prior = nuclear_measure.fermi_mover_rule(child,unit,mass=profile.pdg_mass,
                nucleus_mass=medium.nucleus_mass,remnant_mass=medium.remnant_mass,
                other_mass=medium.other_mass,deuteron_mass=medium.deuteron_mass,
                keep_on_shell=keep_on_shell,momentum_dependent=momentum_dependent)
            prior_hit = jnp.concatenate((p3,prior.energy))
            prior_valid = prior.valid & (prior.energy[0]>prior_p)
            touches_lightcone &= proposal.probability>0.
            domain_valid = (proposal.valid & history.valid & ((proposal.probability==0.) | domain_valid) &
                            ((proposal.probability==1.) | prior_valid))

    def spectral_rule(boundaries):
        marginal = nuclear_spectral.marginal_rule(assets,coordinate='momentum',order=rule.momentum,
                                                  boundaries=boundaries)
        return nuclear_measure.StateRule(marginal.nodes,jnp.zeros_like(marginal.nodes),
                                          marginal.weights,marginal.normalization,marginal.valid)

    vertices = nuclear_measure.vertex_rule(vertex_r0, child.target, method=method,
                                           order=rule.radius, boundaries=radial_boundaries)
    if exact_density_radius:
        variation = nuclear_vertex_cdf.density_radius_variation(vertex_r0, child.target, vertices)
        # The normalized height variation weights the same original responses
        # in the same traversal. Other XML leaves retain their moving shells.
        vertices = vertices._replace(weights=vertices.weights + (original_r0 - vertex_r0)
                                     * jax.lax.stop_gradient(variation.weight_derivative))
    directions = gauss_legendre(rule.direction)
    transfer = gauss_legendre(rule.transfer)
    momentum_joins = None
    momentum_boundary = jnp.asarray(False)
    if (model == 'genie::EffectiveSF' and profile.elastic_model is None and profile.lepton_mass == 0. and
            profile.cc_recoil_mass is None and energy_bin is None and outgoing_energy is None and
            (pauli_momentum is None or local_pauli_total_cdf)):
        momentum_joins,momentum_boundary = effective_massless_nc_joins(
            child,medium,profile,energy,momentum_dependent=momentum_dependent)
    energies = ((outgoing_energy,) if outgoing_energy is not None else energy_bin)
    independent_projection = (energies is not None and not (momentum_dependent or spectral_reset)
                              and model in ('genie::FGMBodekRitchie','genie::LocalFGM','genie::SpectralFunc','genie::SpectralFunc1d'))
    floor = parameters.get('EM-Q2-min',profile.q2_min)
    mass = profile.pdg_mass

    def angle_transfers(outgoing):
        if angle_bin is None:
            return ()
        return elastic_outgoing.lab_transfer_at_cosine(energy,outgoing,profile.lepton_mass,angle_bin)

    if independent_projection:
        def momentum_contacts(outgoing):
            q2_contacts=angle_transfers(outgoing)
            if keep_on_shell:
                return elastic_outgoing.on_shell_energy_density_momentum_joins(
                    energy,outgoing,profile.lepton_mass,mass,mass,floor,q2_contacts=q2_contacts)
            return elastic_outgoing.ground_remnant_energy_density_momentum_joins(
                energy,outgoing,profile.lepton_mass,mass,medium.nucleus_mass,medium.remnant_mass,
                floor,q2_contacts=q2_contacts)

        momentum_joins = jnp.concatenate(tuple(momentum_contacts(outgoing) for outgoing in energies))

    constant_removal_projection = (energies is not None and momentum_dependent and not spectral_reset
        and (model == 'genie::FGMBodekRitchie' or
             (model == 'genie::SpectralFunc1d' and child.spec.use_rfg_removal)))
    effective_projection = energies is not None and model == 'genie::EffectiveSF'
    quadratic_projection = constant_removal_projection or effective_projection
    if quadratic_projection:
        cap = nuclear_binding_domain.momentum_support(child,table=table,assets=assets).upper
        removal = (nuclear_effective.binding_energy(child.parameters) if effective_projection
                   else child.parameters.removal)
        energy_at_zero = mass-removal
        denominator = medium.nucleus_mass-mass
        has_second = effective_projection and not momentum_dependent
        if has_second:
            first_weight,second_weight = nuclear_effective.channel_weights(child.parameters,child.spec)
        else:
            first_weight,second_weight = 1.,0.
        pair_mass = medium.deuteron_mass-2*removal

        def momentum_contacts(outgoing):
            q2_contacts = angle_transfers(outgoing)
            first,tie = quadratic_contacts.momentum_joins(
                energy,outgoing,profile.lepton_mass,mass,energy_at_zero,denominator,
                jnp.where(first_weight>0.,cap,0.),floor,q2_contacts=q2_contacts)
            if not has_second:
                return first,tie
            second = elastic_outgoing.ground_remnant_energy_density_momentum_joins(
                energy,outgoing,profile.lepton_mass,mass,pair_mass,medium.other_mass,
                floor,q2_contacts=q2_contacts)
            return jnp.concatenate((first,jnp.where(second_weight>0.,second,0.))),tie

        contacts, ties = zip(*(momentum_contacts(outgoing) for outgoing in energies),strict=True)
        momentum_joins = jnp.concatenate(contacts)
        momentum_boundary |= jnp.any(jnp.stack(ties))

    spline_projection = (energies is not None and momentum_dependent and not spectral_reset and
                         model=='genie::SpectralFunc1d' and not child.spec.use_rfg_removal)
    if spline_projection:
        spline_cells = _sf1d_hit_energy_cells(child,assets,medium,mass)

        def spline_pauli_contacts(outgoing,kf):
            omega = energy-outgoing
            recoil = jnp.hypot(mass,kf)

            def for_cell(cell):
                coefficients,lo,hi = cell
                return polynomial_contacts.spline_contacts(
                    coefficients,lo,hi,omega,mass,0.,pauli_energy=recoil)

            roots,ties = jax.lax.map(for_cell,spline_cells)
            return roots.ravel(),jnp.any(ties)

        def spline_geometry_contacts(outgoing):
            omega = energy-outgoing
            transfers,valid = _outgoing_transfer_contacts(
                energy,outgoing,profile.lepton_mass,floor,angle_transfers(outgoing))

            def for_transfer(entry):
                q2,enabled = entry
                q = _safe_positive_sqrt(omega**2+q2)

                def for_cell(cell):
                    coefficients,lo,hi = cell
                    return polynomial_contacts.spline_contacts(
                        coefficients,lo,jnp.where(enabled,hi,lo),omega,mass,q)

                return jax.lax.map(for_cell,spline_cells)

            roots,ties = jax.lax.map(for_transfer,(transfers,valid))
            opening,opening_tie = spline_pauli_contacts(outgoing,0.)
            return jnp.concatenate((roots.ravel(),opening)),jnp.any(ties)|opening_tie

        contacts,ties = zip(*(spline_geometry_contacts(outgoing) for outgoing in energies),strict=True)
        momentum_joins = jnp.concatenate(contacts)
        momentum_boundary |= jnp.any(jnp.stack(ties))

    radius_only_pauli = (outgoing_energy is not None and pauli_momentum is not None and
        pauli_radius_dependent and pauli_hbarc is not None and model!='genie::LocalFGM' and
        (independent_projection or quadratic_projection or spline_projection or spectral_reset)) or local_pauli_total_cdf
    placement_r0 = jax.lax.stop_gradient(vertex_r0) if lab_transfer else vertex_r0
    cdf = (nuclear_vertex_cdf.PauliMeasure(placement_r0,child.target,pauli_hbarc,method,rule.radius)
           if radius_only_pauli else None)

    def independent_pauli_contact(outgoing, kf):
        if keep_on_shell:
            return elastic_outgoing.on_shell_pauli_momentum_join(energy,outgoing,mass,mass,kf)
        return elastic_outgoing.ground_remnant_pauli_momentum_join(
            energy,outgoing,medium.nucleus_mass,medium.remnant_mass,mass,kf)

    def quadratic_pauli_contacts(outgoing, kf):
        first = quadratic_contacts.pauli_momentum_join(
            energy,outgoing,mass,energy_at_zero,denominator,kf)
        first = jnp.where(first_weight>0.,first,0.)
        if not has_second:
            return jnp.atleast_1d(first)
        second = elastic_outgoing.ground_remnant_pauli_momentum_join(
            energy,outgoing,pair_mass,medium.other_mass,mass,kf)
        return jnp.stack((first,jnp.where(second_weight>0.,second,0.)))

    recoil_levels = cdf.recoil_boundaries() if radius_only_pauli else ()
    if radius_only_pauli and (independent_projection or quadratic_projection or spline_projection):
        if spline_projection:
            contacts_for = lambda outgoing,kf:spline_pauli_contacts(outgoing,kf)[0]
        else:
            contacts_for = independent_pauli_contact if independent_projection else quadratic_pauli_contacts
        extra = jnp.concatenate(tuple(jnp.atleast_1d(contacts_for(outgoing,kf))
                                      for outgoing in energies for kf in recoil_levels))
        momentum_joins = jnp.concatenate((momentum_joins,extra))

    uses_fixed_radius_pauli = pauli_momentum is not None and not radius_only_pauli
    spectral_marginal = (spectral_rule(momentum_joins)
                         if use_spectral_marginal and not local_pauli_total_cdf and (not uses_fixed_radius_pauli or not independent_projection)
                         else None)

    def at_radius(radius):
        pauli = pauli_momentum(radius) if uses_fixed_radius_pauli else None
        state_boundaries = momentum_joins
        state_boundary = jnp.asarray(False)
        # A correlated SF2d source retains its native momentum/removal triangles.
        joint_spectral = model=='genie::SpectralFunc' and momentum_dependent
        massive_radical = profile.lepton_mass>0. and model!='genie::EffectiveSF' and not momentum_dependent
        if local_pauli_total_cdf and not (spectral_reset or joint_spectral):
            if model=='genie::SpectralFunc1d' and momentum_dependent and not child.spec.use_rfg_removal:
                cells = _sf1d_hit_energy_cells(child,assets,medium,profile.pdg_mass)
                def level_contacts(kf):
                    def cell_contacts(cell):
                        coeff,lo,hi = cell
                        if profile.lepton_mass>0.:
                            return polynomial_contacts.massive_polynomial_total_pauli_joins(
                                coeff,lo,hi,energy,profile.lepton_mass,profile.pdg_mass,kf,floor)
                        return polynomial_contacts.spline_total_pauli_joins(
                            coeff,lo,hi,energy,profile.pdg_mass,kf,floor)
                    return jax.lax.map(cell_contacts,cells)
                roots,ties = jax.lax.map(level_contacts,jnp.asarray(recoil_levels))
                state_boundaries,state_boundary = roots.ravel(),jnp.any(ties)
            else:
                upper = (nuclear_binding_domain.momentum_support(child,table=table,assets=assets).upper
                         if massive_radical or model=='genie::EffectiveSF' or momentum_dependent else None)
                extra, tie = nuclear_elastic_vertex_total.momentum_contacts(
                    child, medium, profile, energy, recoil_levels, floor, keep_on_shell=keep_on_shell,
                    momentum_dependent=momentum_dependent, support_upper=upper)
                state_boundaries = extra if momentum_joins is None else jnp.concatenate((momentum_joins,extra))
                state_boundary |= tie
        if massive_local_phase:
            cap = child.parameters.momentum.pmax
            if momentum_dependent and child.flags['momentum_dependent']:
                kf = nuclear_general.local_fermi_momentum(radius,child.target,hbarc=medium.hbarc)
                offset = mass-child.parameters.removal-jnp.hypot(mass,kf)
                denominator = medium.nucleus_mass-mass
                state_boundaries, state_boundary = polynomial_contacts.correlated_massive_total_pauli_joins(
                    offset, denominator, cap, energy, profile.lepton_mass, mass, pauli, floor)
                opening, phase_tie = polynomial_contacts.correlated_massive_phase_openings(
                    offset, denominator, cap, energy, profile.lepton_mass, mass, floor)
            elif momentum_dependent:
                half = cap/2
                curvature = -half**2/(2*(medium.nucleus_mass-mass))
                coefficients = jnp.stack((mass-child.parameters.removal+curvature,2*curvature,curvature))
                state_boundaries, state_boundary = polynomial_contacts.massive_polynomial_total_pauli_joins(
                    coefficients, 0., cap, energy, profile.lepton_mass, mass, pauli, floor)
                opening, phase_tie = polynomial_contacts.polynomial_massive_phase_openings(
                    coefficients, cap, energy, profile.lepton_mass, mass, floor)
            else:
                offset, radical_mass, sign = ((0.,profile.pdg_mass,1.) if keep_on_shell else
                                               (medium.nucleus_mass,medium.remnant_mass,-1.))
                state_boundaries, state_boundary = polynomial_contacts.massive_radical_total_pauli_joins(
                    energy, profile.lepton_mass, profile.pdg_mass, pauli, floor, cap, offset, radical_mass, sign)
                opening, phase_tie = polynomial_contacts.radical_massive_phase_openings(
                    energy, profile.lepton_mass, profile.pdg_mass, floor, cap, offset, radical_mass, sign)
            state_boundaries = jnp.concatenate((state_boundaries, opening))
            state_boundary |= phase_tie
        if massless_local_phase:
            if momentum_dependent and child.flags['momentum_dependent']:
                kf = nuclear_general.local_fermi_momentum(radius,child.target,hbarc=medium.hbarc)
                offset = profile.pdg_mass-child.parameters.removal-jnp.hypot(profile.pdg_mass,kf)
                state_boundaries,state_boundary = polynomial_contacts.correlated_total_pauli_joins(
                    energy,profile.pdg_mass,mass,offset,medium.nucleus_mass-profile.pdg_mass,
                    child.parameters.momentum.pmax,pauli,floor)
            elif momentum_dependent:
                state_boundaries,state_boundary = quadratic_contacts.total_pauli_momentum_joins(
                    energy,mass,profile.pdg_mass-child.parameters.removal,
                    medium.nucleus_mass-profile.pdg_mass,child.parameters.momentum.pmax,pauli,floor)
            elif keep_on_shell:
                state_boundaries = elastic_outgoing.on_shell_pauli_total_momentum_joins(
                    energy, profile.pdg_mass, mass, pauli, floor)
            else:
                state_boundaries = elastic_outgoing.ground_remnant_pauli_total_momentum_joins(
                    energy, medium.nucleus_mass, medium.remnant_mass, mass, pauli, floor)
        if energies is not None and model=='genie::LocalFGM' and momentum_dependent:
            delta = medium.nucleus_mass-mass
            cap = child.parameters.momentum.pmax
            removal = child.parameters.removal
            locally_correlated = child.flags['momentum_dependent']
            kf = nuclear_general.local_fermi_momentum(radius,child.target,hbarc=medium.hbarc)
            offset = mass-removal-jnp.hypot(mass,kf)

            def local_contacts(outgoing):
                if not locally_correlated:
                    contacts,tie = quadratic_contacts.momentum_joins(
                        energy,outgoing,profile.lepton_mass,mass,mass-removal,
                        delta,cap,floor,q2_contacts=angle_transfers(outgoing))
                    if pauli is not None:
                        gate = quadratic_contacts.pauli_momentum_join(
                            energy,outgoing,mass,mass-removal,delta,pauli)
                        contacts = jnp.concatenate((contacts,jnp.atleast_1d(gate)))
                    return contacts,tie

                omega = energy-outgoing
                transfers,valid = _outgoing_transfer_contacts(
                    energy,outgoing,profile.lepton_mass,floor,angle_transfers(outgoing))

                def recoil_contacts(entry):
                    q2,enabled = entry
                    q = _safe_positive_sqrt(omega**2+q2)
                    contacts,tie = polynomial_contacts.local_correlated_contacts(
                        offset,delta,0.,jnp.where(enabled,cap,0.),omega,mass,mass,q)
                    return contacts,tie & enabled

                contacts,ties = jax.lax.map(recoil_contacts,(transfers,valid))
                recoil_level = jnp.hypot(mass,0. if pauli is None else pauli)
                opening,opening_tie = polynomial_contacts.local_correlated_contacts(
                    offset,delta,0.,cap,omega,mass,mass,0.,pauli_energy=recoil_level)
                return jnp.concatenate((contacts.ravel(),opening)),jnp.any(ties) | opening_tie

            contacts,ties = zip(*(local_contacts(outgoing) for outgoing in energies),strict=True)
            state_boundaries = jnp.concatenate(contacts)
            state_boundary = jnp.any(jnp.stack(ties))
        if pauli is not None and independent_projection:
            joins = jnp.stack(tuple(independent_pauli_contact(outgoing,pauli) for outgoing in energies))
            state_boundaries = jnp.concatenate((momentum_joins,joins))
            if state_outgoing_order is not None and angle_bin is not None:
                cap = nuclear_binding_domain.momentum_support(child,table=table,assets=assets).upper
                angular = elastic_lab_transfer.fixed_pauli_momentum_contacts(
                    energy,angle_bin,cap,pauli,nucleus_mass=medium.nucleus_mass,
                    remnant_mass=medium.remnant_mass,recoil_mass=mass,floor=floor)
                state_boundaries = jnp.concatenate((state_boundaries,angular))
        if pauli is not None and quadratic_projection:
            joins = jnp.concatenate(tuple(quadratic_pauli_contacts(outgoing,pauli) for outgoing in energies))
            state_boundaries = jnp.concatenate((momentum_joins,joins))

        if pauli is not None and spline_projection:
            joins,ties = zip(*(spline_pauli_contacts(outgoing,pauli) for outgoing in energies),strict=True)
            state_boundaries = jnp.concatenate((momentum_joins,*joins))
            state_boundary |= jnp.any(jnp.stack(ties))

        def apply_radius_gate(result, hit_energy, outgoing):
            recoil_energy = energy+hit_energy-outgoing
            p = _safe_positive_sqrt((recoil_energy-mass)*(recoil_energy+mass))
            probability = nuclear_vertex_cdf.pauli_probability(
                p,vertex_r0,child.target,method=method,hbarc=pauli_hbarc,order=rule.radius)
            gate = jnp.where(recoil_energy>=mass,probability.value,0.)
            projected_value = gate*result.value
            status = jnp.where((result.value_status==Status.OK) & (projected_value==0.),
                               Status.PHYSICAL_ZERO,result.value_status)
            status = jnp.where(probability.valid,status,Status.INVALID_INPUT)
            gradient = jnp.where(probability.derivative_boundary & (status<=Status.PHYSICAL_ZERO),
                                 Status.UNDEFINED_DERIVATIVE,jnp.maximum(status,result.gradient_status))
            return elastic.Result(projected_value,status,gradient)

        def at_hit(hit, *, fixed_prior=False):
            hit_energy = hit[3]
            state = elastic.from_lab(energy, hit, radius, lepton_mass=profile.lepton_mass)
            if local_pauli_total_cdf:
                geometry = elastic_outgoing.geometry(energy,hit,profile.lepton_mass,profile.lepton_mass,
                                                     profile.pdg_mass)
                return _prediction(nuclear_elastic_vertex_total.integral(parameters,state,profile,geometry,
                    cdf,transfer,total_energy=energy+hit_energy,azimuth_order=rule.direction,
                    varying_radius=varying_vertex_radius,varying_recoil=varying_generated_recoil and not fixed_prior,
                    on_shell_rest_momentum=(jnp.linalg.norm(hit[:3]) if keep_on_shell and not momentum_dependent and model!='genie::EffectiveSF' else None),
                    **rate_options))
            if energy_bin is None and outgoing_energy is None and pauli is None:
                return _prediction(elastic.integral(parameters, state, profile, transfer, **rate_options))
            geometry = elastic_outgoing.geometry(energy, hit, profile.lepton_mass, profile.lepton_mass,
                                                 profile.pdg_mass)
            if outgoing_energy is not None:
                lab_transfer = None if angle_bin is None else angle_transfers(outgoing_energy)[::-1]
                result = elastic.outgoing_energy_density(parameters,state,profile,geometry,outgoing_energy,
                                                        transfer,lab_transfer_limits=lab_transfer,**rate_options)
                if radius_only_pauli:
                    result = apply_radius_gate(result,hit_energy,outgoing_energy)
                if pauli is not None:
                    recoil_energy = energy+hit_energy-outgoing_energy
                    minimum = jnp.hypot(profile.pdg_mass,pauli)
                    valid = jnp.isfinite(pauli) & (pauli >= 0.)
                    blocked = valid & (recoil_energy < minimum) & (result.value_status <= Status.PHYSICAL_ZERO)
                    status = jnp.where(valid,jnp.where(blocked,Status.PHYSICAL_ZERO,result.value_status),
                                       Status.INVALID_INPUT)
                    gradient = jnp.where(valid & ~blocked,result.gradient_status,status)
                    gradient = jnp.where((status <= Status.PHYSICAL_ZERO) & (recoil_energy == minimum),
                                         Status.UNDEFINED_DERIVATIVE,gradient)
                    value = jnp.where(valid,jnp.where(blocked,0.,result.value),jnp.nan)
                    result = elastic.Result(value,status,gradient)
                return _prediction(result)
            lower, upper = (0., energy + hit_energy) if energy_bin is None else energy_bin
            angular = angle_bin is not None
            valid = geometry.valid
            pauli_contact = jnp.asarray(False)
            if pauli is not None:
                recoil_minimum_energy = jnp.hypot(profile.pdg_mass, pauli)
                ceiling = energy + hit_energy - recoil_minimum_energy
                if energy_bin is not None:
                    pauli_contact = jnp.all(hit[:3]==0.) & ((ceiling==lower) | (ceiling==upper))
                upper = jnp.maximum(lower, jnp.minimum(upper, ceiling))
                valid &= jnp.isfinite(pauli) & (pauli >= 0)
            if angular:
                if profile.lepton_mass == 0:
                    fraction, joins = elastic_outgoing.massless_energy_angle_bin(geometry, energy,
                        lower, upper, angle_bin[0], angle_bin[1])
                else:
                    fraction, joins = elastic_outgoing.massive_energy_angle_bin(geometry, energy,
                        profile.lepton_mass, lower, upper, angle_bin[0], angle_bin[1])
            else:
                fraction = lambda q: geometry.energy_bin_fraction(q,lower,upper)
                joins = geometry.energy_bin_joins(lower,upper)
            qlo, qhi = geometry.q2_bounds
            result = elastic.integral(parameters, state, profile, transfer, lower=qlo, upper=qhi,
                                      projection=fraction, projection_joins=joins,
                                      open_kinematic_quadrature=massless_local_phase or massive_local_phase,
                                      **rate_options)
            gradient = jnp.where(pauli_contact & (result.gradient_status<=Status.PHYSICAL_ZERO),
                                 Status.UNDEFINED_DERIVATIVE,result.gradient_status)
            return _prediction(elastic.Result(jnp.where(valid, result.value, jnp.nan),
                jnp.where(valid, result.value_status, Status.INVALID_INPUT),
                jnp.where(valid, gradient, Status.INVALID_INPUT)))

        def at_state(pair):
            momentum, hit_energy = pair
            if lab_transfer:
                angles = (-1.,1.) if angle_bin is None else angle_bin

                def ring_density(outgoing):
                    result = elastic_lab_transfer.density(parameters,profile,energy,outgoing,
                        momentum,hit_energy,radius,cosine_limits=angles,transfer_rule=transfer,
                        azimuth_rule=directions,fixed_phase=fixed_lab_phase,**rate_options)
                    if radius_only_pauli:
                        result = apply_radius_gate(result,hit_energy,outgoing)
                    return _prediction(result)

                def moving():
                    if state_outgoing_order is None:
                        return ring_density(outgoing_energy)
                    lower,upper = energy_bin
                    if angle_bin is not None:
                        upper = jnp.where(angles[0]==angles[1],lower,upper)
                    gate_valid = jnp.asarray(True)
                    if pauli is not None:
                        gate_valid = jnp.isfinite(pauli) & (pauli>=0.)
                        ceiling = energy+hit_energy-jnp.hypot(profile.pdg_mass,pauli)
                        upper = jnp.maximum(lower,jnp.minimum(upper,ceiling))
                    contacts = elastic_lab_transfer.outgoing_contacts(
                        energy,lower,upper,angles,jnp.atleast_1d(momentum),jnp.empty((0,)),
                        nucleus_mass=medium.nucleus_mass,remnant_mass=medium.remnant_mass,
                        recoil_mass=profile.pdg_mass,floor=floor,
                        hit_energies=jnp.atleast_1d(hit_energy) if momentum_dependent or model=='genie::EffectiveSF' else None)
                    return integrate_energy_density(ring_density,lower,upper,
                        gauss_legendre(state_outgoing_order),boundaries=contacts,valid=gate_valid,affine=True)

                if model=='genie::LocalFGM':
                    return jax.lax.cond(momentum>0.,moving,
                                        lambda:at_hit(jnp.array([0.,0.,0.,hit_energy])))
                return moving()

            def at_direction(cosine):
                px = momentum*jnp.sqrt(1-cosine**2)
                return at_hit(jnp.array([px,0.,momentum*cosine,hit_energy]))

            invariant2 = (hit_energy - momentum)*(hit_energy + momentum)
            timelike = (hit_energy > 0.) & (invariant2 > 0.)
            mass = jnp.sqrt(jnp.where(timelike,invariant2,profile.pdg_mass**2))
            cutoff = parameters.get('EM-Q2-min',profile.q2_min)
            cutoff_valid = jnp.isfinite(cutoff) & (cutoff > 0.)
            safe_cutoff = jnp.where(cutoff_valid,cutoff,profile.q2_min)
            threshold_for = (elastic.weak_transfer_threshold if profile.elastic_model is None else
                             elastic.electromagnetic_transfer_threshold)
            threshold = threshold_for(mass,profile.pdg_mass,profile.lepton_mass,safe_cutoff)
            if massive_local_phase:
                physical = _physical_massive_transfer_threshold(
                    mass, profile.pdg_mass, profile.lepton_mass, safe_cutoff)
                threshold = jnp.maximum(threshold, physical)
            momentum_beam = jnp.sqrt(jnp.maximum((energy-profile.lepton_mass)*(energy+profile.lepton_mass),0.))
            scale = momentum_beam*momentum/mass
            center = energy*hit_energy/mass
            edge = (center-threshold)/jnp.where(scale > 0.,scale,1.)
            upper_cosine = jnp.where(scale > 0.,jnp.clip(edge,-1.,1.),jnp.where(center>threshold,1.,-1.))
            pauli_only = pauli is not None and energy_bin is None and outgoing_energy is None
            if energies is not None or pauli_only or local_pauli_total_cdf:
                contact_energies=(tuple(energy+hit_energy-jnp.hypot(profile.pdg_mass,kf)
                                        for kf in recoil_levels) if local_pauli_total_cdf else energies)
                if pauli is not None:
                    ceiling=energy+hit_energy-jnp.hypot(profile.pdg_mass,pauli)
                    if pauli_only:
                        contact_energies=(ceiling,)
                    elif energy_bin is not None:
                        contact_energies=(*energies,jnp.clip(ceiling,*energy_bin))

                suppression_joins = jnp.empty((0,))
                if model=='genie::EffectiveSF' and outgoing_energy is not None:
                    fixed_mass = elastic.State(center,mass,radius,energy)
                    suppression_joins = elastic.suppression_transfer_joins(fixed_mass,profile,rate_options)

                def polar_contacts(outgoing):
                    transfer_joins = jnp.concatenate((jnp.asarray(angle_transfers(outgoing)),suppression_joins))
                    return elastic_outgoing.energy_density_direction_joins(energy,outgoing,hit_energy,momentum,
                        mass,profile.lepton_mass,profile.pdg_mass,safe_cutoff,upper_cosine,
                        q2_contacts=transfer_joins)

                joins=jnp.sort(jnp.concatenate(tuple(polar_contacts(outgoing) for outgoing in contact_energies)))
                width = jnp.diff(joins)[:,None]
                angle = jnp.pi*directions.nodes
                cosine = jnp.where(width>0.,joins[:-1,None]+width*(1.-jnp.cos(angle))/2.,0.).ravel()
                weights = (width*(jnp.pi/4.)*jnp.sin(angle)*directions.weights).ravel()
            else:
                cosine = -1.+(upper_cosine+1.)*directions.nodes
                weights = (upper_cosine+1.)*directions.weights/2.
            boundary = jnp.where(scale > 0.,jnp.abs(edge)==1.,center==threshold)
            return _average(weights,cosine,at_direction,valid=timelike & cutoff_valid,boundary=boundary)

        def accepted():
            if use_spectral_marginal:
                initial = spectral_rule(state_boundaries) if spectral_marginal is None else spectral_marginal
            else:
                initial = nuclear_measure.conditional_rule(sampling_child, radius, mass=profile.pdg_mass,
                    nucleus_mass=medium.nucleus_mass, table=table, assets=assets, order=rule.momentum,
                    replacement_order=rule.removal, hbarc=medium.hbarc, momentum_boundaries=state_boundaries)
            bound = nuclear_measure.fermi_mover_rule(child, initial, mass=profile.pdg_mass,
                nucleus_mass=medium.nucleus_mass, remnant_mass=medium.remnant_mass,
                other_mass=medium.other_mass, deuteron_mass=medium.deuteron_mass,
                keep_on_shell=keep_on_shell, momentum_dependent=momentum_dependent)
            return _average(bound.weights,(bound.momentum,bound.energy),at_state,
                            valid=bound.valid,boundary=state_boundary)

        if history is None:
            return accepted()
        weights=jnp.stack((history.stale,history.accepted))

        def component(index):
            return jax.lax.cond(index==0,lambda:at_hit(prior_hit, fixed_prior=True),accepted)

        return _average(weights,jnp.arange(2),component,valid=history.valid)

    valid = domain_valid & vertices.valid & jnp.isfinite(energy) & (energy > profile.lepton_mass)
    if outgoing_energy is not None:
        valid &= jnp.isfinite(outgoing_energy) & (outgoing_energy >= 0.)
    if energy_bin is not None:
        lower, upper = energy_bin
        valid &= jnp.isfinite(lower) & jnp.isfinite(upper) & (lower >= 0) & (lower <= upper)
    if angle_bin is not None:
        low, high = angle_bin
        valid &= jnp.isfinite(low) & jnp.isfinite(high) & (low >= -1) & (high <= 1) & (low <= high)
    def projected():
        radius_active = (model=='genie::LocalFGM' or profile.suppression=='local' or
                         (uses_fixed_radius_pauli and pauli_radius_dependent))
        boundary = touches_lightcone | momentum_boundary
        if radius_active:
            result = _average(vertices.weights,vertices.radius,at_radius,valid=valid,
                              boundary=vertices.derivative_boundary | boundary)
            if exact_density_radius:
                end = nuclear_radial.radius_limit(parameters_at_radius, child.target, settings)
                endpoint = at_radius(end)
                shell = nuclear_qel_radial_boundary.normalized_boundary(
                    child.parameters.momentum, parameters_at_radius, child.target, settings,
                    result, endpoint, local_hbarc=medium.hbarc)
                column = variation.endpoint_coefficient * (endpoint.values[0] - result.values[0])
                geometry_status = jnp.where(~variation.valid, Status.INVALID_INPUT,
                    jnp.where(variation.boundary, Status.UNDEFINED_DERIVATIVE, shell.status))
                usable = (geometry_status == Status.OK) & jnp.isfinite(column)
                values = result.values + (original_r0-vertex_r0)*jax.lax.stop_gradient(
                    jnp.where(usable, column, 0.))
                status = jnp.where(~jnp.isfinite(column) & (geometry_status == Status.OK),
                                   Status.INVALID_INPUT, geometry_status)
                regular = ((result.gradient_status == Status.UNQUALIFIED) |
                           (result.gradient_status <= Status.PHYSICAL_ZERO))
                checked_status = jnp.where(usable, result.value_status, status)
                gradient = jnp.where(regular, checked_status, result.gradient_status)
                return result._replace(values=values, gradient_status=gradient)
            if exact_uniform_radius:
                end = nuclear_radial.radius_limit(parameters_at_radius, child.target, settings)
                endpoint = at_radius(end)
                shell = nuclear_qel_radial_boundary.normalized_boundary(
                    child.parameters.momentum, parameters_at_radius, child.target, settings,
                    result, endpoint, local_hbarc=medium.hbarc)
                # With R=A^(1/3) R0, differentiate R^(-3) times the integral
                # of 3 r² F(r) at fixed physical radius. The kernel itself
                # stays live for the other arguments.
                column = 3./vertex_r0 * (endpoint.values - result.values)
                usable = (shell.status == Status.OK) & jnp.all(jnp.isfinite(column))
                values = result.values + (original_r0-vertex_r0)*jax.lax.stop_gradient(
                    jnp.where(usable, column, 0.))
                status = jnp.where(jnp.all(jnp.isfinite(column)), shell.status, Status.INVALID_INPUT)
                regular = ((result.gradient_status == Status.UNQUALIFIED) |
                           (result.gradient_status <= Status.PHYSICAL_ZERO))
                checked = jnp.where(usable, result.value_status, status)
                return result._replace(values=values, gradient_status=jnp.where(
                    regular, checked, result.gradient_status))
            return result
        # Vertex success remains required. Its normalized law cancels when
        # generation, suppression and the explicit Pauli query ignore radius.
        return _average(jnp.ones(1),jnp.zeros(1),at_radius,valid=valid,boundary=boundary)

    return jax.lax.cond(domain_valid,projected,lambda: _prediction(elastic.Result(
        jnp.asarray(jnp.nan),jnp.asarray(Status.INVALID_INPUT),jnp.asarray(Status.INVALID_INPUT))))


def checked_expectation(parameters, energy, profile, child, medium, *, coarse=Rule(),
                        fine=Rule(12,8,16,48,12), rtol=1e-4, atol=0., **options):
    """Paired value convergence check for the declared conditional state fold."""
    first = expectation(parameters, energy, profile, child, medium, rule=coarse, **options)
    second = expectation(parameters, energy, profile, child, medium, rule=fine, **options)
    valid_first = first.value_status <= Status.PHYSICAL_ZERO
    valid_second = second.value_status <= Status.PHYSICAL_ZERO
    error = jnp.where(valid_first & valid_second, jnp.abs(second.values-first.values), jnp.nan)
    valid_tolerance = jnp.isfinite(rtol) & (rtol > 0) & jnp.isfinite(atol) & (atol >= 0)
    status = jnp.where(valid_second & ~valid_first, first.value_status, second.value_status)
    status = jnp.where(valid_first & valid_second & (error > atol + rtol*jnp.abs(second.values)),
                       Status.NONCONVERGED, status)
    status = jnp.where(valid_tolerance, status, Status.INVALID_INPUT)
    gradient = jnp.where(status > Status.PHYSICAL_ZERO, status, second.gradient_status)
    return Prediction(jnp.where(valid_tolerance, second.values, jnp.nan), status, gradient, error)
