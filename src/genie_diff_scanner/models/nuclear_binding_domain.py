"""Full native momentum-support checks for NewQEL independent-removal binding."""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import free_weak, nuclear_effective, nuclear_general, nuclear_map
from . import nuclear_spectral, nuclear_spectral1d


class MomentumSupport(NamedTuple):
    upper: object
    valid: object


class BindingDomain(NamedTuple):
    has_invalid_support: object
    touches_lightcone: object
    valid: object
    upper_momentum: object
    lightcone_violation: object


def histogram_support(histogram):
    """Supremum over all occupied bins of the native uniform-in-bin draw."""
    active = histogram.masses > 0.
    upper = jnp.max(jnp.where(active,histogram.edges[1:],0.))
    valid = histogram.valid & jnp.any(active) & jnp.isfinite(upper)
    return MomentumSupport(jnp.where(valid,upper,jnp.nan),valid)


def momentum_support(child, *, radius=0., table=None, assets=None,
                     hbarc=.19732698040000002):
    """Exact accepted-state momentum supremum at the supplied radius."""
    name = child.selection.algorithm.name
    if getattr(child,'flags',{}).get('native_missing_target_reset',False):
        return MomentumSupport(jnp.asarray(0.),jnp.asarray(True))
    if name == 'genie::FGMBodekRitchie':
        kf, _ = nuclear_map.fermi_momenta(child,radius,table)
        histogram = nuclear_general.br_histogram(child.parameters.momentum,kf,child.spec)
        return histogram_support(histogram)
    if name == 'genie::EffectiveSF':
        return histogram_support(nuclear_effective.histogram(child.parameters,child.spec))
    if name == 'genie::LocalFGM':
        return local_constant_fixed_support(child,radius,hbarc=hbarc)
    if name == 'genie::SpectralFunc':
        if not isinstance(assets,nuclear_spectral.Grid):
            raise ValueError('Verified SpectralFunc grid required')
        # An active rectangle has an active triangle containing at least one
        # right-edge vertex, whichever diagonal was chosen. Its linear density
        # is positive on an open subset approaching that vertex.
        v = assets.density
        active = (v[:-1,:-1] + v[:-1,1:] + v[1:,:-1] + v[1:,1:]) > 0.
        upper = jnp.max(jnp.where(jnp.any(active,axis=1),assets.momentum[1:],0.))
        valid = jnp.any(active) & jnp.isfinite(upper)
        return MomentumSupport(jnp.where(valid,upper,jnp.nan),valid)
    if name == 'genie::SpectralFunc1d':
        if assets is None:
            raise ValueError('Verified, prepared SF1d assets required')
        cutoff = child.parameters.cutoff if child.spec.use_rfg_cutoff else jnp.asarray(1.)
        edges = jnp.clip(assets.boundaries,0.,cutoff)
        left,right = edges[:-1],edges[1:]
        # The prepared partition contains every zero/saturation interface,
        # so one interior evaluation determines positive measure.
        active = (right>left) & (nuclear_spectral1d.spline_value(
            assets.source.momentum,(left+right)/2)>0.)
        upper = jnp.max(jnp.where(active,right,0.))
        valid = jnp.isfinite(cutoff)&(cutoff>0.)&jnp.any(active)&jnp.isfinite(upper)
        return MomentumSupport(jnp.where(valid,upper,jnp.nan),valid)
    raise NotImplementedError('No exact momentum-support rule for this nuclear model')


def _constant_local_removal_valid(child):
    if child.selection.algorithm.name!='genie::LocalFGM' or child.flags['momentum_dependent']:
        raise ValueError('Require a resolved LocalFGM child with constant removal')
    removal=child.parameters.removal
    valid=jnp.isfinite(removal)
    if child.flags['force_positive'] or child.flags['use_mb']:
        # ForcePositive rejects every draw on this constant-negative cell.
        # An active negative MB replacement needs its separate joint domain.
        valid &= removal>=0.
    return valid


def local_constant_fixed_support(child, radius, *, hbarc=.19732698040000002):
    """Positive conditional bin support or the native finite-empty atom."""
    removal_valid=_constant_local_removal_valid(child)
    kf=nuclear_general.local_fermi_momentum(radius,child.target,hbarc=hbarc)
    parameters=child.parameters.momentum
    source=nuclear_general.local_histogram(parameters,kf,child.spec)
    bins=histogram_support(source)
    empty=nuclear_general.local_empty_histogram(parameters,kf,child.spec)
    valid=(removal_valid & jnp.isfinite(radius) & (radius>=0.) & jnp.isfinite(hbarc) & (hbarc>0.)
           & (bins.valid|empty))
    return MomentumSupport(jnp.where(valid,jnp.where(empty,0.,bins.upper),jnp.nan),valid)


def _local_fermi_range(target,radius_end,hbarc):
    kind,(size,shape)=nuclear_general.density_parameters(target)
    maximum_radius = size*jnp.sqrt(1.-1./shape) if kind=='mho' and shape>1. else 0.
    peak = jnp.clip(maximum_radius,0.,radius_end)
    k0,kr,kpeak = (nuclear_general.local_fermi_momentum(r,target,hbarc=hbarc)
                   for r in (0.,radius_end,peak))
    minimum = jnp.minimum(k0,kr)
    return minimum,kpeak


def local_constant_momentum_support(child, radius_end, *, hbarc=.19732698040000002):
    """Whole radial LocalFGM momentum support with no momentum-dependent rejection.

    Both vertex modes give positive measure to interior radii with nonzero
    density. The native core and SRC fill predicates use only whether one
    Fermi-momentum boundary can be crossed on such an open radial interval.
    The Fermi curve is monotone on each side of its single density maximum.
    This support includes the native empty-sampler p=0 atom where applicable.
    """
    removal_valid=_constant_local_removal_valid(child)
    target,params = child.target,child.parameters
    p = params.momentum
    minimum,kpeak = _local_fermi_range(target,radius_end,hbarc)
    fills = nuclear_general._native_fill_grid(jnp.asarray(p.pmax),child.spec)
    edges = jnp.arange(1,child.spec.nbins+1)*p.pmax/child.spec.nbins
    core = (p.src_fraction<1.) & ((fills<kpeak) | ((minimum==kpeak)&(fills==kpeak)))
    tail = (p.src_fraction>0.) & (fills>minimum) & (fills<p.cutoff)
    active = (fills>0.) & (fills<p.pmax) & (core|tail)
    upper = jnp.max(jnp.where(active,edges,0.))
    valid = (jnp.isfinite(radius_end) & (radius_end>0.) & jnp.isfinite(hbarc) & (hbarc>0.)
             & jnp.isfinite(kpeak) & nuclear_general.local_histogram_arithmetic_valid(minimum) & jnp.isfinite(p.src_fraction)
             & (p.src_fraction>=0.) & (p.src_fraction<=1.) & jnp.isfinite(p.pmax)
             & jnp.isfinite(p.cutoff) & (p.cutoff<=p.pmax)
             & (jnp.floor(1000*p.pmax)==child.spec.nbins))
    valid &= removal_valid
    return MomentumSupport(jnp.where(valid,upper,jnp.nan),valid)


def independent_binding(support, state, spec, initial_mass, *,
                        average_nucleon_mass=(free_weak.PROTON_MASS+free_weak.NEUTRON_MASS)/2):
    """Certify the timelike hit condition throughout a positive momentum law.

    The state's removal must be constant whenever UseNuclearModel consumes
    it. Ground-state binding ignores removal. Valencia uses a fixed radius
    and fixed initial/final Fermi energies. These are the same inputs passed
    to nuclear_qel_com.bind.

    A strict violation at the support supremum implies an open interval of
    positive native mass with hit energy at or below |p|. A non-strict
    endpoint tie has no such positive mass and is reported separately.
    """
    p = support.upper
    mi = jnp.asarray(initial_mass)
    valid = support.valid & jnp.isfinite(p) & (p>=0.) & jnp.isfinite(mi) & (mi>0.)
    if spec.binding_mode == 'OnShell':
        return BindingDomain(jnp.asarray(False),jnp.asarray(False),valid,p,
                             jnp.where(valid,-mi*mi/(jnp.hypot(mi,p)+p),jnp.nan))
    ma = jnp.asarray(state.nucleus_mass)
    valid &= jnp.isfinite(ma)&(ma>0.)
    if spec.binding_mode == 'ValenciaStyleQValue':
        avg = jnp.asarray(average_nucleon_mass)
        ki,kf = jnp.asarray(state.kf_initial),jnp.asarray(state.kf_final)
        isobar = jnp.asarray(state.isobar_mass)
        valid &= (jnp.isfinite(avg)&(avg>0.)&jnp.isfinite(ki)&(ki>=0.)&
                  jnp.isfinite(kf)&(kf>=0.)&jnp.isfinite(isobar)&(isobar>0.))
        c = isobar-(jnp.hypot(avg,kf)-jnp.hypot(avg,ki))
        # The native sqrt(max(0, Ef²-p²)+p²) is max(abs(Ef),p).
        # The three constituent margins p ± (c - hypot(mi,p)) - MA and
        # 2p - MA are increasing, so their maximum is increasing too.
        violation = p + jnp.maximum(jnp.abs(c-jnp.hypot(mi,p)),p)-ma
    else:
        remnant = (ma + state.removal - mi if spec.binding_mode=='UseNuclearModel'
                   else jnp.asarray(state.remnant_mass))
        valid &= jnp.isfinite(remnant)&(remnant>0.)
        # Reassociate the difference of squares to retain accuracy where
        # remnant and nucleus masses are close. Its sign equals p-EN.
        numerator = 2*ma*p - (ma-remnant)*(ma+remnant)
        violation = numerator / (jnp.hypot(remnant,p)+ma-p)
    valid &= jnp.isfinite(violation)
    touches = violation==0.
    # With zero supremum the whole source law is the p=0 atom. An
    # equality there is positive-mass invalid support, not an open-bin tie.
    bad = (violation>0.) | (touches&(p==0.))
    return BindingDomain(valid&bad,valid&touches&~bad,valid,
                         p,jnp.where(valid,violation,jnp.nan))


def generated(child, state, spec, initial_mass, *, radius=0., table=None, assets=None):
    """Combine one nonlocal accepted-state law and its independent binding."""
    if spec.binding_mode == 'UseNuclearModel':
        name = child.selection.algorithm.name
        if name == 'genie::FGMBodekRitchie':
            state = state._replace(removal=child.parameters.removal)
        elif name == 'genie::EffectiveSF':
            state = state._replace(removal=nuclear_effective.binding_energy(child.parameters))
        else:
            raise ValueError('Spectral joint binding needs its dedicated support certificate')
    support = momentum_support(child,radius=radius,table=table,assets=assets)
    return independent_binding(support,state,spec,initial_mass)


def _local_native_rectangles(child, minimum, maximum):
    """Occupied uniform bins crossed with their local-kF support intervals."""
    params = child.parameters
    p = params.momentum
    fill = nuclear_general._native_fill_grid(jnp.asarray(p.pmax),child.spec)
    edges = jnp.arange(child.spec.nbins+1)*p.pmax/child.spec.nbins
    usable = (fill>0.) & (fill<p.pmax)
    core = usable & (p.src_fraction<1.)
    tail = usable & (p.src_fraction>0.) & (fill<p.cutoff)
    last_tail = jnp.max(jnp.where(tail,fill,0.))
    first_core = jnp.min(jnp.where(core,fill,jnp.inf))
    # Each active histogram bin keeps its p interval, even where the kF
    # fill condition activates it via a different part of the radial law.
    lows = jnp.concatenate((jnp.maximum(minimum,fill),
                            jnp.full_like(fill,minimum),
                            jnp.atleast_1d(jnp.maximum(minimum,last_tail))))
    highs = jnp.concatenate((jnp.full_like(fill,maximum),
                             jnp.minimum(maximum,fill),
                             jnp.atleast_1d(jnp.minimum(maximum,first_core))))
    active = jnp.concatenate((core,tail,jnp.ones(1,dtype=bool)))
    fixed_core = core & (fill<=maximum)
    fixed_tail = tail & (fill>maximum)
    fixed_atom = ~(jnp.any(fixed_core)|jnp.any(fixed_tail))
    fixed_active = jnp.concatenate((fixed_core,fixed_tail,jnp.atleast_1d(fixed_atom)))
    pleft = jnp.concatenate((edges[:-1],edges[:-1],jnp.zeros(1)))
    pright = jnp.concatenate((edges[1:],edges[1:],jnp.zeros(1)))

    return lows, highs, pleft, pright, active, fixed_active


def _local_force_positive_rectangles(child, minimum, maximum, mi):
    """Intersect the native boxes with ForcePositive and certify radius coverage."""
    params = child.parameters
    lows, highs, pleft, pright, active, fixed_active = (
        _local_native_rectangles(child,minimum,maximum))
    constant = maximum==minimum

    if child.flags['force_positive'] and child.flags['momentum_dependent']:
        # Accept an open subinterval of a uniform bin exactly when its
        # positive-removal cap exceeds the bin's lower edge. The same
        # inverse with p=0 gives the empty atom's acceptance condition.
        required = jnp.maximum(jnp.hypot(mi,pleft)-params.removal,mi)
        thresholds = jnp.sqrt(jnp.maximum((required-mi)*(required+mi),0.))
        lows = jnp.maximum(lows,thresholds)
        high_cap = nuclear_general.positive_removal_cap(highs,mi,params.removal)
        pright = jnp.minimum(pright,high_cap)
        fixed_active &= jnp.concatenate((pright[:-1]>pleft[:-1],
            jnp.atleast_1d(nuclear_general.local_removal_energy(
                0.,maximum,mi,params.removal,momentum_dependent=True)>=0.)))
    active = jnp.where(constant,fixed_active,active & (highs>lows))
    # Check coverage of the continuous kF range. A gap means a positive
    # measure of radii at which native ForcePositive retries indefinitely.
    starts = jnp.where(active,lows,maximum)
    ends = jnp.where(active,highs,minimum)
    order = jnp.argsort(starts)
    covered = jax.lax.associative_scan(jnp.maximum,ends[order])
    predecessor = jnp.concatenate((jnp.atleast_1d(minimum),covered[:-1]))
    no_rejection_gap = jnp.where(constant,jnp.any(fixed_active),
        jnp.all(starts[order]<=predecessor) & (covered[-1]>=maximum))

    if child.flags['force_positive'] and not child.flags['momentum_dependent']:
        no_rejection_gap &= params.removal>=0.
        active &= no_rejection_gap
    return lows, highs, pright, active, no_rejection_gap


def local_generated_momentum_support(child, radius_end, initial_mass, *,
                                     hbarc=.19732698040000002):
    """Exact momentum supremum for a LocalFGM response that ignores removal.

    MB replacement changes only removal. Its own proposal validity is checked
    separately. ForcePositive removes or clips original momentum bins before
    MB, and a positive-measure radial rejection gap makes the law unusable.
    """
    if child.selection.algorithm.name!='genie::LocalFGM':
        raise ValueError('Require a resolved LocalFGM child')
    minimum,maximum=_local_fermi_range(child.target,radius_end,hbarc)
    return _local_generated_support(child,minimum,maximum,initial_mass,hbarc,
                                    jnp.isfinite(radius_end)&(radius_end>0.))


def local_generated_fixed_momentum_support(child, radius, initial_mass, *,
                                           hbarc=.19732698040000002):
    """Exact generated momentum support at one held LocalFGM radius."""
    if child.selection.algorithm.name!='genie::LocalFGM':
        raise ValueError('Require a resolved LocalFGM child')
    kf=nuclear_general.local_fermi_momentum(radius,child.target,hbarc=hbarc)
    return _local_generated_support(child,kf,kf,initial_mass,hbarc,
                                    jnp.isfinite(radius)&(radius>=0.))


def _local_generated_support(child,minimum,maximum,initial_mass,hbarc,valid_radius):
    params=child.parameters
    momentum=params.momentum
    mi=jnp.asarray(initial_mass)
    _,_,right,active,covered=_local_force_positive_rectangles(child,minimum,maximum,mi)
    upper=jnp.max(jnp.where(active,right,0.))
    valid=(valid_radius&jnp.isfinite(hbarc)&(hbarc>0.)
           &jnp.isfinite(mi)&(mi>0.)&jnp.isfinite(maximum)&(maximum>=minimum)
           &nuclear_general.local_histogram_arithmetic_valid(minimum)
           &nuclear_general.local_sampler_configuration_valid(
                momentum.src_fraction,params.src_removal_sigma)
           &jnp.all(jnp.isfinite(jnp.asarray(momentum)))&jnp.isfinite(params.removal)
           &(momentum.src_fraction>=0.)&(momentum.src_fraction<=1.)
           &(momentum.cutoff<=momentum.pmax)
           &(jnp.floor(1000*momentum.pmax)==child.spec.nbins)&covered)
    return MomentumSupport(jnp.where(valid,upper,jnp.nan),valid)


def local_valencia_binding_domain(child, radius_end, nucleus_mass, isobar_mass, initial_mass,
                                  *, hbarc=.19732698040000002,
                                  average_nucleon_mass=(free_weak.PROTON_MASS+free_weak.NEUTRON_MASS)/2):
    """Check Valencia hit energy over the generated law's radial/Fermi boxes.

    Unclipped momentum boxes have exact corner extrema. Moving positive
    removal caps add their bin-edge contact. Bounds on the analytic slopes
    certify when those three limiting states contain the exact maximum.
    Otherwise enclosing bounds can still certify a strict safe result or an
    actual limiting state can prove invalid support; unresolved is explicit.
    """
    if child.selection.algorithm.name!='genie::LocalFGM':
        raise ValueError('Require a resolved LocalFGM child')
    minimum,maximum = _local_fermi_range(child.target,radius_end,hbarc)
    return _local_valencia_domain(child,minimum,maximum,nucleus_mass,isobar_mass,initial_mass,
        hbarc,average_nucleon_mass,jnp.isfinite(radius_end)&(radius_end>0.))


def local_valencia_fixed_binding_domain(child, radius, nucleus_mass, isobar_mass, initial_mass,
                                        *, hbarc=.19732698040000002,
                                        average_nucleon_mass=(free_weak.PROTON_MASS+free_weak.NEUTRON_MASS)/2):
    """Exact Valencia support at one held LocalFGM radius."""
    if child.selection.algorithm.name!='genie::LocalFGM':
        raise ValueError('Require a resolved LocalFGM child')
    kf = nuclear_general.local_fermi_momentum(radius,child.target,hbarc=hbarc)
    return _local_valencia_domain(child,kf,kf,nucleus_mass,isobar_mass,initial_mass,
        hbarc,average_nucleon_mass,jnp.isfinite(radius)&(radius>=0.))


def _local_valencia_domain(child,minimum,maximum,nucleus_mass,isobar_mass,initial_mass,
                           hbarc,average_nucleon_mass,valid_radius):
    target = child.target
    ma, isobar, mi = map(jnp.asarray,(nucleus_mass,isobar_mass,initial_mass))
    avg = jnp.asarray(average_nucleon_mass)
    ratio = ((target.a-target.count)/target.count)**(1/3)
    support = _local_generated_support(child,minimum,maximum,mi,hbarc,valid_radius)
    lows,highs,right,active,_ = _local_force_positive_rectangles(child,minimum,maximum,mi)

    def gap(kf):
        # Rationalize the difference of Fermi energies at small radius
        # changes and keep the exact equal-population cancellation.
        return (ratio*ratio-1.)*kf*kf/(jnp.hypot(avg,ratio*kf)+jnp.hypot(avg,kf))

    def violation(kf, momentum=right):
        # p + max(abs(isobar-Q_LFG-Eon),p) - MA is increasing in p.
        # Q_LFG is monotone in kF, so only these Fermi endpoints can
        # maximize the absolute value for a fixed p.
        energy = isobar-gap(kf)-jnp.hypot(mi,momentum)
        return momentum+jnp.maximum(jnp.abs(energy),momentum)-ma

    low,high = violation(lows),violation(highs)
    upper = jnp.max(jnp.where(active,jnp.maximum(low,high),-jnp.inf))
    lower = jnp.max(jnp.where(active,high,-jnp.inf))
    clipped = (child.flags['force_positive'] and child.flags['momentum_dependent'] and ratio!=1.)
    if clipped:
        # On the moving cap P(k), Eon = hypot(mi,k)+removal. Once P
        # reaches a fixed bin edge, both Valencia branches are monotone in
        # the Fermi gap. Include that contact, rather than pairing its large
        # momentum with an unattainable lower-k Fermi energy.
        removal=child.parameters.removal
        required=jnp.maximum(jnp.hypot(mi,right)-removal,mi)
        contact=jnp.clip(jnp.sqrt(jnp.maximum((required-mi)*(required+mi),0.)),lows,highs)
        p_low=jnp.minimum(right,nuclear_general.positive_removal_cap(lows,mi,removal))
        # `right` is the exact limiting momentum at this inverse contact;
        # avoid shrinking it through a second rounded forward evaluation.
        p_contact=right
        candidates=jnp.maximum(jnp.maximum(violation(lows,p_low),
            violation(contact,p_contact)),high)
        moving=(p_low<right)&(contact>lows)

        def slopes(k,p):
            energy=jnp.hypot(mi,k)
            # Dividing by k gives finite limits at k=0. A_minus and
            # A_plus decrease with k; D decreases for ratio>1 and increases
            # for ratio<1. Thus endpoint bounds certify each slope's sign
            # on the entire moving interval, not just sampled states.
            safe_p=jnp.where(p>0.,p,1.)
            minus=mi*mi/(energy*safe_p*(energy+removal+safe_p))
            plus=(energy+removal+safe_p)/(energy*safe_p)
            d=ratio*ratio/jnp.hypot(avg,ratio*k)-1./jnp.hypot(avg,k)
            return jnp.where(p>0.,minus,jnp.inf),jnp.where(p>0.,plus,jnp.inf),d

        amin,aplus_lo,dlo=slopes(lows,p_low)
        amax,aplus_hi,dhi=slopes(contact,p_contact)
        if ratio>1.:
            # d(p-Eon-gap)/dk = k*(A_minus-D); the other two
            # branches (p+Eon+gap and 2p) are increasing here.
            monotone=(amax>=dlo)|(amin<=dhi)
        else:
            # p-Eon-gap increases. Bound the remaining p+Eon+gap
            # slope using A_plus+D (including unequal declared masses).
            monotone=(aplus_hi+dlo>=0.)|(aplus_lo+dhi<=0.)
        exact_boxes=~moving|monotone
        bounds=jnp.where(exact_boxes,candidates,jnp.maximum(low,high))
        upper=jnp.max(jnp.where(active,bounds,-jnp.inf))
        lower=jnp.max(jnp.where(active,candidates,-jnp.inf))
    exact = (not clipped) | (minimum==maximum) | (lower==upper)
    certified = exact | (upper<0.) | (lower>0.)
    valid = (support.valid & jnp.isfinite(ma)&(ma>0.) & jnp.isfinite(isobar)&(isobar>0.)
             &jnp.isfinite(avg)&(avg>0.) & jnp.isfinite(upper) & certified)
    # A zero-energy p=0 atom at a held radius (or a constant equal-species
    # gap) has positive measure. It is invalid, not a harmless bin endpoint.
    atom_tie=jnp.any(active & (right==0.) & (violation(highs)==0.))
    invalid_atom=atom_tie & ((minimum==maximum) | (ratio==1.))
    bad=(upper>0.)|invalid_atom
    return BindingDomain(valid & bad,valid & exact & (upper==0.) & ~bad,valid,
                         support.upper,jnp.where(valid,upper,jnp.nan))


def local_correlated_remnant_domain(child, radius_end, nucleus_mass, initial_mass, *,
                                   hbarc=.19732698040000002):
    """Timelike binding over the full radial LocalFGM correlated removal law.

    Applies to UseNuclearModel with deterministic momentum-dependent removal,
    including ForcePositive precedence over MB. Histogram occupancy and
    nonnegative-removal acceptance are intervals in local kF. Every open
    interval inside its radial range has positive vertex measure. The
    unconditioned finite-empty histogram contributes its explicit p=0 atom
    subject to the same rejection condition.
    """
    if child.selection.algorithm.name != 'genie::LocalFGM' or not child.flags['momentum_dependent']:
        raise ValueError('Require a resolved LocalFGM child with correlated removal')
    force = child.flags['force_positive']
    if child.flags['use_mb'] and not force:
        raise NotImplementedError('Active MB replacement needs joint support')
    params = child.parameters
    p = params.momentum
    ma, mi = jnp.asarray(nucleus_mass), jnp.asarray(initial_mass)
    minimum, maximum = _local_fermi_range(child.target,radius_end,hbarc)
    lows, highs, pright, active, no_rejection_gap = (
        _local_force_positive_rectangles(child,minimum,maximum,mi))

    def remnant(kf,momentum):
        removal = nuclear_general.local_removal_energy(
            momentum,kf,mi,params.removal,momentum_dependent=True)
        if force:
            removal = jnp.maximum(removal,0.)
        return ma+removal-mi

    # On the positive-remnant domain removal increases with kF and decreases
    # with p. With ForcePositive, the lower envelope in kF either has w=0
    # at the moving cap or increases at a fixed upper bin edge.
    smallest_remnant = jnp.min(jnp.where(active,remnant(lows,pright),jnp.inf))
    if force:
        low_cap = nuclear_general.positive_removal_cap(lows,mi,params.removal)
        smallest_remnant = jnp.min(jnp.where(
            active,remnant(lows,jnp.minimum(pright,low_cap)),jnp.inf))
    mr = remnant(highs,pright)
    # 2MA*p + MR² - MA² is increasing in kF. In p it is strictly
    # increasing whenever 0<MR<=MA, and already positive when MR>MA.
    violation = (2*ma*pright-(ma-mr)*(ma+mr))/(jnp.hypot(mr,pright)+ma-pright)
    largest = jnp.max(jnp.where(active,violation,-jnp.inf))
    upper = jnp.max(jnp.where(active,pright,0.))
    valid = (jnp.isfinite(radius_end) & (radius_end>0.) & jnp.isfinite(hbarc) & (hbarc>0.)
             & jnp.isfinite(ma) & (ma>0.) & jnp.isfinite(mi) & (mi>0.)
             & nuclear_general.local_histogram_arithmetic_valid(minimum) & (maximum>=minimum)
             & jnp.isfinite(params.removal) & jnp.all(jnp.isfinite(jnp.asarray(p)))
             & (p.src_fraction>=0.) & (p.src_fraction<=1.) & (p.cutoff<=p.pmax)
             & (jnp.floor(1000*p.pmax)==child.spec.nbins) & no_rejection_gap
             & (smallest_remnant>0.) & jnp.isfinite(largest))
    return BindingDomain(valid&(largest>0.),valid&(largest==0.),valid,
                         jnp.where(valid,upper,jnp.nan),jnp.where(valid,largest,jnp.nan))


def local_mb_remnant_domain(child, radius_end, nucleus_mass, initial_mass, *,
                            hbarc=.19732698040000002):
    """Whole local positive support with native replacement of signed removal.

    Original nonnegative removal is retained. On the negative branch,
    replacement spans zero and the lightcone endpoint. For a positive endpoint
    every interior replacement is timelike. For a negative endpoint, the
    reversed interval has positive spacelike mass. Momentum beyond half the
    nuclear mass also invalidates the native square-root proposal endpoint.
    """
    if (child.selection.algorithm.name != 'genie::LocalFGM' or
            not child.flags['use_mb'] or child.flags['force_positive']):
        raise ValueError('Require a resolved LocalFGM child with active MB replacement policy')
    dependent = child.flags['momentum_dependent']
    params = child.parameters
    p = params.momentum
    ma,mi = jnp.asarray(nucleus_mass),jnp.asarray(initial_mass)
    minimum, maximum = _local_fermi_range(child.target,radius_end,hbarc)
    lows, highs, pleft, pright, active, fixed_active = (
        _local_native_rectangles(child,minimum,maximum))
    active = jnp.where(maximum==minimum,fixed_active,active & (highs>lows))
    atom = jnp.arange(active.size)==active.size-1

    def original(kf,momentum):
        return nuclear_general.local_removal_energy(
            momentum,kf,mi,params.removal,momentum_dependent=dependent)

    # w_original increases with kF and decreases with p. Its negative
    # subset at the upper p edge is nonempty exactly when the infimum is
    # strictly negative. The positive subset reaches the upper kF edge.
    negative = active & (original(lows,pright)<0.)
    if dependent:
        cap = nuclear_general.positive_removal_cap(highs,mi,params.removal)
        positive_p = jnp.minimum(pright,cap)
        positive = active & jnp.where(atom,original(highs,0.)>=0.,positive_p>pleft)
    else:
        positive_p = pright
        positive = active & (params.removal>=0.)

    mr = ma+jnp.maximum(original(highs,positive_p),0.)-mi
    positive_margin = (2*ma*positive_p-(ma-mr)*(ma+mr)) / (
        jnp.hypot(mr,positive_p)+ma-positive_p)
    worst_positive = jnp.max(jnp.where(positive,positive_margin,-jnp.inf))
    critical = mi*(2*ma-mi)/(2*ma)
    worst_replacement = jnp.max(jnp.where(negative,pright-critical,-jnp.inf))
    worst = jnp.maximum(worst_positive,worst_replacement)
    upper = jnp.max(jnp.where(active,pright,0.))
    valid = (jnp.isfinite(radius_end)&(radius_end>0.)&jnp.isfinite(hbarc)&(hbarc>0.)&
             jnp.isfinite(ma)&jnp.isfinite(mi)&(ma>mi)&(mi>0.)&
             nuclear_general.local_histogram_arithmetic_valid(minimum)&(maximum>=minimum)&
             jnp.isfinite(params.removal)&jnp.all(jnp.isfinite(jnp.asarray(p)))&
             (p.src_fraction>=0.)&(p.src_fraction<=1.)&(p.cutoff<=p.pmax)&
             (jnp.floor(1000*p.pmax)==child.spec.nbins)&jnp.isfinite(worst))
    valid &= ~jnp.any(negative) | (jnp.isfinite(params.src_removal_center)&
        jnp.isfinite(params.src_removal_sigma)&(params.src_removal_sigma>0.))
    return BindingDomain(valid&(worst>0.),valid&(worst==0.),valid,
                         jnp.where(valid,upper,jnp.nan),jnp.where(valid,worst,jnp.nan))


class LocalMBProposalDomain(NamedTuple):
    has_nonreal_support: object
    touches_proposal_edge: object
    valid: object
    upper_negative_momentum: object


def local_mb_proposal_domain(child, nucleus_mass, initial_mass, *,
                             radius=None, radius_end=None, hbarc=.19732698040000002):
    """Certify the native MB proposal before any binding or momentum reset.

    Supply a held radius, or the upper endpoint of the normalized vertex law.
    Only negative original removal reaches the sampler's square root. The
    finite reversed interval above the lightcone momentum remains a real
    draw until the independent proposal threshold p=MA/2.
    """
    if (child.selection.algorithm.name!='genie::LocalFGM' or
            not child.flags['use_mb'] or child.flags['force_positive']):
        raise ValueError('Require a resolved LocalFGM child with active MB replacement policy')
    if (radius is None)==(radius_end is None):
        raise ValueError('Supply either one held radius or the vertex support endpoint')
    if radius is None:
        minimum,maximum = _local_fermi_range(child.target,radius_end,hbarc)
        radial_valid = jnp.isfinite(radius_end)&(radius_end>0.)
    else:
        minimum = maximum = nuclear_general.local_fermi_momentum(radius,child.target,hbarc=hbarc)
        radial_valid = jnp.isfinite(radius)&(radius>=0.)
    params = child.parameters
    p = params.momentum
    ma,mi = jnp.asarray(nucleus_mass),jnp.asarray(initial_mass)
    lows, highs, _, pright, active, fixed_active = _local_native_rectangles(child,minimum,maximum)
    # Use the same span restriction as the original histogram. An open
    # radial interval or an entire constant-kF range gives positive mass.
    active = jnp.where(minimum==maximum,fixed_active,active&(highs>lows))
    negative = active & (nuclear_general.local_removal_energy(
        pright,lows,mi,params.removal,momentum_dependent=child.flags['momentum_dependent'])<0.)
    upper = jnp.max(jnp.where(negative,pright,0.))
    valid = (radial_valid&jnp.isfinite(hbarc)&(hbarc>0.)&
             jnp.isfinite(ma)&(ma>0.)&jnp.isfinite(mi)&(mi>0.)&
             nuclear_general.local_histogram_arithmetic_valid(minimum)&(maximum>=minimum)&
             jnp.isfinite(params.removal)&jnp.all(jnp.isfinite(jnp.asarray(p)))&
             (p.src_fraction>=0.)&(p.src_fraction<=1.)&(p.cutoff<=p.pmax)&
             (jnp.floor(1000*p.pmax)==child.spec.nbins)&
             nuclear_general.local_sampler_configuration_valid(p.src_fraction,params.src_removal_sigma))
    valid &= ~jnp.any(negative) | (jnp.isfinite(params.src_removal_center)&
        jnp.isfinite(params.src_removal_sigma)&(params.src_removal_sigma>0.))
    return LocalMBProposalDomain(valid&(upper>ma/2),valid&(upper==ma/2),valid,
                                 jnp.where(valid,upper,jnp.nan))
