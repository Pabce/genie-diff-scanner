"""Deterministic expectation of the old LS QELXSec nuclear owner.

The historical owner averages 2,000 generated momenta and vertices. It binds
each momentum using the PDG ground-state remnant, independently of the removal
energy returned by the nuclear model. The Q² contraction remains the historical
LS formula. The source-selected radial and momentum rules must be supplied.
"""
import jax
import jax.numpy as jnp

from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from . import nuclear_elastic as elastic, nuclear_elastic_fold as fold
from . import nuclear_binding_domain, nuclear_measure, nuclear_radial, nuclear_spectral
from . import nuclear_sampler_history, nuclear_spectral1d_sampler
from .elastic_outgoing import _positive_root
from .nuclear_qel_legacy_contacts import ContactRule


def _weighted(results, weights):
    active = weights > 0
    value = jnp.sum(jnp.where(active, weights*results.value, 0.))
    status = jnp.max(jnp.where(active, results.value_status, Status.OK))
    gradient = jnp.max(jnp.where(active, results.gradient_status, Status.OK))
    aggregate = jnp.where(value == 0.,Status.PHYSICAL_ZERO,Status.OK)
    status = jnp.where(status <= Status.PHYSICAL_ZERO,aggregate,status)
    gradient = jnp.where(gradient <= Status.PHYSICAL_ZERO,status,jnp.maximum(status,gradient))
    return elastic.Result(value,status,gradient)


def _valid_result(result, valid):
    return elastic.Result(jnp.where(valid, result.value, jnp.nan),
                          jnp.where(valid, result.value_status, Status.INVALID_INPUT),
                          jnp.where(valid, result.gradient_status, Status.INVALID_INPUT))


def _averaging_domain(child, profile, table, assets, nucleus_mass, remnant_mass,
                      vertex_r0, vertex_method, hbarc):
    # The old integrator always binds to the ground-state remnant. In
    # particular it ignores the EffectiveSF FermiMover energy and channel.
    model = child.selection.algorithm.name
    if model == 'genie::SpectralFunc' and not child.flags.get('native_missing_target_reset',False):
        medium = fold.Medium(nucleus_mass,remnant_mass,0.,0.)
        return fold.spectral_binding_support(assets,medium,profile.pdg_mass,
            keep_on_shell=False,momentum_dependent=False)
    if model == 'genie::LocalFGM':
        medium = fold.Medium(nucleus_mass,remnant_mass,0.,0.,hbarc)
        rule = nuclear_radial.RadialSpec(child.spec,method=vertex_method,
            momentum_dependent=child.flags['momentum_dependent'],force_positive=child.flags['force_positive'])
        return fold.local_binding_support(child,medium,profile.pdg_mass,vertex_r0,rule)
    measure = nuclear_binding_domain.momentum_support(child,table=table,assets=assets)
    p = measure.upper
    residual = p+jnp.hypot(remnant_mass,p)-nucleus_mass
    valid = measure.valid & jnp.isfinite(residual) & (nucleus_mass>remnant_mass) & (remnant_mass>0.)
    return valid & (residual<=0.), valid & (residual==0.)


def tau_momentum_joins(beam, nucleus_mass, remnant_mass, profile):
    """Ground-remnant momentum at the massive-lepton production cone contacts."""
    hit_at_rest = nucleus_mass-remnant_mass
    daughter = profile.cc_recoil_mass+profile.lepton_mass
    # At threshold the final lepton is at rest in the COM. Its transfer
    # is above the weak floor for every occupied state if this holds at
    # the maximum invariant hit mass (the p=0 ground-remnant state).
    at_threshold = profile.lepton_mass*(profile.cc_recoil_mass-hit_at_rest**2/daughter)
    a = nucleus_mass*(nucleus_mass+2*beam)
    b0 = (hit_at_rest**2+2*beam*hit_at_rest-daughter**2)/2
    b = (nucleus_mass+beam)*b0+beam**2*remnant_mass
    disc = b*b-a*b0*b0
    root = _positive_root(disc)
    stable = b+jnp.copysign(root,b)
    kinetic = jnp.array([stable/jnp.where(a>0.,a,1.), b0*b0/jnp.where(stable!=0.,stable,1.)])
    active = (a>0.) & (disc>=0.) & (stable!=0.) & (at_threshold>profile.q2_min) & (hit_at_rest>0.)
    kinetic = jnp.where(active & (kinetic>0.),kinetic,0.)
    return _positive_root(kinetic*(2*remnant_mass+kinetic))


def old_owner_total(parameters, held_state, profile, child, *, nucleus_mass, remnant_mass,
                    vertex_r0, vertex_method, momentum_average, integral_model_is_lfg,
                    cutoff_energy=10., radial_boundaries=None, table=None, assets=None,
                    qualify_cutoff_boundary=True, spectral_prior_momentum=None,
                    radius_order=8, momentum_order=4, direction_order=8, q2_order=16,
                    held_hit=None, state_response=None, momentum_boundaries=None, direction_boundaries=None,
                    skip_fixed_zero_weights=False,
                    **differential_options):
    """Dispatch the native historical owner and integrate its fixed-state rule.

    skip_fixed_zero_weights is reserved for first derivatives whose selected
    coordinates cannot activate/change any state weights or contacts. The
    grouped compiler uses it only for non-kinematic form-factor coordinates;
    arbitrary state derivatives must retain the default full rule.

    The integrator model's empty-target type controls the averaging condition.
    Suppression uses the independently resolved global model type. The
    generated law conditions on success unless a selected spectral child's prior
    three-vector is supplied. On an old-owner held branch no draw is attempted.
    """
    if profile.cc_recoil_mass is None or profile.assume_free or held_state.lab_energy is None:
        raise ValueError('Old owner requires ordinary nuclear LS CC and the lab beam energy')
    if child.target != profile.target:
        raise ValueError('Selected momentum measure must match the initial hit species')
    if type(momentum_average) is not bool or type(integral_model_is_lfg) is not bool:
        raise TypeError('Explicit old-owner averaging selectors required')

    if type(skip_fixed_zero_weights) is not bool:
        raise TypeError('A static fixed-weight derivative policy is required')
    sampler = child.selection.algorithm.name
    spectral_reset = child.flags.get('native_missing_target_reset',False)
    if spectral_prior_momentum is not None:
        if sampler not in ('genie::SpectralFunc1d','genie::SpectralFunc'):
            raise ValueError('The prior momentum contract requires a selected spectral child')
        spectral_prior_momentum = jnp.asarray(spectral_prior_momentum,dtype=jnp.float64)
        if spectral_prior_momentum.shape != (3,):
            raise ValueError('Spectral history requires the prior native three-momentum')
    q2_rule = gauss_legendre(q2_order)
    consumes_radius = profile.suppression=='local' or child.selection.algorithm.name=='genie::LocalFGM'

    def vertex_mean(vertices,rate):
        if consumes_radius:
            average_rate = _weighted(jax.lax.map(rate,vertices.radius),vertices.weights)
            boundary = vertices.derivative_boundary
        else:
            # Native vertex sampling remains required to complete the call.
            # Its conditional normalized law cancels for a radius-independent
            # state law and elementary response.
            average_rate = rate(jnp.asarray(0.))
            boundary = jnp.asarray(False)
        return average_rate,boundary

    if state_response is not None and held_hit is None:
        raise ValueError('A historical outgoing projection requires the held hit four-vector')

    def fixed_rate(state, hit):
        if state_response is None:
            return elastic.integral(parameters, state, profile, q2_rule, **differential_options)
        return state_response(hit, state.radius)

    def fixed(_):
        return fixed_rate(held_state, held_hit)

    if not (momentum_average or integral_model_is_lfg):
        return fixed(None)

    def invalid():
        return elastic.Result(jnp.asarray(jnp.nan),jnp.asarray(Status.INVALID_INPUT),jnp.asarray(Status.INVALID_INPUT))

    def accepted():
        valid_domain,touches_lightcone = _averaging_domain(child,profile,table,assets,nucleus_mass,remnant_mass,
            vertex_r0,vertex_method,differential_options.get('hbarc',.1973269804))
        return jax.lax.cond(valid_domain,lambda:_average_vertices(touches_lightcone),invalid)

    def retained_prior():
        p3 = spectral_prior_momentum
        p = jnp.linalg.norm(p3)
        hit_energy = nucleus_mass-jnp.hypot(remnant_mass,p)
        valid = jnp.all(jnp.isfinite(p3)) & (hit_energy>p)
        # Exhaustion preserves the full native vector. The new vertex still
        # enters local suppression. Prior removal is ignored by this owner.
        vertices = nuclear_measure.vertex_rule(vertex_r0,profile.target,method=vertex_method,order=radius_order,
                                                boundaries=radial_boundaries)
        hit = jnp.concatenate((p3,jnp.atleast_1d(hit_energy)))

        def one_radius(radius):
            state = elastic.from_lab(held_state.lab_energy,hit,radius,lepton_mass=0.)
            return fixed_rate(state, hit)

        def inside():
            result,vertex_boundary = vertex_mean(vertices,one_radius)
            gradient = jnp.where((result.value_status<=Status.PHYSICAL_ZERO)&vertex_boundary,
                Status.UNDEFINED_DERIVATIVE,result.gradient_status)
            return result._replace(gradient_status=gradient)
        return jax.lax.cond(valid & vertices.valid,inside,invalid)

    def average(_):
        if spectral_prior_momentum is None or spectral_reset:
            return accepted()
        if sampler=='genie::SpectralFunc1d':
            proposal = nuclear_spectral1d_sampler.proposal_acceptance(assets,child.parameters,child.spec)
            mixture = nuclear_sampler_history.sf1d_state_mixture(proposal.probability,2000)
        else:
            proposal = nuclear_sampler_history.sf2d_proposal_acceptance(assets)
            mixture = nuclear_sampler_history.sf2d_state_mixture(proposal.probability,2000)
        weights = jnp.stack((mixture.stale,mixture.accepted))
        zero = elastic.Result(jnp.asarray(0.),jnp.asarray(Status.PHYSICAL_ZERO),jnp.asarray(Status.PHYSICAL_ZERO))

        def integrate():
            previous = jax.lax.cond(weights[0]>0.,retained_prior,lambda:zero)
            success = jax.lax.cond(weights[1]>0.,accepted,lambda:zero)
            states = jax.tree.map(lambda a,b:jnp.stack((a,b)),previous,success)
            return _weighted(states,weights)
        prior_p = jnp.linalg.norm(spectral_prior_momentum)
        prior_energy = nucleus_mass-jnp.hypot(remnant_mass,prior_p)
        # The retained-state path still has positive probability for any
        # proposal acceptance below one, even if its weight underflows.
        prior_valid = jnp.all(jnp.isfinite(spectral_prior_momentum)) & (
            (proposal.probability==1.) | (prior_energy>prior_p))
        return jax.lax.cond(proposal.valid & mixture.valid & prior_valid,integrate,invalid)

    def _average_vertices(touches_lightcone):
        vertices = nuclear_measure.vertex_rule(vertex_r0, profile.target, method=vertex_method,
                                                order=radius_order, boundaries=radial_boundaries)
        direction = gauss_legendre(direction_order)
        split_directions = (abs(profile.probe_pdg)==16 or
                            (abs(profile.probe_pdg)==14 and sampler=='genie::FGMBodekRitchie'))
        momentum_joins = None
        if split_directions and sampler in ('genie::FGMBodekRitchie','genie::EffectiveSF'):
            momentum_joins = tau_momentum_joins(held_state.lab_energy,nucleus_mass,remnant_mass,profile)

        if sampler=='genie::SpectralFunc' and not spectral_reset:
            marginal = nuclear_spectral.marginal_rule(assets,coordinate='momentum',order=momentum_order)
            spectral = nuclear_measure.StateRule(marginal.nodes,jnp.zeros_like(marginal.nodes),
                marginal.weights,marginal.normalization,marginal.valid)
        else:
            spectral = None

        def at_vertex(radius):
            momenta = spectral
            boundaries = momentum_joins
            contacts_valid = jnp.asarray(True)
            contacts_regular = jnp.asarray(True)
            if momentum_boundaries is not None:
                extra = momentum_boundaries(radius)
                if isinstance(extra,ContactRule):
                    contacts_valid,contacts_regular=extra.valid,extra.regular
                    extra=extra.momentum
                boundaries = extra if boundaries is None else jnp.concatenate((boundaries,extra))
                if sampler == 'genie::SpectralFunc' and not spectral_reset:
                    marginal = nuclear_spectral.marginal_rule(assets,coordinate='momentum',
                        order=momentum_order,boundaries=boundaries)
                    momenta = nuclear_measure.StateRule(marginal.nodes,jnp.zeros_like(marginal.nodes),
                        marginal.weights,marginal.normalization,marginal.valid)
            if momenta is None:
                momenta = nuclear_measure.conditional_rule(child, radius, mass=profile.pdg_mass,
                                                            table=table, assets=assets, nucleus_mass=nucleus_mass,
                                                            order=momentum_order, momentum_boundaries=boundaries,
                                                            hbarc=differential_options.get('hbarc',.1973269804))

            def at_momentum(momentum):
                bound_energy = nucleus_mass - jnp.hypot(remnant_mass, momentum)
                invariant2 = bound_energy**2 - momentum**2
                timelike = (bound_energy > 0) & (invariant2 > 0)
                mass = jnp.sqrt(jnp.where(timelike, invariant2, profile.pdg_mass**2))
                threshold = elastic.weak_transfer_threshold(mass, profile.cc_recoil_mass,
                                                            profile.lepton_mass, profile.q2_min)
                rest_center = held_state.lab_energy*bound_energy/mass
                slope = held_state.lab_energy*momentum/mass
                cut = (rest_center-threshold)/jnp.where(slope > 0, slope, 1.)
                upper = jnp.where(slope > 0, jnp.clip(cut, -1., 1.),
                                  jnp.where(rest_center > threshold, 1., -1.))
                if split_directions or direction_boundaries is not None:
                    joins = jnp.array([-1.,upper])
                    if profile.suppression in ('table','local'):
                        state_at_center = elastic.State(rest_center,mass,radius,held_state.lab_energy)
                        ki,kf = elastic._fermi_momenta(state_at_center,profile,
                            differential_options.get('fermi_momentum'),differential_options.get('final_fermi_momentum'),
                            differential_options.get('hbarc',.1973269804))
                        transfer_p = jnp.array([kf,.5-kf,.5+kf,jnp.abs(ki-kf),ki+kf])
                        q2 = 2*transfer_p**2/(jnp.hypot(1.,transfer_p/mass)+1.)
                        usable = (transfer_p>0.) & (q2>profile.q2_min) & (slope>0.)
                        safe_q2 = jnp.where(usable,q2,profile.q2_min)
                        delta = (profile.cc_recoil_mass**2-mass**2+safe_q2)/(2*mass)
                        opening = (safe_q2+profile.lepton_mass**2)*(jnp.hypot(jnp.sqrt(safe_q2),delta)+delta)/(2*safe_q2)
                        contacts = (rest_center-opening)/jnp.where(slope>0.,slope,1.)
                        joins = jnp.sort(jnp.concatenate((joins,jnp.clip(jnp.where(usable,contacts,-1.),-1.,upper))))
                    if direction_boundaries is not None:
                        extra = direction_boundaries(momentum,bound_energy,mass,radius,upper)
                        joins = jnp.sort(jnp.concatenate((joins,jnp.clip(extra,-1.,upper))))
                    width = jnp.diff(joins)[:,None]
                    u = direction.nodes
                    cosine = (joins[:-1,None]+width*u*u*(3.-2.*u)).ravel()
                    weights = (width*3.*u*(1.-u)*direction.weights).ravel()
                else:
                    cosine = -1. + (upper+1.)*direction.nodes
                    weights = (upper+1.)*direction.weights/2.

                def at_direction(c):
                    state = elastic.State(rest_center - slope*c, mass, radius, held_state.lab_energy)
                    hit = None
                    if state_response is not None:
                        hit = jnp.array([momentum*_positive_root(1.-c*c),0.,momentum*c,bound_energy])
                    return fixed_rate(state, hit)

                if skip_fixed_zero_weights:
                    zero=elastic.Result(jnp.asarray(0.),jnp.asarray(Status.PHYSICAL_ZERO),jnp.asarray(Status.PHYSICAL_ZERO))
                    results=jax.lax.map(lambda item:jax.lax.cond(item[1]>0.,lambda:at_direction(item[0]),lambda:zero),(cosine,weights))
                else:
                    results=jax.vmap(at_direction)(cosine)
                return _valid_result(_weighted(results,weights),timelike)

            if skip_fixed_zero_weights:
                zero=elastic.Result(jnp.asarray(0.),jnp.asarray(Status.PHYSICAL_ZERO),jnp.asarray(Status.PHYSICAL_ZERO))
                results=jax.lax.map(lambda item:jax.lax.cond(item[1]>0.,lambda:at_momentum(item[0]),lambda:zero),
                    (momenta.momentum,momenta.weights))
            else:
                results = jax.lax.map(at_momentum, momenta.momentum)
            result=_valid_result(_weighted(results,momenta.weights),momenta.valid)
            vs=jnp.where((result.value_status<=Status.PHYSICAL_ZERO)&~contacts_valid,
                         Status.UNQUALIFIED,result.value_status)
            gs=jnp.where((result.gradient_status<=Status.PHYSICAL_ZERO)&~(contacts_valid&contacts_regular),
                         Status.UNQUALIFIED,result.gradient_status)
            return result._replace(value_status=vs,gradient_status=gs)

        result,vertex_boundary = vertex_mean(vertices,at_vertex)
        valid = vertices.valid & jnp.isfinite(nucleus_mass) & jnp.isfinite(remnant_mass)
        valid &= (nucleus_mass > remnant_mass) & (remnant_mass > 0)
        gradient = jnp.where((result.value_status <= Status.PHYSICAL_ZERO) & (vertex_boundary | touches_lightcone),
                             Status.UNDEFINED_DERIVATIVE, result.gradient_status)
        return _valid_result(result._replace(gradient_status=gradient), valid)

    result = jax.lax.cond(integral_model_is_lfg | (held_state.rest_energy < cutoff_energy), average, fixed, operand=None)
    boundary = qualify_cutoff_boundary & (not integral_model_is_lfg) & (held_state.rest_energy == cutoff_energy)
    gradient = jnp.where(boundary & (result.value_status <= Status.PHYSICAL_ZERO),
                         Status.UNDEFINED_DERIVATIVE, result.gradient_status)
    valid_cutoff = integral_model_is_lfg | jnp.isfinite(cutoff_energy)
    return _valid_result(result._replace(gradient_status=gradient), valid_cutoff)
