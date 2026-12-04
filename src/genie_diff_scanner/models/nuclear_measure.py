"""Source-specific nuclear state rules for inclusive cross-section consumers.

Rules carry unit-normalized initial-state weights and correlated removal
energy. They contain no species multiplier, Pauli veto, cross-section binding
choice or threshold renormalization. Consumers own those contracts. A finite
rule alone does not certify a folded value or its derivative convergence.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..numerics.moving_boundary import gauss_legendre
from ..core.contracts import Status
from . import nuclear_general as general
from . import nuclear_histogram_quadrature as histogram
from . import nuclear_effective as effective
from . import nuclear_map as model_map
from . import nuclear_radial as radial
from . import nuclear_local_mb as mb
from . import nuclear_spectral as spectral
from . import nuclear_spectral1d as sf1d
from . import nuclear_spectral1d_sampler as sf1d_sampler
from . import nuclear_vertex_policy as vertex


class StateRule(NamedTuple):
    momentum: object
    removal: object
    weights: object
    normalization: object
    valid: object


class VertexRule(NamedTuple):
    radius: object
    weights: object
    normalization: object
    valid: object
    derivative_boundary: object


class DirectionRule(NamedTuple):
    vectors: object
    weights: object
    valid: object


class BoundRule(NamedTuple):
    momentum: object
    removal: object
    energy: object
    weights: object
    valid: object


def fermi_mover_rule(child, rule, *, mass, nucleus_mass, remnant_mass,
                     other_mass, deuteron_mass, keep_on_shell=False,
                     momentum_dependent=False):
    """Initial energies for FermiMover consumers, without event selection.

    EffectiveSF's two latent channels are expanded with their native weights.
    The momentum-dependent switch precedes that special two-body branch.
    Default ground-state binding uses the remnant PDG mass, not the sampled
    removal energy. No threshold or Pauli acceptance is divided out.
    """
    for flag in (keep_on_shell, momentum_dependent):
        if type(flag) is not bool:
            raise TypeError('Binding selectors must be explicit booleans')
    p, removal, weights = rule.momentum, rule.removal, rule.weights
    valid = rule.valid & jnp.isfinite(mass) & (mass > 0)
    if child.selection.algorithm.name == 'genie::EffectiveSF':
        energies = effective.initial_energies(child.parameters, p, mass, other_mass,
            nucleus_mass, deuteron_mass, force_momentum_dependent=momentum_dependent)
        channel_weights = effective.channel_weights(child.parameters, child.spec)
        weights = weights[:, None] * channel_weights
        p = jnp.broadcast_to(p[:, None], weights.shape)
        removal = jnp.broadcast_to(removal[:, None], weights.shape)
    elif momentum_dependent:
        energies = mass - removal - p*p/(2*(nucleus_mass-mass))
        valid = valid & jnp.isfinite(nucleus_mass) & (nucleus_mass > mass)
    elif keep_on_shell:
        energies = jnp.sqrt(mass*mass + p*p)
    else:
        energies = nucleus_mass - jnp.sqrt(remnant_mass*remnant_mass + p*p)
        valid = (valid & jnp.isfinite(nucleus_mass) & (nucleus_mass > 0) &
                 jnp.isfinite(remnant_mass) & (remnant_mass > 0))
    # A consumer may have explicit source behavior for spacelike states. Do
    # not reject those here or silently condition them out; hit_rest_energy
    # marks the invalid rest-frame request when that frame is needed.
    valid = (valid & jnp.all((weights == 0) | jnp.isfinite(energies)) &
             jnp.all(jnp.isfinite(weights) & (weights >= 0)))
    return BoundRule(jnp.where(valid, p.ravel(), jnp.nan),
                     jnp.where(valid, removal.ravel(), jnp.nan),
                     jnp.where(valid, energies.ravel(), jnp.nan),
                     jnp.where(valid, weights.ravel(), jnp.nan), valid)


def hit_rest_energy(beam_energy, energy, momentum, cosine):
    """Native boost of a massless beam along +z into the hit rest frame."""
    invariant2 = energy*energy-momentum*momentum
    valid = (jnp.isfinite(beam_energy) & (beam_energy >= 0) &
             jnp.isfinite(energy) & (energy > 0) & jnp.isfinite(momentum) &
             (momentum >= 0) & jnp.isfinite(cosine) & (jnp.abs(cosine) <= 1) &
             (invariant2 > 0))
    result = beam_energy*(energy-momentum*cosine)/jnp.sqrt(jnp.where(valid, invariant2, 1.))
    return jnp.where(valid, result, jnp.nan)


def _result(momentum, removal, weights, normalization, valid):
    momentum, removal, weights = (jnp.asarray(x) for x in (momentum, removal, weights))
    valid = (valid & jnp.all(jnp.isfinite(momentum) & (momentum >= 0)) &
             jnp.all(jnp.isfinite(removal)) &
             jnp.all(jnp.isfinite(weights) & (weights >= 0)) &
             jnp.isfinite(normalization) & (normalization > 0))
    return StateRule(jnp.where(valid, momentum, jnp.nan),
                     jnp.where(valid, removal, jnp.nan),
                     jnp.where(valid, weights, jnp.nan),
                     jnp.where(valid, normalization, jnp.nan), valid)


def partitioned_histogram_rule(source, *, boundaries=None, order=8):
    """Native bin law with live response splits and one shared normalization.

    Bins outside each piece are identically absent on an open support cell.
    Keep their inactive recurrence abscissae bounded to avoid 0*inf tangents
    in narrow pieces. Crossing/activation derivatives require the consumer's
    explicit boundary checks; this raw rule confers no derivative status.
    """
    if boundaries is None:
        return histogram.histogram_rule(source,order=order)
    return histogram.partitioned_uniform_bins(source.edges[:-1],source.edges[1:],source.masses,
        boundaries,order=order,valid=source.valid)


def effective_positive_component_rule(parameters, spec, *, boundaries=None, order=8):
    """Compress each positive EffectiveSF component with one normalization."""
    sources,probabilities,valid=effective.positive_component_mixture(parameters,spec)
    rules=tuple(partitioned_histogram_rule(source,boundaries=boundaries,order=order)
                for source in sources)
    return histogram.HistogramRule(jnp.concatenate([r.nodes for r in rules]),
        jnp.concatenate([r.weights*probabilities[i] for i,r in enumerate(rules)]),
        sum(r.normalization*probabilities[i] for i,r in enumerate(rules)),
        valid&jnp.all(jnp.stack([r.valid for r in rules])))


def _local_histogram_rule(child, radius, mass, spec, parameters, *, valid,
                          nucleus_mass, order, replacement_order, profile, hbarc, momentum_boundaries):
    """Nonempty conditional histogram contract, including removal replacement."""
    p = child.parameters
    if not child.flags['use_mb'] or spec.force_positive:
        rule = histogram.local_rule(p.momentum, parameters, child.target, mass,
                                    radius, spec, order=order, hbarc=hbarc,boundaries=momentum_boundaries)
        return _result(rule.momentum, rule.removal, rule.weights, rule.acceptance,
                       valid & rule.valid)
    if profile == 'native_public_probability':
        raise NotImplementedError('LocalFGM public Prob is not a joint removal law')
    if nucleus_mass is None:
        raise ValueError('Native MB replacement requires the resolved nucleus mass')
    replacement = mb.Parameters(p.src_removal_center, p.src_removal_sigma)
    rule, _, _ = mb.momentum_rule(p.momentum, parameters, child.target, mass,
        radius, spec, nucleus_mass=nucleus_mass, bound_replacement=False,
        order=order, hbarc=hbarc, replacement_parameters=replacement,
        support_edges=momentum_boundaries)
    ro = order if replacement_order is None else replacement_order
    size = 5 * ro

    def draw(momentum, removal):
        def replaced():
            result = mb.rule(replacement, mb.upper_limit(nucleus_mass, mass, momentum), order=ro)
            return result.removal, result.weights, result.value_status == Status.OK

        def unchanged():
            return jnp.full((size,), removal), jnp.zeros(size).at[0].set(1.), jnp.asarray(True)

        return jax.lax.cond(removal < 0, replaced, unchanged)

    def active_draw(momentum, removal, weight):
        return jax.lax.cond(weight > 0, lambda: draw(momentum, removal),
            lambda: (jnp.zeros(size), jnp.zeros(size), jnp.asarray(True)))

    removal, weights, okay = jax.vmap(active_draw)(rule.momentum, rule.removal, rule.weights)
    momentum = jnp.broadcast_to(rule.momentum[:, None], removal.shape)
    weights = rule.weights[:, None] * weights
    return _result(momentum.ravel(), removal.ravel(), weights.ravel(), rule.acceptance,
                   valid & rule.valid & jnp.all(okay))


def local_empty_rule(removal_offset,kf,mass,*,momentum_dependent,force_positive=False,
                     replacement_parameters=None,nucleus_mass=None,replacement_order=8,
                     size=1,valid=True):
    """Accepted LocalFGM state after ROOT draws p=0 from a finite empty PDF.

    The caller must prove finite empty histogram support separately. This is
    not a fallback for malformed input or a normalized public probability.
    """
    removal=general.local_removal_energy(jnp.asarray(0.),kf,mass,removal_offset,
        momentum_dependent=momentum_dependent)
    valid=jnp.asarray(valid)&jnp.isfinite(removal)
    if force_positive:
        valid &= removal>=0
    base=_result(jnp.zeros(size),jnp.full((size,),removal),
        jnp.zeros(size).at[0].set(1.),jnp.asarray(1.),valid)
    if replacement_parameters is None or force_positive:
        return base
    if nucleus_mass is None:
        raise ValueError('Native MB replacement requires the resolved nucleus mass')
    def replaced():
        replacement=mb.rule(replacement_parameters,mb.upper_limit(nucleus_mass,mass,jnp.asarray(0.)),
            order=replacement_order)
        count=replacement.weights.shape[0]
        if count>size:raise ValueError('Insufficient storage for the empty-state replacement rule')
        return _result(jnp.zeros(size),jnp.zeros(size).at[:count].set(replacement.removal),
            jnp.zeros(size).at[:count].set(replacement.weights),jnp.asarray(1.),
            valid&(replacement.value_status==Status.OK))
    return jax.lax.cond(removal<0,replaced,lambda:base)


def conditional_rule(child, radius, *, mass, table=None, assets=None,
                     nucleus_mass=None, order=8, replacement_order=None,
                     profile='native_accepted_state', hbarc=.1973269804,
                     momentum_boundaries=None):
    """Return magnitude/removal nodes at a fixed radius for a resolved child.

    normalization is the retained raw mass: one for normalized histograms,
    preconditioning acceptance for LocalFGM, the raw joint table integral for
    SpectralFunc and the clipped raw spline integral for native SF1d. Its units
    therefore belong to the selected model; cross sections use weights only.
    SF1d requires explicitly prepared sampler assets for the native profile.
    Its public probability remains a distinct opt-in profile.
    """
    if profile not in ('native_accepted_state', 'native_public_probability'):
        raise ValueError('Unknown nuclear measure profile')
    name = child.selection.algorithm.name
    p = child.parameters
    valid = jnp.isfinite(radius) & (radius >= 0) & jnp.isfinite(mass) & (mass > 0)
    if getattr(child,'flags',{}).get('native_missing_target_reset',False):
        if profile=='native_public_probability':
            raise ValueError('Zero native spectral Prob has no normalized probability rule')
        # Both native spectral generators reset p,w before returning false
        # for an unprovided target. An owner ignoring that bool sees this
        # deterministic state, not an accepted draw or a stale prior state.
        return _result(jnp.zeros(1),jnp.zeros(1),jnp.ones(1),jnp.asarray(1.),valid)
    if name == 'genie::FGMBodekRitchie':
        kf, _ = model_map.fermi_momenta(child, radius, table)
        source = general.br_histogram(p.momentum, kf, child.spec)
        rule = partitioned_histogram_rule(source, boundaries=momentum_boundaries, order=order)
        return _result(rule.nodes, jnp.full_like(rule.nodes, p.removal), rule.weights,
                       rule.normalization, valid & rule.valid)
    if name == 'genie::EffectiveSF':
        if child.target.a <= 1:
            # GenerateNucleon only samples momentum when A>1.
            return _result(jnp.zeros(1), jnp.atleast_1d(effective.binding_energy(p)),
                           jnp.ones(1), jnp.asarray(1.), valid)
        rule = partitioned_histogram_rule(effective.histogram(p, child.spec),
                                         boundaries=momentum_boundaries,order=order)
        return _result(rule.nodes, jnp.full_like(rule.nodes, effective.binding_energy(p)),
                       rule.weights, rule.normalization, valid & rule.valid)
    if name == 'genie::LocalFGM':
        valid &= general.local_sampler_configuration_valid(p.momentum.src_fraction, p.src_removal_sigma)
        spec = radial.RadialSpec(child.spec, momentum_dependent=child.flags['momentum_dependent'],
                                force_positive=child.flags['force_positive'])
        parameters = radial.RadialParameters(removal=p.removal)
        def nonempty():
            return _local_histogram_rule(child, radius, mass, spec, parameters,
                valid=valid, nucleus_mass=nucleus_mass, order=order,
                replacement_order=replacement_order, profile=profile, hbarc=hbarc,
                momentum_boundaries=momentum_boundaries)

        if profile == 'native_public_probability':
            return nonempty()
        # ROOT 6.40 TH1D::GetRandom returns zero for a finite empty histogram;
        # LocalFGM then computes removal and returns success. This is an
        # explicit accepted-sampler compatibility law, not a normalized PDF.
        kf = general.local_fermi_momentum(radius, child.target, hbarc=hbarc)
        empty = general.local_empty_histogram(p.momentum, kf, child.spec)
        shape = jax.eval_shape(nonempty).momentum.shape

        def atom():
            replacement_parameters=(mb.Parameters(p.src_removal_center,p.src_removal_sigma)
                if child.flags['use_mb'] and not spec.force_positive else None)
            return local_empty_rule(parameters.removal,kf,mass,
                momentum_dependent=spec.momentum_dependent,force_positive=spec.force_positive,
                replacement_parameters=replacement_parameters,nucleus_mass=nucleus_mass,
                replacement_order=order if replacement_order is None else replacement_order,
                size=shape[0],valid=valid & jnp.isfinite(hbarc) & (hbarc>0))

        return jax.lax.cond(empty, atom, nonempty)
    if name == 'genie::SpectralFunc':
        if momentum_boundaries is not None:
            raise NotImplementedError('Joint spectral response splits require triangular geometry')
        if assets is None:
            raise ValueError('SpectralFunc requires verified joint assets')
        rule = spectral.joint_rule(assets, gauss_legendre(order))
        return _result(rule.momentum, rule.removal, rule.weights, rule.normalization,
                       valid & rule.valid)
    if name == 'genie::SpectralFunc1d':
        if assets is None:
            raise ValueError('SpectralFunc1d requires verified assets')
        if profile == 'native_public_probability':
            if momentum_boundaries is not None:
                raise NotImplementedError('Extra SF1d momentum breaks require the native accepted sampler law')
            source = assets.source if isinstance(assets, sf1d_sampler.Assets) else assets
            rule = sf1d.public_shape_rule(source, p, child.spec, gauss_legendre(order),
                                         measure_profile=profile)
        else:
            if not isinstance(assets, sf1d_sampler.Assets):
                raise TypeError('Prepare immutable SF1d sampler geometry before folding')
            rule = sf1d_sampler.accepted_rule(assets,p,child.spec,gauss_legendre(order),
                                            measure_profile='native_accepted_sampler',boundaries=momentum_boundaries)
        return _result(rule.momentum, rule.removal, rule.weights, rule.normalization,
                       valid & rule.valid)
    raise NotImplementedError(f'No nuclear state rule for {name}')


def vertex_rule(r0, target, *, method='density', order=8, boundaries=None):
    """Normalized native volume-vertex law, with caller-owned moving splits.

    For LocalFGM, supply the live histogram/removal shells from radial_partition
    as additional boundaries. Pauli/threshold shells belong to the consumer.
    """
    if method not in ('density', 'uniform_volume'):
        raise ValueError('Unsupported volume-vertex prescription')
    gauss = gauss_legendre(order)
    end = r0 * target.a**(1 / 3) * (3 if method == 'density' else 1)
    edges = jnp.array([0., end])
    if boundaries is not None:
        edges = jnp.sort(jnp.concatenate((edges, jnp.clip(boundaries, 0., end))))
    valid = jnp.isfinite(r0) & (r0 > 0) & jnp.all(jnp.isfinite(edges))
    if method == 'density':
        envelope = vertex.realistic_envelope(r0, target)
        radius, weights, normalization = vertex.clipped_rule(edges, target, gauss, envelope)
        valid = valid & envelope.valid & jnp.isfinite(normalization) & (normalization > 0)
        boundary = envelope.derivative_boundary
    else:
        width = jnp.diff(edges)
        radius = edges[:-1, None] + width[:, None] * gauss.nodes
        raw = width[:, None] * gauss.weights * radius**2
        normalization = end**3 / 3
        weights = (raw / jnp.where(valid, normalization, 1.)).ravel()
        radius = radius.ravel()
        boundary = jnp.asarray(False)
    return VertexRule(jnp.where(valid, radius, jnp.nan),
                      jnp.where(valid, weights, jnp.nan),
                      jnp.where(valid, normalization, jnp.nan), valid, boundary)


class GaussianRule(NamedTuple):
    nodes: object
    weights: object
    valid: object


def gaussian_rule_from_measure(nodes, weights, lower, upper, order):
    """Reduce a positive discrete rule by its first 2*order moments.

    The supplied rule must already resolve the underlying continuous measure's
    moments. Bounds are an affine coordinate change for numerical conditioning.
    An exact single atom is retained with zero-weight padding.
    """
    if type(order) is not int or order < 2:
        raise ValueError('Gaussian order must be an integer >= 2')
    dtype=jnp.result_type(nodes,weights,lower,upper,1.)
    nodes,weights=(jnp.asarray(values,dtype=dtype) for values in (nodes,weights))
    lower,upper=jnp.asarray(lower,dtype=dtype),jnp.asarray(upper,dtype=dtype)
    if nodes.ndim!=1 or weights.shape!=nodes.shape or not nodes.size or lower.ndim or upper.ndim:
        raise ValueError('One nonempty vector of nodes and weights and two scalar bounds are required')
    active=weights>0
    mass=jnp.sum(weights)
    valid=(jnp.all(jnp.isfinite(weights)&(weights>=0))&jnp.isfinite(mass)&(mass>0)
           &jnp.isfinite(lower)&jnp.isfinite(upper)&(upper>=lower)
           &jnp.all(~active|(jnp.isfinite(nodes)&(nodes>=lower)&(nodes<=upper))))
    normalized=weights/jnp.where(valid,mass,1.)
    anchor=nodes[jnp.argmax(weights)]
    atom=jnp.all(~active|(nodes==anchor))

    def reduce(_):
        def one_atom(_):
            return GaussianRule(jnp.full(order,anchor),jnp.zeros(order,dtype=dtype).at[0].set(1.),
                                jnp.asarray(True))

        def multiple(_):
            span=upper-lower
            safe_nodes=jnp.where(active,nodes,lower)
            x=jnp.where(active,2*(safe_nodes-lower)/span-1,0.)

            def step(carry,index):
                previous,current,beta_previous,good=carry
                alpha=jnp.sum(normalized*x*current*current)
                residual=(x-alpha)*current-beta_previous*previous
                norm2=jnp.sum(normalized*residual*residual)
                regular=jnp.isfinite(norm2)&(norm2>0)
                beta=jnp.sqrt(jnp.where(regular,norm2,1.))
                good &= jnp.isfinite(alpha)&(regular|(index==order-1))
                return (current,residual/beta,beta,good),(alpha,beta)

            final,(alpha,beta)=jax.lax.scan(step,(jnp.zeros_like(x),jnp.ones_like(x),
                jnp.asarray(0.,dtype=dtype),span>0),jnp.arange(order))
            matrix=jnp.diag(alpha)+jnp.diag(beta[:-1],1)+jnp.diag(beta[:-1],-1)
            eigenvalues,eigenvectors=jnp.linalg.eigh(matrix)
            values=lower+span*(eigenvalues+1)/2
            probability=eigenvectors[0]**2
            regular=final[-1]&jnp.all(jnp.isfinite(values))&jnp.all(jnp.isfinite(probability))
            return GaussianRule(jnp.where(regular,values,jnp.nan),
                                jnp.where(regular,probability,jnp.nan),regular)

        return jax.lax.cond(atom,one_atom,multiple,None)

    return jax.lax.cond(valid,reduce,lambda _:GaussianRule(
        jnp.full(order,jnp.nan,dtype=dtype),jnp.full(order,jnp.nan,dtype=dtype),
        jnp.asarray(False)),None)


def gaussian_vertex_rule(r0, target, *, method='density', order=8, moment_order=128):
    """Gaussian compression of the accepted vertex law, with live moments.

    This is for radius-continuous responses. LocalFGM fill/conditioning shells
    require their explicit piecewise rule instead. Moment construction and the
    final response rule each need independent convergence checks.
    """
    if type(order) is not int or order < 2 or type(moment_order) is not int or moment_order < 2*order:
        raise ValueError('Vertex moment rule must resolve at least twice the Gaussian order')
    source=vertex_rule(r0,target,method=method,order=moment_order)
    end=r0*target.a**(1/3)*(3 if method=='density' else 1)
    rule=gaussian_rule_from_measure(source.radius,source.weights,0.,end,order)
    return VertexRule(rule.nodes,rule.weights,source.normalization,source.valid&rule.valid,
                      source.derivative_boundary)


def isotropic_rule(momentum, *, cosine_order=8, azimuth_order=8, cosine_edges=None):
    """Direction rule normalized over the entire sphere, including zero pieces.

    Caller-supplied moving edges split cos(theta) in [-1,1]. A support veto
    remains inside the consuming integrand; no angular renormalization occurs.
    """
    c, phi = gauss_legendre(cosine_order), gauss_legendre(azimuth_order)
    edges = jnp.array([-1., 1.])
    if cosine_edges is not None:
        edges = jnp.sort(jnp.concatenate((edges, jnp.clip(cosine_edges, -1., 1.))))
    widths = jnp.diff(edges)
    cosine = (edges[:-1, None] + widths[:, None] * c.nodes).ravel()
    cw = (widths[:, None] * c.weights / 2).ravel()
    azimuth = 2 * jnp.pi * phi.nodes
    transverse2 = 1-cosine**2
    # Zero-width endpoint panels have exactly zero projected component.
    # Keep their inactive square root regular in the transpose.
    positive = transverse2>0.
    sine = jnp.where(positive,jnp.sqrt(jnp.where(positive,transverse2,1.)),0.)
    x = sine[:, None] * jnp.cos(azimuth)
    y = sine[:, None] * jnp.sin(azimuth)
    z = jnp.broadcast_to(cosine[:, None], x.shape)
    vectors = momentum * jnp.stack((x, y, z), axis=-1).reshape(-1, 3)
    weights = (cw[:, None] * phi.weights).ravel()
    valid = jnp.isfinite(momentum) & (momentum >= 0) & jnp.all(jnp.isfinite(edges))
    return DirectionRule(jnp.where(valid, vectors, jnp.nan),
                         jnp.where(valid, weights, jnp.nan), valid)
