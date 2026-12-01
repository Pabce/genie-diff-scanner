"""Native NewQEL expectation for resolved nuclear models and LS CC responses.

The accepted state measure, binding prescription, Pauli provider and vertex
provider are separate inputs. Every state, including kinematically zero states,
keeps its original probability. A raw rule is not a convergence certificate.
"""
from dataclasses import dataclass, replace
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..core.contracts import Measure, Prediction, Status
from . import free_weak as weak
from . import nuclear_general as nuclear
from . import nuclear_map as mapping
from . import nuclear_measure as measure
from . import nuclear_qel_com as com
from . import nuclear_qel_invariants as invariants
from . import nuclear_qel_lepton_bins as lepton_bins
from . import nuclear_qel_transfer_integral as transfer_integral
from . import nuclear_qel_local as local
from . import nuclear_qel_forward as forward_geometry
from . import nuclear_binding_domain as binding_domain
from . import nuclear_qel_vertex_orientation as vertex_orientation
from . import nuclear_radial as radial
from . import nuclear_effective as effective
from . import nuclear_vertex_cdf as vertex_cdf, nuclear_vertex_policy as vertex
from . import nuclear_spectral as spectral
from . import nuclear_spectral1d_sampler as sf1d_sampler

MEASURE = Measure((), 'GeV^-2', 'per_nucleus', kind='total',
    support_description='Native NewQEL nuclear-state expectation; no event acceptance normalization')


@dataclass(frozen=True)
class Rule:
    radius: int = 6
    momentum: int = 8
    orientation: int = 8
    angular: int = 24
    replacement: int = 8
    azimuth: int = 12

    def __post_init__(self):
        if any(type(v) is not int or v < 2 for v in
               (self.radius, self.momentum, self.orientation, self.angular, self.replacement, self.azimuth)):
            raise ValueError('All quadrature orders must be static integers >= 2')


@dataclass(frozen=True)
class NativeConfig:
    average_over_nucleons: bool = True
    pauli_local: bool = True
    vertex_method: str = 'density'
    momentum_partition: str = 'global'
    vertex_quadrature: str = 'legendre'
    effective_quadrature: str = 'combined'
    angular_quadrature: str = 'invariants'

    def __post_init__(self):
        if type(self.average_over_nucleons) is not bool or type(self.pauli_local) is not bool:
            raise TypeError('Native selectors must be explicit booleans')
        if self.vertex_method not in ('density', 'uniform_volume'):
            raise ValueError('Unsupported volume-vertex method')
        if self.momentum_partition not in ('global','response'):
            raise ValueError('Expected global or response-split histogram quadrature')
        if self.vertex_quadrature not in ('legendre','gaussian','pauli_cdf'):
            raise ValueError('Expected Legendre, Gaussian or explicit Pauli-CDF vertex quadrature')
        if self.effective_quadrature not in ('combined','positive_components'):
            raise ValueError('Expected combined or positive-component EffectiveSF quadrature')
        if self.angular_quadrature not in ('invariants','lab_transfer'):
            raise ValueError('Expected invariants or laboratory-transfer angular quadrature')


class Controls(NamedTuple):
    vertex_r0: object = 1.4
    influence_cutoff: object = 10.


def state(child, momentum, removal, cosine, radius, medium, spec, *,
          table=None, pauli_table=None, pauli_local=True):
    """Resolved integral-model kF and independently selected Pauli kF.

    The latter selector comes from the global model's ModelType(empty Target),
    not from the child selected by the integral's NuclearModelMap refinement.
    """
    if child.target != spec.target:
        raise ValueError('Nuclear child and cross-section target disagree')
    final_neutron = not spec.target.neutron
    if spec.binding_mode == 'ValenciaStyleQValue':
        if child.model_type == 1:
            ki = nuclear.local_fermi_momentum(radius, spec.target, hbarc=medium.local_hbarc)
            kf = nuclear.local_fermi_momentum(radius, spec.target, hbarc=medium.local_hbarc,neutron=final_neutron)
        else:
            ki = mapping.fermi_momenta(child, radius, table)[1]
            kf = mapping.fermi_momenta(child, radius, table,neutron=final_neutron)[1]
    else:
        # These nuclear-model queries are absent from the other binding modes.
        ki = kf = jnp.asarray(0.)
    if spec.do_pauli and spec.binding_mode != 'OnShell':
        if pauli_local:
            kp = nuclear.local_fermi_momentum(radius, spec.target, hbarc=medium.pauli_hbarc,neutron=final_neutron)
        else:
            if pauli_table is None:
                raise ValueError('PauliBlocker requires its independently resolved Fermi table')
            kp = nuclear.table_fermi_momentum(pauli_table, spec.target,neutron=final_neutron)[0]
    else:
        kp = jnp.asarray(0.)
    transverse = momentum * com._positive_sqrt(1-cosine*cosine)
    return com.State(jnp.stack((transverse, 0.*momentum, momentum*cosine)), removal,
                     medium.nucleus_mass, medium.remnant_mass, medium.isobar_mass, ki, kf, kp)


def _prediction(value, valid, failure, boundary=False):
    valid = jnp.asarray(valid, dtype=bool)
    status = jnp.where(~valid, Status.INVALID_INPUT,
        jnp.where(failure > Status.PHYSICAL_ZERO, failure,
        jnp.where(~jnp.isfinite(value),Status.INVALID_INPUT,
        jnp.where(value == 0, Status.PHYSICAL_ZERO, Status.OK))))
    gradient = jnp.where(status > Status.PHYSICAL_ZERO, status,
        jnp.where(boundary, Status.UNDEFINED_DERIVATIVE, Status.UNQUALIFIED))
    return Prediction(jnp.atleast_1d(jnp.where(valid, value, jnp.nan)),
        jnp.atleast_1d(status), jnp.atleast_1d(gradient), jnp.full((1,), jnp.nan))


def _average(weights, entries, response, *, valid=True, boundary=False):
    """Bounded-memory value sum; zero-weight padding skips the response.

    Raw AD is unqualified where a physical zero-weight cell can become active:
    that one-sided derivative may need the omitted response times d(weight).
    A checked selected-column operator must resolve such support activation;
    finite arithmetic alone never promotes this raw sum's derivative status.
    """
    def add(carry, entry):
        weight, point = entry

        def active():
            result = response(point)
            status = result.value_status[0]
            return (carry[0] + weight*result.values[0],
                    carry[1] & (status != Status.INVALID_INPUT),
                    jnp.maximum(carry[2], jnp.where(status > Status.PHYSICAL_ZERO, status, Status.OK)),
                    carry[3] | (result.gradient_status[0] == Status.UNDEFINED_DERIVATIVE))

        return jax.lax.cond(weight > 0, active, lambda: carry), None

    valid = (jnp.asarray(valid) & jnp.all(jnp.isfinite(weights) & (weights >= 0)))
    start = (jnp.asarray(0.), valid, jnp.asarray(Status.OK), jnp.asarray(boundary))
    value, valid, failure, boundary = jax.lax.scan(jax.checkpoint(add), start, (weights, entries))[0]
    return _prediction(value, valid, failure, boundary)


def fold_states(parameters, child, states, medium, spec, energy, radius, *,
                config=NativeConfig(), rule=Rule(), table=None, pauli_table=None,
                zero_momentum=False, lepton_bin=None, _state_slice=None, **options):
    """Fold a supplied joint state rule, preserving correlated removal energy.

    zero_momentum implements NewQEL's above-cutoff assignment *after* the state
    draw. The removal distribution and its probabilities still participate.
    This entry point also permits independently checkpointed spectral chunks.
    A private state slice retains the original weights and validity: all
    slices must succeed and be summed before accepting the complete fold.

    ``lepton_bin`` = (E' low, E' high, cos low, cos high) keeps, for every state,
    only the outgoing angles whose lab lepton falls in that bin
    (nuclear_qel_lepton_bins); the state rule is the one of the total.
    """
    if lepton_bin is not None and (config.angular_quadrature != 'invariants' or options.get('azimuth_measure') is not None):
        raise NotImplementedError('A lepton bin needs the plain centre-of-mass angular integral')
    if _state_slice is not None:
        start,stop = _state_slice
        name=child.selection.algorithm.name
        grouped=(config.vertex_quadrature=='pauli_cdf' and
            ((config.momentum_partition=='response' and
              name in ('genie::FGMBodekRitchie','genie::EffectiveSF','genie::SpectralFunc')) or
             (name=='genie::EffectiveSF' and config.effective_quadrature=='positive_components')))
        limit=rule.momentum if grouped else len(states.weights)
        if not (type(start) is int and type(stop) is int and 0<=start<stop<=limit):
            raise ValueError('Invalid private state rule slice')
        if grouped:
            # Each response interval has the same Gaussian order. Group
            # corresponding columns across intervals, including zero-width
            # pieces; the same convention handles the one-piece cutoff law.
            if len(states.weights)%rule.momentum:
                raise ValueError('CDF response pieces require a common Gaussian order')
            indices=jnp.arange(len(states.weights)).reshape(-1,rule.momentum)[:,start:stop].ravel()
        else:
            indices=slice(start,stop)
        states = states._replace(momentum=states.momentum[indices],
            removal=states.removal[indices],weights=states.weights[indices])
    geometry = {k:v for k,v in options.items()
                if k in ('initial_mass', 'final_mass', 'lepton_mass', 'q2_min')}
    inputs = {k:v for k,v in options.items()
              if k in ('initial_mass', 'final_mass', 'lepton_mass', 'q2_min',
                       'gf', 'pion_mass', 'form_factors')}

    def angles(fixed, **collinear):
        """One state's integral over the outgoing angles, or over those inside lepton_bin."""
        if lepton_bin is None:
            return invariants.integral(parameters, fixed, spec, energy, order=rule.angular, **collinear, **options)
        return lepton_bins.integral(parameters, fixed, spec, energy, lepton_bin,
                                    orders=(rule.angular, rule.azimuth), **inputs)

    def one_state(entry):
        sampled_p, removal = entry
        p = 0.*sampled_p if zero_momentum else sampled_p
        initial = state(child, p, removal, jnp.asarray(0.), radius, medium, spec,
                        table=table, pauli_table=pauli_table, pauli_local=config.pauli_local)
        if zero_momentum:
            return angles(initial, fixed_collinear=True)
        if config.angular_quadrature == 'lab_transfer':
            return jax.lax.cond(p>0,
                lambda:transfer_integral.integral(parameters,initial,spec,energy,
                    order=rule.angular,transfer_order=rule.azimuth,
                    azimuth_measure=options.get('azimuth_measure'),**inputs),
                lambda:invariants.integral(parameters,initial,spec,energy,
                    order=rule.angular,fixed_collinear=True,**options))
        def directional():
            if options.get('azimuth_measure') is None:
                directions = local.orientation_rule_for_state(initial, p, spec, energy,
                    order=rule.orientation, **geometry)
            else:
                directions = vertex_orientation.rule(initial,p,spec,energy,options['azimuth_measure'],
                    order=rule.orientation,**geometry)
            # Check the parameter domain even when every physical direction is zero.
            preflight = com.differential(parameters, initial, spec, energy, .23, .71, **inputs)

            def one_direction(cosine):
                oriented = initial._replace(momentum=jnp.stack(
                    (p*com._positive_sqrt(1-cosine*cosine), 0.*p, p*cosine)))
                return angles(oriented)

            return _average(directions.weights, directions.cosine, one_direction,
                valid=directions.valid & (preflight.value_status[0] != Status.INVALID_INPUT),
                boundary=directions.degenerate)

        if child.selection.algorithm.name == 'genie::LocalFGM':
            kf = nuclear.local_fermi_momentum(radius, child.target, hbarc=medium.local_hbarc)
            atom = nuclear.local_empty_histogram(child.parameters.momentum, kf, child.spec)
            # This generated atom is identically at rest throughout its open
            # radial/configuration cell; it has no angular degree of freedom.
            return jax.lax.cond(atom & (sampled_p == 0),
                lambda: angles(initial, fixed_collinear=True), directional)
        return directional()

    return _average(states.weights, (states.momentum, states.removal), one_state,
                    valid=states.valid)


def fixed_radius(parameters, child, medium, spec, energy, radius, *,
                 config=NativeConfig(), rule=Rule(), table=None, pauli_table=None,
                 assets=None, zero_momentum=False, _checked_spectral1d_domain=False,
                 _checked_binding_domain=False, _prior_momentum=None,
                 _prior_removal=None, _fixed_prior_collinear=False,
                 _selected_nuclear_fields=None, _checked_source_configuration=False,
                 _checked_generation_domain=False, **options):
    if child.selection.algorithm.name=='genie::LocalFGM' and not _checked_source_configuration:
        valid=nuclear.local_sampler_configuration_valid(child.parameters.momentum.src_fraction,
            child.parameters.src_removal_sigma)
        return jax.lax.cond(valid,lambda:fixed_radius(parameters,child,medium,spec,energy,radius,
            config=config,rule=rule,table=table,pauli_table=pauli_table,assets=assets,
            zero_momentum=zero_momentum,_checked_spectral1d_domain=_checked_spectral1d_domain,
            _checked_binding_domain=_checked_binding_domain,_prior_momentum=_prior_momentum,
            _prior_removal=_prior_removal,_fixed_prior_collinear=_fixed_prior_collinear,
            _selected_nuclear_fields=_selected_nuclear_fields,_checked_source_configuration=True,
            _checked_generation_domain=_checked_generation_domain,**options),
            lambda:_prediction(jnp.asarray(jnp.nan),False,Status.INVALID_INPUT))
    mi = options.get('initial_mass')
    if mi is None:
        mi = weak.NEUTRON_MASS if spec.target.neutron else weak.PROTON_MASS
    if (child.selection.algorithm.name=='genie::LocalFGM' and child.flags['use_mb'] and
            not child.flags['force_positive'] and not _checked_generation_domain):
        domain=binding_domain.local_mb_proposal_domain(child,medium.nucleus_mass,mi,
            radius=radius,hbarc=medium.local_hbarc)
        result=jax.lax.cond(domain.valid&~domain.has_nonreal_support,
            lambda:fixed_radius(parameters,child,medium,spec,energy,radius,
                config=config,rule=rule,table=table,pauli_table=pauli_table,assets=assets,
                zero_momentum=zero_momentum,_checked_spectral1d_domain=_checked_spectral1d_domain,
                _checked_binding_domain=_checked_binding_domain,_prior_momentum=_prior_momentum,
                _prior_removal=_prior_removal,_fixed_prior_collinear=_fixed_prior_collinear,
                _selected_nuclear_fields=_selected_nuclear_fields,_checked_source_configuration=True,
                _checked_generation_domain=True,**options),
            lambda:_prediction(jnp.asarray(jnp.nan),False,Status.INVALID_INPUT))
        return result._replace(gradient_status=jnp.where(
            (result.value_status<=Status.PHYSICAL_ZERO)&domain.touches_proposal_edge,
            Status.UNDEFINED_DERIVATIVE,result.gradient_status))
    if getattr(child,'flags',{}).get('native_missing_target_reset',False):
        # Off-asset native generation overwrites both fields before returning
        # false. NewQEL ignores that bool, so no previous state survives.
        _prior_momentum=jnp.zeros(3,dtype=jnp.float64)
        _prior_removal=jnp.asarray(0.)
        _fixed_prior_collinear=True
    if _prior_momentum is not None:
        # Failed SF1d generation retains the model's preceding p,w. A new
        # vertex still supplies the current Pauli and Valencia quantities.
        # Only this explicit state is checked here; its accepted-draw sibling
        # still owns the full positive-support certificate below.
        if options.pop('_state_slice',None) is not None:
            raise ValueError('A supplied prior state is not a generated-rule slice')
        momentum=jnp.asarray(_prior_momentum)
        if momentum.shape!=(3,) or _prior_removal is None:
            raise ValueError('Prior nuclear state requires momentum[3] and removal')
        initial=state(child,jnp.asarray(0.),_prior_removal,jnp.asarray(0.),radius,medium,spec,
            table=table,pauli_table=pauli_table,pauli_local=config.pauli_local)
        initial=initial._replace(momentum=jnp.zeros_like(momentum) if zero_momentum else momentum)
        result=invariants.integral(parameters,initial,spec,energy,order=rule.angular,
            fixed_collinear=True if zero_momentum else _fixed_prior_collinear,**options)
        valid=jnp.isfinite(radius)&(radius>=0)&jnp.all(jnp.isfinite(momentum))&jnp.isfinite(_prior_removal)
        return result._replace(values=jnp.where(valid,result.values,jnp.nan),
            value_status=jnp.where(valid,result.value_status,Status.INVALID_INPUT),
            gradient_status=jnp.where(~valid,Status.INVALID_INPUT,
                jnp.where(result.gradient_status==Status.OK,Status.UNQUALIFIED,result.gradient_status)))
    name=child.selection.algorithm.name
    local_constant=(name=='genie::LocalFGM' and not child.flags['momentum_dependent'] and
                    (not child.flags['use_mb'] or child.flags['force_positive']))
    local_ground=(name=='genie::LocalFGM' and spec.binding_mode=='UseGroundStateRemnant')
    local_valencia=(name=='genie::LocalFGM' and spec.binding_mode=='ValenciaStyleQValue')
    independent_removal=(name in ('genie::FGMBodekRitchie','genie::EffectiveSF') or
        local_constant or local_ground or local_valencia or
        (name in ('genie::SpectralFunc','genie::SpectralFunc1d') and spec.binding_mode!='UseNuclearModel'))
    if independent_removal and not zero_momentum and not _checked_binding_domain:
        initial=state(child,jnp.asarray(0.),jnp.asarray(0.),jnp.asarray(0.),radius,medium,spec,
            table=table,pauli_table=pauli_table,pauli_local=config.pauli_local)
        if local_valencia:
            domain=binding_domain.local_valencia_fixed_binding_domain(child,radius,
                medium.nucleus_mass,medium.isobar_mass,mi,hbarc=medium.local_hbarc)
        elif local_ground:
            support=binding_domain.local_generated_fixed_momentum_support(child,radius,mi,
                hbarc=medium.local_hbarc)
            domain=binding_domain.independent_binding(support,initial,spec,mi)
        elif local_constant:
            support=binding_domain.local_constant_fixed_support(child,radius,hbarc=medium.local_hbarc)
            domain=binding_domain.independent_binding(support,
                initial._replace(removal=child.parameters.removal),spec,mi)
        else:
            domain=binding_domain.generated(child,initial,spec,mi,radius=radius,table=table,assets=assets)
        # Gaussian nodes alone cannot prove validity between their abscissae.
        # A positive-mass spacelike tail invalidates the original expectation;
        # it must never be dropped and the remaining weights renormalized.
        result=jax.lax.cond(domain.valid&~domain.has_invalid_support,
            lambda:fixed_radius(parameters,child,medium,spec,energy,radius,config=config,rule=rule,
                table=table,pauli_table=pauli_table,assets=assets,zero_momentum=False,
                _checked_spectral1d_domain=_checked_spectral1d_domain,_checked_binding_domain=True,
                _selected_nuclear_fields=_selected_nuclear_fields,**options),
            lambda:_prediction(jnp.asarray(jnp.nan),local_valencia&~domain.valid,
                Status.UNSUPPORTED))
        return result._replace(gradient_status=jnp.where(
            (result.value_status<=Status.PHYSICAL_ZERO)&domain.touches_lightcone,
            Status.UNDEFINED_DERIVATIVE,result.gradient_status))
    if (child.selection.algorithm.name=='genie::SpectralFunc1d' and not zero_momentum and
            spec.binding_mode=='UseNuclearModel' and not _checked_spectral1d_domain):
        if assets is None:
            raise ValueError('SpectralFunc1d requires verified prepared assets')
        domain=sf1d_sampler.remnant_binding_domain(assets,child.parameters,child.spec,medium.nucleus_mass,mi)
        def supported():
            return fixed_radius(parameters,child,medium,spec,energy,radius,config=config,rule=rule,
                table=table,pauli_table=pauli_table,assets=assets,zero_momentum=False,
                _checked_spectral1d_domain=True,_selected_nuclear_fields=_selected_nuclear_fields,**options)
        result=jax.lax.cond(domain.valid&domain.certified&~domain.has_spacelike_support,supported,
            lambda:_prediction(jnp.asarray(jnp.nan),domain.valid&~domain.has_spacelike_support,
                               Status.UNSUPPORTED))
        return result._replace(gradient_status=jnp.where(
            (result.value_status<=Status.PHYSICAL_ZERO)&domain.touches_lightcone,
            Status.UNDEFINED_DERIVATIVE,result.gradient_status))
    is_spectral = child.selection.algorithm.name == 'genie::SpectralFunc'
    if is_spectral and assets is None:
        raise ValueError('SpectralFunc requires its verified joint assets')
    if is_spectral and not zero_momentum and spec.binding_mode == 'UseNuclearModel':
        domain = spectral.remnant_binding_support(assets,medium.nucleus_mass,mi)

        def supported():
            states = measure.conditional_rule(child,radius,mass=mi,assets=assets,order=rule.momentum)
            return fold_states(parameters,child,states,medium,spec,energy,radius,
                config=config,rule=rule,table=table,pauli_table=pauli_table,**options)

        # The full positive initial measure is required. Never discard an
        # invalid subset and renormalize the remainder into a prediction.
        result = jax.lax.cond(domain.valid & ~domain.has_spacelike_support, supported,
            lambda: _prediction(jnp.asarray(jnp.nan),False,Status.INVALID_INPUT))
        return result._replace(gradient_status=jnp.where(
            (result.value_status<=Status.PHYSICAL_ZERO)&domain.touches_lightcone,
            Status.UNDEFINED_DERIVATIVE,result.gradient_status))
    if is_spectral and (
            zero_momentum or spec.binding_mode != 'UseNuclearModel'):
        # NewQEL's cutoff overwrites the sampled p; other binding modes ignore
        # sampled removal. Integrating that inactive variable is exact here.
        coordinate = 'removal' if zero_momentum else 'momentum'
        boundaries=None
        if config.momentum_partition=='response' and not zero_momentum and spec.binding_mode!='OnShell':
            initial=state(child,jnp.asarray(0.),jnp.asarray(0.),jnp.asarray(0.),radius,medium,spec,
                table=table,pauli_table=pauli_table,pauli_local=config.pauli_local)
            # Only static removal flags are consumed by the recoil geometry;
            # the spectral source retains its own exact triangular marginal.
            geometry=radial.RadialSpec(nuclear.HistogramSpec.at(1.),momentum_dependent=False)
            mf=options.get('final_mass')
            if mf is None:mf=weak.PROTON_MASS if spec.target.neutron else weak.NEUTRON_MASS
            pauli=initial.pauli_kf if spec.do_pauli else 0.
            law=options.get('azimuth_measure')
            recoils=[pauli] if law is None else [pauli,*law.recoil_boundaries()]
            joins=[]
            for recoil in recoils:
                join=com._positive_sqrt(mf*mf+recoil*recoil-mi*mi)
                boundary=forward_geometry.forward_recoil(initial._replace(pauli_kf=recoil),
                    replace(spec,do_pauli=True),geometry,energy,0.,assets.momentum[-1],
                    initial_mass=mi,final_mass=mf,lepton_mass=options.get('lepton_mass'))
                joins.extend((join,jnp.where(boundary.certified,boundary.root,join)))
            boundaries=jnp.asarray(joins)
        projected = spectral.marginal_rule(assets, coordinate=coordinate, order=rule.momentum,
            boundaries=boundaries)
        zeros = jnp.zeros_like(projected.nodes)
        states = measure.StateRule(zeros if zero_momentum else projected.nodes,
            projected.nodes if zero_momentum else zeros, projected.weights,
            projected.normalization, projected.valid & jnp.isfinite(radius) & (radius>=0))
    else:
        boundaries=None
        partition_boundary=jnp.asarray(False)
        name=child.selection.algorithm.name
        local_response = config.momentum_partition=='response' and local_constant
        clipped_local_response = (name == 'genie::LocalFGM'
                                  and spec.binding_mode in ('UseNuclearModel', 'ValenciaStyleQValue')
                                  and child.flags['momentum_dependent'] and child.flags['force_positive'])
        if (config.momentum_partition=='response' and not zero_momentum and spec.binding_mode!='OnShell' and
                (name in ('genie::FGMBodekRitchie','genie::EffectiveSF') or local_constant or clipped_local_response)):
            if name=='genie::FGMBodekRitchie':
                kf=mapping.fermi_momenta(child,radius,table)[0]
                source=nuclear.br_histogram(child.parameters.momentum,kf,child.spec)
                removal=child.parameters.removal
                histogram_spec=child.spec
            elif name=='genie::EffectiveSF':
                source=effective.histogram(child.parameters,child.spec)
                removal=effective.binding_energy(child.parameters)
                histogram_spec=child.spec.histogram
            else:
                kf=nuclear.local_fermi_momentum(radius,child.target,hbarc=medium.local_hbarc)
                source=nuclear.local_histogram(child.parameters.momentum,kf,child.spec)
                removal=child.parameters.removal
                histogram_spec=child.spec
            cap=jnp.max(jnp.where(source.masses>0,source.edges[1:],0.))
            initial=state(child,jnp.asarray(0.),removal,jnp.asarray(0.),radius,medium,spec,
                table=table,pauli_table=pauli_table,pauli_local=config.pauli_local)
            if clipped_local_response and not local_valencia:
                initial = initial._replace(kf_initial=kf)
            rs = radial.RadialSpec(histogram_spec, momentum_dependent=clipped_local_response,
                                   force_positive=clipped_local_response)
            boundary=forward_geometry.forward_recoil(initial,spec,rs,energy,removal,cap,
                initial_mass=mi,final_mass=options.get('final_mass'),lepton_mass=options.get('lepton_mass'))
            mf=options.get('final_mass')
            if mf is None:mf=weak.PROTON_MASS if spec.target.neutron else weak.NEUTRON_MASS
            pauli=initial.pauli_kf if spec.do_pauli else 0.
            join=com._positive_sqrt(mf*mf+pauli*pauli-mi*mi)
            joins=[join,jnp.where(boundary.certified,boundary.root,join)]
            partition_boundary=boundary.certified&boundary.degenerate
            law=options.get('azimuth_measure')
            if law is not None:
                # CDF entry/exit at a recoil-density corner is the same
                # kinematic join as a Pauli ceiling at that momentum. These
                # are integration splits, never additional state vetoes.
                for recoil in law.recoil_boundaries():
                    corner=forward_geometry.forward_recoil(initial._replace(pauli_kf=recoil),
                        replace(spec,do_pauli=True),rs,energy,removal,cap,
                        initial_mass=mi,final_mass=mf,lepton_mass=options.get('lepton_mass'))
                    corner_join=com._positive_sqrt(mf*mf+recoil*recoil-mi*mi)
                    joins.extend((corner_join,jnp.where(corner.certified,corner.root,corner_join)))
                    partition_boundary |= corner.certified&corner.degenerate
            boundaries=jnp.asarray(joins)
            interior=(boundaries>source.edges[0])&(boundaries<boundary.cap)
            bin_tie=jnp.any(interior[:,None]&(boundaries[:,None]==source.edges[None,:]))
            partition_boundary |= bin_tie
        if local_response and boundaries is not None:
            # This constant-removal route has the same normalized histogram
            # as the shared measure. Response splits do not condition it.
            # A finite empty ROOT histogram instead produces an accepted p=0
            # atom, whose response has no momentum contact to split.
            empty=nuclear.local_empty_histogram(child.parameters.momentum,kf,child.spec)

            def nonempty():
                result=measure.partitioned_histogram_rule(source,boundaries=boundaries,order=rule.momentum)
                valid=result.valid & jnp.isfinite(removal)
                if child.flags['force_positive']:
                    valid &= removal>=0
                return measure.StateRule(result.nodes,jnp.full_like(result.nodes,removal),
                    result.weights,result.normalization,valid)

            size=jax.eval_shape(nonempty).momentum.shape[0]
            states=jax.lax.cond(empty,
                lambda:measure.local_empty_rule(removal,kf,mi,momentum_dependent=False,
                    force_positive=child.flags['force_positive'],size=size),nonempty)
            partition_boundary=jnp.where(empty,False,partition_boundary)
        elif name=='genie::EffectiveSF' and config.effective_quadrature=='positive_components' and child.target.a>1:
            result=measure.effective_positive_component_rule(child.parameters,child.spec,
                boundaries=boundaries,order=rule.momentum)
            removal=effective.binding_energy(child.parameters)
            states=measure.StateRule(result.nodes,jnp.full_like(result.nodes,removal),
                result.weights,result.normalization,result.valid&jnp.isfinite(removal))
        else:
            states = measure.conditional_rule(child, radius, mass=mi, table=table, assets=assets,
                nucleus_mass=medium.nucleus_mass, order=rule.momentum,
                replacement_order=rule.replacement, hbarc=medium.local_hbarc,
                momentum_boundaries=boundaries)
    result = fold_states(parameters, child, states, medium, spec, energy, radius,
        config=config, rule=rule, table=table, pauli_table=pauli_table,
        zero_momentum=zero_momentum, **options)
    if not is_spectral:
        result=result._replace(gradient_status=jnp.where(
            (result.value_status<=Status.PHYSICAL_ZERO)&partition_boundary,
            Status.UNDEFINED_DERIVATIVE,result.gradient_status))
    if child.selection.algorithm.name == 'genie::SpectralFunc1d':
        # Raw calls remain conservative. A selected checked direction that
        # holds cutoff fixed does not cross its joint-law jump. Removal
        # knots also cannot affect a binding that ignores sampled removal.
        relevant=(_selected_nuclear_fields is None or
            ('cutoff' in _selected_nuclear_fields and
             (not zero_momentum or spec.binding_mode=='UseNuclearModel')))
        tied = (sf1d_sampler.cutoff_boundary(assets,child.parameters,child.spec,
                    include_removal=spec.binding_mode=='UseNuclearModel')
                if relevant else jnp.asarray(False))
        result = result._replace(gradient_status=jnp.where(
            (result.value_status<=Status.PHYSICAL_ZERO)&tied,
            Status.UNDEFINED_DERIVATIVE,result.gradient_status))
    return result


def integral(parameters, child, medium, spec, energy, *, controls=Controls(),
             config=NativeConfig(), rule=Rule(), table=None, pauli_table=None,
             assets=None, held_state=None, radial_boundaries=None, _vertex_slice=None,
             _state_slice=None, _selected_nuclear_fields=None,
             _ordinary_binding_invalid=False, _checked_source_configuration=False, **options):
    """Owning NewQEL expectation for a nuclear target, including cutoff policy.

    This is the conditional-success state expectation. The separate SF1d
    finite-estimator interface retains the supplied preceding model state
    after source rejection exhaustion; that history is not inferred here.
    Free nucleons use the separately qualified free-CCQE owning interface.
    Private vertex slices are checkpointable pieces of the SAME normalized
    rule. Every slice is required in their sum; no slice is renormalized.
    """
    if child.selection.algorithm.name=='genie::LocalFGM' and not _checked_source_configuration:
        valid=nuclear.local_sampler_configuration_valid(child.parameters.momentum.src_fraction,
            child.parameters.src_removal_sigma)
        return jax.lax.cond(valid,lambda:integral(parameters,child,medium,spec,energy,
            controls=controls,config=config,rule=rule,table=table,pauli_table=pauli_table,
            assets=assets,held_state=held_state,radial_boundaries=radial_boundaries,
            _vertex_slice=_vertex_slice,_state_slice=_state_slice,
            _selected_nuclear_fields=_selected_nuclear_fields,
            _ordinary_binding_invalid=_ordinary_binding_invalid,_checked_source_configuration=True,**options),
            lambda:_prediction(jnp.asarray(jnp.nan),False,Status.INVALID_INPUT))
    if not config.average_over_nucleons:
        if _vertex_slice is not None or _state_slice is not None:
            raise ValueError('Held-state NewQEL cannot be partitioned into vertex or state slices')
        if held_state is None:
            raise ValueError('AverageOverNucleons=false requires the held native state')
        result = invariants.integral(parameters, held_state, spec, energy, order=rule.angular, **options)
        return result._replace(gradient_status=jnp.where(result.gradient_status == Status.OK,
                                                         Status.UNQUALIFIED, result.gradient_status))
    options=dict(options,_selected_nuclear_fields=_selected_nuclear_fields)
    if _state_slice is not None:
        options = dict(options,_state_slice=_state_slice)
    mi = options.get('initial_mass')
    if mi is None:
        mi = weak.NEUTRON_MASS if spec.target.neutron else weak.PROTON_MASS

    def ordinary_average():
        local_child = child.selection.algorithm.name == 'genie::LocalFGM'
        recoil_count=spec.target.z if spec.target.neutron else spec.target.a-spec.target.z
        radius_dependent = local_child or (config.pauli_local and spec.do_pauli and
            spec.binding_mode != 'OnShell' and recoil_count>0)
        if not radius_dependent:
            # The source still draws a vertex, but every normalized vertex
            # has the same response. Its exact integral is one copy.
            if _vertex_slice is not None and _vertex_slice[0] != 0:
                return _prediction(jnp.asarray(0.),True,Status.OK)
            result = fixed_radius(parameters,child,medium,spec,energy,0.,config=config,
                rule=rule,table=table,pauli_table=pauli_table,assets=assets,**options)
            valid = jnp.isfinite(controls.vertex_r0) & (controls.vertex_r0 > 0)
            if config.vertex_method == 'density':
                valid &= vertex.realistic_envelope(controls.vertex_r0,child.target).valid
            return result._replace(values=jnp.where(valid,result.values,jnp.nan),
                value_status=jnp.where(valid,result.value_status,Status.INVALID_INPUT),
                gradient_status=jnp.where(valid,result.gradient_status,Status.INVALID_INPUT))
        if config.vertex_quadrature == 'pauli_cdf':
            if local_child or _vertex_slice is not None or radial_boundaries is not None:
                raise ValueError('Pauli-CDF requires a radius-independent nuclear state and no vertex slices')
            final_target = nuclear.Target(spec.target.a,spec.target.z,not spec.target.neutron)
            law = vertex_cdf.PauliMeasure(controls.vertex_r0,final_target,
                hbarc=medium.pauli_hbarc,method=config.vertex_method,order=rule.radius)
            valid=(jnp.isfinite(controls.vertex_r0)&(controls.vertex_r0>0)&
                jnp.isfinite(medium.pauli_hbarc)&(medium.pauli_hbarc>0))
            if config.vertex_method=='density':
                valid &= vertex.realistic_envelope(controls.vertex_r0,child.target).valid
            result = jax.lax.cond(valid,
                lambda:fixed_radius(parameters,child,medium,replace(spec,do_pauli=False),energy,0.,
                    config=config,rule=rule,table=table,pauli_table=pauli_table,assets=assets,
                    azimuth_measure=law,azimuth_order=rule.azimuth,**options),
                lambda:_prediction(jnp.asarray(jnp.nan),False,Status.INVALID_INPUT))
            if config.vertex_method == 'density':
                boundary = vertex.realistic_envelope(controls.vertex_r0,child.target).derivative_boundary
                result = result._replace(gradient_status=jnp.where(
                    (result.value_status<=Status.PHYSICAL_ZERO)&boundary,
                    Status.UNDEFINED_DERIVATIVE,result.gradient_status))
            return result
        boundaries = radial_boundaries
        if child.selection.algorithm.name == 'genie::LocalFGM':
            if config.vertex_quadrature != 'legendre':
                raise ValueError('LocalFGM requires its explicit moving radial shell rule')
            spec_r = radial.RadialSpec(child.spec, method=config.vertex_method,
                momentum_dependent=child.flags['momentum_dependent'],
                force_positive=child.flags['force_positive'])
            rp = radial.RadialParameters(controls.vertex_r0, child.parameters.removal)
            shells = radial.radial_partition(child.parameters.momentum, rp, child.target, mi, spec_r,
                hbarc=medium.local_hbarc, split_removal_zero=child.flags['use_mb'])
            boundaries = shells if boundaries is None else jnp.concatenate((shells, boundaries))
        if config.vertex_quadrature == 'gaussian':
            if boundaries is not None:
                raise ValueError('Gaussian vertex profile cannot discard declared radial boundaries')
            vertices = measure.gaussian_vertex_rule(controls.vertex_r0,child.target,
                method=config.vertex_method,order=rule.radius,moment_order=max(128,2*rule.radius))
        else:
            vertices = measure.vertex_rule(controls.vertex_r0, child.target, method=config.vertex_method,
                                          order=rule.radius, boundaries=boundaries)
        weights,radii = vertices.weights,vertices.radius
        if _vertex_slice is not None:
            start,stop = _vertex_slice
            if not (type(start) is int and type(stop) is int and 0<=start<stop<=len(weights)):
                raise ValueError('Invalid private vertex rule slice')
            weights,radii = weights[start:stop],radii[start:stop]
        return _average(weights, radii,
            lambda radius: fixed_radius(parameters, child, medium, spec, energy, radius,
                config=config, rule=rule, table=table, pauli_table=pauli_table, assets=assets, **options),
            valid=vertices.valid, boundary=vertices.derivative_boundary)

    def supported_nuclear_average():
        if _ordinary_binding_invalid:
            # The compiler can prove this from immutable SF2D assets and
            # fixed masses. Avoid tracing an enormous unused joint rule on
            # an ordinary branch whose full positive support is invalid.
            # The above-cutoff removal marginal remains a separate branch.
            return _prediction(jnp.asarray(jnp.nan),False,Status.INVALID_INPUT)
        local_child=child.selection.algorithm.name=='genie::LocalFGM'
        deterministic=(local_child and (not child.flags['use_mb'] or child.flags['force_positive']))
        constant=deterministic and not child.flags['momentum_dependent']
        correlated=deterministic and child.flags['momentum_dependent'] and spec.binding_mode=='UseNuclearModel'
        replacement=(local_child and child.flags['use_mb'] and not child.flags['force_positive']
                     and spec.binding_mode=='UseNuclearModel')
        ground=local_child and spec.binding_mode=='UseGroundStateRemnant'
        valencia=local_child and spec.binding_mode=='ValenciaStyleQValue'
        if ground or valencia or constant or correlated or replacement:
            end=controls.vertex_r0*child.target.a**(1/3)*(3 if config.vertex_method=='density' else 1)
            if valencia:
                domain=binding_domain.local_valencia_binding_domain(child,end,
                    medium.nucleus_mass,medium.isobar_mass,mi,hbarc=medium.local_hbarc)
            elif ground:
                support=binding_domain.local_generated_momentum_support(child,end,mi,hbarc=medium.local_hbarc)
                initial=state(child,jnp.asarray(0.),jnp.asarray(0.),jnp.asarray(0.),0.,medium,spec,
                    table=table,pauli_table=pauli_table,pauli_local=config.pauli_local)
                domain=binding_domain.independent_binding(support,initial,spec,mi)
            elif replacement:
                domain=binding_domain.local_mb_remnant_domain(child,end,medium.nucleus_mass,mi,
                    hbarc=medium.local_hbarc)
            elif constant:
                support=binding_domain.local_constant_momentum_support(child,end,hbarc=medium.local_hbarc)
                initial=state(child,jnp.asarray(0.),child.parameters.removal,jnp.asarray(0.),0.,medium,spec,
                    table=table,pauli_table=pauli_table,pauli_local=config.pauli_local)
                domain=binding_domain.independent_binding(support,initial,spec,mi)
            else:
                domain=binding_domain.local_correlated_remnant_domain(child,end,medium.nucleus_mass,mi,
                    hbarc=medium.local_hbarc)

            def unavailable():
                # A failed certificate can mean an unresolved native law;
                # only a proved positive invalid interval is native-invalid.
                return jax.lax.cond(domain.valid,
                    lambda:_prediction(jnp.asarray(jnp.nan),False,Status.INVALID_INPUT),
                    lambda:_prediction(jnp.asarray(jnp.nan),True,Status.UNSUPPORTED))

            result=jax.lax.cond(domain.valid & ~domain.has_invalid_support,ordinary_average,unavailable)
            return result._replace(gradient_status=jnp.where(
                (result.value_status<=Status.PHYSICAL_ZERO)&domain.touches_lightcone,
                Status.UNDEFINED_DERIVATIVE,result.gradient_status))
        return ordinary_average()

    def nuclear_average():
        if (child.selection.algorithm.name!='genie::LocalFGM' or not child.flags['use_mb'] or
                child.flags['force_positive']):
            return supported_nuclear_average()
        end=controls.vertex_r0*child.target.a**(1/3)*(3 if config.vertex_method=='density' else 1)
        domain=binding_domain.local_mb_proposal_domain(child,medium.nucleus_mass,mi,
            radius_end=end,hbarc=medium.local_hbarc)
        result=jax.lax.cond(domain.valid&~domain.has_nonreal_support,supported_nuclear_average,
            lambda:_prediction(jnp.asarray(jnp.nan),False,Status.INVALID_INPUT))
        return result._replace(gradient_status=jnp.where(
            (result.value_status<=Status.PHYSICAL_ZERO)&domain.touches_proposal_edge,
            Status.UNDEFINED_DERIVATIVE,result.gradient_status))

    def above_cutoff():
        if _vertex_slice is not None and _vertex_slice[0] != 0:
            return _prediction(jnp.asarray(0.),True,Status.OK)
        return fixed_radius(parameters, child, medium, spec, energy, 0.,
            config=config, rule=rule, table=table, pauli_table=pauli_table,
            assets=assets, zero_momentum=True, **options)
    result = jax.lax.cond(energy > controls.influence_cutoff,above_cutoff,nuclear_average)
    valid = jnp.isfinite(controls.influence_cutoff) & jnp.isfinite(energy) & (energy > 0)
    return result._replace(values=jnp.where(valid, result.values, jnp.nan),
        value_status=jnp.where(valid, result.value_status, Status.INVALID_INPUT),
        gradient_status=jnp.where(~valid, Status.INVALID_INPUT,
            jnp.where(energy == controls.influence_cutoff, Status.UNDEFINED_DERIVATIVE,
                      result.gradient_status)))


def checked_integral(parameters, child, medium, spec, energy, *, coarse=Rule(),
                     fine=Rule(12,16,16,48,16), rtol=1e-4, atol=0., **options):
    """Paired-rule value check; XML derivatives require separate refinement."""
    low = integral(parameters, child, medium, spec, energy, rule=coarse, **options)
    high = integral(parameters, child, medium, spec, energy, rule=fine, **options)
    error = jnp.abs(high.values-low.values)
    valid = jnp.isfinite(rtol) & (rtol > 0) & jnp.isfinite(atol) & (atol >= 0)
    accepted = (error <= atol+rtol*jnp.abs(high.values)) & (low.value_status <= Status.PHYSICAL_ZERO)
    okay = high.value_status <= Status.PHYSICAL_ZERO
    status = jnp.where(~valid, Status.INVALID_INPUT,
        jnp.where(okay & ~accepted, Status.NONCONVERGED, high.value_status))
    return Prediction(jnp.where(valid, high.values, jnp.nan), status,
        jnp.where(status > Status.PHYSICAL_ZERO, status, high.gradient_status), error)
