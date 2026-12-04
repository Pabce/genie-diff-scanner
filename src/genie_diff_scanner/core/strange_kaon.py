"""Checked stationary single-kaon density and ordinary-density projections."""
from dataclasses import dataclass, replace
import math

import jax
import jax.numpy as jnp

from .checked_composition import CheckedCompiledSum, compile_checked_sum
from .compiled import CompiledModel, Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction, Status, Target
from ..models import strange_kaon as density
from ..models import strange_kaon_integrals as nn_total
from ..models import strange_kaon_projection as outgoing
from ..models import strange_kaon_reaction_integrals as reaction_total
from ..models.strange_kaon_channel_sum import REACTIONS

ALGORITHM = 'genie::AlamSimoAtharVacasSKPXSec2014'
INTEGRATOR = 'genie::AlamSimoAtharVacasSKXSec/Default'
POINT = 'd4Sigma_dTl_dTk_dcostheta_dphi'
OUTGOING = 'd2Sigma_dTl_dcostheta'
TOTAL = 'reaction_total'
SUM = 'reaction_sum_total'
CARBON = Target(1000060120, 12, 6)
LEPTON_MASS = .1056583745
HIT_SPECIES = {'NN': 2112, 'NP': 2112, 'PP': 2212}
CONSTANTS = density.Constants(
    gf=1.16639e-5, neutron_mass=.939565413, proton_mass=.938272081,
    kaon_charged_mass=.4936, kaon_neutral_mass=.49767,
    sigma_minus_mass=1.19744, sigma_zero_mass=1.19255, lambda_mass=1.11568,
    eta_mass=.54745, pion_neutral_mass=.1349766, pion_charged_mass=.13957018,
    form_factor_mass_nn=1., form_factor_mass_np_pp=1.1,
)


@dataclass(frozen=True)
class StrangeKaonNumerics(Numerics):
    """Explicit outgoing and reaction orders, both on the accepted maps."""

    order: int = 16
    fine_order: int = 32
    outgoing_coarse: tuple[int, int] = (64, 32)
    outgoing_fine: tuple[int, int] = (128, 48)
    relative_tolerance: float = 2e-7
    absolute_tolerance: float = 1e-28
    derivative_tolerance: float = 3e-6

    def __post_init__(self):
        super().__post_init__()
        if type(self.fine_order) is not int or self.fine_order <= self.order:
            raise ValueError('Fine reaction order must exceed the coarse order')
        for rule in (self.outgoing_coarse, self.outgoing_fine):
            if type(rule) is not tuple or len(rule) != 2 or any(type(n) is not int or n < 2 for n in rule):
                raise ValueError('Each outgoing rule needs integer kaon and azimuth orders >= 2')
        if any(b <= a for a, b in zip(self.outgoing_coarse, self.outgoing_fine)):
            raise ValueError('Fine outgoing orders must exceed the coarse orders')
        if not math.isfinite(self.derivative_tolerance) or self.derivative_tolerance <= 0:
            raise ValueError('Positive finite derivative tolerance required')


@dataclass(frozen=True)
class CompiledStrangeKaon(CompiledModel):
    requires_checked_composition = True
    prediction_kernel: object = None
    coarse_prediction_kernel: object = None
    parameter_registry: tuple = ()

    def raw_prediction(self, parameters, points):
        p, x = self._validate(parameters, points)
        return self.prediction_kernel(p, x)

    def _prediction(self, parameters, points):
        fine = self.prediction_kernel(parameters, points)
        status, raw_gradient, error = fine.value_status, fine.gradient_status, fine.errors
        eligible = True
        if self.observable == TOTAL:
            reviewed_rule = (self.numerics.order, self.numerics.fine_order) == (16, 32)
            eligible = reviewed_rule & (points[:, 0] == 2.)[None, :]
        gradient = jnp.where((raw_gradient == Status.UNQUALIFIED) & eligible, status, raw_gradient)
        if self.coarse_prediction_kernel is not None:
            coarse = self.coarse_prediction_kernel(parameters, points)
            fine_valid = status <= Status.PHYSICAL_ZERO
            valid = fine_valid & (coarse.value_status <= Status.PHYSICAL_ZERO)
            error = jnp.where(valid, jnp.abs(fine.values-coarse.values), jnp.nan)
            allowed = self.numerics.relative_tolerance * jnp.maximum(jnp.abs(fine.values),
                                                                    self.numerics.absolute_tolerance)
            converged = jnp.isfinite(error) & (error <= allowed)
            status = jnp.where(fine_valid & ~valid, coarse.value_status, status)
            status = jnp.where(valid & ~converged, Status.NONCONVERGED, status)
            gradient = jnp.where((gradient <= Status.PHYSICAL_ZERO) &
                                 (coarse.gradient_status == Status.UNDEFINED_DERIVATIVE),
                                 Status.UNDEFINED_DERIVATIVE, gradient)
        return Prediction(fine.values, status, jnp.where(status <= Status.PHYSICAL_ZERO, gradient, status), error)

    def _operators(self, parameters, points):
        fine, vector, coarse = self._selected(parameters, points)
        scale = jnp.maximum(jnp.abs(vector), .1)
        budget = None if coarse is None else self.numerics.derivative_tolerance * jnp.maximum(
            jnp.abs(fine(vector)), self.numerics.absolute_tolerance)
        return fine, coarse, vector, scale, budget

    def _refined(self, fine, coarse, budget):
        if coarse is not None and not bool(jnp.all(jnp.isfinite(coarse) & (jnp.abs(fine-coarse) <= budget))):
            raise ValueError('Parameter/value-scaled derivative refinement did not converge')
        return self._checked_derivative(fine, None)

    def jacobian(self, parameters, points):
        fine, coarse, vector, scale, budget = self._operators(parameters, points)
        actual = jax.jacfwd(fine)(vector)
        if coarse is None:
            return self._refined(actual, None, None)
        return self._refined(actual, jax.jacfwd(coarse)(vector), budget[:, None]/scale)

    def jvp(self, parameters, points, direction):
        fine, coarse, vector, scale, budget = self._operators(parameters, points)
        direction = jnp.asarray(direction, dtype=jnp.float64)
        if direction.shape != vector.shape or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        value, tangent = jax.jvp(fine, (vector,), (direction,))
        if coarse is None:
            return value, self._refined(tangent, None, None)
        previous = jax.jvp(coarse, (vector,), (direction,))[1]
        return value, self._refined(tangent, previous, budget*jnp.sum(jnp.abs(direction)/scale))

    def vjp(self, parameters, points, cotangent):
        fine, coarse, vector, scale, budget = self._operators(parameters, points)
        value = fine(vector)
        cotangent = jnp.asarray(cotangent, dtype=jnp.float64)
        if cotangent.shape != value.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        # The six-coordinate forward linearization avoids transposing the
        # enormous literal matrix scan. Contraction is the same pullback.
        result = cotangent @ jax.jacfwd(fine)(vector)
        if coarse is None:
            return value, self._refined(result, None, None)
        previous = cotangent @ jax.jacfwd(coarse)(vector)
        return value, self._refined(result, previous, jnp.dot(jnp.abs(cotangent), budget)/scale)


@dataclass(frozen=True)
class CompiledStrangeKaonSum(CheckedCompiledSum):
    """Source-complete, component-first NN/NP/PP sum with shared XML leaves."""

    @property
    def interaction(self):
        return self.operator.interaction

    @property
    def observable(self):
        return self.operator.observable

    def raw_prediction(self, parameters, points):
        x, children = self._children(parameters, points)
        rows = [model.raw_prediction(p, x) for model, p in children]
        return Prediction(*(jnp.concatenate([row[i] for row in rows], axis=0)
                            for i in range(len(Prediction._fields))))


def _reaction(spec, interaction, observable, numerics, selected):
    reaction = interaction.native_channel
    if reaction not in HIT_SPECIES or interaction.hit_pdg != HIT_SPECIES[reaction]:
        raise ValueError('Select NN/NP/PP and its matching initial nucleon')
    c = CONSTANTS
    options = dict(reaction=reaction, target=interaction.target, probe_pdg=interaction.probe_pdg,
                   hit_mass=c.proton_mass if reaction == 'PP' else c.neutron_mass,
                   lepton_mass=LEPTON_MASS, constants=c)

    def batch(orders):
        if observable == POINT:
            def row(p, x):
                return density.prediction(p, *x, assume_free_nucleon=spec['selectors']['assume_free_nucleon'],
                                          **options)
        elif observable == OUTGOING:
            def row(p, x):
                return outgoing.prediction(p, *x, kaon_order=orders[0], phi_order=orders[1], **options)
        else:
            model = nn_total if reaction == 'NN' else reaction_total

            def row(p, x):
                return model.prediction(p, x[0], momentum_order=orders, angular_order=orders,
                                        kaon_order=2*orders, **options)

        @jax.jit
        def predict(p, x):
            result = jax.lax.map(lambda point: row(p, point), x)
            return Prediction(*(leaf.T for leaf in result))

        return predict

    if observable == POINT:
        fine, coarse = batch(None), None
        axes, units = ('Tl_GeV', 'Tk_GeV', 'costheta', 'phi_kq_rad'), 'GeV^-4'
        measure_axes = ('Tl', 'Tk', 'costheta', 'phi_kq')
    elif observable == OUTGOING:
        fine, coarse = batch(numerics.outgoing_fine), batch(numerics.outgoing_coarse)
        axes, units = ('Tl_GeV', 'costheta'), 'GeV^-3'
        measure_axes = ('Tl', 'costheta')
    else:
        fine, coarse = batch(numerics.fine_order), batch(numerics.order)
        axes, units, measure_axes = (), 'GeV^-2', ()
    measure = Measure(measure_axes, units, 'per_nucleus',
                      kind='total' if observable == TOTAL else 'density',
                      support_description='Stationary single-kaon ordinary-density support')
    registry = tuple(Parameter(ALGORITHM+'/Default', 'resolved XML', key, activity='active')
                     for key in density.KEYS)
    return CompiledStrangeKaon(
        ALGORITHM, 'Default', spec['reference_profile'], interaction, observable,
        ('energy_GeV',)+axes, measure, density.KEYS, selected,
        jax.jit(lambda p, x: fine(p, x).values[0]),
        jax.jit(lambda p, x: coarse(p, x).values[0]) if coarse else None,
        numerics, fine, coarse, registry,
    )


def compile_strange_kaon(spec, *, interaction, observable, numerics=None, free_parameters=None):
    """Compile a bounded stationary C12 positive-muon-neutrino profile."""
    if not jax.config.x64_enabled:
        raise ValueError('Single kaon requires JAX x64')
    expected = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters',
                'selectors', 'assets', 'constants', 'lepton_mass_GeV'}
    if set(spec) != expected or type(spec['schema_version']) is not int or spec['schema_version'] != 1:
        raise ValueError('Exact version-1 single-kaon manifest required')
    if (spec['algorithm'], spec['configuration']) != (ALGORITHM, 'Default'):
        raise NotImplementedError('Only the named stationary single-kaon profile is supported')
    if not isinstance(spec['reference_profile'], str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit reference profile required')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    if (interaction.target != CARBON or interaction.probe_pdg != 14 or
            interaction.current != Current.CC or interaction.process != 'SingleKaon'):
        raise NotImplementedError('Only stationary C12 positive-muon-neutrino CC SingleKaon is supported')
    if observable not in (POINT, OUTGOING, TOTAL, SUM):
        raise NotImplementedError('Only ordinary density, outgoing density and deterministic reaction projections are supported')
    if spec['assets'] or dict(spec['constants']) != CONSTANTS._asdict() or spec['lepton_mass_GeV'] != LEPTON_MASS:
        raise NotImplementedError('The pinned literal matrix and constants require no external assets')
    selectors = spec['selectors']
    if (set(selectors) != {'XSec-Integrator', 'assume_free_nucleon'} or
            selectors['XSec-Integrator'] != INTEGRATOR or type(selectors['assume_free_nucleon']) is not bool):
        raise ValueError('Explicit native integrator and discrete assume-free setting required')
    keys = density.KEYS
    if set(spec['parameters']) != set(keys) or any(type(v) not in (int, float) or not math.isfinite(v)
                                                  for v in spec['parameters'].values()):
        raise ValueError('Exactly six finite owning XML defaults required')
    selected = keys if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= set(keys):
        raise ValueError('Select unique active owning XML coordinates')
    numerics = StrangeKaonNumerics() if numerics is None else numerics
    if not isinstance(numerics, StrangeKaonNumerics):
        raise TypeError('Typed StrangeKaonNumerics required')
    if observable != SUM:
        return _reaction(spec, interaction, observable, numerics, selected)
    if interaction.hit_pdg is not None or interaction.native_channel is not None:
        raise ValueError('The source-complete sum requires no hit or reaction selector')
    components = {key: _reaction(spec, replace(interaction, hit_pdg=HIT_SPECIES[key], native_channel=key),
                                 TOTAL, numerics, selected) for key in REACTIONS}
    bindings = {reaction: {key: key for key in keys} for reaction in REACTIONS}
    checked = compile_checked_sum(components, required_components=REACTIONS, parameter_bindings=bindings,
                                  free_parameters=selected)
    operator = replace(checked.operator, interaction=interaction, observable=SUM)
    return CompiledStrangeKaonSum(checked.labels, checked.components, checked.bindings, operator)
