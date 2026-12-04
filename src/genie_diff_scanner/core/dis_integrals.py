"""Checked ordinary DIS integrals with explicitly bounded qualification."""
from dataclasses import dataclass, replace
import hashlib
import json
import math

import jax
import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Current, Interaction, Measure, Prediction, Status, Target
from .dis import (
    CONFIGURATIONS, CompiledDIS, _asset, _bindings, _numeric_block, _profile,
)
from ..models import charm_dis, dis_general, dis_integrals, dis_native_total_integrals
from ..models import dis_structure, inelastic_phase_space as phase

BIN = 'dis_xy_bin'
TOTAL = 'dis_fresh_density_total'
OBSERVABLES = (BIN, TOTAL)
BIN_POINT = (20., .85, 1.15, .03, .2)
TOTAL_POINT = (10.,)
CARBON = Target(1000060120, 12, 6)
VALUE_GATE = 3e-7
DERIVATIVE_GATE = 5e-5
SCALE_FLOOR = 1e-22
BIN_RULES = ((4, 4, 3), (6, 6, 3))
TOTAL_RULES = ((16, 8, 12), (24, 12, 24))
MANIFEST_KEYS = {
    'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters',
    'consumers', 'base_pdfs', 'aliases', 'selectors', 'assets', 'constants', 'phase_space',
    'structure_constants', 'stationary_kinematics', 'bin_bounds',
}
# The digest includes selectors, masses, floors, consumer identities, optional
# bounds, and nominal XML values. Only the asset location is caller-specific.
QUALIFIED = {
    '6ad00acf8ebae3c9e960be1ccd24222bc90b0c50e148f6f791c5f07735876637': (BIN, Current.CC, 14),
    '20329c602310c568ed43637a4456d033c864d9dd3fea360b3635c577d88fc11e': (BIN, Current.CC, 14),
    'e2c01f130daee016cc82cb3afa56c543bced216cdead183115c064861f577c10': (TOTAL, Current.CC, 14),
    '4e5032f9b17bb224ca7d6d5e58442d05e73fb72211c37a39e9cbb25f72e968ac': (TOTAL, Current.NC, 14),
    '8da4bc6ecc8aabfa66ee7d714cb3314dc064715e075f614a576600405961f83f': (TOTAL, Current.EM, 11),
}


@dataclass(frozen=True)
class DISIntegralNumerics:
    coarse: tuple[int, int, int]
    fine: tuple[int, int, int]
    relative_tolerance: float = VALUE_GATE
    derivative_tolerance: float = DERIVATIVE_GATE

    def __post_init__(self):
        for rule in (self.coarse, self.fine):
            if (not isinstance(rule, tuple) or len(rule) != 3 or
                    any(type(count) is not int for count in rule) or
                    min(rule[:2]) < 2 or rule[2] < 1):
                raise ValueError('DIS rules require (Q2 order, x order, log panels)')
        if self.coarse == self.fine or any(f < c for f, c in zip(self.fine, self.coarse)):
            raise ValueError('The DIS fine rule must refine at least one quadrature dimension')
        if (not math.isfinite(self.relative_tolerance) or not 0 < self.relative_tolerance <= VALUE_GATE
                or not math.isfinite(self.derivative_tolerance)
                or not 0 < self.derivative_tolerance <= DERIVATIVE_GATE):
            raise ValueError('DIS gates must be positive and at most the retained refinement tolerances')


def _manifest_digest(spec):
    asset = {key: value for key, value in spec['assets']['grv98_lo'].items() if key != 'path'}
    payload = {**spec, 'assets': {'grv98_lo': asset}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=dict).encode()).hexdigest()


@dataclass(frozen=True)
class CompiledDISIntegral(CompiledDIS):
    coarse_prediction_kernel: object = None
    derivative_tolerance: float = DERIVATIVE_GATE

    def raw_prediction(self, parameters, points):
        """Fine rule with its original domain and raw gradient status."""
        p, x = self._validate(parameters, points)
        return self.prediction_kernel(p, x)

    def _prediction(self, parameters, points):
        fine = self.prediction_kernel(parameters, points)
        coarse = self.coarse_prediction_kernel(parameters, points)
        both_finite = jnp.isfinite(fine.values) & jnp.isfinite(coarse.values)
        error = jnp.where(both_finite, jnp.abs(fine.values - coarse.values), jnp.nan)
        budget = self.numerics.relative_tolerance*jnp.maximum(jnp.abs(fine.values), SCALE_FLOOR)
        usable = fine.value_status <= Status.PHYSICAL_ZERO
        status = jnp.where(usable & (~both_finite | (error > budget)),
                           Status.NONCONVERGED, fine.value_status)
        return Prediction(fine.values, status, status, error)

    def _operators(self, parameters, points):
        fine, vector, coarse = self._selected(parameters, points)
        scale = jnp.maximum(jnp.abs(vector), .1)
        return fine, coarse, vector, scale

    def _budget(self, value):
        return self.derivative_tolerance*jnp.maximum(jnp.abs(value), SCALE_FLOOR)

    @staticmethod
    def _check_operator(fine, coarse, budget):
        if not bool(jnp.all(jnp.isfinite(fine) & jnp.isfinite(coarse))):
            raise ValueError('Nonfinite derivative in requested DIS integral domain')
        if not bool(jnp.all(jnp.abs(fine-coarse) <= budget)):
            raise ValueError('Parameter/value-scaled DIS derivative refinement did not converge')
        return fine

    def jacobian(self, parameters, points):
        fine, coarse, vector, scale = self._operators(parameters, points)
        if vector.size == 0:
            return jnp.zeros((len(points), 0), dtype=jnp.float64)

        def with_value(fn):
            def value_and_aux(selected):
                value = fn(selected)
                return value, value
            return value_and_aux

        jac, value = jax.jacrev(with_value(fine), has_aux=True)(vector)
        previous = jax.jacrev(coarse)(vector)
        return self._check_operator(jac, previous, self._budget(value)[:, None]/scale[None, :])

    def jvp(self, parameters, points, direction):
        fine, coarse, vector, scale = self._operators(parameters, points)
        direction = jnp.asarray(direction, dtype=jnp.float64)
        if direction.shape != vector.shape or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        value, tangent = jax.jvp(fine, (vector,), (direction,))
        previous = jax.jvp(coarse, (vector,), (direction,))[1]
        return value, self._check_operator(tangent, previous,
                                           self._budget(value)*jnp.sum(jnp.abs(direction)/scale))

    def vjp(self, parameters, points, cotangent):
        fine, coarse, vector, scale = self._operators(parameters, points)
        value, pullback = jax.vjp(fine, vector)
        cotangent = jnp.asarray(cotangent, dtype=jnp.float64)
        if cotangent.shape != value.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        previous = jax.vjp(coarse, vector)[1](cotangent)[0]
        return value, self._check_operator(pullback(cotangent)[0], previous,
                                           jnp.dot(jnp.abs(cotangent), self._budget(value))/scale)


def _bin_bounds(spec, fresh):
    bounds = spec['bin_bounds']
    if not set(bounds) <= {'y', 'w_GeV'} or (fresh and bounds):
        raise ValueError('Only finite bins accept additional fixed y and W bounds')
    for key, limits in bounds.items():
        if (not isinstance(limits, (tuple, list)) or len(limits) != 2
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in limits)
                or not 0 <= limits[0] <= limits[1] or (key == 'y' and limits[1] > 1)):
            raise ValueError('Finite, ordered y and W bounds required')
    return {f'{key.split("_")[0]}_bounds': tuple(limits) for key, limits in bounds.items()}


def _parameter_domain(tree, qpm, current, opts):
    # These scalar domain predicates mirror the density guards and are needed
    # even when geometry proves the integral is empty and no density is called.
    valid = tree['charm']['Charm-Mass'] > 0
    if opts['pdf_model'] == 'BYPDF':
        valid &= tree['pdf']['PDF-Q2min'] > 0
    if qpm:
        sf = tree['structure']
        valid &= ((sf['Charm-Mass'] > 0) & (sf['PDF-Q2min'] > 0)
                  & (sf['LowQ2CutoffF1F2'] >= 0))
        if opts['charm_pdf_model'] == 'BYPDF':
            valid &= tree['charm_pdf']['PDF-Q2min'] > 0
        if current == Current.EM:
            valid &= jnp.sin(tree['xsec']['WeinbergAngle']) != 0
    return valid


def compile_dis_integral(spec, *, interaction, observable, numerics=None, free_parameters=None, asset_root=None):
    """Compile a direct x/Q² bin or the explicitly fresh QPM density total."""
    if not jax.config.x64_enabled:
        raise ValueError('Compiled DIS integrals require JAX x64')
    if set(spec) != MANIFEST_KEYS or spec['schema_version'] != 1:
        raise ValueError('Exact version-1 DIS integral manifest required')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    if spec['algorithm'] not in CONFIGURATIONS or CONFIGURATIONS[spec['algorithm']] != spec['configuration']:
        raise NotImplementedError('Unsupported named ordinary DIS configuration')
    if not isinstance(spec['reference_profile'], str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit DIS integral reference profile required')
    if observable not in OBSERVABLES:
        raise NotImplementedError('Only direct x/Q2 bins and fresh QPM density totals are supported')
    fresh = observable == TOTAL
    qpm, roles, aliases, flags = _profile(spec, interaction)
    if fresh and (not qpm or flags['assume_free_nucleon'] or flags['no_nuclear_correction']):
        raise NotImplementedError('Fresh QPM density owns its interaction flags')
    bounds = _bin_bounds(spec, fresh)
    rules = TOTAL_RULES if fresh else BIN_RULES
    if numerics is None:
        numerics = DISIntegralNumerics(*rules)
    elif not isinstance(numerics, DISIntegralNumerics):
        raise TypeError('Typed DISIntegralNumerics required')

    model, bindings, names, active, registry, _, _ = _bindings(
        qpm, roles, aliases, flags, interaction, spec['parameters'])
    current, hit = interaction.current, interaction.hit_pdg
    count = interaction.target.Z if hit == 2212 else interaction.target.A-interaction.target.Z
    if qpm and model == 'BY' and current == Current.CC:
        # The CC contraction consumes down valence for neutrinos and up
        # valence for antineutrinos, after the struck-neutron interchange.
        unused_flavor = 'U' if (interaction.probe_pdg > 0) == (hit == 2212) else 'D'
        active.difference_update(bindings['structure'][f'BY-Cv{order}{unused_flavor}'] for order in (1, 2))
    if fresh and current == Current.EM and count > 0:
        # Native fresh EM uses skip-process for the charm child. In ordinary
        # EM point densities the same consumer is structurally inactive.
        active.update(bindings['charm'].values(), bindings['charm_pdf'].values())
    registry = tuple(replace(entry, activity='active' if name in active else 'inactive')
                     for name, entry in zip(names, registry, strict=True))
    selected = tuple(name for name in names if name in active) if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= active:
        raise ValueError('Select unique structurally active XML coordinates')

    masses = _numeric_block(spec['stationary_kinematics'],
        ('hit_mass', 'pdg_nucleon_mass', 'lepton_mass', 'incident_mass'), 'stationary masses',
        nonnegative=('lepton_mass', 'incident_mass'))
    mass, ml = masses['hit_mass'], masses['lepton_mass']
    constants_type = dis_general.Constants if qpm else charm_dis.Constants
    constants = constants_type(**_numeric_block(spec['constants'], constants_type._fields, 'coupling constants'))
    phase_space = phase.Constants(**_numeric_block(
        spec['phase_space'], phase.Constants._fields, 'phase-space constants',
        nonnegative=('em_q2_min', 'weak_q2_min')))
    if (phase_space.em_q2_min if current == Current.EM else phase_space.weak_q2_min) <= 0:
        raise NotImplementedError('Logarithmic DIS quadrature requires a positive Q2 floor')
    expected_structure = dis_structure.Constants()._asdict() if qpm else {}
    if dict(spec['structure_constants']) != expected_structure:
        raise NotImplementedError('Only the pinned structure-function constants are supported')
    grid = _asset(spec['assets'], asset_root)
    options = dict(target=interaction.target, hit_pdg=hit, probe_pdg=interaction.probe_pdg,
                   current=current, mass=mass, lepton_mass=ml, nucleon_mass=masses['pdg_nucleon_mass'],
                   pdf_model=roles['pdf'].split('::')[1].split('/')[0], hit_quark=flags['hit_quark'], constants=constants,
                   phase_space=phase_space)
    if not fresh:
        options['assume_free_nucleon'] = flags['assume_free_nucleon']
    if qpm:
        options.update(model=model, charm_pdf_model=roles['charm_pdf'].split('::')[1].split('/')[0],
                       include_r=flags['IncludeR'], include_nuclear=flags['IncludeNuclMod'],
                       use2016=flags['Use2016Corrections'], charm_off=flags['Charm-Prod-Off'])
        if not fresh:
            options['no_nuclear_correction'] = flags['no_nuclear_correction']

    nominal = dict(spec['parameters'])
    anchor = QUALIFIED.get(_manifest_digest(spec))
    anchored = (anchor == (observable, current, interaction.probe_pdg)
                and interaction.target == CARBON and hit == 2212
                and (numerics.coarse, numerics.fine) == rules)
    point = TOTAL_POINT if fresh else BIN_POINT
    coordinates = ('energy_GeV',) if fresh else ('energy_GeV', 'Q2_lower_GeV2', 'Q2_upper_GeV2', 'x_lower', 'x_upper')
    normalization = 'per_nucleon' if flags['assume_free_nucleon'] or interaction.target.kind == 'nucleon' else 'per_nucleus'
    description = ('Full support of the fresh native QPM density with its own interaction bits'
                   if fresh else 'Direct-density x/Q2 bin intersected with native stationary support')
    measure = Measure((), 'GeV^-2', normalization, kind='total' if fresh else 'integral',
                      support_description=description)
    structurally_empty = ((count == 0 and not flags['assume_free_nucleon'])
                          or (not qpm and current != Current.CC))
    kernel = dis_native_total_integrals.integral if fresh else dis_integrals.integral
    family = {} if fresh else {'family': 'QPM' if qpm else 'CHARM'}
    empty_static_bounds = any(lo == hi for lo, hi in bounds.values())
    w_bounds = bounds.get('w_bounds')

    def build(rule):
        q_order, x_order, log_panels = rule

        @jax.jit
        def predict(parameters, points):
            tree = {role: {key: parameters[name] for key, name in members.items()}
                    for role, members in bindings.items()}
            valid_params = _parameter_domain(tree, qpm, current, options)
            anchor_params = anchored & jnp.all(jnp.asarray([
                parameters[name] == nominal[name] for name in names
            ]))

            def row_prediction(row):
                energy = row[0]
                valid = valid_params & jnp.all(jnp.isfinite(row)) & (energy > 0)
                wl, wh, _, _, above = phase.dis_limits(
                    energy, mass, ml, mass, current=current, charm=not qpm, constants=phase_space)
                if w_bounds is not None:
                    wl, wh = jnp.maximum(wl, w_bounds[0]), jnp.minimum(wh, w_bounds[1])
                _, _, qmin, qmax, _ = phase.dis_limits(
                    energy, mass, ml, wl, current=current, charm=not qpm, constants=phase_space)
                empty = structurally_empty | empty_static_bounds | ~above | (wh <= wl) | (qmax <= qmin)
                row_bounds = {}
                if not fresh:
                    qlo, qhi, xlo, xhi = row[1:]
                    valid &= (qlo >= 0) & (qhi >= qlo) & (xlo >= 0) & (xhi >= xlo) & (xhi <= 1)
                    empty |= (xhi == xlo) | (jnp.minimum(qhi, qmax) <= jnp.maximum(qlo, qmin))
                    row_bounds = dict(q2_bounds=(qlo, qhi), x_bounds=(xlo, xhi))

                def integrate(_):
                    return kernel(grid, tree, energy, q_order=q_order, x_order=x_order,
                                  log_panels=log_panels, **family, **bounds, **row_bounds, **options)

                value = jax.lax.cond(valid & ~empty, integrate,
                                     lambda _: jnp.where(valid, 0., jnp.nan), None)
                qualified = anchor_params & jnp.all(row == jnp.asarray(point))
                status = jnp.where(~valid, Status.INVALID_INPUT,
                    jnp.where(empty, Status.PHYSICAL_ZERO,
                    jnp.where(~jnp.isfinite(value) | (value < 0), Status.NONCONVERGED,
                    jnp.where(qualified & (value > 0), Status.OK, Status.UNQUALIFIED))))
                gradient = jnp.where(status == Status.OK, Status.UNQUALIFIED, status)
                return value, status, gradient

            value, status, gradient = jax.lax.map(row_prediction, points)
            return Prediction(value[None, :], status[None, :], gradient[None, :],
                              jnp.full((1, value.size), jnp.nan))

        return predict

    fine, coarse = build(numerics.fine), build(numerics.coarse)
    generic_numerics = Numerics(order=numerics.coarse[0], relative_tolerance=numerics.relative_tolerance)
    return CompiledDISIntegral(
        spec['algorithm'], spec['configuration'], spec['reference_profile'], interaction, observable,
        coordinates, measure, names, selected, lambda p, x: fine(p, x).values[0],
        lambda p, x: coarse(p, x).values[0], generic_numerics, prediction_kernel=fine,
        parameter_registry=registry,
        consumer_bindings=tuple((role, key, name) for role, members in bindings.items()
                                for key, name in members.items()),
        coarse_prediction_kernel=coarse, derivative_tolerance=numerics.derivative_tolerance)
