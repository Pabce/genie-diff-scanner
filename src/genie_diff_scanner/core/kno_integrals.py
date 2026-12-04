"""Checked direct KNO Q²/W integrals with separate moving XML consumers."""
from dataclasses import dataclass
import hashlib
import json

import jax
import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Current, Measure, Prediction, Status, Target
from .dis import _asset, _profile, STRUCTURES
from .dis_integrals import CompiledDISIntegral, DISIntegralNumerics, _parameter_domain
from .prediction_adapter import _consistent_value_status, valid_status
from ..models import dis_general, inelastic_phase_space as phase, kno_cached_integrals, kno_integrals


OBSERVABLE = 'kno_Q2_W_bin'
_RULES = {False: ((8, 8, 2), (12, 12, 2)), True: ((4, 4, 2), (8, 8, 2))}
_ANCHORS = {False: (10., .15, .75, 1.15, 1.95), True: (10., .15, .75, 1.4, 1.405)}
# The digest includes every declared consumer, selector, input default and
# geometry constant. The verified asset location and display label can move.
_QUALIFIED = {
    False: '83e307b456d886c6959d27fa56fd96f840978d1660beba20a0684f796f2a68cd',
    True: '8abe55da3cdfc31a02eee31b9d0b4321790f526d3217f7b1893a9138a3e93605',
}


def _digest(spec):
    child = dict(spec['dis_manifest'])
    child.pop('reference_profile')
    info = {key: value for key, value in child['assets']['grv98_lo'].items() if key != 'path'}
    child['assets'] = {'grv98_lo': info}
    payload = {key: value for key, value in spec.items() if key not in ('reference_profile', 'dis_manifest')}
    payload['dis_manifest'] = child
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=dict).encode()).hexdigest()


@dataclass(frozen=True)
class CompiledKNOIntegral(CompiledDISIntegral):
    def _prediction(self, parameters, points):
        fine = self.prediction_kernel(parameters, points)
        coarse = self.coarse_prediction_kernel(parameters, points)
        fs, cs = map(_consistent_value_status, (fine, coarse))
        fv, cv = map(valid_status, (fs, cs))
        error = jnp.where(fv & cv, jnp.abs(fine.values-coarse.values), jnp.nan)
        budget = self.numerics.absolute_tolerance + self.numerics.relative_tolerance*jnp.abs(fine.values)
        status = jnp.where(fv, jnp.where(cv, jnp.where(error <= budget, fs, Status.NONCONVERGED), cs), fs)
        gradient = jnp.where(valid_status(fine.gradient_status), coarse.gradient_status, fine.gradient_status)
        return Prediction(fine.values, status, jnp.where(valid_status(status), gradient, status), error)


def compile_kno_integral(spec, *, interaction, numerics, free_parameters, asset_root, bind, registry, normalization):
    selectors, child = spec['selectors'], spec['dis_manifest']
    cached = selectors['UseCache']
    rules = _RULES[cached]
    rules_supplied = DISIntegralNumerics(*rules) if numerics is None else numerics
    if not isinstance(rules_supplied, DISIntegralNumerics):
        raise TypeError('KNO Q²/W bins require typed DISIntegralNumerics')
    _, roles, _, flags = _profile(child, interaction)
    grid = _asset(child['assets'], asset_root)
    masses = child['stationary_kinematics']
    mass, ml = masses['hit_mass'], masses['lepton_mass']
    constants = phase.Constants(**child['phase_space'])
    current, probe, hit = interaction.current, interaction.probe_pdg, interaction.hit_pdg
    floor = constants.em_q2_min if current == Current.EM else constants.weak_q2_min
    if floor <= 0:
        raise ValueError('Positive native Q² floor required for log integration')
    options = dict(target=interaction.target, hit_pdg=hit, probe_pdg=probe, current=current,
                   mass=mass, lepton_mass=ml, nucleon_mass=masses['pdg_nucleon_mass'],
                   pdf_model=roles['pdf'].split('::')[1].split('/')[0],
                   charm_pdf_model=roles['charm_pdf'].split('::')[1].split('/')[0],
                   model=STRUCTURES[roles['structure']], constants=dis_general.Constants(**child['constants']),
                   phase_space=constants, assume_free_nucleon=flags['assume_free_nucleon'],
                   no_nuclear_correction=flags['no_nuclear_correction'], include_r=flags['IncludeR'],
                   include_nuclear=flags['IncludeNuclMod'], use2016=flags['Use2016Corrections'],
                   charm_off=flags['Charm-Prod-Off'])
    # compile_kno passes the already validated point child and all consumer
    # bindings in public manifest order. No shape/cut defaults are reconstructed.
    names = tuple(spec['parameters'])
    eligible = tuple(name for name, entry in zip(names, registry, strict=True) if entry.activity == 'active')
    selected = eligible if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= set(eligible):
        raise ValueError('Select unique active continuous XML coordinates')
    anchored = (_digest(spec) == _QUALIFIED[cached] and interaction.target == Target(1000060120, 12, 6)
                and current == Current.EM and probe == 11 and hit == 2212
                and (rules_supplied.coarse, rules_supplied.fine) == rules)
    nominal = dict(spec['parameters'])
    kernel = kno_cached_integrals.integral if cached else kno_integrals.integral

    def build(rule):
        q_order, x_order, panels = rule

        @jax.jit
        def predict(parameters, rows):
            tree = bind(parameters)
            valid_params = _parameter_domain(tree['dis'], True, current, options) & (tree['join']['Wcut'] > 0)
            anchor = anchored & jnp.all(jnp.asarray([parameters[key] == nominal[key] for key in names]))

            def one(row):
                energy, ql, qh, wl, wh = row
                valid = (valid_params & jnp.all(jnp.isfinite(row)) & (energy > 0)
                         & (ql >= 0) & (qh >= ql) & (wl >= 0) & (wh >= wl))
                kinlo, kinhi, _, _, above = phase.dis_limits(energy, mass, ml, mass, current=current, constants=constants)
                _, _, qmin, qmax, _ = phase.dis_limits(energy, mass, ml, kinlo, current=current, constants=constants)
                empty = ~above | (jnp.minimum(wh, kinhi) <= jnp.maximum(wl, kinlo))
                empty |= jnp.minimum(qh, qmax) <= jnp.maximum(ql, qmin)
                # The cached builder itself validates even empty bins. Use it
                # before declaring any zero from invalid cache construction.
                if cached:
                    value = jax.lax.cond(valid, lambda _: kernel(grid, tree, energy, q2_bounds=(ql, qh),
                        w_bounds=(wl, wh), q_order=q_order, x_order=x_order, log_panels=panels, **options),
                        lambda _: jnp.nan, None)
                else:
                    value = jax.lax.cond(valid & ~empty, lambda _: kernel(grid, tree, energy, q2_bounds=(ql, qh),
                        w_bounds=(wl, wh), q_order=q_order, x_order=x_order, log_panels=panels, **options),
                        lambda _: jnp.where(valid, 0., jnp.nan), None)
                qualified = anchor & jnp.all(row == jnp.asarray(_ANCHORS[cached]))
                status = jnp.where(~valid, Status.INVALID_INPUT, jnp.where(~jnp.isfinite(value) | (value < 0),
                    Status.NONCONVERGED, jnp.where(empty & (value == 0), Status.PHYSICAL_ZERO,
                    jnp.where(qualified & (value > 0), Status.OK, Status.UNQUALIFIED))))
                return value, status

            values, status = jax.lax.map(one, rows)
            return Prediction(values[None], status[None], status[None], jnp.zeros_like(values)[None])

        return predict

    fine, coarse = build(rules_supplied.fine), build(rules_supplied.coarse)
    numerics = Numerics(order=rules_supplied.coarse[0], relative_tolerance=rules_supplied.relative_tolerance)
    coordinates = ('energy_GeV', 'Q2_lower_GeV2', 'Q2_upper_GeV2', 'W_lower_GeV', 'W_upper_GeV')
    measure = Measure((), 'GeV^-2', normalization, kind='integral',
                      support_description='Direct KNO density Q²/W bin with live joining and stored-W surfaces')
    return CompiledKNOIntegral(spec['algorithm'], spec['configuration'], spec['reference_profile'], interaction, OBSERVABLE,
        coordinates, measure, names, selected, lambda p, x: fine(p, x).total, lambda p, x: coarse(p, x).total,
        numerics, prediction_kernel=fine, parameter_registry=registry,
        coarse_prediction_kernel=coarse, derivative_tolerance=rules_supplied.derivative_tolerance)
