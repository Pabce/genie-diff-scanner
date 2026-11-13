"""Checked fresh-density native RESXSec with explicit shared BWNorm inputs."""
from dataclasses import dataclass
import math

import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction, Status
from .linear import CompiledLinearCombination
from .prediction_adapter import compile_prediction, scalar_prediction
from .weak_res import BRS, RS, _tau_asset, _topology, _total_geometry, _width_cap
from ..models import native_dispatch, res_bskln, res_em, res_linear, res_weak


@dataclass(frozen=True)
class FreshRESNumerics(Numerics):
    order: int = 32
    relative_tolerance: float = 2e-6
    absolute_tolerance: float = 1e-27
    fine_w: int = 48
    coarse_q: int = 48
    fine_q: int = 80

    def __post_init__(self):
        super().__post_init__()
        if any(type(value) is not int for value in (self.fine_w, self.coarse_q, self.fine_q)
               ) or self.fine_w <= self.order or not 2 <= self.coarse_q < self.fine_q:
            raise ValueError('Both fresh RES integration rules must refine their orders')


def compile_res_linear_fresh(spec, *, interaction, observable, numerics=None, free_parameters=None, asset_root=None):
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters', 'assets',
              'source_recipe', 'constants', 'resonance', 'normalise', 'charged_pion_mass'}
    if (set(spec) != fields or spec['configuration'] != 'RESXSec' or spec['source_recipe'] != 'fresh-shared-BWNorm'
            or type(spec['normalise']) is not bool or observable != 'total'):
        raise ValueError('Explicit named native fresh RESXSec total recipe required')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    target, hit, probe, current = interaction.target, interaction.hit_pdg, interaction.probe_pdg, interaction.current
    r = spec['resonance']
    if (target.kind != 'nucleon' or target.pdg != hit or abs(probe) not in (12, 14, 16)
            or current not in (Current.CC, Current.NC) or interaction.process != 'RES' or type(r) is not int
            or not 0 <= r < len(res_em.NAMES) or interaction.native_channel != f'resonance:{r}'):
        raise NotImplementedError('Explicit stationary free RESXSec weak hit and resonance required')
    current = current.value
    fixed = dict(spec['constants'])
    if set(fixed) != set(res_weak.Constants._fields):
        raise ValueError('Exact native resonance constants required')
    for key, value in fixed.items():
        items = tuple(value) if key in ('masses', 'widths') else (value,)
        if ((key in ('masses', 'widths') and len(items) != len(res_em.NAMES)) or any(
                type(item) not in (int, float) or not math.isfinite(item) or item <= 0 for item in items)):
            raise ValueError('Explicit positive finite native resonance constants required')
        if key in ('masses', 'widths'):
            fixed[key] = items
    c = res_weak.Constants(**fixed)
    pion = spec['charged_pion_mass']
    if type(pion) not in (int, float) or not math.isfinite(pion) or pion <= 0:
        raise ValueError('Explicit native charged-pion mass required')
    tau = _tau_asset(spec['assets'], probe, current == 'CC' and abs(probe) == 16, asset_root)
    p0 = spec['parameters']
    keys = tuple(p0)
    numerics = FreshRESNumerics() if numerics is None else numerics
    if not isinstance(numerics, FreshRESNumerics):
        raise TypeError('Typed FreshRESNumerics required')
    coeffs = tuple(f'parent:LinearCoefficients-{i}' for i in range(2))
    shared = {'shared:'+key: key for key in res_weak.WIDTH_KEYS}
    if current == 'NC':
        shared['helicity:WeinbergAngle'] = 'WeinbergAngle'
    common = set(shared.values())
    rs_keys = {f'rs:{key}': key for key in res_weak.parameter_keys(current) if key not in common}
    brs_keys = {f'brs:{key}': key for key in res_bskln.parameter_keys(current, res_linear.BRS_PROFILE) if key not in common}
    if set(keys) != set(coeffs) | set(shared) | set(rs_keys) | set(brs_keys):
        raise ValueError('Every ordered native consumer and the shared BWNorm state must be explicit')
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in p0.values()):
        raise ValueError('Finite native scalar controls required')
    counts = res_weak.normalization_counts({key: p0[name] for name, key in shared.items()}, c)
    if any(count < 3 or count > 25001 for count in counts):
        raise ValueError('Nominal BWNorm Simpson topology outside the prepared range')
    width = res_weak.WIDTH_KEYS[res_em.INDEX[r]]
    global_width = res_weak.WIDTH_KEYS[1]
    owner = spec['algorithm']+'/'+spec['configuration']
    rs_owner, brs_owner = RS+'/NoPauliBlock', BRS+'/NoPauliBlock'
    registry = {name: Parameter(owner, 'resolved XML', name.split(':')[1], activity='active', element=i)
                for i, name in enumerate(coeffs)}
    for name, key in shared.items():
        if key == 'WeinbergAngle':
            consumer = 'genie::RSHelicityAmplModelNC'+('p' if hit == 2212 else 'n')+'/Default'
            registry[name] = Parameter(consumer, 'resolved XML', key, activity='active', units='radians')
        else:
            registry[name] = Parameter('genie::BWNorm', 'explicit shared RS and BRS normalization', key,
                                       activity='active' if key in (width, global_width) else 'inactive',
                                       units='1', dependencies=(rs_owner, brs_owner))
    for mapping, consumer in ((rs_keys, rs_owner), (brs_keys, brs_owner)):
        registry.update({name: Parameter(consumer, 'resolved XML', key, activity='active',
                                         units='GeV' if key in ('Wcut', 'RES-Ma', 'RES-Mv') else '1')
                         for name, key in mapping.items()})
    active = tuple(key for key in keys if registry[key].activity == 'active')
    selection = active if free_parameters is None else tuple(free_parameters)
    if len(set(selection)) != len(selection) or not set(selection) <= set(active):
        raise ValueError('Select unique active fresh RESXSec controls')
    measure = Measure((), 'GeV^-2', 'per_nucleon', kind='total',
                      support_description='Fresh stationary free-hit RS and BRS integrals with shared BWNorm state')
    coordinates = ('energy_GeV',)

    def child(mapping, algorithm, evaluator, options):
        pairs = {**shared, **mapping}
        child_spec = {**spec, 'algorithm': algorithm, 'configuration': 'NoPauliBlock',
                      'parameters': {key: p0[key] for key in keys if key in pairs}}

        def bind(p):
            return {key: p[name] for name, key in pairs.items()}

        def build(wo, qo):
            def evaluate(p, row):
                pp = bind(p)
                value = evaluator(pp, row[0], current=current, probe=probe, hit=hit, resonance=r, counts=counts,
                                  constants=c, w_order=wo, q_order=qo, **options)
                result = scalar_prediction(value)
                matched, _ = _topology(pp, c, r, counts[r])
                status = jnp.where(~matched, Status.UNSUPPORTED,
                                   jnp.where(value < 0, Status.UNQUALIFIED, result.value_status))
                return Prediction(result.values, status, status, result.errors)
            return evaluate

        def boundary(p, rows, selected):
            pp = bind(p)
            _, mesh = _topology(pp, c, r, counts[r])
            keys = {pairs[name] for name in selected}
            moving_width = bool(keys & {width, global_width})
            low, upper, angular, above = _total_geometry(pp, c, rows[:, 0], current, probe, hit, r)
            cap = _width_cap(pp, c, r)
            w = pp['Wcut']
            limit = jnp.minimum(w, cap)
            tie = moving_width & (width != global_width) & (pp[width] == pp[global_width]) & (cap <= w)
            tie |= bool(keys & {width, global_width, 'Wcut'}) & (w == cap)
            tie |= bool(keys & {width, global_width, 'Wcut'}) & (limit == angular)
            return ((width in keys) & mesh) | (above & (upper >= low) & (limit <= angular) & tie)

        return compile_prediction(child_spec, interaction=interaction, observable='total', coordinates=coordinates,
                                  measure=measure, fine=build(numerics.fine_w, numerics.fine_q),
                                  coarse=build(numerics.order, numerics.coarse_q), numerics=numerics,
                                  boundary=boundary, registry=tuple(registry[key] for key in child_spec['parameters']),
                                  sequential_rows=True)

    children = (child(rs_keys, RS, res_weak.integral, {'tau_table': tau}),
                child(brs_keys, BRS, res_bskln.integral,
                      {'profile': res_linear.BRS_PROFILE, 'charged_pion_mass': pion}))
    bindings = tuple(tuple((key, key) for key in model.parameter_names) for model in children)

    def raw(p, x):
        weights, valid = native_dispatch.linear_coefficients(
            jnp.asarray([p[name] for name in coeffs]), normalise=spec['normalise'])
        values = [model.kernel({key: p[key] for key in model.parameter_names}, x) for model in children]
        return jnp.where(valid, weights @ jnp.stack(values), jnp.nan)

    return CompiledLinearCombination(spec['algorithm'], spec['configuration'], spec['reference_profile'], interaction,
        'total', coordinates, measure, keys, selection, raw, None, numerics, children, bindings,
        ('CrossSection-0', 'CrossSection-1'), coeffs, spec['normalise'], tuple(registry[key] for key in keys))
