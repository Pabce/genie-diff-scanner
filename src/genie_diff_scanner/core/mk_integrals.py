"""Common checked free MK native-domain totals and outgoing-bin integrals."""
from dataclasses import replace

import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Measure, Parameter
from .prediction_adapter import compile_prediction, scalar_prediction
from .res_mk import ANGULAR, compile_mk
from ..models import res_mk, res_mk_bins, res_mk_integrals


OBSERVABLES = frozenset({'native_fresh_total', 'supported_density_total', 'outgoing_lepton_bin'})
_WCUT = 'SPPXSec:Wcut'


def compile_mk_integral(spec, *, interaction, observable, numerics=None, free_parameters=None):
    if 'nuclear_profile' in spec:
        from .res_nuclear import compile_nuclear_res
        return compile_nuclear_res(spec, interaction=interaction, observable=observable, numerics=numerics,
                                   free_parameters=free_parameters)
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters', 'assets', 'angular_manifest'}
    if set(spec) != fields or spec['assets'] or observable not in OBSERVABLES:
        raise ValueError('Exact resolved MK integral manifest required; branching belongs to the angular child')
    point_spec = spec['angular_manifest']
    if (spec['algorithm'], spec['configuration']) != (point_spec['algorithm'], point_spec['configuration']):
        raise ValueError('MK integral and angular manifest factories differ')
    point = compile_mk(point_spec, interaction=interaction, observable=ANGULAR, free_parameters=())
    p0 = spec['parameters']
    has_cut = _WCUT in p0
    if set(p0) != set(point.parameter_names) | ({_WCUT} if has_cut else set()) or any(
            p0[key] != point_spec['parameters'][key] for key in point.parameter_names):
        raise ValueError('Complete resolved angular controls and optional owning SPP Wcut required')
    native = observable == 'native_fresh_total'
    binned = observable == 'outgoing_lepton_bin'
    channel, probe = point_spec['interaction']['channel'], interaction.probe_pdg
    current = point_spec['interaction']['current']
    if native and current == 'NC':
        raise NotImplementedError('Native MK NC total has undefined sqrt(Q²min) geometry; use supported_density_total')
    if binned and has_cut:
        raise ValueError('The outgoing bin only uses the owning MK-WMax cut')
    c = res_mk.Constants()
    options = dict(channel=channel, probe=probe, branching=tuple(point_spec['assets']['branching']), constants=c)
    numerics = Numerics(order=24, relative_tolerance=3e-6) if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')

    def integrated(order):
        def evaluate(p, row):
            child = {key: p[key] for key in res_mk.parameter_keys(current)}
            if binned:
                result = res_mk_bins.integral(child, *row, energy_order=order, cosine_order=order,
                                              pion_order=order, **options)
                return scalar_prediction(result.value, derivative_undefined=~result.topology_regular)
            fn = res_mk_integrals.native_total if native else res_mk_integrals.supported_integral
            return scalar_prediction(fn(child, row[0], integrator_wcut=p.get(_WCUT, -1.),
                                        w_order=order, q_order=order, pion_order=order, **options))

        return evaluate

    def boundary(p, rows, selected):
        final_mass = res_mk.LEPTON_MASSES[abs(probe)] if current == 'CC' else 0.
        low, high, _, _ = res_mk.bounds(rows[:, 0], jnp.asarray(1.3), final_mass=final_mass, constants=c)
        cut, owning = p.get(_WCUT, -1.), p['MK-WMax']
        tie = (_WCUT in selected) & ((cut == low) | (cut == high))
        if not native:
            tie |= ('MK-WMax' in selected) & ((owning == low) | (owning == high))
            tie |= (('MK-WMax' in selected) or (_WCUT in selected)) & (cut == owning) & (cut >= low) & (cut <= high)
        return tie

    coordinates = ('energy_GeV', 'Eprime_lower_GeV', 'Eprime_upper_GeV', 'costheta_lower', 'costheta_upper') if binned else ('energy_GeV',)
    measure = Measure((), 'GeV^-2', 'per_nucleon', kind='integral' if binned else 'total',
                      support_description=('Deterministic fresh native CC SPP total-domain integral' if native else
                                           'Support-split integral retaining MK-WMax'))
    registry = dict(zip(point.parameter_names, point.parameter_registry))
    if native:
        registry['MK-WMax'] = replace(registry['MK-WMax'], activity='inactive')
    if has_cut:
        registry[_WCUT] = Parameter('genie::SPPXSec/NoPauliBlock', 'resolved XML', 'Wcut', activity='active', units='GeV')
    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=coordinates,
                              measure=measure, fine=integrated(2*numerics.order), coarse=integrated(numerics.order),
                              numerics=numerics, free_parameters=free_parameters, registry=tuple(registry[key] for key in p0),
                              boundary=boundary)
