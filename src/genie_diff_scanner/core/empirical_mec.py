"""Compiled access to the source's unnormalized empirical MEC shape."""
import math

import jax
import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction
from .empirical_mec_rates import OBSERVABLES as INTEGRALS, compile_empirical_mec_integral
from .prediction_adapter import compile_prediction
from ..models import mec_empirical
from ..numerics.moving_boundary import gauss_legendre


BOX = 'native_W_Q2_shape_box'


def compile_empirical_mec_shape(spec, *, interaction, observable, numerics=None, free_parameters=None):
    if observable in INTEGRALS:
        return compile_empirical_mec_integral(spec, interaction=interaction, observable=observable,
                                              numerics=numerics, free_parameters=free_parameters)
    required = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters', 'assets', 'constants'}
    if set(spec) != required or spec['assets']:
        raise ValueError('Exact empirical MEC shape manifest without external assets required')
    if spec['configuration'] not in ('Default', 'Reweight'):
        raise NotImplementedError('Empirical MEC has Default and Reweight shape configurations')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    current = interaction.current
    if (interaction.process != 'MEC' or interaction.target.kind != 'nucleus' or
            interaction.hit_pdg not in mec_empirical.CLUSTERS.values() or
            current not in (Current.EM, Current.CC, Current.NC) or
            (current == Current.EM and abs(interaction.probe_pdg) != 11) or
            (current != Current.EM and abs(interaction.probe_pdg) not in (12, 14, 16))):
        raise NotImplementedError('Explicit nuclear MEC hit-cluster interaction required')
    keys = set(mec_empirical.SHAPE_KEYS)
    if current == Current.EM:
        keys.add('EM-Q2-min')
    if set(spec['parameters']) != keys:
        raise ValueError('Manifest must provide exact shape controls and live EM cut where active')
    constants = dict(spec['constants'])
    required_constants = {'cluster_mass', 'final_mass', 'alpha'}
    if observable == 'native_Tl_costheta_shape':
        required_constants.update(('hit_p4_mass', 'incident_mass'))
    if set(constants) != required_constants or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                                                   for v in constants.values()):
        raise ValueError('Explicit finite empirical shape constants required')
    if constants['cluster_mass'] <= 0 or constants['alpha'] <= 0:
        raise ValueError('Positive cluster mass and electromagnetic coupling required')
    coarse, boundary = None, None
    if observable == 'native_W_Q2_shape':
        child = mec_empirical.shape_wq2
        coordinates = ('hit_cluster_rest_energy_GeV', 'W_GeV', 'Q2_GeV2')
        measure = Measure(('W', 'Q2'), 'native_shape_weight', 'per_hit_cluster',
                          support_description='Unnormalized native empirical MEC W/Q² shape')
    elif observable == 'native_Tl_costheta_shape':
        if constants['hit_p4_mass'] <= 0:
            raise ValueError('Positive hit four-vector mass required')
        child = mec_empirical.shape_tlcos
        coordinates = ('hit_cluster_rest_energy_GeV', 'Tl_GeV', 'costheta_l')
        measure = Measure(('Tl', 'costheta_l'), 'native_shape_weight', 'per_hit_cluster',
                          support_description='Unnormalized shape transformed from W/Q² with the stationary hit P4 mass')
    elif observable == BOX:
        coordinates = ('hit_cluster_rest_energy_GeV', 'W_lower_GeV', 'W_upper_GeV',
                       'Q2_lower_GeV2', 'Q2_upper_GeV2')
        measure = Measure((), 'native_shape_weight*GeV^3', 'per_hit_cluster', kind='integral',
                          support_description='Finite W/Q² integral of the unnormalized native shape')
        numerics = Numerics(order=16, relative_tolerance=3e-6) if numerics is None else numerics
        if not isinstance(numerics, Numerics):
            raise TypeError('Typed Numerics required')
    else:
        raise NotImplementedError('Owning empirical MEC rates require separately resolved QE providers')

    def pack(result):
        return Prediction(result.value[None], result.value_status[None], result.gradient_status[None],
                          jnp.zeros_like(result.value)[None])

    def point(p, row):
        shape = {key: p[key] for key in mec_empirical.SHAPE_KEYS}
        return pack(child(shape, *row, current=current, em_q2_min=p.get('EM-Q2-min', .02), **constants))

    if observable == BOX:
        def build(order):
            rule = gauss_legendre(order)

            def evaluate(p, row):
                shape = {key: p[key] for key in mec_empirical.SHAPE_KEYS}
                result = mec_empirical.shape_box_integral(shape, row[0], row[1:], rule, rule, current=current,
                                                        em_q2_min=p.get('EM-Q2-min', .02), **constants)
                return pack(result)
            return evaluate
        coarse, point = build(numerics.order), build(2*numerics.order)
        nodes = gauss_legendre(numerics.order).nodes

        def boundary(p, rows, selected):
            if 'EM-Q2-min' not in selected:
                return False
            cut = p['EM-Q2-min']
            shape = {key: p[key] for key in mec_empirical.SHAPE_KEYS}

            def tie(row):
                energy, wlo, whi, qlo, qhi = row
                lo, hi, _, _ = mec_empirical.shape_limits(energy, wlo, cluster_mass=constants['cluster_mass'],
                    final_mass=constants['final_mass'], current=current, em_q2_min=cut)
                lower, upper = jnp.maximum(wlo, lo), jnp.minimum(whi, hi)
                w = lower+(upper-lower)*nodes
                values = jax.vmap(lambda x: mec_empirical.shape_wq2(shape, energy, x, cut, current=current,
                                                                  em_q2_min=cut, **constants).value)(w)
                return (upper > lower) & ((cut == qlo) | (cut == qhi)) & jnp.any(values > 0)

            return jax.vmap(tie)(rows)

    owner = 'genie::EmpiricalMECPXSec2015/'+spec['configuration']
    units = {'EmpiricalMEC-Mq2d': 'GeV^2', 'EmpiricalMEC-Mass': 'GeV', 'EmpiricalMEC-Width': 'GeV'}
    registry = tuple(Parameter('genie::KPhaseSpace', 'CommonParamList/Kinematics', key, activity='active', units='GeV^2')
                     if key == 'EM-Q2-min' else Parameter(owner, owner, key, activity='active', units=units[key])
                     for key in spec['parameters'])
    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=coordinates,
                              measure=measure, fine=point, numerics=numerics, free_parameters=free_parameters,
                              registry=registry, coarse=coarse, boundary=boundary)
