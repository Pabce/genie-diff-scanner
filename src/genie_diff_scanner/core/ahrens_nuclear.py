"""Checked fixed-state local-suppression Ahrens NC density and integral."""
import math

import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction
from .prediction_adapter import compile_prediction
from ..models import free_weak, mec_empirical_nc
from ..numerics.moving_boundary import gauss_legendre


def compile_ahrens_nuclear(spec, *, interaction, observable, numerics=None, free_parameters=None):
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters',
              'assets', 'constants', 'selectors'}
    if set(spec) != fields or spec['assets'] or spec['configuration'] != 'Default':
        raise ValueError('Exact ordinary nuclear Ahrens manifest required')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    target, probe, hit = interaction.target, interaction.probe_pdg, interaction.hit_pdg
    if (target.kind != 'nucleus' or target.A < 3 or interaction.current != Current.NC or interaction.process != 'QEL'
            or abs(probe) not in (12, 14, 16) or hit not in (2212, 2112)
            or (target.Z if hit == 2212 else target.A-target.Z) <= 0):
        raise NotImplementedError('Explicit A>=3 stationary nuclear Ahrens NC hit required')
    selectors = {'NuclearModelType': 'LocalFermiGas', 'XSec-Integrator': 'genie::QELXSec/Default',
                 'assume_free_nucleon': False}
    if dict(spec['selectors']) != selectors or spec['selectors']['assume_free_nucleon'] is not False:
        raise ValueError('Actual global empty-target LocalFGM-type suppression required')
    if set(spec['parameters']) != set(free_weak.AHRENS_KEYS):
        raise ValueError('Complete Ahrens owning XML controls required')
    options = dict(spec['constants'])
    if set(options) != {'mass', 'gf', 'hbarc', 'radius'} or any(
            type(v) not in (int, float) or not math.isfinite(v) or v < 0 or (v == 0 and key != 'radius')
            for key, v in options.items()):
        raise ValueError('Explicit finite stationary physical constants and radius required')
    options.update(target=target, probe_pdg=probe, hit_pdg=hit)
    numerics = Numerics(order=18, relative_tolerance=2e-6) if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')

    def adapt(raw):
        return Prediction(raw.value[None], raw.value_status[None], raw.gradient_status[None], jnp.zeros((1,)))

    coarse = None
    if observable == 'dSigma_dQ2':
        coordinates = ('energy_GeV', 'Q2_GeV2')
        measure = Measure(('Q2',), 'GeV^-4', 'per_nucleus')
        fine = lambda p, row: adapt(mec_empirical_nc.ahrens_local_density(p, *row, **options))
    elif observable == 'support_split_total':
        coordinates = ('energy_GeV',)
        measure = Measure((), 'GeV^-2', 'per_nucleus', kind='total',
                          support_description='Stationary fixed-radius Ahrens nuclear QELXSec support')

        def build(order):
            rule = gauss_legendre(order)
            return lambda p, row: adapt(mec_empirical_nc.ahrens_local_total(p, row[0], rule, **options))

        coarse, fine = build(numerics.order), build(2*numerics.order)
    else:
        raise NotImplementedError('Nuclear Ahrens exposes a Q² density and the support-split integral')
    owner = spec['algorithm']+'/'+spec['configuration']
    registry = tuple(Parameter(owner, 'resolved XML', key, activity='active',
                               units='GeV' if key in ('QEL-Ma', 'QEL-Mv') else
                               'radians' if key == 'WeinbergAngle' else '1') for key in spec['parameters'])
    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=coordinates,
                              measure=measure, fine=fine, coarse=coarse, numerics=numerics,
                              free_parameters=free_parameters, registry=registry)
