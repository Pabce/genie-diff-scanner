"""Checked empirical MEC shape integration and normal nuclear NC rate."""
import math

import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction
from .prediction_adapter import compile_prediction
from ..models import free_weak, mec_empirical, mec_empirical_nc, mec_empirical_reweight
from ..numerics.moving_boundary import gauss_legendre


REWEIGHT = 'reweight_rectangle_shape'
NORMAL_NC = 'normal_nc_ahrens_total'
OBSERVABLES = (REWEIGHT, NORMAL_NC)
_AHRENS = 'genie::AhrensNCELPXSec/Default'
_AHRENS_SELECTORS = {'XSecModel-QEL-NC': _AHRENS, 'XSec-Integrator': 'genie::QELXSec/Default',
                     'GlobalNuclearModelType': 'LocalFermiGas', 'IntegrateForReweighting': False}
_REWEIGHT_SELECTORS = {'XSec-Integrator': 'genie::MECXSec/Fast', 'IntegrateForReweighting': True}


def compile_empirical_mec_integral(spec, *, interaction, observable, numerics=None, free_parameters=None):
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters', 'assets',
              'constants', 'selectors'}
    if set(spec) != fields or spec['assets']:
        raise ValueError('Exact resolved empirical integral manifest required')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    target, probe, current = interaction.target, interaction.probe_pdg, interaction.current
    cluster = next((name for name, pdg in mec_empirical.CLUSTERS.items() if pdg == interaction.hit_pdg), None)
    if (interaction.process != 'MEC' or target.kind != 'nucleus' or target.A < 2 or cluster is None
            or current not in (Current.CC, Current.NC) or abs(probe) not in (12, 14, 16)):
        raise NotImplementedError('Explicit weak empirical MEC hit-cluster interaction required')
    options = dict(spec['constants'])
    registry = {}
    owner = spec['algorithm']+'/'+spec['configuration']
    if observable == REWEIGHT:
        selectors = _REWEIGHT_SELECTORS
        if spec['configuration'] != 'Reweight':
            raise ValueError('The rectangle shape is the explicit Reweight configuration')
        keys = mec_empirical_reweight.PARAMETER_KEYS
        names = {'cluster_mass', 'recoil_mass', 'final_mass'}
        units = {'EmpiricalMEC-Mq2d': 'GeV^2', 'EmpiricalMEC-Mass': 'GeV', 'EmpiricalMEC-Width': 'GeV'}
        registry = {key: Parameter(owner, 'resolved XML', key, activity='active', units=units[key])
                    for key in mec_empirical.SHAPE_KEYS}
        cut = 'NSV-Q3Max'
        registry[cut] = Parameter(selectors['XSec-Integrator'], 'CommonParamList/MultiNucleons', cut,
                                  activity='active', units='GeV')
        measure = Measure((), 'native_shape_weight*GeV^3', 'per_hit_cluster', kind='integral',
                          support_description='Stationary weak unnormalized shape over the native MECXSec lepton rectangle')

        def evaluate(p, energy, rule):
            return mec_empirical_reweight.integral(p, energy, rule, rule, current=current, **options)

        default = Numerics(order=12, relative_tolerance=2e-6)
    elif observable == NORMAL_NC:
        selectors = _AHRENS_SELECTORS
        if spec['configuration'] != 'Default' or current != Current.NC or target.A < 3:
            raise NotImplementedError('Normal NC Ahrens LocalFGM suppression requires Default and A>=3')
        ahrens, parent = frozenset(free_weak.AHRENS_KEYS), mec_empirical.rate_keys(current)
        keys = ahrens | parent
        names = {'proton_mass', 'neutron_mass', 'gf', 'hbarc'}
        registry = {key: Parameter(_AHRENS, 'resolved XML', key, activity='active',
                                   units='GeV' if key in ('QEL-Ma', 'QEL-Mv') else '1') for key in ahrens}
        registry.update({key: Parameter(owner, 'resolved XML', key, activity='active', units='1') for key in parent})
        measure = Measure((), 'GeV^-2', 'per_nucleus', kind='total',
                          support_description='Normal empirical NC rate from both required fixed-radius Ahrens QE totals')

        def evaluate(p, energy, rule):
            tree = {'ahrens': {key: p[key] for key in ahrens}, 'empirical': {key: p[key] for key in parent}}
            return mec_empirical_nc.normal_nc_total(tree, energy, rule, target=target, probe_pdg=probe,
                                                     cluster=cluster, **options)

        default = Numerics(order=18, relative_tolerance=2e-6)
    else:
        raise NotImplementedError('The normal CC/EM empirical rate needs its selected tensor QE children')

    if dict(spec['selectors']) != selectors or type(spec['selectors']['IntegrateForReweighting']) is not bool:
        raise ValueError('Exact resolved empirical and child source selectors required')
    if set(spec['parameters']) != keys or set(options) != names:
        raise ValueError('Complete live XML controls and explicit physical constants required')
    if any(type(v) not in (float, int) or not math.isfinite(v) or v < 0 or (v == 0 and key != 'final_mass')
           for key, v in options.items()):
        raise ValueError('Finite physical masses and numerical constants required')
    numerics = default if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')

    def integrated(order):
        rule = gauss_legendre(order)

        def point(p, row):
            raw = evaluate(p, row[0], rule)
            return Prediction(raw.value[None], raw.value_status[None], raw.gradient_status[None], jnp.zeros((1,)))

        return point

    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=('energy_GeV',),
                              measure=measure, fine=integrated(2*numerics.order), coarse=integrated(numerics.order),
                              numerics=numerics, free_parameters=free_parameters,
                              registry=tuple(registry[key] for key in spec['parameters']))
