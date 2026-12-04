"""Checked stationary Pais strange-QE density on the selected DeltaS graph."""
from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp

from .compiled import CompiledModel, Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction, Status, Target
from ..models import strange_pais as density
from ..models.elastic_form_factors import axial_parameter_keys, elastic_parameter_keys

ALGORITHM = 'genie::PaisQELLambdaPXSec'
POINT = 'dSigma_dQ2'
ELASTIC = 'genie::BBA07ELFormFactorsModel/Default'
AXIAL = 'genie::DipoleAxialFormFactorModel/Default'
DELTA_S = 'genie::LwlynSmithFFDeltaS/Default'
INTEGRATOR = 'genie::QELXSec/Default'
ELASTIC_KEYS = elastic_parameter_keys('BBA07')
AXIAL_KEYS = axial_parameter_keys('Dipole')
SU3_KEYS = ('SU3-D', 'SU3-F')
KEYS = ('CabibboAngle',) + ELASTIC_KEYS + AXIAL_KEYS + SU3_KEYS
HIT_MASSES = {2212: .938272081, 2112: .939565413}
HYPERON_MASSES = {3112: 1.19744, 3122: 1.11568, 3212: 1.19255}
HIT_BY_HYPERON = {3112: 2112, 3122: 2212, 3212: 2212}
CC_LEPTON_MASSES = {12: .0005109989461, 14: .1056583745, 16: 1.77686}
TARGETS = (Target(1000060120, 12, 6), Target(1000180400, 40, 18),
           Target(1000822080, 208, 82), Target(2212, 1, 1, 'nucleon'),
           Target(2112, 1, 0, 'nucleon'))
SELECTORS = {'FormFactorsAlg': DELTA_S, 'ElasticFormFactorsModel': ELASTIC,
             'AxialFormFactorModel': AXIAL, 'UseElFFTransverseEnhancement': False,
             'XSec-Integrator': INTEGRATOR}
CONSTANTS = {'gf': 1.16639e-5, 'pion_mass': .13957018,
             'bba07_proton_mass': .938272081, 'bba07_neutron_mass': .939565413,
             'hit_masses': {str(k): v for k, v in HIT_MASSES.items()},
             'hyperon_masses': {str(k): v for k, v in HYPERON_MASSES.items()},
             'cc_lepton_masses': {str(k): v for k, v in CC_LEPTON_MASSES.items()},
             'nc_lepton_mass': 0.}


def _inactive(hyperon):
    if hyperon != 3122:
        return ()
    return tuple(key for key in ELASTIC_KEYS if key.startswith(('BBA07-Gen-', 'BBA07-Gmn-'))
                 or key == 'AnomMagnMoment-N')


def _nested(p):
    return {'CabibboAngle': p['CabibboAngle'],
            'form_factors': {'elastic': {key: p[key] for key in ELASTIC_KEYS},
                             'axial': {key: p[key] for key in AXIAL_KEYS},
                             'strange': {key: p[key] for key in SU3_KEYS}}}


def _check_selection(selected, inactive):
    if len(set(selected)) != len(selected) or not set(selected) <= set(KEYS) - set(inactive):
        raise ValueError('Select unique active Pais XML coordinates')


@dataclass(frozen=True)
class CompiledStrangePais(CompiledModel):
    requires_checked_composition = True
    inactive_parameters: tuple[str, ...] = ()
    parameter_registry: tuple[Parameter, ...] = ()
    prediction_kernel: object = None
    fixed_zero_kernel: object = None

    def raw_prediction(self, parameters, points):
        p, x = self._validate(parameters, points)
        return self.prediction_kernel(p, x)

    def _prediction(self, parameters, points):
        raw = self.prediction_kernel(parameters, points)
        # The support and multiplicity do not move in these XML coordinates.
        # Other zero values can lie on the max(value,0) kink.
        smooth = (raw.value_status == Status.OK) | self.fixed_zero_kernel(points)[None, :]
        gradient = jnp.where((raw.gradient_status == Status.UNQUALIFIED) &
                             (raw.value_status <= Status.PHYSICAL_ZERO) & smooth,
                             raw.value_status, raw.gradient_status)
        return raw._replace(gradient_status=gradient)

    def _selected(self, parameters, points):
        _check_selection(self.free_parameters, self.inactive_parameters)
        return super()._selected(parameters, points)


def compile_strange_pais(spec, *, interaction, observable, numerics=None, free_parameters=None):
    """Compile the selected stationary hit-rest dσ/dQ² density."""
    if not jax.config.x64_enabled:
        raise ValueError('Pais requires JAX x64')
    expected = {'schema_version', 'algorithm', 'configuration', 'reference_profile',
                'parameters', 'selectors', 'assets', 'constants'}
    if set(spec) != expected or type(spec['schema_version']) is not int or spec['schema_version'] != 1:
        raise ValueError('Exact version-1 Pais manifest required')
    if (spec['algorithm'], spec['configuration']) != (ALGORITHM, 'Default'):
        raise NotImplementedError('Pais has one source configuration')
    if not isinstance(spec['reference_profile'], str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit reference profile required')
    if spec['assets'] or spec['constants'] != CONSTANTS:
        raise NotImplementedError('Pais requires the pinned masses and constants and has no external assets')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    extended = (observable != POINT or spec['selectors'].get('form_factor_layout') == 'grouped' or
                'state_representation' in spec['selectors'])
    if ((not extended and interaction.target not in TARGETS) or interaction.target.kind not in ('nucleus','nucleon') or interaction.process != 'StrangeQE' or
            interaction.current not in (Current.CC, Current.NC) or
            type(interaction.probe_pdg) is not int or type(interaction.hit_pdg) is not int or
            abs(interaction.probe_pdg) not in CC_LEPTON_MASSES or interaction.hit_pdg not in HIT_MASSES):
        raise NotImplementedError('Only the selected weak Pais interactions are supported')
    channels = {f'hyperon_pdg={pdg}': pdg for pdg in HYPERON_MASSES}
    if interaction.native_channel not in channels:
        raise ValueError('Specify the native Pais hyperon channel explicitly')

    if extended:
        from .strange_pais_observables import compile_observables
        return compile_observables(spec, interaction=interaction, observable=observable,
                                   numerics=numerics, free_parameters=free_parameters)
    selectors = spec['selectors']
    if (set(selectors) != set(SELECTORS) | {'assume_free_nucleon'} or
            any(selectors[k] != v for k, v in SELECTORS.items()) or
            selectors['UseElFFTransverseEnhancement'] is not False or
            type(selectors['assume_free_nucleon']) is not bool):
        raise NotImplementedError('Explicit selected DeltaS, BBA07, dipole and free-nucleon selectors required')
    parameters = spec['parameters']
    if set(parameters) != set(KEYS) or any(type(v) not in (float, int) or not math.isfinite(v)
                                          for v in parameters.values()):
        raise ValueError('Exactly 43 finite Pais XML defaults required')
    hyperon = channels[interaction.native_channel]
    inactive = _inactive(hyperon)
    selected = tuple(k for k in KEYS if k not in inactive) if free_parameters is None else tuple(free_parameters)
    _check_selection(selected, inactive)
    free = selectors['assume_free_nucleon']
    target, hit = interaction.target, interaction.hit_pdg
    mass, recoil = HIT_MASSES[hit], HYPERON_MASSES[hyperon]
    lepton = CC_LEPTON_MASSES[abs(interaction.probe_pdg)] if interaction.current == Current.CC else 0.
    centers = (target.Z if hit == 2212 else target.A - target.Z) if target.kind == 'nucleus' else 0
    mismatch = hit != HIT_BY_HYPERON[hyperon]
    constants = dict(hit_mass=mass, hyperon_mass=recoil, lepton_mass=lepton, gf=CONSTANTS['gf'],
                     pion_mass=CONSTANTS['pion_mass'], proton_mass=CONSTANTS['bba07_proton_mass'],
                     neutron_mass=CONSTANTS['bba07_neutron_mass'])

    @jax.jit
    def predict(p, x):
        return density.prediction(_nested(p), x[:, 0], x[:, 1], target=target, hit_pdg=hit,
                                  probe_pdg=interaction.probe_pdg, current=interaction.current,
                                  hyperon_pdg=hyperon, assume_free_nucleon=free, **constants)

    # Reuse the exact threshold algebra from the raw source, including its
    # strict opening. This guard never overrides a raw invalid/unsupported row.
    @jax.jit
    def fixed_zero(x):
        m, mr, ml = (jnp.asarray(v, dtype=x.dtype) for v in (mass, recoil, lepton))
        below = ~(x[:, 0] > ((mr+ml)**2-m*m)/(2*m))
        return below | mismatch | (not free and centers == 0)

    @jax.jit
    def derivative_values(p, x):
        zeros = fixed_zero(x)

        def mixed_rows():
            # Veto before evaluating the response. A post-evaluation mask can
            # pass a zero cotangent through an overflowed subthreshold row.
            def row(args):
                point, zero = args
                return jax.lax.cond(zero, lambda: jnp.zeros((), dtype=x.dtype),
                                    lambda: predict(p, point[None, :]).values[0, 0])
            return jax.lax.map(row, (x, zeros))

        return jax.lax.cond(jnp.any(zeros), mixed_rows, lambda: predict(p, x).values[0])

    def consumer(key):
        if key in ELASTIC_KEYS:
            return ELASTIC
        if key in AXIAL_KEYS:
            return AXIAL
        return DELTA_S if key in SU3_KEYS else ALGORITHM+'/Default'

    registry = tuple(Parameter(consumer(k), 'resolved XML', k,
                               activity='inactive' if k in inactive else 'active') for k in KEYS)
    normalization = 'per_nucleon' if free or target.kind == 'nucleon' else 'per_nucleus'
    measure = Measure(('Q2',), 'GeV^-4', normalization,
                      support_description='Native hit-rest threshold and stationary selected hit species')
    if numerics is not None and (type(numerics) is not Numerics or numerics != Numerics()):
        raise ValueError('Pais density has no numerical rule or refinement override')
    return CompiledStrangePais(
        ALGORITHM, 'Default', spec['reference_profile'], interaction, observable,
        ('energy_GeV', 'Q2_GeV2'), measure, KEYS, selected,
        derivative_values,
        inactive_parameters=inactive, parameter_registry=registry, prediction_kernel=predict,
        fixed_zero_kernel=fixed_zero,
    )
