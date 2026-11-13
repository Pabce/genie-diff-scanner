"""Checked free-nucleon COM adapters; no native runtime or nuclear fold.

The named Dipole/BBA07 profile is the full COM contraction, distinct from the
older native Q2 contraction and the unsplit NewQELXSec numerical integrator.
"""
from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp

from .compiled import CompiledModel, Numerics
from .contracts import Current, Interaction, Measure, Prediction, Status
from ..models import free_weak_com as com
from ..models import free_weak_projection as projection

SELECTORS = {
    'FormFactorsAlg': 'genie::LwlynSmithFFCC/Dipole',
    'ElasticFormFactorsModel': 'genie::BBA07ELFormFactorsModel/Default',
    'AxialFormFactorModel': 'genie::DipoleAxialFormFactorModel/Default',
    'UseElFFTransverseEnhancement': False,
}
CONSTANTS = ('proton_mass_GeV', 'neutron_mass_GeV', 'electron_mass_GeV',
             'muon_mass_GeV', 'tau_mass_GeV', 'pion_mass_GeV',
             'fermi_constant_GeV_minus2', 'q2_min_GeV2')


@dataclass(frozen=True)
class CompiledFreeCCQE(CompiledModel):
    requires_checked_composition = True
    boundary_kernel: object = None

    @property
    def parameter_registry(self):
        from .nieves_stationary import form_factor_registry
        return form_factor_registry({'algorithm': self.algorithm, 'configuration': self.configuration,
                                     'parameters': self.parameter_names})

    def _prediction(self, parameters, points):
        result = super()._prediction(parameters, points)
        boundary = (self.boundary_kernel(points) | (parameters['QEL-CC-XSecScale'] == 0))[None, :]
        gradient = jnp.where((result.value_status <= Status.PHYSICAL_ZERO) & boundary,
                             Status.UNDEFINED_DERIVATIVE, result.gradient_status)
        return result._replace(gradient_status=gradient)

    def raw_prediction(self, parameters, points):
        """Fine-rule values before convergence checking; no qualification claim."""
        p, x = self._validate(parameters, points)
        value = self.kernel(p, x)
        status = jnp.where(jnp.isfinite(value), jnp.where(value == 0, Status.PHYSICAL_ZERO,
                                                       Status.OK), Status.INVALID_INPUT)
        gradient = jnp.where((status <= Status.PHYSICAL_ZERO) & (self.coarse_kernel is not None),
                             Status.UNQUALIFIED, status)
        boundary = self.boundary_kernel(x) | (p['QEL-CC-XSecScale'] == 0)
        gradient = jnp.where((status <= Status.PHYSICAL_ZERO) & boundary,
                             Status.UNDEFINED_DERIVATIVE, gradient)
        return Prediction(value[None, :], status[None, :], gradient[None, :],
                          jnp.full((1, value.size), jnp.nan))


def compile_free_ccqe(spec, *, interaction, observable, numerics=None, free_parameters=None):
    """Compile COM/Q2/energy densities, support total or outgoing-lepton bins.

    Operators differentiate selected XML leaves only. Masses and the native Q2
    floor are explicit constants. Threshold/support ties conservatively reject
    derivative requests; open forbidden domains retain physical zeros.
    """
    if not jax.config.x64_enabled:
        raise ValueError('Free CCQE requires JAX x64')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    expected = {'schema_version', 'algorithm', 'configuration', 'reference_profile',
                'parameters', 'selectors', 'assets', 'constants'}
    if set(spec) != expected or spec['schema_version'] != 1:
        raise ValueError('Exact version-1 free CCQE manifest required')
    if (spec['algorithm'], spec['configuration']) != ('genie::LwlynSmithQELCCPXSec', 'Dipole'):
        raise NotImplementedError('Only the named LwlynSmithQELCCPXSec/Dipole profile is supported')
    if not isinstance(spec['reference_profile'], str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit reference profile required')
    if dict(spec['selectors']) != SELECTORS or type(spec['selectors'].get('UseElFFTransverseEnhancement')) is not bool:
        raise NotImplementedError('Only the BBA07/Dipole profile without transverse enhancement is supported')
    if spec['assets']:
        raise NotImplementedError('This free CCQE profile has no external assets')
    probe, hit = interaction.probe_pdg, interaction.hit_pdg
    if interaction.process != 'QEL' or interaction.current != Current.CC or interaction.native_channel is not None:
        raise ValueError('Explicit QEL charged-current interaction required')
    if probe not in (12, -12, 14, -14, 16, -16) or hit != (2112 if probe > 0 else 2212):
        raise ValueError('CCQE requires neutrino-neutron or antineutrino-proton')
    if interaction.target.kind != 'nucleon' or interaction.target.pdg != hit:
        raise NotImplementedError('Only the actual stationary free hit nucleon is supported')
    keys = tuple(com.cc_parameter_keys())
    if set(spec['parameters']) != set(keys):
        raise ValueError('Manifest must contain all 42 active XML coordinates')
    if not all(jnp.ndim(v) == 0 and math.isfinite(float(v)) for v in spec['parameters'].values()):
        raise ValueError('Finite scalar XML defaults required')
    selected = keys if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= set(keys):
        raise ValueError('Select unique active XML coordinates')
    constants = dict(spec['constants'])
    if set(constants) != set(CONSTANTS) or not all(
            type(v) in (int, float) and math.isfinite(v) and v > 0 for v in constants.values()):
        raise ValueError('Complete positive finite constants, including a positive Q2 floor, required')
    numerics = Numerics(order=64, relative_tolerance=2e-5, absolute_tolerance=1e-28) if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')
    mp, mn = constants['proton_mass_GeV'], constants['neutron_mass_GeV']
    mi, mf = (mn, mp) if probe > 0 else (mp, mn)
    ml = constants[{12: 'electron_mass_GeV', 14: 'muon_mass_GeV', 16: 'tau_mass_GeV'}[abs(probe)]]
    floor = constants['q2_min_GeV2']
    options = dict(probe_pdg=probe, hit_pdg=hit, initial_mass=mi, final_mass=mf,
                   lepton_mass=ml, gf=constants['fermi_constant_GeV_minus2'],
                   pion_mass=constants['pion_mass_GeV'], q2_min=floor)
    coarse = None
    if observable == 'd2Sigma_dcostheta_star_dphi_star':
        raw = lambda p, x: com.com_differential(p, x[:, 0], x[:, 1], **options)
        coordinates = ('energy_GeV', 'costheta_star')
        measure = Measure(('costheta_star', 'phi_star'), 'GeV^-2', 'per_nucleon',
                          support_description='COM outgoing-lepton cosine; azimuth-independent density per unit phi')
    elif observable == 'dSigma_dQ2':
        raw = lambda p, x: com.full_dq2(p, x[:, 0], x[:, 1], **options)
        coordinates = ('energy_GeV', 'Q2_GeV2')
        measure = Measure(('Q2',), 'GeV^-4', 'per_nucleon',
                          support_description='Full COM contraction transformed to Q2; not historical LS Q2 contraction')
    elif observable == 'support_split_total':
        def integral(order):
            return lambda p, x: jax.vmap(lambda row: com.com_total(p, row[0], order=order,
                                                                coordinate='log_q2', **options))(x)
        coarse, raw = integral(numerics.order), integral(2 * numerics.order)
        coordinates = ('energy_GeV',)
        measure = Measure((), 'GeV^-2', 'per_nucleon', kind='total',
                          support_description='Native COM measure with exact support split; not unsplit NewQELXSec Integral')
    elif observable == 'dSigma_dEprime':
        raw = lambda p, x: projection.energy_density(p, x[:, 0], x[:, 1], **options)
        coordinates = ('energy_GeV', 'Eprime_GeV')
        measure = Measure(('Eprime',), 'GeV^-3', 'per_nucleon',
                          support_description='Two-body energy spectrum with full azimuth; dQ2/dEprime = -2 M_initial')
    elif observable in ('lepton_energy_bin', 'lepton_energy_angle_bin'):
        angular = observable == 'lepton_energy_angle_bin'
        def integral(order):
            def row_value(p, row):
                angles = dict(cosine_lower=row[3], cosine_upper=row[4]) if angular else {}
                return projection.energy_angle_bin(p, row[0], row[1], row[2], order=order, **angles, **options)
            return lambda p, x: jax.vmap(lambda row: row_value(p, row))(x)
        coarse, raw = integral(numerics.order), integral(2*numerics.order)
        coordinates = ('energy_GeV', 'Eprime_lower_GeV', 'Eprime_upper_GeV')
        if angular:
            coordinates += ('costheta_lower', 'costheta_upper')
        measure = Measure((), 'GeV^-2', 'per_nucleon', kind='integral',
                          support_description='Energy/angle rectangle integral along the exact two-body curve, full azimuth; not a bin average')
    else:
        raise NotImplementedError('Unsupported free CCQE observable; no ordinary two-dimensional lab density exists')

    def boundary(x):
        energy = x[:, 0]
        threshold = max(0., ((mf + ml)**2 - mi**2) / (2 * mi))
        low, high, _ = com.weak_q2_limits(energy, mi, mf, ml, q2_min=floor)
        unfloored, _, _ = com.weak_q2_limits(energy, mi, mf, ml, q2_min=0.)
        tie = (energy == threshold) | (high == floor) | (unfloored == floor)
        if observable in ('dSigma_dQ2', 'd2Sigma_dcostheta_star_dphi_star'):
            q2 = x[:, 1] if observable == 'dSigma_dQ2' else com.com_kinematics(energy, x[:, 1], mi, mf, ml).q2
            tie = tie | (q2 == low) | (q2 == high)
        elif observable == 'dSigma_dEprime':
            q2 = projection.q2_from_energy(energy, x[:, 1], mi, mf)
            tie = tie | (q2 == low) | (q2 == high) | (x[:, 1] == ml)
        elif observable == 'lepton_energy_angle_bin':
            fold = jax.vmap(lambda row: projection.energy_panels(
                row[0], row[1], row[2], row[3], row[4], mi, mf, ml, floor).angle_fold_tie)(x)
            tie = tie | fold
        return tie

    return CompiledFreeCCQE(spec['algorithm'], spec['configuration'], spec['reference_profile'],
                           interaction, observable, coordinates, measure, keys, selected,
                           jax.jit(raw), jax.jit(coarse) if coarse else None, numerics, jax.jit(boundary))
