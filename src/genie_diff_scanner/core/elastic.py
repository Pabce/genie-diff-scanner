"""First compiled-model adapter: standalone free Rosenbluth/BBA07 Q² density.

The factory deliberately rejects every unimplemented profile. Operator products
differentiate the pure parameterized kernel; no native callback or dense Jacobian
is needed for JVP/VJP. Numeric validity is separate from receipt qualification.
"""
from dataclasses import dataclass
import math
import jax
import jax.numpy as jnp
from .adapters import free_elastic_q2_prediction
from genie_diff_scanner.models.elastic_form_factors import elastic_form_factors, elastic_parameter_keys


@dataclass(frozen=True)
class CompiledFreeElastic:
    form_factor_model: str
    mass: float
    proton: bool
    alpha: float
    lepton_mass: float
    q2_min: float
    free_parameters: tuple[str, ...]
    reference_profile: str

    @property
    def parameter_names(self):
        return elastic_parameter_keys(self.form_factor_model) + ('QEL-EM-XSecScale',)

    def _validate(self, parameters, points):
        if set(parameters) != set(self.parameter_names):
            raise ValueError('Resolved parameter set must contain exactly the supported model dependencies')
        if not all(math.isfinite(float(v)) for v in parameters.values()):
            raise ValueError('Nonfinite parameter')
        if parameters['QEL-EM-XSecScale'] < 0:
            raise ValueError('Negative scale is outside this physical profile')
        if parameters['AnomMagnMoment-P'] == 0:
            raise ValueError('Native BBA07 Gmn is undefined at zero proton magnetic moment')
        points = jnp.asarray(points, dtype=jnp.float64)
        if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] == 0:
            raise ValueError('Points must have nonempty shape (N,2): energy_GeV,Q2_GeV2')
        return points

    def _evaluate(self, parameters, points):
        ff = elastic_form_factors(self.form_factor_model, parameters, points[:, 1], self.mass)
        return free_elastic_q2_prediction(points[:, 0], points[:, 1], self.mass, ff,
                                         proton=self.proton, alpha=self.alpha,
                                         scale=parameters['QEL-EM-XSecScale'], q2_min=self.q2_min,
                                         lepton_mass=self.lepton_mass)

    def evaluate(self, parameters, points):
        return self._evaluate(parameters, self._validate(parameters, points))

    def _selected_function(self, parameters, points):
        points = self._validate(parameters, points)
        if not bool(jnp.all(jnp.isfinite(self._evaluate(parameters, points).total))):
            raise ValueError('Derivatives unavailable for invalid prediction points')
        vector = jnp.array([parameters[k] for k in self.free_parameters])
        def function(v):
            p = dict(parameters)
            p.update(zip(self.free_parameters, v))
            return self._evaluate(p, points).total
        return function, vector

    def jacobian(self, parameters, points):
        function, vector = self._selected_function(parameters, points)
        return jax.jacfwd(function)(vector)

    def jvp(self, parameters, points, direction):
        function, vector = self._selected_function(parameters, points)
        direction = jnp.asarray(direction, dtype=vector.dtype)
        if direction.shape != vector.shape or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction does not match selected parameters')
        return jax.jvp(function, (vector,), (direction,))

    def vjp(self, parameters, points, cotangent):
        function, vector = self._selected_function(parameters, points)
        value, pullback = jax.vjp(function, vector)
        cotangent = jnp.asarray(cotangent, dtype=value.dtype)
        if cotangent.shape != value.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent does not match the point array')
        return value, pullback(cotangent)[0]


def compile_free_elastic(spec, *, target_pdg=2212, probe_pdg=11, free_parameters=None):
    """Compile only the declared direct free-target BBA07 profile.

    It is not the G21 hybrid dispatch for positrons and does not import a tune.
    Other form-factor combinations await cross-section-level closure even though
    their elementary form-factor kernels exist.
    """
    if not jax.config.x64_enabled:
        raise ValueError('The qualified elastic profile requires JAX x64; enable jax_enable_x64 before compilation')
    if spec['algorithm'] != 'genie::RosenbluthPXSec' or spec['form_factor_model'] != 'BBA07':
        raise NotImplementedError('Only the direct Rosenbluth/BBA07 profile is integrated')
    if spec['configuration'] != 'Default' or spec['observable'] != 'dSigma_dQ2':
        raise NotImplementedError('Unsupported configuration/observable')
    if dict(spec['selectors']) != {'UseElFFTransverseEnhancement': False,
                                  'ElasticFormFactorsModel': 'genie::BBA07ELFormFactorsModel/Default'}:
        raise NotImplementedError('Unimplemented elastic selector/dependency')
    if spec['assets']:
        raise NotImplementedError('This free elastic profile has no external assets')
    if target_pdg not in (2212, 2112) or probe_pdg not in (-11, 11):
        raise NotImplementedError('This adapter supports only e± on free p/n')
    supported = elastic_parameter_keys('BBA07') + ('QEL-EM-XSecScale',)
    selected = supported if free_parameters is None else tuple(free_parameters)
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(supported):
        raise ValueError('Select unique supported continuous XML coordinates')
    constants = spec['constants']
    mass = constants['proton_mass_GeV' if target_pdg == 2212 else 'neutron_mass_GeV']
    if not all(math.isfinite(x) and x > 0 for x in (mass, constants['alpha'], constants['electron_mass_GeV'], spec['q2_min_GeV2'])):
        raise ValueError('Invalid constants/cut')
    return CompiledFreeElastic('BBA07', mass, target_pdg == 2212, constants['alpha'],
                               constants['electron_mass_GeV'], spec['q2_min_GeV2'], selected, spec['reference_profile'])
