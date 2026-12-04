"""Checked free-hit MK single-pion densities with explicit native providers."""
from dataclasses import dataclass
import hashlib
import json
import math

import jax
import jax.numpy as jnp

from .compiled import CompiledModel, Numerics
from .contracts import Interaction, Measure, Parameter, Prediction, Status, Target
from ..models import res_mk as mk, res_mk_projection as outgoing

ALGORITHM = 'genie::MKSPPPXSec2020'
CONFIGURATION = 'NoPauliBlock'
ANGULAR = 'd4Sigma_dW_dQ2_dcostheta_pi_dphi_pi'
AZIMUTH = 'd3Sigma_dW_dQ2_dcostheta_pi'
WQ2 = 'd2Sigma_dW_dQ2'
OUTGOING = 'd2Sigma_dEprime_dcostheta'
OBSERVABLES = (ANGULAR, AZIMUTH, WQ2, OUTGOING)
PARAMETERS = tuple(sorted(set(mk.parameter_keys('CC')) | set(mk.parameter_keys('NC'))))
GATE_VALUE = 1e-7
GATE_DERIVATIVE = 1e-6
VALUE_FLOOR = 1e-25
PROVIDERS = {
    'XSec-Integrator': 'genie::SPPXSec/NoPauliBlock',
    'CCFormFactorsAlg': 'genie::MKFFCC/Default',
    'EMFormFactorsAlg': 'genie::MKFFEM/Default',
    'CCElastic': 'genie::GalsterELFormFactorsModel/MK',
    'EMElastic': 'genie::GalsterELFormFactorsModel/MK',
    'CCAxial': 'genie::DipoleAxialFormFactorModel/MK',
    'HelictyAmplCCAlg': 'genie::RSHelicityAmplModelCC/Default',
    'HelictyAmplNCpAlg': 'genie::RSHelicityAmplModelNCp/Default',
    'HelictyAmplNCnAlg': 'genie::RSHelicityAmplModelNCn/Default',
}
SELECTORS = {'UsePauliBlockingForRES': False, 'UseAuthorCode': False, 'assume_free_nucleon': True,
             'CCUseElFFTransverseEnhancement': False, 'EMUseElFFTransverseEnhancement': False}
BRANCHING_SHA256 = '8ebf309545af4f2aa2aa3602cbbbf68f3a7c34ffceed598094e55eed1123f5cd'
FIELDS = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'observable',
          'interaction', 'parameters', 'providers', 'selectors', 'constants', 'assets', 'anchors'}
QUALIFIED = frozenset({
    'd309df154aac9c58330ebbccb420e20a2afe7d280f74ede0f86a4a417fb5fc1f',
    'ebe57a63262b75fb36664f7dce98a75e48d444ce7a1cf4d4bbe7f6500f3ca926',
    'd37bab1747d139facc35fa6c495923fce342e2290208040b8fc71e61c8e0e577',
    '2b1c3a5ecc860dca45e7f316faea3df778839d0debe22ca95ca9ad587699260c',
    '9d756f243818d3831e3184462ff849cee957f76ea28caadf98f49eb7c9c2641f',
    '0f40fdc3fb6664ae20aba8e22e110bbdb4e4a3789f6e00653f3540bdd9a8db28',
    '9ef02829554cb1b3465dc3af455dd7feb892a42e698ca1c09a3764e36d149833',
    '38f5dfac993f698cb523896965f2f9d82efe9f7d1161539e24d6e258c342782a',
    'ee982cb8c35f637d3e3c5bc2d0f37ff96813d1fd6b78690c4056cbc4f5a4607b',
    '0e96b35fd717f9d7dc99cbdb9579cde2e756e6f63fe0fa1695cf578b2031bd32',
    'f389904a87e90fcac528965dced6b01da102846528c92d18b0ff558b171c721d',
    '4c07cc4b93cdd291f656dcafcc8b2357c42c95dedb2125e51b54672a946bc19c',
    '15a59d779b5a139a75b2a7d4816835fb4a891e47b0841df06cc9c8c3a028ffb0',
    'babbdf714eb82ab2a2be1eaa88866f671baf8d71439854753d414558078856ac',
    '3c23a10846d494ca1325ecff9f043e3ad0e660548c3a4fa7d29511025d798b40',
})


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=dict).encode()).hexdigest()


def _parameters_valid(p, current):
    positive = ('RES-Omega', 'RES-Ma', 'RES-Mv', 'MK-fPi', 'Mass-rho770',
                'GVCAL-Cv52', 'FermiConstant', 'EL-Mv', 'QEL-Ma')
    return (jnp.all(jnp.asarray([p[key] > 0 for key in positive]))
            & (p['QEL-FA0'] != 0) & (p['GVCAL-Cv3'] != 0)
            & (p['MK-NonResBkg-VWmax'] > p['MK-NonResBkg-VWmin'])
            & (p[f'RES-{current}-XSecScale'] >= 0))


def _near(a, b):
    return jnp.abs(a-b) <= 16*jnp.finfo(jnp.float64).eps*jnp.maximum(1., jnp.maximum(jnp.abs(a), jnp.abs(b)))


def _support(p, energy, w, q2, final_mass, c):
    """Mirror the native threshold and distinguish XML cut and angular ties."""
    wl, wh, ql, qh = mk.bounds(energy, w, final_mass=final_mass, constants=c)
    mass = (c.proton_mass+c.neutron_mass)/2
    threshold = ((mass+c.pion_mass+final_mass)**2-mass**2)/(2*mass)
    native = (energy >= threshold) & (w >= wl) & (w <= wh) & (q2 >= ql) & (q2 <= qh)
    cut = p['MK-WMax']
    allowed = native & ((cut < wl) | (w <= cut))
    cut_tie = native & (_near(cut, wl) | ((cut >= wl) & _near(w, cut)))
    switch_tie = allowed & (_near(w, p['MK-NonResBkg-VWmin']) | _near(w, p['MK-NonResBkg-VWmax']))
    angular_tie = native & (_near(w, wl) | _near(w, wh) | _near(q2, ql) | _near(q2, qh))
    return allowed, cut_tie | switch_tie | angular_tie


def _registry(key, current, inactive):
    # One XML value feeds each parent/provider use of a shared control.
    if key in ('AnomMagnMoment-P', 'AnomMagnMoment-N', 'EL-Mv', 'Galster-Gen-p'):
        owner = PROVIDERS['CCElastic']
        dependencies = (PROVIDERS['CCFormFactorsAlg'],)
        if current == 'NC':
            dependencies += (PROVIDERS['EMFormFactorsAlg'],)
    elif key in ('QEL-FA0', 'QEL-Ma'):
        owner = PROVIDERS['CCAxial']
        dependencies = (PROVIDERS['CCFormFactorsAlg'],)
        if key == 'QEL-FA0':
            dependencies += (ALGORITHM+'/'+CONFIGURATION,)
    else:
        owner = ALGORITHM+'/'+CONFIGURATION
        dependencies = ()
    return Parameter(owner, 'resolved XML', key, activity='inactive' if key in inactive else 'active',
                     dependencies=dependencies)


@dataclass(frozen=True)
class CompiledMK(CompiledModel):
    requires_checked_composition = True
    prediction_kernel: object = None
    refinement_kernel: object = None
    inactive_parameters: tuple = ()
    parameter_registry: tuple = ()

    def raw_prediction(self, parameters, points):
        p, x = self._validate(parameters, points)
        return self.prediction_kernel(p, x)

    def _prediction(self, parameters, points):
        fine = self.prediction_kernel(parameters, points)
        status, grad, error = fine.value_status, fine.gradient_status, fine.errors
        if self.refinement_kernel is not None:
            coarse = self.refinement_kernel(parameters, points)
            usable = (status <= Status.PHYSICAL_ZERO) & (coarse.value_status <= Status.PHYSICAL_ZERO)
            error = jnp.where(usable, jnp.abs(fine.values-coarse.values), jnp.nan)
            budget = self.numerics.relative_tolerance*jnp.maximum(jnp.abs(fine.values), VALUE_FLOOR)
            status = jnp.where((status <= Status.PHYSICAL_ZERO) & ~usable, coarse.value_status, status)
            status = jnp.where(usable & (~jnp.isfinite(error) | (error > budget)), Status.NONCONVERGED, status)
            grad = jnp.where((grad <= Status.PHYSICAL_ZERO)
                             & (coarse.gradient_status == Status.UNDEFINED_DERIVATIVE),
                             Status.UNDEFINED_DERIVATIVE, grad)
        grad = jnp.where((grad == Status.UNQUALIFIED) & (status == Status.OK), Status.OK, grad)
        usable = (status <= Status.PHYSICAL_ZERO) | (status == Status.UNQUALIFIED)
        return Prediction(fine.values, status, jnp.where(usable, grad, status), error)

    def _derivatives(self, parameters, points):
        if (len(set(self.free_parameters)) != len(self.free_parameters)
                or not set(self.free_parameters) <= set(self.parameter_names)-set(self.inactive_parameters)):
            raise ValueError('Select unique structurally active MK XML coordinates')
        p, x = self._validate(parameters, points)
        prediction = self._prediction(p, x)
        if not bool(jnp.all(prediction.gradient_status <= Status.PHYSICAL_ZERO)):
            raise ValueError('Derivative unavailable for this MK status or anchor')
        value = prediction.total
        if not self.free_parameters:
            return value, jnp.zeros((len(x), 0), dtype=jnp.float64)
        vector = jnp.asarray([p[key] for key in self.free_parameters])

        def differentiate(kernel):
            return jax.jacfwd(lambda v: kernel({**p, **dict(zip(self.free_parameters, v))}, x))(vector)

        fine = self._checked_derivative(differentiate(self.kernel), None)
        if self.coarse_kernel is not None:
            coarse = differentiate(self.coarse_kernel)
            budget = GATE_DERIVATIVE*jnp.maximum(jnp.abs(value), VALUE_FLOOR)
            if not bool(jnp.all(jnp.isfinite(coarse)
                                & (jnp.abs(fine-coarse) <= budget[:, None]))):
                raise ValueError('Value-scaled MK derivative refinement did not converge')
        return value, fine

    def jacobian(self, parameters, points):
        return self._derivatives(parameters, points)[1]

    def jvp(self, parameters, points, direction):
        value, jac = self._derivatives(parameters, points)
        direction = jnp.asarray(direction, dtype=jnp.float64)
        if direction.shape != (len(self.free_parameters),) or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        return value, self._checked_derivative(jac @ direction, None)

    def vjp(self, parameters, points, cotangent):
        value, jac = self._derivatives(parameters, points)
        cotangent = jnp.asarray(cotangent, dtype=jnp.float64)
        if cotangent.shape != value.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        return value, self._checked_derivative(cotangent @ jac, None)


def compile_mk(spec, *, interaction, observable, numerics=None, free_parameters=None):
    """Bind the retained MK NoPauliBlock provider graph to one native SPP channel."""
    if 'nuclear_profile' in spec:
        from .res_nuclear import compile_nuclear_res
        return compile_nuclear_res(spec, interaction=interaction, observable=observable, numerics=numerics,
                                   free_parameters=free_parameters)
    if not jax.config.x64_enabled:
        raise ValueError('MK resonance requires JAX x64')
    if set(spec) != FIELDS or type(spec['schema_version']) is not int or spec['schema_version'] != 1:
        raise ValueError('Exact version-1 MK manifest required')
    if (spec['algorithm'], spec['configuration']) != (ALGORITHM, CONFIGURATION):
        raise NotImplementedError('Only MKSPPPXSec2020/NoPauliBlock is supported')
    if not isinstance(spec['reference_profile'], str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit MK reference profile required')
    if observable not in OBSERVABLES or observable != spec['observable']:
        raise NotImplementedError('Only the declared free MK density or outgoing point is supported')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    binding = spec['interaction']
    if set(binding) != {'channel', 'probe', 'current', 'hit'}:
        raise ValueError('Explicit native MK SPP channel binding required')
    channel, probe = binding['channel'], interaction.probe_pdg
    current, hit = mk.channel_info(channel, probe)
    target = Target(hit, 1, int(hit == 2212), 'nucleon')
    if (interaction.process != 'SPP' or interaction.native_channel != f'spp:{channel}'
            or interaction.current.value != current or interaction.hit_pdg != hit
            or interaction.target != target
            or dict(binding) != dict(channel=channel, probe=probe, current=current, hit=hit)):
        raise ValueError('Explicit matching free-hit MK SPP interaction required')
    if dict(spec['providers']) != PROVIDERS:
        raise NotImplementedError('Only the sealed MK helicity and form-factor providers are supported')
    selectors = spec['selectors']
    if dict(selectors) != SELECTORS or any(type(value) is not bool for value in selectors.values()):
        raise NotImplementedError('Only the sealed ordinary, no-Pauli, free-hit MK selectors are supported')
    c = mk.Constants()
    constants = dict(spec['constants'])
    for key in ('masses', 'widths'):
        constants[key] = tuple(constants.get(key, ()))
    if constants != c._asdict():
        raise ValueError('Pinned native MK mass and width constants required')
    assets = spec['assets']
    if (set(assets) != {'branching', 'branching_sha256'} or assets['branching_sha256'] != BRANCHING_SHA256
            or _digest(assets['branching']) != BRANCHING_SHA256):
        raise ValueError('Pinned native PDG N-pion branching data required')
    branching = tuple(assets['branching'])

    nominal = dict(spec['parameters'])
    if set(nominal) != set(PARAMETERS) or any(
            type(v) not in (int, float) or not math.isfinite(v) for v in nominal.values()):
        raise ValueError('Complete finite 29-coordinate MK XML closure required')
    keys = mk.parameter_keys(current)
    inactive = tuple(key for key in PARAMETERS if key not in keys)
    selected = tuple(key for key in PARAMETERS if key in keys) if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= set(keys):
        raise ValueError('Select unique structurally active MK XML coordinates')
    policy = Numerics(order=32, relative_tolerance=GATE_VALUE)
    if numerics is None:
        numerics = policy
    elif not isinstance(numerics, Numerics) or numerics.order != 32 or numerics.relative_tolerance > GATE_VALUE:
        raise ValueError('Only the retained 32/64 pion rules and unchanged or tighter gates are supported')
    measure_axes = {
        ANGULAR: ('W', 'Q2', 'costheta_pi', 'phi_pi'), AZIMUTH: ('W', 'Q2', 'costheta_pi'),
        WQ2: ('W', 'Q2'), OUTGOING: ('Eprime', 'costheta'),
    }[observable]
    point_axes = ('energy_GeV',)+tuple({'W': 'W_GeV', 'Q2': 'Q2_GeV2', 'Eprime': 'Eprime_GeV',
                                      'phi_pi': 'phi_pi_rad'}.get(key, key) for key in measure_axes)
    measure = Measure(measure_axes, 'GeV^-3' if observable == OUTGOING else 'GeV^-5', 'per_nucleon',
                      support_description='Free stationary MK SPP in its explicit native or outgoing chart')
    anchors = tuple(tuple(row) for row in spec['anchors'])
    if not anchors or any(len(row) != len(point_axes) or any(
            type(v) not in (int, float) or not math.isfinite(v) for v in row) for row in anchors):
        raise ValueError('Explicit finite MK anchor rows required')
    certified = _digest(spec) in QUALIFIED
    opts = dict(channel=channel, probe=probe, branching=branching, constants=c)
    final_mass = mk.LEPTON_MASSES[abs(probe)] if current == 'CC' else 0.

    def build(order):
        @jax.jit
        def predict(parameters, points):
            p = {key: parameters[key] for key in keys}
            valid_parameters = _parameters_valid(p, current)
            on_vector = certified & jnp.all(jnp.asarray([parameters[key] == nominal[key] for key in PARAMETERS]))

            def row_predict(row):
                energy = row[0]
                valid = valid_parameters & jnp.all(jnp.isfinite(row)) & (energy > 0)
                singular = jnp.asarray(False)
                angle_tie = jnp.asarray(False)
                if observable == OUTGOING:
                    eprime, cosine = row[1:]
                    valid &= (eprime >= 0) & (jnp.abs(cosine) <= 1)
                    singular = eprime == final_mass
                    w, q2, _ = outgoing.to_wq2(energy, eprime, cosine, final_mass=final_mass, constants=c)
                    mapped = (eprime > final_mass) & jnp.isfinite(w) & jnp.isfinite(q2) & (q2 >= 0)
                    value = outgoing.density(p, energy, eprime, cosine, pion_order=order, **opts)
                else:
                    w, q2 = row[1:3]
                    valid &= (w > 0) & (q2 >= 0)
                    mapped = jnp.asarray(True)
                    if observable in (ANGULAR, AZIMUTH):
                        cosine = row[3]
                        valid &= jnp.abs(cosine) <= 1
                        angle_tie = jnp.abs(cosine) == 1
                        phi = row[4] if observable == ANGULAR else None
                        value = mk.density(p, energy, w, q2, cosine, phi=phi, **opts)
                    else:
                        value = mk.inclusive_density(p, energy, w, q2, pion_order=order, **opts)
                allowed, tie = _support(p, energy, w, q2, final_mass, c)
                tie = mapped & (tie | (allowed & angle_tie))
                zero = (~mapped | ~allowed) & (value == 0)
                on_row = on_vector & jnp.any(jnp.all(row == jnp.asarray(anchors), axis=1))
                status = jnp.where(~valid, Status.INVALID_INPUT,
                    jnp.where(singular | (tie & ~jnp.isfinite(value)), Status.UNSUPPORTED,
                    jnp.where(~jnp.isfinite(value), Status.NONCONVERGED,
                    jnp.where(zero, Status.PHYSICAL_ZERO,
                              jnp.where(on_row & (value > 0), Status.OK, Status.UNQUALIFIED)))))
                usable = (status <= Status.PHYSICAL_ZERO) | (status == Status.UNQUALIFIED)
                gradient = jnp.where(usable, jnp.where(tie, Status.UNDEFINED_DERIVATIVE,
                    jnp.where(zero, Status.PHYSICAL_ZERO, Status.UNQUALIFIED)), status)
                return jnp.where(usable, value, jnp.nan), status, gradient

            values, status, gradient = jax.lax.map(row_predict, points)
            return Prediction(values[None, :], status[None, :], gradient[None, :],
                              jnp.full((1, values.size), jnp.nan))
        return predict

    fine = build(64)
    coarse = build(32) if observable in (WQ2, OUTGOING) else None
    return CompiledMK(ALGORITHM, CONFIGURATION, spec['reference_profile'], interaction, observable,
        point_axes, measure, PARAMETERS, selected, lambda p, x: fine(p, x).values[0],
        (lambda p, x: coarse(p, x).values[0]) if coarse is not None else None, numerics,
        prediction_kernel=fine, refinement_kernel=coarse, inactive_parameters=inactive,
        parameter_registry=tuple(_registry(key, current, inactive) for key in PARAMETERS))
