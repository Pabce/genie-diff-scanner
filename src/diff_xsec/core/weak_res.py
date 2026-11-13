"""Checked free stationary Rein–Sehgal and Berger–Sehgal resonance profiles."""
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .compiled import CompiledModel, Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction, Status, Target
from ..models import res_bskln as bs, res_em, res_weak as rs

RS = 'genie::ReinSehgalRESPXSec'
BRS = 'genie::BergerSehgalRESPXSec2014'
DENSITY = 'd2Sigma_dW_dQ2'
TOTAL = 'resonance_total'
VALUE_GATE = 2e-6
DERIVATIVE_GATE = 2e-5
VALUE_FLOOR = 1e-24
PROFILES = {
    'RS': (RS, 'NoPauliBlock', None, {}),
    'BRS': (BRS, 'NoPauliBlock', bs.Profile(), {}),
    'BRS-I': (BRS, 'SaritaSchwinger-TypeI-NoPauliBlock',
              bs.Profile('BRS', 'SaritaSchwinger', 'SaritaSchwinger'), {}),
    'BRS-II': (BRS, 'SaritaSchwinger-TypeII-NoPauliBlock',
               bs.Profile('BRS', 'SaritaSchwinger', 'SaritaSchwinger'), {}),
    'BRS-Dipole': (BRS, 'NoPauliBlock', bs.Profile('BRS', 'Dipole', 'Dipole'),
                  {'minibooneGA': False, 'minibooneGV': False,
                   'GASaritaSchwinger': False, 'GVSaritaSchwinger': False}),
}
TAU = {16: '9c3fff507062b2b299f4ccce3b1ed9ff99c55118eadad7839bf2c969d82f6574',
       -16: '7611b7c143ac3c8060f2f191e179d64cd8d9ae0de7303d2db4cccb22adcfb40e'}
FIELDS = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'profile',
          'observable', 'interaction', 'resonance', 'parameters', 'providers', 'selectors',
          'constants', 'assets', 'anchors'}
QUALIFIED = frozenset({
    '1402ab553e8a76f28407cec98ba7a4c0efe2357453a40f7161615c154176bd77',
    '1f1ae5d50926fd33ed467c22336a0d5c99f537bf32962ac363ab3f3dc7c6b9e2',
    'a92e8267ada8ad935f4247dbb0e1ff567ca0c33206843708ab39b70574d212c2',
    '149daeb33ac6095e9e7af025bc42f04c8530448b1e706560540b2f12caecbeb5',
    'ebf707192f354f4fff7f24982149e2bc9a98cdcb410bb28e125d287317bffcd1',
    '052786d57081e57980c010b30b34a1bd35e593d0d5267851702d04f93551ae95',
    '60bf1a0f75790d5fcef4d2ad8f44617424b565bcfc866b43b39ba18f7b707ea2',
    'b8c64d669fafe97f5cd2785417ab505d1003a8e767f6ab03539157afae6da2c8',
    '8d871405ea8a74f2e5517a9ed5d72f21609a1559a01f291896f812af2f0a6e73',
    '78a09a09de0c74ce2918d5aa3d64e3c29ea1550f4fdce4d580a902806ae0f89f',
    'f4950962d78292aba721b7ad6d50c50d39645afc33db2e0aa07cb780460f4d3c',
    '137b86124e7d82d0cc9999c7cf48cb43542a515f71a3110c0e4c669aa007984f',
    '82956a7e605e8affbff23c1b5f14082e34a17b8d35f640279a44636d0e439cc5',
    '487639106bcd69c7ad6d948701f9d1104daef1246a02d02471f1cf6aaa07d266',
    '5d922da2c84068921ad75421f75e51d2aeba959d2d702440ddbb7329990b58e5',
    '0173c573341af6ae8e4ed99e4b319acacd3d2010a66c7cd23b526ab7662d2e8e',
    '1510ecee3882d43902dfdf32c42c6b6466afd7840a7ed819f4e1d9a007a7af71',
})


def _digest(spec):
    asset = {key: value for key, value in spec['assets'].items() if key != 'path'}
    return hashlib.sha256(json.dumps({**spec, 'assets': asset}, sort_keys=True, default=dict).encode()).hexdigest()


def _tau_asset(asset, probe, required, root):
    if not required:
        if asset:
            raise ValueError('Only RS charged-current tau requires a reduction table')
        return None
    if (set(asset) != {'path', 'sha256', 'probe'} or asset['sha256'] != TAU[probe]
            or asset['probe'] != probe or not isinstance(asset['path'], str) or not asset['path']):
        raise ValueError('Explicit signed native RS tau reduction table required')
    path = (Path.cwd() if root is None else Path(root)) / asset['path']
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != asset['sha256']:
        raise ValueError('RS tau reduction table hash mismatch')
    table = np.loadtxt(io.BytesIO(data)).T
    if (table.ndim != 2 or table.shape[0] != 2 or table.shape[1] < 4
            or not np.isfinite(table).all() or not (np.diff(table[0]) > 0).all()):
        raise ValueError('Malformed native RS tau reduction table')
    return tuple(map(jnp.asarray, table))


def _topology(p, c, resonance, count):
    mass, width = c.masses[resonance], c.widths[resonance]
    high = mass+p[rs.WIDTH_KEYS[res_em.INDEX[resonance]]]*width
    count_coordinate = (high-.001)/width+.5
    matched = (1000*jnp.floor(count_coordinate)+1 == count) & (high > .001)

    def near(a, b):
        return jnp.abs(a-b) <= 8*jnp.finfo(jnp.float64).eps*jnp.maximum(1., jnp.abs(b))

    count_tie = near(count_coordinate, jnp.round(count_coordinate))
    mean = (c.proton_mass+c.neutron_mass)/2
    pion = False
    for crossing in (mean-c.neutral_pion_mass, mean+c.neutral_pion_mass):
        spacing = jnp.where(high > .001, high-.001, 1.)
        index = jnp.round((crossing-.001)*(count-1)/spacing)
        knot = .001+(high-.001)*index/(count-1)
        pion = pion | ((index >= 0) & (index < count) & near(knot, crossing))
    return matched, count_tie | pion


def _total_geometry(p, c, energy, current, probe, hit, resonance):
    m = c.proton_mass if hit == 2212 else c.neutron_mass
    ml = rs.LEPTON_MASSES[abs(probe)] if current == 'CC' else 0.
    safe_energy = jnp.where(energy > 0, energy, 1.)
    root = jnp.sqrt(m*m+2*m*safe_energy)
    lower = c.neutron_mass+c.photon_test+c.small_number
    angular_upper = root-ml-c.small_number
    q_at_max_w = -ml*ml+2*m*safe_energy*ml/root
    min_lepton = (c.q2_min+ml*ml)/(4*safe_energy)+safe_energy*ml*ml/(c.q2_min+ml*ml)
    cut_w2 = m*m+2*m*(safe_energy-min_lepton)-c.q2_min
    cut_w = jnp.sqrt(jnp.maximum(cut_w2, 0.))
    angular_upper = jnp.minimum(angular_upper, jnp.where(c.q2_min > q_at_max_w, cut_w, angular_upper))
    upper = jnp.minimum(angular_upper, jnp.minimum(p['Wcut'], _width_cap(p, c, resonance)))
    threshold = jnp.maximum(0., (((c.proton_mass+c.neutron_mass)/2+c.photon_test+ml)**2-m*m)/(2*m))
    return lower, upper, angular_upper, energy > threshold


def _width_cap(p, c, resonance):
    own = p[rs.WIDTH_KEYS[res_em.INDEX[resonance]]]
    general = p[rs.WIDTH_KEYS[1]]
    return c.masses[resonance]+jnp.minimum(own, general)*c.widths[resonance]


@dataclass(frozen=True)
class CompiledWeakRes(CompiledModel):
    requires_checked_composition = True
    prediction_kernel: object = None
    coarse_prediction_kernel: object = None
    inactive_parameters: tuple = ()
    parameter_registry: tuple = ()

    def raw_prediction(self, parameters, points):
        p, x = self._validate(parameters, points)
        return self.prediction_kernel(p, x)

    def _prediction(self, parameters, points):
        fine = self.prediction_kernel(parameters, points)
        status, gradient, error = fine.value_status, fine.gradient_status, fine.errors
        if self.coarse_prediction_kernel is not None:
            coarse = self.coarse_prediction_kernel(parameters, points)
            valid = (status <= Status.PHYSICAL_ZERO) & (coarse.value_status <= Status.PHYSICAL_ZERO)
            error = jnp.where(valid, jnp.abs(fine.values-coarse.values), jnp.nan)
            budget = self.numerics.relative_tolerance*jnp.maximum(jnp.abs(fine.values), VALUE_FLOOR)
            status = jnp.where((status <= Status.PHYSICAL_ZERO) & ~valid, coarse.value_status, status)
            status = jnp.where(valid & (~jnp.isfinite(error) | (error > budget)), Status.NONCONVERGED, status)
            gradient = jnp.where((gradient <= Status.PHYSICAL_ZERO)
                                 & (coarse.gradient_status == Status.UNDEFINED_DERIVATIVE),
                                 Status.UNDEFINED_DERIVATIVE, gradient)
        gradient = jnp.where((gradient == Status.UNQUALIFIED) & (status == Status.OK), Status.OK, gradient)
        gradient = jnp.where((status > Status.PHYSICAL_ZERO)
                             & (gradient != Status.UNDEFINED_DERIVATIVE), status, gradient)
        return Prediction(fine.values, status, gradient, error)

    def _selected(self, parameters, points):
        if (len(set(self.free_parameters)) != len(self.free_parameters)
                or not set(self.free_parameters) <= set(self.parameter_names)-set(self.inactive_parameters)):
            raise ValueError('Select unique structurally active weak RES XML coordinates')
        return super()._selected(parameters, points)

    @staticmethod
    def _budget(value):
        return DERIVATIVE_GATE*jnp.maximum(jnp.abs(value), VALUE_FLOOR)

    def _refined(self, fine, coarse=None, budget=None):
        if coarse is not None and not bool(jnp.all(jnp.isfinite(coarse) & (jnp.abs(fine-coarse) <= budget))):
            raise ValueError('Value-scaled weak RES derivative refinement did not converge')
        return self._checked_derivative(fine, None)

    def jacobian(self, parameters, points):
        fine, vector, coarse = self._selected(parameters, points)
        jacobian = jax.jacfwd(fine)(vector)
        if coarse is None:
            return self._refined(jacobian)
        return self._refined(jacobian, jax.jacfwd(coarse)(vector), self._budget(fine(vector))[:, None])

    def jvp(self, parameters, points, direction):
        fine, vector, coarse = self._selected(parameters, points)
        direction = jnp.asarray(direction, dtype=jnp.float64)
        if direction.shape != vector.shape or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        value, tangent = jax.jvp(fine, (vector,), (direction,))
        if coarse is None:
            return value, self._refined(tangent)
        previous = jax.jvp(coarse, (vector,), (direction,))[1]
        return value, self._refined(tangent, previous, self._budget(value)*jnp.sum(jnp.abs(direction)))

    def vjp(self, parameters, points, cotangent):
        fine, vector, coarse = self._selected(parameters, points)
        value = fine(vector)
        cotangent = jnp.asarray(cotangent, dtype=jnp.float64)
        if cotangent.shape != value.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        result = cotangent @ jax.jacfwd(fine)(vector)
        if coarse is None:
            return value, self._refined(result)
        previous = cotangent @ jax.jacfwd(coarse)(vector)
        return value, self._refined(result, previous, jnp.dot(jnp.abs(cotangent), self._budget(value)))


def compile_weak_res(spec, *, interaction, observable, numerics=None, free_parameters=None, asset_root=None):
    """Compile a single explicitly selected free hit and resonance."""
    if spec['algorithm'] == RS and isinstance(interaction, Interaction) and interaction.current == Current.EM:
        from .res_rs_em import compile_rs_em
        return compile_rs_em(spec, interaction=interaction, observable=observable, numerics=numerics,
                             free_parameters=free_parameters)
    if 'nuclear_profile' in spec:
        from .res_nuclear import compile_nuclear_res
        return compile_nuclear_res(spec, interaction=interaction, observable=observable, numerics=numerics,
                                   free_parameters=free_parameters, asset_root=asset_root)
    if not jax.config.x64_enabled:
        raise ValueError('Weak resonance requires JAX x64')
    if set(spec) != FIELDS or type(spec['schema_version']) is not int or spec['schema_version'] != 1:
        raise ValueError('Exact version-1 weak RES manifest required')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    if observable not in (DENSITY, TOTAL) or observable != spec['observable']:
        raise NotImplementedError('Only the declared free density or deterministic resonance total is supported')
    name = spec['profile']
    if name not in PROFILES:
        raise NotImplementedError('Unsupported named weak RES profile')
    algorithm, config, profile, overrides = PROFILES[name]
    if (spec['algorithm'], spec['configuration']) != (algorithm, config):
        raise ValueError('Explicit native factory and profile must agree')
    if not isinstance(spec['reference_profile'], str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit reference profile required')
    current, probe, hit = interaction.current.value, interaction.probe_pdg, interaction.hit_pdg
    resonance = spec['resonance']
    rs._selectors(current, probe, hit, resonance)
    target = Target(hit, 1, int(hit == 2212), 'nucleon')
    if (interaction.process != 'RES' or interaction.target != target
            or interaction.native_channel != f'resonance:{resonance}'
            or dict(spec['interaction']) != dict(current=current, probe=probe, hit=hit)):
        raise ValueError('Explicit matching free-hit RES interaction and resonance required')
    providers = {'helicity': 'genie::RSHelicityAmplModel'+(
                    'CC' if current == 'CC' else 'NCp' if hit == 2212 else 'NCn')+'/Default',
                 'integrator': 'genie::ReinSehgalRESXSecFast/NoPauliBlock'}
    if dict(spec['providers']) != providers:
        raise NotImplementedError('Only the recorded helicity and free integrator providers are supported')
    selectors = spec['selectors']
    if (set(selectors) != {'assume_free_nucleon', 'form_factors', 'registry_overrides'}
            or selectors['assume_free_nucleon'] is not True
            or dict(selectors['registry_overrides']) != overrides
            or any(type(value) is not bool for value in selectors['registry_overrides'].values())):
        raise NotImplementedError('Explicit native free-hit selectors and overrides required')
    expected_factors = (dict(lepton_model='RS', vector_model='Dipole', axial_model='Dipole')
                        if profile is None else vars(profile))
    if dict(selectors['form_factors']) != expected_factors:
        raise NotImplementedError('Form-factor selectors must match the recorded profile')

    c = rs.Constants()
    normalized_constants = dict(spec['constants'])
    for key in ('masses', 'widths'):
        normalized_constants[key] = tuple(normalized_constants.get(key, ()))
    if normalized_constants != c._asdict():
        raise ValueError('The pinned native weak RES constants are required')
    model = rs if profile is None else bs
    names = rs.parameter_keys(current) if profile is None else bs.parameter_keys(current, profile)
    nominal = dict(spec['parameters'])
    if set(nominal) != set(names) or any(type(v) not in (int, float) or not math.isfinite(v) for v in nominal.values()):
        raise ValueError('Complete finite weak RES XML controls required')
    positive = ('RES-Omega', 'RES-Ma', 'RES-Mv', 'Wcut', *rs.WIDTH_KEYS)
    if any(nominal[key] <= 0 for key in positive) or ('RES-Mb' in nominal and nominal['RES-Mb'] <= 0):
        raise ValueError('Positive weak RES geometry and form-factor defaults required')
    counts = rs.normalization_counts(nominal, c)
    if any(count < 3 or count > 25001 for count in counts):
        raise NotImplementedError('Native Simpson topology outside the retained preparation bound')
    ir = res_em.INDEX[resonance]
    inactive = tuple(key for key in rs.WIDTH_KEYS if key not in (rs.WIDTH_KEYS[ir], rs.WIDTH_KEYS[1]))
    active = set(names)-set(inactive)
    selected = tuple(key for key in names if key in active) if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= active:
        raise ValueError('Select unique structurally active weak RES XML coordinates')
    registry = tuple(Parameter(providers['helicity'] if key == 'WeinbergAngle' else algorithm+'/'+config,
                               'resolved XML', key, activity='active' if key in active else 'inactive')
                     for key in names)
    binned = observable == TOTAL
    policy = Numerics(order=48, relative_tolerance=VALUE_GATE)
    if numerics is None:
        numerics = policy
    elif not isinstance(numerics, Numerics) or numerics.order != 48 or numerics.relative_tolerance > VALUE_GATE:
        raise ValueError('Only the retained 48/80 rules and unchanged or tighter gates are supported')
    coordinates = ('energy_GeV',) if binned else ('energy_GeV', 'W_GeV', 'Q2_GeV2')
    anchors = tuple(tuple(row) for row in spec['anchors'])
    if not anchors or any(len(row) != len(coordinates) or any(type(v) not in (int, float)
                            or not math.isfinite(v) for v in row) for row in anchors):
        raise ValueError('Explicit finite weak RES anchor rows required')
    tau_required = model is rs and current == 'CC' and abs(probe) == 16
    tau = _tau_asset(spec['assets'], probe, tau_required, asset_root)
    extra = {'tau_table': tau} if model is rs else {'profile': profile}
    options = dict(current=current, probe=probe, hit=hit, resonance=resonance, counts=counts,
                   constants=c, **extra)
    certified = _digest(spec) in QUALIFIED
    forbidden = current == 'CC' and not rs.DELTA[resonance] and (
        (probe > 0 and hit == 2212) or (probe < 0 and hit == 2112))
    measure = Measure(() if binned else ('W', 'Q2'), 'GeV^-2' if binned else 'GeV^-5', 'per_nucleon',
                      kind='total' if binned else 'density',
                      support_description='Stationary free hit, single resonance, ordinary-density measure')

    def build(order):
        @jax.jit
        def predict(p, points):
            matched, topology_tie = _topology(p, c, resonance, counts[resonance])
            on_vector = certified & jnp.all(jnp.asarray([p[key] == nominal[key] for key in names]))
            cap = _width_cap(p, c, resonance)
            widths_tie = (ir != 1) & (p[rs.WIDTH_KEYS[ir]] == p[rs.WIDTH_KEYS[1]])

            def row_predict(row):
                energy = row[0]
                angular_tie = False
                if binned:
                    valid = rs._valid(p, c, energy, 1.2, .2)
                    value = model.integral(p, energy, w_order=order, q_order=order, **options)
                    low, upper, angular, above = _total_geometry(p, c, energy, current, probe, hit, resonance)
                    empty = (~above | (upper <= low)) | forbidden
                    live_upper = jnp.minimum(p['Wcut'], cap)
                    boundary_tie = (~empty & (live_upper <= angular)
                                    & ((p['Wcut'] == cap) | (widths_tie & (cap <= p['Wcut']))
                                       | (live_upper == angular))) | (above & (upper == low))
                else:
                    w, q = row[1:]
                    valid = rs._valid(p, c, energy, w, q)
                    value = model.density(p, energy, w, q, **options)
                    allowed = rs.support(c, energy, w, q, current=current, probe=probe, hit=hit)
                    empty = (~allowed | (w >= p['Wcut']) | (w > cap)) | forbidden
                    boundary_tie = allowed & (not forbidden) & (
                        ((w == p['Wcut']) & (w <= cap)) | ((w == cap) & (w < p['Wcut'])))
                    if model is bs:
                        angular_tie = bs._angular_boundary(p, c, energy, w, q, current=current,
                                                           probe=probe, hit=hit, resonance=resonance)
                if 'RES-Mb' in names:
                    valid &= p['RES-Mb'] > 0
                on_row = on_vector & jnp.any(jnp.all(row == jnp.asarray(anchors), axis=1))
                zero = empty & (value == 0)
                status = jnp.where(~valid, Status.INVALID_INPUT,
                    jnp.where(~matched | angular_tie, Status.UNSUPPORTED,
                    jnp.where(~jnp.isfinite(value), Status.NONCONVERGED,
                    jnp.where(zero, Status.PHYSICAL_ZERO,
                              jnp.where(on_row & (value > 0), Status.OK, Status.UNQUALIFIED)))))
                tie = topology_tie | boundary_tie
                usable = (status <= Status.PHYSICAL_ZERO) | (status == Status.UNQUALIFIED)
                gradient = jnp.where(usable, jnp.where(tie, Status.UNDEFINED_DERIVATIVE,
                    jnp.where(zero, Status.PHYSICAL_ZERO, Status.UNQUALIFIED)), status)
                return jnp.where(usable, value, jnp.nan), status, gradient

            value, status, gradient = jax.lax.map(row_predict, points)
            return Prediction(value[None, :], status[None, :], gradient[None, :],
                              jnp.full((1, value.size), jnp.nan))

        return predict

    fine, coarse = build(80), build(48) if binned else None
    return CompiledWeakRes(algorithm, config, spec['reference_profile'], interaction, observable,
        coordinates, measure, names, selected, lambda p, x: fine(p, x).values[0],
        (lambda p, x: coarse(p, x).values[0]) if coarse is not None else None, numerics,
        prediction_kernel=fine, coarse_prediction_kernel=coarse,
        inactive_parameters=inactive, parameter_registry=registry)
