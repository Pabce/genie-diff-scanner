"""Checked ordinary Alvarez–Ruso coherent pion observables."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp

from .coherent_current import is_native_weak_mix
from .compiled import CompiledModel, Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction, Status
from ..models import coherent_ar, coherent_ar_current, coherent_ar_eikonal, coherent_ar_nucleus
from ..models import ar_embedded, coherent_ar_domains, coherent_ar_projection, coherent_ar_wrapper
from ..numerics.moving_boundary import gauss_legendre

ALGORITHM = 'genie::AlvarezRusoCOHPiPXSec'
POINT = 'd5Sigma_dEprime_dOmegaL_dOmegaPi'
OUTGOING = 'd2Sigma_dEprime_dcostheta'
TOTAL = 'full_support_total'
BIN = 'lepton_energy_angle_bin'
NATIVE_HEAD = 'b230cbdd6b35bedcd0725cd0962a9ff57d58d695'
TARGET_SHA = 'f60aa4c4d5d9a35212889a8d48f48605f1b4ffe1c95c8fa0b691e652c9db0ced'
CHARGED_LEPTON_MASS = {12: .0005109989461, 14: .1056583745, 16: 1.77686}


@lru_cache(maxsize=1)
def _catalogue(data):
    payload = json.loads(data)
    if payload['native_commit'] != NATIVE_HEAD:
        raise ValueError('Coherent target catalogue native revision mismatch')
    return payload['masses']


def target_mass(asset, target):
    if set(asset) != {'path', 'sha256'} or asset['sha256'] != TARGET_SHA:
        raise ValueError('Explicit pinned ion-mass catalogue required')
    path = Path(asset['path'])
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[3]/path
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != TARGET_SHA:
        raise ValueError('Coherent target mass asset identity mismatch')
    try:
        return float(_catalogue(data)[str(target.pdg)])
    except KeyError:
        raise NotImplementedError('Target mass absent from the pinned native ion catalogue') from None


@dataclass(frozen=True)
class CoherentARNumerics(Numerics):
    order: int = 16
    fine_order: int = 24
    relative_tolerance: float = 3e-6
    absolute_tolerance: float = 1e-28
    transfer_orders: tuple[int, int] = (48, 72)
    polar_orders: tuple[int, int] = (64, 96)
    adaptive: bool = True
    max_energy_panels: int = 96
    seed_energy_panels: int = 2
    energy_error_fraction: float = .25

    def __post_init__(self):
        super().__post_init__()
        if (type(self.adaptive) is not bool or type(self.max_energy_panels) is not int
                or type(self.seed_energy_panels) is not int or self.seed_energy_panels < 1
                or self.max_energy_panels < 9 * self.seed_energy_panels):
            raise ValueError('Explicit AR energy policy with budget for the complete seeded chart required')
        if (type(self.energy_error_fraction) not in (int, float) or not math.isfinite(self.energy_error_fraction)
                or not 0 < self.energy_error_fraction <= .5):
            raise ValueError('Each embedded energy check may use at most half the combined error budget')
        for pair in ((self.order, self.fine_order), self.transfer_orders, self.polar_orders):
            if (not isinstance(pair, tuple) or len(pair) != 2 or
                    any(type(n) is not int for n in pair) or not 4 <= pair[0] < pair[1] <= 128):
                raise ValueError('Increasing coherent AR rule orders in [4,128] required')


@dataclass(frozen=True)
class CompiledCoherentAR(CompiledModel):
    requires_checked_composition = True
    fine_prediction: object = None
    coarse_prediction: object = None
    parameter_registry: tuple = ()

    def raw_prediction(self, parameters, points):
        p, x = self._validate(parameters, points)
        return self.fine_prediction(p, x)

    def _prediction(self, parameters, points):
        fine = self.fine_prediction(parameters, points)
        status, error = fine.value_status, fine.errors
        if self.coarse_prediction is not None:
            coarse = self.coarse_prediction(parameters, points)
            status, error = _checked_refinement(fine, coarse, self.numerics,
                                                self.observable == TOTAL and self.numerics.adaptive)
        # XML space is empty. These operators do not claim a kinematic derivative.
        return Prediction(fine.values, status, status, error)

    def _empty_value(self, parameters, points):
        if self.free_parameters or self.parameter_names:
            raise ValueError('Alvarez–Ruso owns no active continuous XML controls')
        result = self.evaluate(parameters, points)
        if not bool(jnp.all(result.gradient_status <= Status.PHYSICAL_ZERO)):
            raise ValueError('Derivative unavailable for invalid or nonconverged prediction')
        return result.total

    def jacobian(self, parameters, points):
        value = self._empty_value(parameters, points)
        return jnp.empty((*value.shape, 0), dtype=value.dtype)

    def jvp(self, parameters, points, direction):
        if jnp.asarray(direction).shape != (0,):
            raise ValueError('Alvarez–Ruso requires an empty XML direction')
        value = self._empty_value(parameters, points)
        return value, jnp.zeros_like(value)

    def vjp(self, parameters, points, cotangent):
        value = self._empty_value(parameters, points)
        cotangent = jnp.asarray(cotangent)
        if cotangent.shape != value.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match finite prediction points')
        return value, jnp.empty(0, dtype=value.dtype)


def _checked_refinement(fine, coarse, numerics, embedded):
    error = jnp.abs(fine.values - coarse.values)
    if embedded:
        error += fine.errors + coarse.errors
    budget = numerics.absolute_tolerance + numerics.relative_tolerance * jnp.abs(fine.values)
    regular = (coarse.value_status <= Status.PHYSICAL_ZERO) & jnp.isfinite(error) & (error <= budget)
    status = jnp.where((fine.value_status <= Status.PHYSICAL_ZERO) & ~regular,
                       Status.NONCONVERGED, fine.value_status)
    return status, error


def _adaptive_inputs(numerics, physical, fine):
    transfer = gauss_legendre(numerics.transfer_orders[fine])
    options = dict(physical, polar_rule=gauss_legendre(numerics.polar_orders[fine]))
    policy = dict(max_panels=numerics.max_energy_panels, seed_panels=numerics.seed_energy_panels,
                  relative_tolerance=numerics.relative_tolerance * numerics.energy_error_fraction,
                  absolute_tolerance=numerics.absolute_tolerance * numerics.energy_error_fraction)
    return transfer, options, policy


def _physical_options(interaction, mass):
    optics = coherent_ar_eikonal.Constants(hbar=.19733, nucleon_mass=4.7581145644352096,
                                           charged_pion_mass=.7072932650889372,
                                           delta_mass=6.243348705214615, rho0=.17, fstar=2.13)
    direct = coherent_ar_current.Constants(optical=optics, axial_mass_nucleon_GeV=1.,
                vector_mass_nucleon_GeV=.84, axial_mass_delta_GeV=1.28, vector_mass_delta_GeV=.73,
                axial_coupling=1.267, ca5_a=-1.21, ca5_b=2., pion_decay_constant=.47129174479298636,
                sin_weinberg=.47717921300065247)
    wrapper = coherent_ar_wrapper.Constants(nucleon_mass=.938918747, pion_mass=.13957018,
                neutral_pion_mass=.1349766, epsilon=1e-6, cm2=2.5681894626911321e27)
    electroweak = coherent_ar.Electroweak(gf_fermi_units=4.5418210557671008e-7,
                                         cos_cabibbo=.97400000089432637)
    cc = interaction.current == Current.CC
    lepton = CHARGED_LEPTON_MASS[abs(interaction.probe_pdg)] if cc else 0.
    pion = optics.charged_pion_mass if cc else .68401459484112903
    target = interaction.target
    return dict(mass_number=target.A, charge=target.Z, current=interaction.current.value,
                probe_sign=1 if interaction.probe_pdg > 0 else -1, target_mass=mass,
                lepton_mass=lepton, direct_lepton_mass=lepton/optics.hbar, pion_mass=pion,
                geometry=coherent_ar_nucleus.native_geometry(target.A), constants=direct,
                electroweak=electroweak, wrapper_constants=wrapper,
                normalization_rule=gauss_legendre(128))


def compile_coherent_ar(spec, *, interaction, observable, numerics=None, free_parameters=None):
    if not jax.config.x64_enabled:
        raise ValueError('Coherent Alvarez–Ruso requires JAX x64')
    if (set(spec) != {'schema_version','algorithm','configuration','reference_profile','family_contract',
                     'parameters','selectors','assets'} or type(spec['schema_version']) is not int or
            spec['schema_version'] != 1 or spec['family_contract'] != 'heading14-ar-v1' or
            spec['algorithm'] != ALGORITHM or spec['configuration'] not in ('Default','Fast')):
        raise ValueError('Explicit heading14-ar-v1 Default or Fast manifest required')
    if not isinstance(spec['reference_profile'], str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit coherent Alvarez–Ruso reference profile required')
    if spec['parameters'] or (free_parameters is not None and tuple(free_parameters)):
        raise ValueError('No active continuous physics XML in the pinned AR path')
    configuration=spec['configuration']
    owner='genie::COHXSecAR/'+configuration
    if dict(spec['selectors']) != {'XSec-Integrator':owner,
                                  'projection':'ordinary_current_state'}:
        raise ValueError('Explicit ordinary current-state projection required')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed coherent interaction required')
    mixed = is_native_weak_mix(interaction)
    if (type(interaction.probe_pdg) is not int or abs(interaction.probe_pdg) not in CHARGED_LEPTON_MASS or (interaction.current not in (Current.CC, Current.NC) and not mixed)
            or interaction.process != 'COH' or interaction.target.kind != 'nucleus' or interaction.target.A < 2
            or interaction.hit_pdg is not None or (interaction.native_channel is not None and not mixed)):
        raise NotImplementedError('Stationary coherent pion production on native ions requires signed CC or NC')
    if set(spec['assets']) != {'target_masses'}:
        raise ValueError('Exactly one pinned ion-mass catalogue required')
    mass = target_mass(spec['assets']['target_masses'], interaction.target)
    physical = None if mixed else _physical_options(interaction, mass)
    n = CoherentARNumerics() if numerics is None else numerics
    if type(n) is not CoherentARNumerics:
        raise TypeError('Explicit CoherentARNumerics required')
    coordinates = ('energy_GeV',)
    if observable == POINT:
        coordinates += ('lepton_energy_GeV','theta_lepton','theta_pion','relative_phi')
        axes = ('Eprime','OmegaL','OmegaPi')
    elif observable == OUTGOING:
        coordinates += ('lepton_energy_GeV','cosine_lepton')
        axes = ('Eprime','cosThetaL')
    elif observable in (TOTAL,BIN):
        axes = ()
        if observable==BIN:
            coordinates += ('lepton_energy_lower_GeV','lepton_energy_upper_GeV','cosine_lower','cosine_upper')
    else:
        raise NotImplementedError('Unknown ordinary Alvarez–Ruso observable')

    def batch(fine):
        polar = gauss_legendre(n.polar_orders[fine])
        energy = gauss_legendre((n.order,n.fine_order)[fine])
        transfer = gauss_legendre(n.transfer_orders[fine])
        if observable == TOTAL and n.adaptive and not mixed:
            adaptive_transfer, adaptive_options, adaptive_policy = _adaptive_inputs(n, physical, fine)
        def one(row):
            if mixed:
                # The native current switch exits before wave preparation.
                valid = jnp.all(jnp.isfinite(row)) & (row[0] > 0)
                if observable == POINT:
                    valid &= (row[1] >= 0) & jnp.all((row[2:4] >= 0) & (row[2:4] <= jnp.pi))
                elif observable == OUTGOING:
                    valid &= (row[1] >= 0) & (jnp.abs(row[2]) <= 1)
                elif observable == BIN:
                    valid &= (row[1] >= 0) & (row[1] <= row[2]) & (row[3] >= -1) & (row[3] <= row[4]) & (row[4] <= 1)
                return jnp.where(valid, 0., jnp.nan), jnp.where(valid, Status.PHYSICAL_ZERO, Status.INVALID_INPUT), 0.
            if observable == POINT:
                r = coherent_ar_wrapper.density(*row,**physical)
                return r.value,r.value_status,jnp.nan
            if observable == OUTGOING:
                r = coherent_ar_projection.outgoing_density(*row,**physical,polar_rule=polar,polar_mapping='quadratic')
            elif observable == TOTAL and n.adaptive:
                r = ar_embedded.integral(row[0], adaptive_transfer, **adaptive_policy, **adaptive_options)
            else:
                r = coherent_ar_domains.integral(row[0],energy,transfer,**physical,polar_rule=polar,
                                                bounds=row[1:] if observable==BIN else None)
            return r.value,r.value_status,r.numerical_error
        @jax.jit
        def evaluate(_parameters, points):
            value,status,error = jax.lax.map(one,points)
            gradient = jnp.where(status <= Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status)
            return Prediction(value[None,:],status[None,:],gradient[None,:],error[None,:])
        return evaluate

    fine = batch(True)
    coarse = None if observable == POINT else batch(False)
    return CompiledCoherentAR(ALGORITHM,configuration,spec['reference_profile'],interaction,observable,coordinates,
                              Measure(axes,'GeV^-3' if axes else 'GeV^-2','per_nucleus',
                                      kind='density' if axes else 'integral' if observable==BIN else 'total'),(),(),
                              lambda p,x:fine(p,x).total,
                              None if coarse is None else lambda p,x:coarse(p,x).total,
                              n,fine,coarse,(
                                  Parameter(ALGORITHM+'/'+configuration,'resolved XML','UseLookupTable',kind='discrete',activity='inactive'),
                                  Parameter(owner,'resolved XML','gsl-integration-type',kind='numerical',activity='inactive'),
                                  Parameter(owner,'resolved XML','gsl-max-eval',kind='numerical',activity='inactive'),
                                  Parameter(owner,'resolved XML','gsl-relative-tolerance',kind='numerical',activity='inactive'),
                                  Parameter(owner,'resolved XML','split-integral',kind='discrete',activity='inactive')))

