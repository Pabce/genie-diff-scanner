"""Checked current-state Rein diffraction; no history-dependent native integral."""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
from .compiled import CompiledModel, Numerics
from .contracts import Current, Interaction, Measure, Prediction, Status
from ..models import diffractive_rein as point, diffractive_rein_integrals as base
from ..models import diffractive_rein_split_integrals as split
from ..models.inelastic_phase_space import Constants as PhaseConstants

ALGORITHM = 'genie::ReinDFRPXSec'
POINT = 'd3Sigma_dxdy_dt'
TOTAL = 'current_state_total'
CAP = 'phase::DFR-t-max'
ICAP = 'integrator::DFR-t-max'
ASSET_SHA256 = '06bd25f13b26e27121e8cb430e673284ff65f7cae523a3702c14dad0808983c3'


@dataclass(frozen=True)
class DiffractiveNumerics(Numerics):
    order: int = 64
    relative_tolerance: float = 2e-6
    absolute_tolerance: float = 1e-30
    fine_order: int = 96
    derivative_tolerance: float = 2e-5

    def __post_init__(self):
        super().__post_init__()
        if type(self.fine_order) is not int or self.fine_order <= self.order:
            raise ValueError('Fine order must be an integer above coarse order')
        if not math.isfinite(self.derivative_tolerance) or self.derivative_tolerance <= 0:
            raise ValueError('Positive finite derivative tolerance required')


@dataclass(frozen=True)
class CompiledDiffractive(CompiledModel):
    requires_checked_composition = True
    prediction_kernel: object = None
    coarse_prediction_kernel: object = None
    derivative_domain: object = None

    def raw_prediction(self, parameters, points):
        p, x = self._validate(parameters, points)
        return self.prediction_kernel(p, x)

    def _prediction(self, parameters, points):
        fine = self.prediction_kernel(parameters, points)
        if self.coarse_prediction_kernel is None:
            return fine
        coarse = self.coarse_prediction_kernel(parameters, points)
        valid = (fine.value_status <= Status.PHYSICAL_ZERO) & (coarse.value_status <= Status.PHYSICAL_ZERO)
        error = jnp.where(valid, jnp.abs(fine.values-coarse.values), jnp.nan)
        converged = error <= self.numerics.absolute_tolerance + self.numerics.relative_tolerance*jnp.abs(fine.values)
        status = jnp.where((fine.value_status <= Status.PHYSICAL_ZERO) & ~valid, coarse.value_status, fine.value_status)
        status = jnp.where(valid & ~converged, Status.NONCONVERGED, status)
        gradient = jnp.where((fine.gradient_status == Status.UNQUALIFIED) & self.derivative_domain(parameters, points)[None, :],
                             status, fine.gradient_status)
        gradient = jnp.where((gradient <= Status.PHYSICAL_ZERO) & (coarse.gradient_status == Status.UNDEFINED_DERIVATIVE),
                             Status.UNDEFINED_DERIVATIVE, gradient)
        gradient = jnp.where(status > Status.PHYSICAL_ZERO, status, gradient)
        return Prediction(fine.values, status, gradient, error)

    def _operators(self, parameters, points):
        if len(set(self.free_parameters)) != len(self.free_parameters) or not set(self.free_parameters) <= set(self.parameter_names):
            raise ValueError('Unique represented XML coordinates required')
        p, x = self._validate(parameters, points)
        result = self._prediction(p, x)
        if not bool(jnp.all(result.gradient_status <= Status.PHYSICAL_ZERO)):
            raise ValueError('Derivative unavailable for this status or unqualified geometry')
        vector = jnp.asarray([p[k] for k in self.free_parameters], dtype=jnp.float64)
        def bind(kernel):
            return lambda selected: kernel({**p, **dict(zip(self.free_parameters, selected))}, x)
        scale = jnp.maximum(jnp.abs(vector), .1)
        budget = self.numerics.absolute_tolerance + self.numerics.derivative_tolerance*jnp.abs(result.total)
        return bind(self.kernel), bind(self.coarse_kernel) if self.coarse_kernel else None, vector, scale, budget

    @staticmethod
    def _check(fine, coarse, budget):
        if not bool(jnp.all(jnp.isfinite(fine))):
            raise ValueError('Nonfinite derivative')
        if coarse is not None and not bool(jnp.all(jnp.isfinite(coarse) & (jnp.abs(fine-coarse) <= budget))):
            raise ValueError('Parameter/value-scaled derivative refinement did not converge')
        return fine

    def jacobian(self, parameters, points):
        fine, coarse, vector, scale, budget = self._operators(parameters, points)
        return self._check(jax.jacrev(fine)(vector), jax.jacrev(coarse)(vector) if coarse else None,
                           budget[:, None]/scale[None, :])

    def jvp(self, parameters, points, direction):
        fine, coarse, vector, scale, budget = self._operators(parameters, points)
        direction = jnp.asarray(direction, dtype=jnp.float64)
        if direction.shape != vector.shape or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        value, tangent = jax.jvp(fine, (vector,), (direction,))
        previous = jax.jvp(coarse, (vector,), (direction,))[1] if coarse else None
        return value, self._check(tangent, previous, budget*jnp.sum(jnp.abs(direction)/scale))

    def vjp(self, parameters, points, cotangent):
        fine, coarse, vector, scale, budget = self._operators(parameters, points)
        value, pullback = jax.vjp(fine, vector)
        cotangent = jnp.asarray(cotangent, dtype=jnp.float64)
        if cotangent.shape != value.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        previous = jax.vjp(coarse, vector)[1](cotangent)[0] if coarse else None
        return value, self._check(pullback(cotangent)[0], previous, jnp.dot(jnp.abs(cotangent), budget)/scale)


def compile_diffractive(spec, *, interaction, observable, numerics=None, free_parameters=None):
    """Current-state density or positive-pion-energy total with explicit cap consumers.

    XML Ma/beta change only the smooth integrand. Total cap derivatives are
    admitted at the separately reviewed energy/cap geometries, with independent
    value and operator refinement. Other valid values retain UNQUALIFIED gradients.
    """
    if not jax.config.x64_enabled:
        raise ValueError('Diffraction requires JAX x64')
    expected = {'schema_version','algorithm','configuration','reference_profile','parameters','selectors','assets','constants','phase_constants','lepton_masses'}
    if set(spec) != expected or type(spec['schema_version']) is not int or spec['schema_version'] != 1:
        raise ValueError('Exact version-1 diffraction manifest required')
    if (spec['algorithm'], spec['configuration']) != (ALGORITHM, 'Default'):
        raise NotImplementedError('Only the Rein diffraction Default profile is supported')
    if not isinstance(spec['reference_profile'], str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit current-state reference profile required')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed interaction required')
    if (interaction.probe_pdg not in (12,-12,14,-14,16,-16) or interaction.current not in (Current.CC,Current.NC)
            or interaction.process != 'DFR' or interaction.hit_pdg != 2212 or interaction.native_channel is not None):
        raise ValueError('Explicit weak free-proton diffraction interaction required')
    if interaction.target.kind != 'nucleon' or interaction.target.pdg != 2212:
        raise NotImplementedError('Only an actual stationary free proton is supported')
    if set(spec['selectors']) != {'kinematics','shared_tmax'} or spec['selectors']['kinematics'] != 'current-state' or type(spec['selectors']['shared_tmax']) is not bool:
        raise ValueError('Explicit current-state kinematics and shared-cap binding required')
    shared = spec['selectors']['shared_tmax']
    if observable not in (POINT,TOTAL):
        raise NotImplementedError('Only current-state density and total are supported')
    if observable == POINT and not shared:
        raise NotImplementedError('The point manifest represents only its phase cap; use the shared manifest')
    keys = point.PARAMETER_KEYS + (() if shared else (ICAP,))
    if set(spec['parameters']) != set(keys) or any(type(v) not in (int,float) or not math.isfinite(v) for v in spec['parameters'].values()):
        raise ValueError('Complete finite XML defaults required')
    selected = keys if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= set(keys):
        raise ValueError('Select unique active XML coordinates')
    for values, fields in ((spec['constants'],point.Constants._fields),(spec['phase_constants'],PhaseConstants._fields)):
        if set(values) != set(fields) or any(type(v) not in (int,float) or not math.isfinite(v) or v <= 0 for v in values.values()):
            raise ValueError('Complete positive finite constants required')
    if spec['lepton_masses'] != {'12':.0005109989461,'14':.1056583745,'16':1.77686}:
        raise NotImplementedError('Only pinned charged-lepton masses supported')
    assets = spec['assets']
    if set(assets) != {'pion_total'} or set(assets['pion_total']) != {'path','sha256','kind'} or assets['pion_total']['kind'] != 'Rein-pion-total-v1':
        raise ValueError('Explicit portable native pion table required')
    asset = assets['pion_total']
    if asset['sha256'] != ASSET_SHA256:
        raise NotImplementedError('Alternative pion assets require a separate geometry qualification')
    payload = Path(asset['path']).read_bytes()
    if hashlib.sha256(payload).hexdigest() != asset['sha256']:
        raise ValueError('Pion table asset hash mismatch')
    data = json.loads(payload)
    # This bounded adapter uses the source's constants and table construction.
    if spec['constants'] != data['constants'] or spec['phase_constants'] != data['phase_constants']:
        raise NotImplementedError('Alternative constants need a separate geometry qualification')
    table = point.PionTable(**{k:jnp.asarray(v,dtype=jnp.float64) for k,v in data['table'].items()})
    if jnp.shape(table.total) != (60,):
        raise ValueError('Exactly 60 pion-table entries required')
    c = point.Constants(**spec['constants']); pc = PhaseConstants(**spec['phase_constants'])
    current = interaction.current.value
    ml = 0. if current == 'NC' else spec['lepton_masses'][str(abs(interaction.probe_pdg))]
    options = dict(mass=c.proton_mass,lepton_mass=ml,current=current,table=table,constants=c,phase_constants=pc)
    tau = abs(interaction.probe_pdg) == 16 and current == 'CC'
    if numerics is None:
        numerics = DiffractiveNumerics(order=48,fine_order=64) if tau and observable == TOTAL else DiffractiveNumerics()
    if not isinstance(numerics,DiffractiveNumerics):
        raise TypeError('Typed DiffractiveNumerics required')
    def prediction(order):
        if observable == POINT:
            fn = lambda p,row: point.density(p,*row,**options)
        else:
            model = split if tau else base
            fn = lambda p,row: model.integral(p,row[0],shared_tmax=shared,t_order=order,p_order=order,t_panels=4,**options)
        def calculate(p,x):
            result = jax.vmap(lambda row: fn(p,row))(x)
            return Prediction(*(jnp.asarray(v)[None,:] for v in result))
        return jax.jit(calculate)
    fine = prediction(numerics.fine_order)
    coarse = prediction(numerics.order) if observable == TOTAL else None
    threshold = max(0.,((.5*(pc.proton_mass+pc.neutron_mass)+pc.pion_mass+ml)**2-c.proton_mass**2)/(2*c.proton_mass))
    def domain(p,x):
        # No neighborhood is inferred from finite-difference step sizes. The
        # exact reviewed support geometry is retained as an explicit boundary.
        if shared:
            anchor = (x[:,0] == (5. if tau else 3.)) & (p[CAP] == .35)
            anchor &= ((interaction.probe_pdg == 16 and current == 'CC') if tau else interaction.probe_pdg == 14)
        else:
            anchor = ((x[:,0] == 3.) & (interaction.probe_pdg == 14) & (current == 'CC') &
                      (((p[CAP] == .3)&(p[ICAP] == .35))|((p[CAP] == .35)&(p[ICAP] == .3))))
        cap = p[CAP] if shared else jnp.minimum(p[CAP],p[ICAP])
        empty = (x[:,0] >= 0) & ((x[:,0] < threshold)|(cap < pc.small_number))
        # The saved root/support checks certify these rule pairs. Alternative
        # node sets remain value-only until their geometry has its own check.
        reviewed_pair = (48,64) if tau else (64,96)
        anchor &= (numerics.order,numerics.fine_order) == reviewed_pair
        return anchor | empty
    coordinates = ('energy_GeV','x','y','abs_t_GeV2') if observable == POINT else ('energy_GeV',)
    measure = Measure(('x','y','abs_t') if observable == POINT else (), 'GeV^-4' if observable == POINT else 'GeV^-2',
                      'per_nucleon',kind='density' if observable == POINT else 'total',
                      support_description='Stationary free-proton current-state measure; no history-dependent DFRXSec integral')
    return CompiledDiffractive(ALGORITHM,'Default',spec['reference_profile'],interaction,observable,coordinates,measure,keys,selected,
        jax.jit(lambda p,x:fine(p,x).values[0]),jax.jit(lambda p,x:coarse(p,x).values[0]) if coarse else None,numerics,
        fine,coarse,jax.jit(domain) if coarse else None)
