"""Checked ordinary stationary dark-DIS density and retained finite W/Q² bins."""

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

import jax
import jax.numpy as jnp

from .compiled import CompiledModel, Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction, Status, Target
from .dis import _pdf_interpolation_tie
from ..assets import grv98
from ..models import dark_dis as density
from ..models import dark_dis_integrals as bins
from ..models import dis_structure as sf

ALGORITHM = 'genie::QPMDMDISPXSec'
POINT = 'dSigma_dxdy'
BIN = 'W_Q2_bin'
CARBON = Target(1000060120, 12, 6)
DARK = 2000010000
CUT = 'structure:LowQ2CutoffF1F2'
SF_FLOOR = 'structure:PDF-Q2min'
PDF_FLOOR = 'pdf:PDF-Q2min'
TOPOLOGY_SHA256 = 'ed3b14194d15a906b28967e0c7e1bef542829a13871b5ea75857ddbfe0d8b196'
CONSTANTS = dict(dark_mass=.1, mediator_mass=.3, photon_test_mass=1e-6, epsilon=1e-6, q2_min=1e-4)
STRUCTURE_CONSTANTS = sf.Constants()
CONSUMERS = {
    'structure':'genie::BYStrucFunc/Default',
    'pdf':'genie::BYPDF/Default',
    'base_pdf':'genie::GRV98LO/Default',
    'charm':'genie::AivazisCharmPXSecLO/CC-Default',
    'charm_pdf':'genie::GRV98LO/Default',
    'integrator':'genie::DMDISXSec/Default',
}
GROUPS = {'cross_section': density.KEYS, 'structure': sf.BASE_KEYS+sf.BY_KEYS, 'pdf': sf.PDF_KEYS}
KEYS = tuple(f'{group}:{key}' for group, keys in GROUPS.items() for key in keys)
BIN_ROW = (20.,1.4,1.8,.5,1.2)
# This vector is bound by both sealed finite-bin fixtures, not by a
# caller-supplied manifest default. Its ordering is exactly KEYS.
BIN_NOMINAL = (
    1.032, 1.032, 1.032, 0.501716712132, 0.2, 0.7, -0.3,
    0.8, 0.22, 0.995, 0.97417, 0.2248, 1.43, 0.8,
    0.8, 0.501716712132, 0.538, 0.305, 0.363, 0.621, 0.291,
    0.189, 0.202, 0.255, -0.00817, 0.0506, 0.0798, 0.91,
)


@dataclass(frozen=True)
class DarkDISNumerics(Numerics):
    """Explicit coarse and fine orders for both live finite-bin axes."""

    order: int = 12
    fine_order: int = 20
    relative_tolerance: float = 2e-7
    absolute_tolerance: float = 1e-25
    derivative_tolerance: float = 3e-6

    def __post_init__(self):
        super().__post_init__()
        if type(self.fine_order) is not int or self.fine_order <= self.order:
            raise ValueError('Fine order must exceed the coarse order')
        if type(self.derivative_tolerance) not in (int,float) or not math.isfinite(self.derivative_tolerance) or self.derivative_tolerance <= 0:
            raise ValueError('Positive finite derivative tolerance required')


@dataclass(frozen=True)
class CompiledDarkDIS(CompiledModel):
    requires_checked_composition = True
    prediction_kernel: object = None
    coarse_prediction_kernel: object = None
    regularity_kernel: object = None
    inactive_parameters: tuple = ()
    parameter_registry: tuple = ()
    consumer_bindings: tuple = ()

    def raw_prediction(self, parameters, points):
        p, x = self._validate(parameters, points)
        return self.prediction_kernel(p, x)

    def _prediction(self, parameters, points):
        fine = self.prediction_kernel(parameters, points)
        status, gradient, error = fine.value_status, fine.gradient_status, fine.errors
        if self.coarse_prediction_kernel is not None:
            coarse = self.coarse_prediction_kernel(parameters, points)
            fine_valid = status <= Status.PHYSICAL_ZERO
            valid = fine_valid & (coarse.value_status <= Status.PHYSICAL_ZERO)
            error = jnp.where(valid, jnp.abs(fine.values-coarse.values), jnp.nan)
            allowed = self.numerics.relative_tolerance*jnp.maximum(jnp.abs(fine.values), self.numerics.absolute_tolerance)
            status = jnp.where(fine_valid & ~valid, coarse.value_status, status)
            status = jnp.where(valid & (~jnp.isfinite(error) | (error > allowed)), Status.NONCONVERGED, status)
            gradient = jnp.where(coarse.gradient_status == Status.UNDEFINED_DERIVATIVE,
                                 Status.UNDEFINED_DERIVATIVE, gradient)
        # The declared representation fixes which floor is inactive. A
        # different ordering requires a different activity contract.
        masked = parameters[SF_FLOOR] < parameters[PDF_FLOOR]
        status = jnp.where((status <= Status.PHYSICAL_ZERO) & ~masked, Status.UNSUPPORTED, status)
        eligible, tie = self.regularity_kernel(
            parameters, points, CUT in self.free_parameters, PDF_FLOOR in self.free_parameters,
            bool({'structure:BY-A','structure:BY-B'}.intersection(self.free_parameters)),
            bool(self.free_parameters))
        gradient = jnp.where((gradient == Status.UNQUALIFIED) & eligible, status, gradient)
        gradient = jnp.where(tie, Status.UNDEFINED_DERIVATIVE, gradient)
        return Prediction(fine.values, status, jnp.where(status <= Status.PHYSICAL_ZERO, gradient, status), error)

    def _selected(self, parameters, points):
        active = set(self.parameter_names)-set(self.inactive_parameters)
        if len(set(self.free_parameters)) != len(self.free_parameters) or not set(self.free_parameters) <= active:
            raise ValueError('Select unique active owning XML coordinates')
        return super()._selected(parameters, points)

    def _derivatives(self, parameters, points):
        fine, vector, coarse = self._selected(parameters, points)
        value = fine(vector)
        if not self.free_parameters:
            return value, jnp.zeros((len(value),0), dtype=jnp.float64), None, None, None
        scale = jnp.maximum(jnp.abs(vector), .1)
        budget = None if coarse is None else self.numerics.derivative_tolerance*jnp.maximum(
            jnp.abs(value), self.numerics.absolute_tolerance)
        return value, jax.jacfwd(fine)(vector), jax.jacfwd(coarse)(vector) if coarse else None, scale, budget

    def _refined(self, actual, other, budget):
        if other is not None and not bool(jnp.all(jnp.isfinite(other) & (jnp.abs(actual-other) <= budget))):
            raise ValueError('Parameter/value-scaled derivative refinement did not converge')
        return self._checked_derivative(actual, None)

    def jacobian(self, parameters, points):
        _, jac, other, scale, budget = self._derivatives(parameters, points)
        return self._refined(jac, other, budget[:,None]/scale if other is not None else None)

    def jvp(self, parameters, points, direction):
        value, jac, other, scale, budget = self._derivatives(parameters, points)
        direction = jnp.asarray(direction, dtype=jnp.float64)
        if direction.shape != (len(self.free_parameters),) or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        return value, self._refined(jac@direction, other@direction if other is not None else None,
                                    budget*jnp.sum(jnp.abs(direction)/scale) if other is not None else None)

    def vjp(self, parameters, points, cotangent):
        value, jac, other, scale, budget = self._derivatives(parameters, points)
        cotangent = jnp.asarray(cotangent, dtype=jnp.float64)
        if cotangent.shape != value.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        return value, self._refined(cotangent@jac, cotangent@other if other is not None else None,
                                    (jnp.abs(cotangent)@budget)/scale if other is not None else None)


def _asset(assets):
    if set(assets) != {'grv98_lo'}:
        raise ValueError('Explicit GRV98 LO asset required')
    spec = assets['grv98_lo']
    if (set(spec) != {'path','sha256','topology_sha256'} or spec['sha256'] != grv98.REFERENCE_SHA256 or
            spec['topology_sha256'] != TOPOLOGY_SHA256):
        raise ValueError('Exact GRV98 LO and ROOT topology hashes required')
    if not isinstance(spec['path'],str) or not spec['path']:
        raise ValueError('Explicit GRV98 LO asset path required')
    topology = Path(grv98.__file__).with_name('grv98_root640_topology.json')
    if hashlib.sha256(topology.read_bytes()).hexdigest() != TOPOLOGY_SHA256:
        raise ValueError('GRV98 ROOT topology hash mismatch')
    return grv98.prepare(grv98.load(spec['path']))


def _tree(parameters):
    return {role:{key:parameters[f'{role}:{key}'] for key in keys} for role,keys in GROUPS.items()}


def _near(value, other):
    return jnp.abs(value-other) <= 16*jnp.finfo(jnp.float64).eps*jnp.maximum(jnp.abs(value),jnp.abs(other))


def _bin_status(grid, p, row, *, opts, cut_moves, pdf_moves, has_selection, reviewed):
    exact_chart = jnp.all(row == jnp.asarray(BIN_ROW))
    e, wl, wh, ql, qh = row
    # These are the same fixed W endpoints and kinematic candidates used
    # by the raw rule. At the retained chart both fixed Q² bounds are live.
    geometry = {key:opts[key] for key in ('hit_mass','dark_mass','neutron_mass','photon_test_mass','epsilon','q2_min')}
    _, _, upper_w_low, upper_w_high = density.support_limits(e,wh,**geometry)
    fixed = jnp.concatenate((jnp.asarray([ql,qh,upper_w_low,upper_w_high,.35,.8,p[SF_FLOOR]]),
                             jnp.geomspace(ql,qh,5)[1:-1], grid.q2))
    cut, floor = p[CUT], p[PDF_FLOOR]
    shared = _near(cut,floor)
    cut_tie = cut_moves & (cut >= ql) & (cut <= qh) & (jnp.any(_near(cut,fixed)) | shared)
    floor_tie = pdf_moves & (floor >= ql) & (floor <= qh) & (jnp.any(_near(floor,fixed)) | shared)
    vector = jnp.asarray([p[key] for key in KEYS])
    anchored = reviewed & exact_chart & jnp.all(vector == jnp.asarray(BIN_NOMINAL))
    eligible = ~has_selection | anchored
    return eligible, anchored & (cut_tie | floor_tie)


def _point_status(grid, p, row, *, opts, cut_moves, pdf_moves, x_moves, has_selection):
    e,x,y = row
    m = opts['hit_mass']
    q2 = 2*m*e*x*y
    w = jnp.sqrt(jnp.maximum(0.,m*m+2*m*e*y*(1-x)))
    geometry = {key:opts[key] for key in ('hit_mass','dark_mass','neutron_mass','photon_test_mass','epsilon','q2_min')}
    lo,hi,ql,qh = density.support_limits(e,w,**geometry)
    active = (e > opts['dark_mass']) & (w >= lo) & (w <= hi) & (q2 >= ql) & (q2 <= qh) & (lo >= 0) & (ql >= 0)
    if opts['probe_pdg'] < 0:
        return jnp.asarray(True), jnp.asarray(False)
    q = jnp.where(active,q2,1.)
    x_safe = jnp.where(active,x,.3)
    tree = _tree(p)
    xi = sf.scaling_variable(tree['structure'],x_safe,q,'BY',STRUCTURE_CONSTANTS)
    floor = p[PDF_FLOOR]
    live_floor = pdf_moves & (q < floor)
    qpdf = jnp.where(q < floor,floor,q)
    table_tie = _pdf_interpolation_tie(grid,xi,qpdf,x_moves=x_moves,q2_moves=live_floor)
    tie = (cut_moves & _near(q,p[CUT])) | (pdf_moves & _near(q,floor)) | table_tie

    def clip_tie(_):
        flags = {name:opts[name] for name in ('target','hit_pdg','probe_pdg','include_r','include_nuclear','use2016',
                                              'charm_off','assume_free_nucleon','no_nuclear_correction','constants')}
        functions = density.structure_functions(grid,{'structure':tree['structure'],'pdf':tree['pdf']},x,q,
                                                 mass=m,**flags)
        options = {name:opts[name] for name in ('dark_mass','mediator_mass','hit_mass','probe_pdg','velocity_mode')}
        positive = density.contract(tree['cross_section'],functions,e,x,y,**options)
        negative = density.contract(tree['cross_section'],-functions,e,x,y,**options)
        return (positive == 0) & (negative == 0)

    exact_clip = jax.lax.cond(active & has_selection,clip_tie,lambda _:jnp.asarray(False),None)
    eligible = ~active | ~has_selection | (floor > .8)
    return eligible, active & (tie | exact_clip)


def _inactive(mode, probe):
    if probe < 0:
        return KEYS
    own = density.KEYS[:4]+(('DarkScalarCharge',) if mode == 0 else ('DarkLeftCharge','DarkRightCharge'))
    structure = ('CKM-Vcd','CKM-Vcs','CKM-Vud','CKM-Vus','Charm-Mass','PDF-Q2min','WeinbergAngle')
    return tuple(f'cross_section:{key}' for key in own)+tuple(f'structure:{key}' for key in structure)


def compile_dark_dis(spec, *, interaction, observable, numerics=None, free_parameters=None):
    """Bind the ordinary independent overlay28 graph, with no owning total."""
    if not jax.config.x64_enabled:
        raise ValueError('Dark DIS requires JAX x64')
    if not isinstance(interaction,Interaction):
        raise TypeError('Typed Interaction required')
    fields = {'schema_version','algorithm','configuration','reference_profile',
              'parameters','selectors','consumers','assets','constants'}
    if set(spec) != fields or type(spec['schema_version']) is not int or spec['schema_version'] != 1:
        raise ValueError('Exact version-one dark DIS manifest required')
    configuration = spec['configuration']
    if spec['algorithm'] != ALGORITHM or configuration not in ('Velocity0','Velocity2'):
        raise NotImplementedError('Only the two named ordinary QPMDMDIS velocity profiles are supported')
    if not isinstance(spec['reference_profile'],str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit reference profile required')
    if (interaction.target != CARBON or interaction.current != Current.EXOTIC or interaction.process != 'DarkMatterDIS'
            or interaction.hit_pdg not in (2212,2112) or type(interaction.probe_pdg) is not int
            or abs(interaction.probe_pdg) != DARK or interaction.native_channel is not None):
        raise NotImplementedError('Explicit stationary C12 DarkMatterDIS p/n interaction required')
    if observable not in (POINT,BIN):
        raise NotImplementedError('Ordinary density and retained finite W/Q² bin only')
    if spec['consumers'] != {**CONSUMERS,'cross_section':f'{ALGORITHM}/{configuration}'}:
        raise NotImplementedError('Exact ordinary BY/BYPDF/GRV98 and process-vetoed charm graph required')
    if spec['constants'] != {**CONSTANTS,'structure':STRUCTURE_CONSTANTS._asdict()}:
        raise NotImplementedError('Only the pinned fixed physical constants are supported')
    mode = 0 if configuration == 'Velocity0' else 2
    flags = spec['selectors']
    required = {'velocity-mode':mode,'include_r':True,'include_nuclear':True,'use2016':False,'charm_off':False}
    discrete = ('assume_free_nucleon','no_nuclear_correction')
    if (set(flags) != set(required)|set(discrete) or
            any(type(flags[k]) is not type(v) or flags[k] != v for k,v in required.items()) or
            any(type(flags[k]) is not bool for k in discrete)):
        raise NotImplementedError('Only the pinned ordinary provider flags and explicit native free/nuclear bits are supported')
    if set(spec['parameters']) != set(KEYS) or any(type(v) not in (int,float) or not math.isfinite(v)
                                                  for v in spec['parameters'].values()):
        raise ValueError('All 28 unique finite overlay XML values required')
    if not 0 < spec['parameters'][SF_FLOOR] < spec['parameters'][PDF_FLOOR]:
        raise ValueError('Manifest requires strict masking of the structure PDF floor')
    inactive = _inactive(mode,interaction.probe_pdg)
    active = tuple(key for key in KEYS if key not in inactive)
    selected = active if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= set(active):
        raise ValueError('Select unique active owning XML coordinates')
    numerics = DarkDISNumerics() if numerics is None else numerics
    if not isinstance(numerics,DarkDISNumerics):
        raise TypeError('Typed DarkDISNumerics required')

    integrated = observable == BIN
    hit = interaction.hit_pdg
    if integrated and ((mode,hit) not in ((0,2212),(2,2112)) or interaction.probe_pdg != DARK or any(flags[k] for k in discrete)):
        raise NotImplementedError('Finite bins require one of the two retained positive-probe selected-hit profiles')
    grid = _asset(spec['assets'])
    mass = STRUCTURE_CONSTANTS.proton_mass if hit == 2212 else STRUCTURE_CONSTANTS.neutron_mass
    opts = dict(target=interaction.target,hit_pdg=hit,probe_pdg=interaction.probe_pdg,hit_mass=mass,
                neutron_mass=STRUCTURE_CONSTANTS.neutron_mass,velocity_mode=mode,constants=STRUCTURE_CONSTANTS,
                **CONSTANTS,**{key:flags[key] for key in flags if key != 'velocity-mode'})

    def batch(order):
        if integrated:
            def one(tree, row):
                return bins.integral(grid,tree,row[0],w_bounds=row[1:3],q2_bounds=row[3:5],
                                     q_order=order,x_order=order,**opts)
        else:
            def one(tree, row):
                return density.prediction(grid,tree,*row,**opts)

        @jax.jit
        def predict(p,x):
            tree = _tree(p)
            result = jax.lax.map(lambda row:one(tree,row),x)
            return Prediction(*(v.T for v in result))
        return predict

    @jax.jit
    def regularity(p,x,cut_moves,pdf_moves,x_moves,has_selection):
        if integrated:
            eligible,tie = jax.vmap(lambda row:_bin_status(grid,p,row,opts=opts,
                cut_moves=cut_moves,pdf_moves=pdf_moves,has_selection=has_selection,
                reviewed=(numerics.order,numerics.fine_order)==(12,20)))(x)
        else:
            eligible,tie = jax.vmap(lambda row:_point_status(grid,p,row,opts=opts,cut_moves=cut_moves,
                pdf_moves=pdf_moves,x_moves=x_moves,has_selection=has_selection))(x)
        return eligible[None,:],tie[None,:]

    fine = batch(numerics.fine_order)
    coarse = batch(numerics.order) if integrated else None
    coordinates = ('energy_GeV','W_lower_GeV','W_upper_GeV','Q2_lower_GeV2','Q2_upper_GeV2') if integrated else ('energy_GeV','x','y')
    measure = Measure(() if integrated else ('x','y'),'GeV^-2',
                      'per_nucleon' if flags['assume_free_nucleon'] else 'per_nucleus',
                      kind='integral' if integrated else 'density',
                      support_description='Ordinary stationary dark DIS selected-hit measure')
    registry = tuple(Parameter(spec['consumers'][role],'independent XML overlay',key,
                               activity='inactive' if f'{role}:{key}' in inactive else 'active')
                     for role,keys in GROUPS.items() for key in keys)
    bindings = tuple((role,key,f'{role}:{key}') for role,keys in GROUPS.items() for key in keys)
    return CompiledDarkDIS(ALGORITHM,configuration,spec['reference_profile'],interaction,observable,
                           coordinates,measure,KEYS,selected,jax.jit(lambda p,x:fine(p,x).values[0]),
                           jax.jit(lambda p,x:coarse(p,x).values[0]) if coarse else None,
                           numerics,fine,coarse,regularity,inactive,registry,bindings)
