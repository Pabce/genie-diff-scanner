"""Checked common adapter for the stationary non-FM Berger–Sehgal profile."""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp

from .coherent_current import is_native_weak_mix
from .compiled import CompiledModel, Numerics
from .contracts import Current, Interaction, Measure, Prediction, Status
from ..models import coherent_bs as point, coherent_bs_integrals as total
from ..models.coherent_rs import limits

ALGORITHM = 'genie::BergerSehgalCOHPiPXSec2015'
POINT_OBSERVABLE = 'd2Sigma_dQ2dy'
TOTAL_OBSERVABLE = 'support_split_total'
CAP = 'integrator::COH-Q2-max'
ASSET_SHA256 = '9f40f8893098b1f076a875cc05b3224c2babb1c8036b8dfdc230cdbf987b04d8'
TARGET_MASSES = {1000060120: 11.1748631, 1000180400: 37.2155259}
LEPTON_MASSES = {12: .0005109989461, 14: .1056583745, 16: 1.77686}
CONSTANTS = point.Constants(
    gf=1.16639e-5, proton_mass=.938272081, nucleon_mass=.938918747,
    pion_mass=.13957018, neutral_pion_mass=.1349766, fermi=5.067730717679395,
    millibarn=2.5681894626911315, epsilon=1e-6,
)


def _cap_regular(p, energy, *, mt, ml, current, fit, table, use_rs, orders):
    """Reject coalescence of cap-dependent and independent outer ν cuts.

    Between these events the cap-owned affine intersections and CC PCAC
    intersection have a regular ordering. Interior Gauss nodes never sit on
    their panel boundaries. The veto is conservative, including numerical
    resolution edges and inactive physical intersections within the ν range.
    """
    c = CONSTANTS
    e = jnp.where(energy > 0, energy, 5.)
    _, _, yl, yh, above, _ = limits(e, mt, ml, current=current, constants=c)
    opened = above & (energy > 0) & (yh > yl)
    lo, hi = jnp.where(opened, e*yl, 1.), jnp.where(opened, e*yh, 1.)
    pion = c.pion_mass if current == 'CC' else c.neutral_pion_mass
    a, b = total._curves(p, e, mt, pion, c.epsilon, table, use_rs)
    indices = jnp.asarray([i for i in range(len(a)) if i != 2])
    slopes, offsets = a[indices], b[indices]
    moving = jnp.where(slopes != 0, (p[CAP]-offsets)/jnp.where(slopes != 0, slopes, 1.), jnp.inf)
    fixed = [jnp.stack((lo, hi)), jnp.hypot(jnp.asarray(fit.high_threshold), pion),
             jnp.exp(jnp.linspace(jnp.log(lo), jnp.log(hi), 9))[1:-1]]
    for i in range(6):
        if i == 2:
            continue
        other = jnp.asarray([j for j in range(i+1, len(a)) if j != 2], dtype=jnp.int32)
        den = a[i]-a[other]
        fixed.append(jnp.where(den != 0, (b[other]-b[i])/jnp.where(den != 0, den, 1.), jnp.inf))
    if current == 'CC':
        moving = jnp.concatenate((moving, jnp.atleast_1d(p[CAP]*e/(p[CAP]+ml*ml))))
        fixed.append(total._pcac_crossings(slopes, offsets, e, ml, jnp.inf))
        # The PCAC curve is not an affine one, even if it intersects it.
        slopes = jnp.append(slopes, jnp.nan)
        offsets = jnp.append(offsets, jnp.nan)
    independent = jnp.concatenate(fixed)
    tol = 64*jnp.finfo(jnp.float64).eps*jnp.maximum(1., hi)
    relevant = (moving >= lo-tol) & (moving <= hi+tol)
    collide_fixed = jnp.any(relevant[:, None] & (jnp.abs(moving[:, None]-independent[None, :]) <= tol))
    # The table's Tπ=0/1 lines coincide identically with the physical pion
    # threshold and the response switch, respectively. Both copies have the
    # same cap motion and their intentional coalescence is regular.
    same_curve = (slopes[:, None] == slopes[None, :]) & (offsets[:, None] == offsets[None, :])
    distinct = ~jnp.eye(len(moving), dtype=bool) & ~same_curve
    collide_moving = jnp.any(distinct & relevant[:, None] & relevant[None, :] &
                             (jnp.abs(moving[:, None]-moving[None, :]) <= tol))
    outer_regular = ~(collide_fixed | collide_moving)
    if use_rs:
        return ~opened | outer_regular

    def inner_regular(order):
        outer = total.geometry(p, e, target_mass=mt, lepton_mass=ml, current=current,
                               fit=fit, nucleus_table=table, constants=c, use_rs_pion_xsec=use_rs,
                               y_order=order, y_panels=8)
        nu = outer.nu
        curves = a[:, None]*nu[None, :] + b[:, None]
        lower = jnp.maximum(curves[0], curves[1])
        if current == 'CC':
            lower = jnp.maximum(lower, ml*ml*nu/(e-nu))
        upper = jnp.min(curves[2:6], axis=0)
        positive = (outer.weights != 0) & (upper > lower)
        lower = jnp.where(positive, lower, c.epsilon)
        upper = jnp.where(positive, upper, c.epsilon)
        resolution = jnp.exp(jnp.linspace(jnp.log(lower), jnp.log(upper), 7, axis=0))[1:-1]
        qtol = 64*jnp.finfo(jnp.float64).eps*jnp.maximum(1., upper)
        physical = curves[6:]
        interior = (physical > lower+qtol) & (physical < upper-qtol)
        tied = jnp.abs(physical[:, None, :]-resolution[None, :, :]) <= qtol
        return ~jnp.any(tied & interior[:, None, :] & positive[None, None, :])

    return ~opened | (outer_regular & inner_regular(orders[0]) & inner_regular(orders[1]))


@dataclass(frozen=True)
class CoherentBSNumerics(Numerics):
    """Explicit outer-rule pair and separate value/parameter-scaled gates."""
    order: int = 12
    relative_tolerance: float = 2e-6
    absolute_tolerance: float = 1e-30
    fine_order: int = 20
    derivative_tolerance: float = 2e-5

    def __post_init__(self):
        super().__post_init__()
        if type(self.fine_order) is not int or self.fine_order <= self.order:
            raise ValueError('Fine order must be an integer above coarse order')
        if not math.isfinite(self.derivative_tolerance) or self.derivative_tolerance <= 0:
            raise ValueError('Positive finite derivative tolerance required')


@dataclass(frozen=True)
class CompiledCoherentBS(CompiledModel):
    requires_checked_composition = True
    prediction_kernel: object = None
    coarse_prediction_kernel: object = None
    inactive_parameters: tuple[str, ...] = ()
    cap_domain_kernel: object = None

    def raw_prediction(self, parameters, points):
        """Retain low-level domain statuses and the raw unqualified gradient."""
        p, x = self._validate(parameters, points)
        return self.prediction_kernel(p, x)

    def _prediction(self, parameters, points):
        fine = self.prediction_kernel(parameters, points)
        status = fine.value_status
        gradient = jnp.where(fine.gradient_status == Status.UNQUALIFIED, status,
                             fine.gradient_status)
        error = fine.errors
        if self.coarse_prediction_kernel is not None:
            coarse = self.coarse_prediction_kernel(parameters, points)
            valid = (status <= Status.PHYSICAL_ZERO) & (coarse.value_status <= Status.PHYSICAL_ZERO)
            error = jnp.where(valid, jnp.abs(fine.values - coarse.values), jnp.nan)
            converged = jnp.isfinite(error) & (
                error <= self.numerics.absolute_tolerance + self.numerics.relative_tolerance*jnp.abs(fine.values))
            status = jnp.where((status <= Status.PHYSICAL_ZERO) & ~valid, coarse.value_status, status)
            status = jnp.where(valid & ~converged, Status.NONCONVERGED, status)
            coarse_gradient = jnp.where(coarse.gradient_status == Status.UNQUALIFIED,
                                        coarse.value_status, coarse.gradient_status)
            gradient = jnp.where((gradient <= Status.PHYSICAL_ZERO) & (coarse_gradient > Status.PHYSICAL_ZERO),
                                 coarse_gradient, gradient)
        if self.cap_domain_kernel is not None and CAP in self.free_parameters:
            gradient = jnp.where((gradient <= Status.PHYSICAL_ZERO) &
                                 ~self.cap_domain_kernel(parameters, points)[None, :],
                                 Status.UNQUALIFIED, gradient)
        gradient = jnp.where(status <= Status.PHYSICAL_ZERO, gradient, status)
        return Prediction(fine.values, status, gradient, error)

    def _operators(self, parameters, points):
        if len(set(self.free_parameters)) != len(self.free_parameters) or not set(self.free_parameters) <= set(self.parameter_names):
            raise ValueError('Select unique owning Berger–Sehgal XML coordinates')
        if set(self.free_parameters).intersection(self.inactive_parameters):
            raise ValueError('Inactive XML reads cannot be selected for derivatives')
        p, x = self._validate(parameters, points)
        prediction = self._prediction(p, x)
        if not bool(jnp.all(prediction.gradient_status <= Status.PHYSICAL_ZERO)):
            raise ValueError('Derivative unavailable for this status or moving-cap domain')
        vector = jnp.asarray([p[k] for k in self.free_parameters], dtype=jnp.float64)

        def bind(kernel):
            def resolved(selected):
                return kernel({**p, **dict(zip(self.free_parameters, selected))}, x)
            return resolved

        scale = jnp.maximum(jnp.abs(vector), .1)
        value_budget = self.numerics.absolute_tolerance + self.numerics.derivative_tolerance * jnp.abs(prediction.total)
        return bind(self.kernel), bind(self.coarse_kernel) if self.coarse_kernel else None, vector, scale, value_budget

    @staticmethod
    def _check_operator(fine, coarse, budget):
        if not bool(jnp.all(jnp.isfinite(fine))):
            raise ValueError('Nonfinite derivative')
        if coarse is not None and not bool(jnp.all(jnp.isfinite(coarse) & (jnp.abs(fine-coarse) <= budget))):
            raise ValueError('Parameter/value-scaled derivative refinement did not converge')
        return fine

    def jacobian(self, parameters, points):
        fine, coarse, vector, scale, value_budget = self._operators(parameters, points)
        return self._check_operator(jax.jacfwd(fine)(vector), jax.jacfwd(coarse)(vector) if coarse else None,
                                    value_budget[:, None] / scale[None, :])

    def jvp(self, parameters, points, direction):
        fine, coarse, vector, scale, value_budget = self._operators(parameters, points)
        direction = jnp.asarray(direction, dtype=jnp.float64)
        if direction.shape != vector.shape or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        value, tangent = jax.jvp(fine, (vector,), (direction,))
        previous = jax.jvp(coarse, (vector,), (direction,))[1] if coarse else None
        return value, self._check_operator(tangent, previous, value_budget*jnp.sum(jnp.abs(direction)/scale))

    def vjp(self, parameters, points, cotangent):
        fine, coarse, vector, scale, value_budget = self._operators(parameters, points)
        value, pullback = jax.vjp(fine, vector)
        cotangent = jnp.asarray(cotangent, dtype=jnp.float64)
        if cotangent.shape != value.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        previous = jax.vjp(coarse, vector)[1](cotangent)[0] if coarse else None
        return value, self._check_operator(pullback(cotangent)[0], previous,
                                           jnp.dot(jnp.abs(cotangent), value_budget)/scale)


def _exact(mapping, keys, label):
    if set(mapping) != set(keys):
        raise ValueError(f'{label} requires exactly {", ".join(keys)}')


def _load_asset(assets):
    if len(assets) != 1:
        raise ValueError('Exactly one explicit Berger pion fit/carbon table asset required')
    asset = assets[0]
    _exact(asset, ('path', 'sha256', 'kind'), 'Pion asset')
    if asset['kind'] != 'berger_sehgal_pion_fit_and_carbon' or asset['sha256'] != ASSET_SHA256:
        raise ValueError('Expected the pinned Berger pion input kind and digest')
    if not isinstance(asset['path'], str) or not asset['path']:
        raise ValueError('Explicit pion asset path required')
    payload = Path(asset['path']).read_bytes()
    if hashlib.sha256(payload).hexdigest() != ASSET_SHA256:
        raise ValueError('Berger pion asset hash mismatch')
    parsed = json.loads(payload)
    return point.PionNucleonFit(**parsed['fit']), point.PionNucleusTable(**parsed['nucleus_table'])


def compile_coherent_bs(spec, *, interaction, observable, numerics=None, free_parameters=None):
    """Compile checked point or deterministic-total profiles from explicit inputs."""
    if not jax.config.x64_enabled:
        raise ValueError('Berger–Sehgal requires JAX x64')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    fields = ('schema_version', 'algorithm', 'configuration', 'reference_profile',
              'parameters', 'selectors', 'assets', 'constants')
    broad=spec.get('family_contract')=='heading14-bs-v1'
    _exact(spec, fields + (('family_contract','target_catalogue') if broad else ()), 'Berger–Sehgal manifest')
    if type(spec['schema_version']) is not int or spec['schema_version'] != 1:
        raise ValueError('Unsupported manifest schema')
    if (spec['algorithm'], spec['configuration']) != (ALGORITHM, 'Default'):
        raise NotImplementedError('Only the named non-FM Berger–Sehgal model is supported')
    if not isinstance(spec['reference_profile'], str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit reference profile required')
    selectors = spec['selectors']
    _exact(selectors, ('COH-UseRSPionXSec', 'XSec-Integrator'), 'Discrete selectors')
    use_rs = selectors['COH-UseRSPionXSec']
    if type(use_rs) is not bool or selectors['XSec-Integrator'] != 'genie::COHXSec/Default':
        raise NotImplementedError('Explicit pion response and named COHXSec dependency required')
    mixed = broad and is_native_weak_mix(interaction)
    current = Current.NC if mixed else interaction.current
    if (interaction.process != 'COH' or interaction.hit_pdg is not None
            or (interaction.native_channel is not None and not mixed)):
        raise ValueError('Inclusive coherent interaction requires no hit species or channel selector')
    if (current not in (Current.CC, Current.NC) or type(interaction.probe_pdg) is not int
            or abs(interaction.probe_pdg) not in LEPTON_MASSES):
        raise NotImplementedError('Signed neutrino CC or NC required')
    if (interaction.target.kind != 'nucleus' or interaction.target.A<2 or
            (not broad and interaction.target.pdg not in TARGET_MASSES)):
        raise NotImplementedError('A stationary supported nuclear ion is required')
    uncapped=broad and observable in ('full_support_total','q2y_bin')
    binned=uncapped and observable=='q2y_bin'
    if observable not in (POINT_OBSERVABLE, TOTAL_OBSERVABLE) and not uncapped:
        raise NotImplementedError('Unknown checked non-FM Q²/y observable')
    capped=observable==TOTAL_OBSERVABLE
    integrated=capped or uncapped
    if not broad and capped and (interaction.target.pdg != 1000060120 or interaction.probe_pdg != 14):
        raise NotImplementedError('Support-split total is bounded to C12 muon neutrino')
    keys = total.PARAMETER_KEYS if capped else point.PARAMETER_KEYS
    # The two response manifests declare both observables' source consumers.
    _exact(spec['parameters'], total.PARAMETER_KEYS, 'Configured XML consumers')
    if not all(type(v) in (int, float) and math.isfinite(v) for v in spec['parameters'].values()):
        raise ValueError('Finite scalar XML defaults required')
    inactive = ('CabibboAngle',) if current == Current.NC else ()
    active = tuple(k for k in keys if k not in inactive)
    selected = active if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= set(active):
        raise ValueError('Select unique active XML coordinates')
    explicit = spec['constants']
    _exact(explicit, ('point', 'target_masses_GeV', 'charged_lepton_masses_GeV'), 'Pinned constants')
    if (dict(explicit['point']) != CONSTANTS._asdict() or
            dict(explicit['target_masses_GeV']) != {str(k): v for k,v in TARGET_MASSES.items()} or
            dict(explicit['charged_lepton_masses_GeV']) != {str(k): v for k,v in LEPTON_MASSES.items()}):
        raise NotImplementedError('Only the pinned constants and masses are supported')
    numerics = CoherentBSNumerics() if numerics is None else numerics
    if not isinstance(numerics, CoherentBSNumerics):
        raise TypeError('Explicit CoherentBSNumerics required')
    fit, table = _load_asset(spec['assets'])
    if broad:
        from .coherent_ar import target_mass
        mt=target_mass(spec['target_catalogue'],interaction.target)
    else:
        mt=TARGET_MASSES[interaction.target.pdg]
    ml = LEPTON_MASSES[abs(interaction.probe_pdg)] if current == Current.CC else 0.
    options = dict(mass_number=interaction.target.A, target_mass=mt, lepton_mass=ml,
                   current=current.value, use_rs_pion_xsec=use_rs, fit=fit,
                   nucleus_table=table if not use_rs else None, constants=CONSTANTS)

    def prediction_batch(order):
        @jax.jit
        def predict(p, x):
            if integrated:
                def at_row(row):
                    parameters=dict(p)
                    if uncapped:
                        parameters[CAP]=1.
                    return total.integral(parameters,row[0],y_order=order,q_order=order,
                                          y_panels=8,q_panels=6,owner_cut=capped,
                                          bounds=row[1:] if binned else None,**options)
                rows=jax.lax.map(at_row,x)
            else:
                rows = jax.vmap(lambda row: point.density(p, row[0], row[1], row[2], **options))(x)
            return Prediction(*(field[None, :] for field in rows))
        return predict

    @jax.jit
    def cap_domain(p, x):
        return jax.vmap(lambda e: _cap_regular(p, e, mt=mt, ml=ml, current=interaction.current.value,
                                               fit=fit, table=options['nucleus_table'], use_rs=use_rs,
                                               orders=(numerics.order, numerics.fine_order)))(x[:, 0])

    def differentiated_capped(order):
        def raw_value(parameters, energy):
            return total.integral(parameters,energy,y_order=order,q_order=order,**options).value

        value=jax.custom_jvp(raw_value)

        def derivative(primals,tangents):
            parameters,energy=primals
            direction,energy_direction=tangents
            zero=jax.custom_derivatives.SymbolicZero
            smooth={key:parameters[key] for key in point.PARAMETER_KEYS}
            seeds={key:jnp.zeros_like(v) if isinstance(direction[key],zero) else direction[key]
                   for key,v in smooth.items()}
            def at(p,e):
                return raw_value({**p,CAP:parameters[CAP]},e)
            if isinstance(energy_direction,zero):
                primal,tangent=jax.jvp(lambda p:at(p,energy),(smooth,),(seeds,))
            else:
                primal,tangent=jax.jvp(at,(smooth,energy),(seeds,energy_direction))
            if not isinstance(direction[CAP],zero):
                tangent+=total.q_cap_face(parameters,energy,y_order=order,**options)*direction[CAP]
            return primal,tangent

        value.defjvp(derivative,symbolic_zeros=True)
        return jax.jit(lambda p,x:jax.lax.map(lambda row:value(p,row[0]),x))

    fine = prediction_batch(numerics.fine_order)
    coarse = prediction_batch(numerics.order) if integrated else None
    coordinates = ('energy_GeV',) if integrated else ('energy_GeV', 'Q2_GeV2', 'y')
    if binned:
        coordinates += ('Q2_lower_GeV2','Q2_upper_GeV2','y_lower','y_upper')
    measure = (Measure((), 'GeV^-2', 'per_nucleus', kind='integral' if binned else 'total',
                       support_description='Deterministic non-FM Q²/y support projection') if integrated else
               Measure(('Q2', 'y'), 'GeV^-4', 'per_nucleus',
                       support_description='Native non-FM Q²/y density with 100 fixed logarithmic t cells'))
    fine_value=jax.jit(lambda p,x:fine(p,x).total)
    coarse_value=jax.jit(lambda p,x:coarse(p,x).total) if coarse else None
    if broad and capped:
        fine_value=differentiated_capped(numerics.fine_order)
        coarse_value=differentiated_capped(numerics.order)
    return CompiledCoherentBS(ALGORITHM, 'Default', spec['reference_profile'], interaction, observable,
                              coordinates, measure, keys, selected, fine_value, coarse_value, numerics,
                              fine, coarse, inactive, cap_domain if capped and not broad else None)
