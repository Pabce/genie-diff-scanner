"""Fixed-interaction Rosenbluth/Ahrens measures for the native QELXSec owner.

The invariant mass of the hit four-vector controls the support and suppression.
The elementary contraction and Sachs provider use the PDG nucleon mass.
The native integrator holds the hit four-vector and vertex fixed.
"""
from dataclasses import dataclass
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from genie_diff_scanner.assets.nuclear_data import deuterium_suppression
from genie_diff_scanner.core.contracts import Status
from .elastic_form_factors import elastic_form_factors
from .free_elastic import native_em_q2_limits, rosenbluth_contraction
from .free_weak import ahrens_contraction, ls_q2_contraction, weak_q2_limits
from . import elastic_outgoing, nuclear_general, nuclear_qel_suppression, transverse_enhancement
from .qel_form_factors import Evaluation


class State(NamedTuple):
    rest_energy: object
    invariant_mass: object
    radius: object
    lab_energy: object = None


class Result(NamedTuple):
    value: object
    value_status: object
    gradient_status: object


@dataclass(frozen=True)
class FreeSpecies:
    neutron: bool
    a = 1
    count = 1

    @property
    def z(self):
        return int(not self.neutron)


@dataclass(frozen=True)
class Profile:
    # The caller resolves ModelType(Target()) before choosing local or table.
    target: nuclear_general.Target | FreeSpecies
    probe_pdg: int
    suppression: str
    pdg_mass: float
    lepton_mass: float
    q2_min: float
    coupling: float
    elastic_model: str | None = None
    assume_free: bool = False
    cc_recoil_mass: float | None = None

    def __post_init__(self):
        expected = ('none',) if self.assume_free or self.target.a == 1 else (
            ('deuterium',) if self.target.a == 2 else ('local', 'table'))
        if self.suppression not in expected or self.target.count <= 0:
            raise ValueError('Suppression must match the native target branch and hit species')
        expected_probes = (11, 13, 15) if self.elastic_model is not None else (12, 14, 16)
        if abs(self.probe_pdg) not in expected_probes:
            raise ValueError('Probe and elastic current mismatch')
        if self.cc_recoil_mass is not None and (self.elastic_model is not None or
                self.target.neutron != (self.probe_pdg > 0) or self.lepton_mass <= 0 or
                not math.isfinite(self.cc_recoil_mass) or self.cc_recoil_mass <= 0):
            raise ValueError('Historical LS CC needs the corresponding hit species, lepton and recoil mass')
        if not all(math.isfinite(v) and v > 0 for v in (self.pdg_mass, self.q2_min, self.coupling)):
            raise ValueError('Finite positive PDG mass, cutoff and coupling required')
        if not math.isfinite(self.lepton_mass) or self.lepton_mass < 0:
            raise ValueError('Invalid lepton mass')


def from_lab(energy, hit_p4, radius, *, lepton_mass):
    """Convert a lab probe along +z and hit (px,py,pz,E) to native invariants."""
    hit = jnp.asarray(hit_p4)
    invariant2 = hit[..., 3]**2 - jnp.sum(hit[..., :3]**2, axis=-1)
    valid = (hit[..., 3] > 0) & (invariant2 > 0) & (energy >= lepton_mass)
    mass = jnp.sqrt(jnp.where(valid, invariant2, 1.))
    momentum = jnp.sqrt(jnp.maximum((energy-lepton_mass)*(energy+lepton_mass), 0.))
    rest_energy = (hit[..., 3]*energy - hit[..., 2]*momentum)/mass
    return State(jnp.where(valid, rest_energy, jnp.nan), jnp.where(valid, mass, jnp.nan), radius, energy)


def limits(state, profile, *, q2_min=None):
    energy, mass = state.rest_energy, state.invariant_mass
    recoil = profile.pdg_mass if profile.cc_recoil_mass is None else profile.cc_recoil_mass
    lepton = profile.lepton_mass
    floor = profile.q2_min if q2_min is None else q2_min
    threshold = jnp.maximum(0., ((recoil+lepton)**2-mass**2)/(2*mass))
    if profile.elastic_model is None:
        low, high, _ = weak_q2_limits(energy, mass, recoil, lepton, q2_min=floor)
    else:
        low, high = native_em_q2_limits(energy, mass, lepton, floor, recoil_mass=recoil)
    return low, high, threshold, (energy > threshold) & (high >= low)


def weak_transfer_threshold(mass, recoil, lepton, cutoff):
    """Minimum hit-rest energy with positive transfer support above a floor."""
    threshold = jnp.maximum(0., ((recoil + lepton)**2 - mass**2)/(2*mass))
    _, highest, _ = weak_q2_limits(threshold, mass, recoil, lepton, q2_min=0.)
    delta = (recoil**2 - mass**2 + cutoff)/(2*mass)
    magnitude = jnp.hypot(jnp.sqrt(cutoff), delta)
    floor_threshold = (cutoff + lepton**2) * (magnitude + delta)/(2*cutoff)
    return jnp.where(highest < cutoff, jnp.maximum(threshold, floor_threshold), threshold)


def electromagnetic_transfer_threshold(mass, recoil, lepton, cutoff):
    """First native EM rest-frame energy with positive Q² support above cutoff.

    Substituting Qmax=cutoff into electromagnetic::InelQ2Lim_W gives a
    quadratic with one positive root. Use that root only when the upper
    limit at the native kinematic threshold is below the cutoff.
    """
    lepton2 = lepton**2
    threshold = jnp.maximum(lepton,((recoil+lepton)**2-mass*mass)/(2*mass))
    _, high = native_em_q2_limits(threshold,mass,lepton,cutoff,recoil_mass=recoil)
    safe = jnp.where(cutoff>0.,cutoff,1.)
    offset = cutoff+recoil*recoil-mass*mass-lepton2
    root = jnp.hypot(offset,2*jnp.sqrt(safe*(mass*mass+lepton2)))
    # Rationalize the positive-root numerator when its two terms cancel.
    denominator = jnp.where(offset<0.,root-offset,1.)
    numerator = jnp.where(offset<0.,4*safe*(mass*mass+lepton2)/denominator,offset+root)
    crossing = (cutoff+lepton2)*numerator/(4*safe*mass)
    return jnp.where(high<cutoff,jnp.maximum(threshold,crossing),threshold)


def _state_valid(state):
    energy, mass, radius = state.rest_energy, state.invariant_mass, state.radius
    return (jnp.isfinite(energy) & (energy > 0) & jnp.isfinite(mass) & (mass > 0)
            & jnp.isfinite(radius) & (radius >= 0))


def _fermi_momenta(state, profile, fermi_momentum, final_fermi_momentum, hbarc):
    if profile.suppression == 'local':
        species = profile.target
        initial = nuclear_general.local_fermi_momentum(state.radius, species, hbarc=hbarc)
        if profile.cc_recoil_mass is None:
            return initial, initial
        final = nuclear_general.Target(species.a, species.z, not species.neutron)
        return initial, nuclear_general.local_fermi_momentum(state.radius, final, hbarc=hbarc)
    if fermi_momentum is None:
        raise ValueError('Resolved Default Fermi table momentum required')
    if profile.cc_recoil_mass is None:
        return fermi_momentum, fermi_momentum
    if final_fermi_momentum is None:
        raise ValueError('Resolved recoil-species Fermi table momentum required for CC')
    return fermi_momentum, final_fermi_momentum


def suppression_transfer_joins(state, profile, options):
    """Q² joins of the source suppression at a fixed invariant hit mass."""
    if profile.suppression in ('local','table'):
        ki,kf = _fermi_momenta(state,profile,options.get('fermi_momentum'),
            options.get('final_fermi_momentum'),options.get('hbarc',.1973269804))
        momenta = jnp.array([kf,.5-kf,.5+kf,jnp.abs(ki-kf),ki+kf])
        q2 = 2*momenta**2/(jnp.hypot(1.,momenta/state.invariant_mass)+1)
        return jnp.where(momenta>0.,q2,0.)
    return jnp.empty((0,))


def differential(parameters, state, q2, profile, *, elastic_options=None,
                 enhancement_parameters=None, enhancement_selection=None,
                 fermi_momentum=None, final_fermi_momentum=None, deuterium_table=None,
                 hbarc=.1973269804, form_factors=None, _open_kinematic_quadrature=False):
    """dσ/dQ² for the fixed native hit state (per species per nucleus)."""
    valid = _state_valid(state) & jnp.isfinite(q2) & (q2 >= 0)
    q2_min = parameters.get('EM-Q2-min', profile.q2_min)
    valid &= jnp.isfinite(q2_min) & (q2_min > 0)
    for value in jax.tree.leaves(parameters):
        valid &= jnp.isfinite(value)
    safe = State(jnp.where(valid, state.rest_energy, 1.),
                 jnp.where(valid, state.invariant_mass, profile.pdg_mass),
                 jnp.where(valid, state.radius, 0.), state.lab_energy)
    low, high, threshold, above = limits(safe, profile, q2_min=jnp.where(valid, q2_min, profile.q2_min))
    active = valid & above & (q2 >= low) & (q2 <= high)
    energy = jnp.where(active, safe.rest_energy, 1.)
    q = jnp.where(active, q2, .1)
    hit = 2112 if profile.target.neutron else 2212
    # Internal positive-width open Gauss panels may round a node onto a
    # kinematic face. Its finite one-sided contraction is already included;
    # the owning integral separately preserves genuine support contacts.
    boundary = ((above & ((q2 == low) | (q2 == high))) & ~jnp.asarray(_open_kinematic_quadrature)) | (safe.rest_energy == threshold)
    if profile.cc_recoil_mass is not None:
        if form_factors is None or state.lab_energy is None:
            raise ValueError('Legacy LS CC needs its native form-factor provider and lab energy')
        factors = form_factors(parameters, q, lab_energy=state.lab_energy, hit_mass=profile.pdg_mass,
                               target_a=profile.target.a)
        if isinstance(factors, Evaluation):
            boundary |= active & factors.nonsmooth
            factors = factors.values
        bare = ls_q2_contraction(parameters, energy, q, factors, probe_pdg=profile.probe_pdg,
                                mass=profile.pdg_mass, lepton_mass=profile.lepton_mass, gf=profile.coupling)
    elif profile.elastic_model is None:
        bare = ahrens_contraction(parameters, energy, q, probe_pdg=profile.probe_pdg,
                                  hit_pdg=hit, mass=profile.pdg_mass, gf=profile.coupling)
        boundary |= active & ((parameters['QEL-Ma'] == 0) | (parameters['QEL-Mv'] == 0))
    else:
        ff = elastic_form_factors(profile.elastic_model, parameters, q, profile.pdg_mass,
                                  **(elastic_options or {}))
        if profile.elastic_model == 'BBA03':
            boundary |= active & (q == parameters['BBA03-Q2Max'])
        if (enhancement_parameters is None) != (enhancement_selection is None):
            raise ValueError('TE values and selection must be supplied together')
        if enhancement_selection is not None:
            effect = transverse_enhancement.apply(enhancement_parameters, enhancement_selection, ff, q)
            ff = effect.values
            boundary |= active & effect.nonsmooth
        bare = rosenbluth_contraction(energy, q, profile.pdg_mass, ff,
                                     proton=hit == 2212, alpha=profile.coupling)
        backward = 4*energy**2/(1+2*energy/profile.pdg_mass)
        # The native Mott and epsilon factors multiply to NaN at this point.
        bare = jnp.where(q == backward, jnp.nan, bare)
        if not profile.assume_free:
            bare *= parameters['QEL-EM-XSecScale']

    suppression_status = gradient_status = Status.OK
    if profile.suppression == 'deuterium':
        if deuterium_table is None:
            raise ValueError('Verified deuterium suppression table required')
        bare *= deuterium_suppression(deuterium_table, q)
        boundary |= active & ((q == .20) | (q == 3e-5))
    elif profile.suppression != 'none':
        ki, kf = _fermi_momenta(safe, profile, fermi_momentum, final_fermi_momentum, hbarc)
        # Both radius and table lookups feed the same RQEFG tail. The
        # opt-in checks equal species and positive ordered intervals itself.
        suppression = nuclear_qel_suppression.rqefg(q, safe.invariant_mass, ki, kf,
            qualify_tail_upper_roundoff=True)
        bare *= suppression.value
        suppression_status, gradient_status = suppression.value_status, suppression.gradient_status
    value = jnp.where(active, bare * (1 if profile.assume_free else profile.target.count), 0.)
    status = jnp.where(value == 0, Status.PHYSICAL_ZERO, Status.OK)
    status = jnp.where(active, jnp.maximum(status, suppression_status), status)
    status = jnp.where(valid, jnp.where(jnp.isfinite(value), status, jnp.maximum(status, Status.UNQUALIFIED)),
                       Status.INVALID_INPUT)
    gradient = jnp.where(active, jnp.maximum(status, gradient_status), status)
    gradient = jnp.where((status <= Status.PHYSICAL_ZERO) & boundary, Status.UNDEFINED_DERIVATIVE, gradient)
    return Result(jnp.where(valid, value, jnp.nan), status, gradient)


def _transfer_partition(parameters, state, profile, lower, upper, projection_joins, options):
    q2_min = parameters.get('EM-Q2-min', profile.q2_min)
    low, high, threshold, above = limits(state, profile, q2_min=q2_min)
    if lower is not None:
        low = jnp.maximum(low, lower)
    if upper is not None:
        high = jnp.minimum(high, upper)
    support_contact = above & (high == low)
    high = jnp.maximum(high, low)
    cuts = [low, high]
    cuts.extend(projection_joins)
    if profile.suppression in ('local', 'table'):
        q2 = suppression_transfer_joins(state,profile,options)
        cuts.extend(jnp.where(q2==0.,low,q2))
    elif profile.suppression == 'deuterium':
        table = options.get('deuterium_table')
        if table is None:
            raise ValueError('Verified deuterium suppression table required')
        cuts.extend([3e-5, .20])
        cuts.extend(table.x)
    if profile.elastic_model == 'BBA03':
        cuts.append(parameters['BBA03-Q2Max'])
    form_factors = options.get('form_factors')
    if hasattr(form_factors, 'transfer_boundaries'):
        cuts.extend(form_factors.transfer_boundaries(parameters))
    cuts = jnp.asarray(cuts)
    edges = jnp.sort(jnp.where(cuts <= low, low, jnp.where(cuts >= high, high, cuts)))
    valid = _state_valid(state) & jnp.all(jnp.isfinite(edges)) & (low > 0) & (q2_min > 0)
    if lower is not None and upper is not None:
        valid &= lower <= upper
    return edges, above, valid, (state.rest_energy == threshold) | support_contact


def integral(parameters, state, profile, rule, *, lower=None, upper=None,
             projection=None, projection_joins=(), open_kinematic_quadrature=False, **options):
    """Native fixed-state Q² total or interval with moving suppression joins."""
    if type(open_kinematic_quadrature) is not bool:
        raise TypeError('A static internal quadrature qualification is required')
    edges, above, valid, support_boundary = _transfer_partition(
        parameters,state,profile,lower,upper,projection_joins,options)
    log_width = jnp.log(edges[1:]/edges[:-1])
    coordinate, rule_weights = rule.nodes, rule.weights
    if projection is not None:
        coordinate = jnp.sin(jnp.pi*coordinate/2)**2
        rule_weights = rule_weights*jnp.pi*jnp.sin(jnp.pi*rule.nodes)/2
    nodes = edges[:-1, None]*jnp.exp(log_width[:, None]*coordinate)
    weights = log_width[:, None]*rule_weights*nodes
    if projection is not None:
        weights *= jax.vmap(projection)(nodes.ravel()).reshape(nodes.shape)
    return _integrated_response(parameters,state,profile,nodes,weights,above,valid,support_boundary,options,
                                open_kinematic_quadrature=open_kinematic_quadrature)


def _integrated_response(parameters,state,profile,nodes,weights,above,valid,support_boundary,options,*,open_kinematic_quadrature=False):
    evaluated = jax.vmap(lambda q: differential(parameters, state, q, profile,
        _open_kinematic_quadrature=open_kinematic_quadrature,**options))(nodes.ravel())
    active = (weights.ravel() > 0) & above
    value = jnp.sum(jnp.where(active, weights.ravel()*evaluated.value, 0.))
    status = jnp.max(jnp.where(active, evaluated.value_status, Status.OK))
    gradient = jnp.max(jnp.where(active, evaluated.gradient_status, Status.OK))
    status = jnp.where((status == Status.OK) & (value == 0), Status.PHYSICAL_ZERO, status)
    gradient = jnp.maximum(gradient, status)
    gradient = jnp.where((status <= Status.PHYSICAL_ZERO) & support_boundary,
                         Status.UNDEFINED_DERIVATIVE, gradient)
    for value_at_leaf in jax.tree.leaves(parameters):
        valid &= jnp.isfinite(value_at_leaf)
    return Result(jnp.where(valid, value, jnp.nan), jnp.where(valid, status, Status.INVALID_INPUT),
                  jnp.where(valid, gradient, Status.INVALID_INPUT))



def outgoing_energy_density(parameters, state, profile, geometry, outgoing, rule,
                            *, lab_transfer_limits=None, **options):
    """Push the fixed-hit Q² density to Eprime with exact azimuth preimages."""
    lower,upper = geometry.q2_bounds
    angle_valid = True
    disjoint = jnp.asarray(False)
    if lab_transfer_limits is not None:
        angle_low,angle_high = lab_transfer_limits
        angle_valid = (lower <= upper) & jnp.isfinite(angle_low) & jnp.isfinite(angle_high) & (angle_low <= angle_high)
        lower = jnp.maximum(lower,angle_low)
        upper = jnp.minimum(upper,angle_high)
        disjoint = upper < lower
        # Both valid intervals can be occupied separately but share no Q².
        # Only their internal intersection becomes zero width.
        upper = jnp.maximum(upper,lower)
    edges, above, valid, support_boundary = _transfer_partition(
        parameters,state,profile,lower,upper,(),options)
    valid &= angle_valid & geometry.valid & jnp.isfinite(outgoing) & (outgoing >= 0.)
    nodes = elastic_outgoing.energy_density_rule(geometry,outgoing,edges,rule)
    boundary = ~disjoint & (support_boundary | nodes.derivative_boundary)
    result = _integrated_response(parameters,state,profile,nodes.transfer,nodes.weights,above,valid,
                                  boundary,options)
    singular = valid & above & ~disjoint & nodes.singular
    return Result(jnp.where(singular,jnp.nan,result.value),
                  jnp.where(singular,Status.UNSUPPORTED,result.value_status),
                  jnp.where(singular,Status.UNSUPPORTED,result.gradient_status))
