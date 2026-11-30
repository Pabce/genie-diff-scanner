"""Smith–Moniz one-dimensional CCQE for free nucleons, D, tritium and He-3.

The native owning Integral uses this Q² density for A<4. For light ions it
uses hit-rest quasielastic limits, species multiplicity and the empirical
deuterium Pauli factor. The free electron-flavor radiative correction is a
separate native branch. Units are natural GeV units.
"""
from dataclasses import dataclass

import jax.numpy as jnp

from ..core.contracts import Measure, Prediction, Status, Target
from ..numerics.moving_boundary import gauss_legendre
from . import free_weak
from . import nuclear_smith_moniz as sm

Q2_DENSITY = Measure(('Q2',), 'GeV^-4', 'per_nucleus', kind='density')
Q2_INTEGRAL = Measure((), 'GeV^-2', 'per_nucleus', kind='integral')
HIT_POINT_MEASURES = {
    'native_hit_dSigma_dQ2': Q2_DENSITY,
    'native_hit_logQ2_response': Measure(('native_logQ2',), 'GeV^-6', 'per_nucleus',
        support_description='GENIE kPSlogQ2fE returns the Q² density divided by Q² in GeV²'),
    'native_hit_dSigma_dQD2': Measure(('QD2',), 'GeV^-2', 'per_nucleus',
        support_description='GENIE dipole coordinate QD2 = 1/(1 + Q²/(0.7 GeV²))'),
}


@dataclass(frozen=True)
class Spec:
    target: Target
    probe: int
    form_factors: sm.FormFactors = sm.FormFactors()

    def __post_init__(self):
        if abs(self.probe) not in free_weak.LEPTON_MASSES:
            raise ValueError('Expected a signed electron, muon or tau neutrino')
        if self.target.kind == 'electron' or self.target.A < 1:
            raise ValueError('Smith–Moniz one-dimensional density requires a nuclear target or nucleon')
        if self.species_count == 0:
            raise ValueError('The struck CCQE nucleon species is absent')

    @property
    def species_count(self):
        return self.target.A - self.target.Z if self.probe > 0 else self.target.Z


def _kinematics(energy, spec, initial_mass, final_mass, lepton_mass, q2_min, hit_invariant_mass=None):
    initial = (free_weak.NEUTRON_MASS if spec.probe > 0 else free_weak.PROTON_MASS)
    final = (free_weak.PROTON_MASS if spec.probe > 0 else free_weak.NEUTRON_MASS)
    mi = jnp.asarray(initial if initial_mass is None else initial_mass)
    mf = jnp.asarray(final if final_mass is None else final_mass)
    ml = jnp.asarray(free_weak.LEPTON_MASSES[abs(spec.probe)] if lepton_mass is None else lepton_mass)
    valid = (jnp.isfinite(mi) & (mi > 0) & jnp.isfinite(mf) & (mf > 0)
             & jnp.isfinite(ml) & (ml >= 0) & jnp.isfinite(q2_min) & (q2_min >= 0)
             & jnp.isfinite(energy) & (energy > 0))
    # Give unselected branches harmless arithmetic so open zeros remain
    # differentiable even when an inactive massive final state is below threshold.
    mi, mf, ml = (jnp.where(valid, value, default)
                  for value, default in zip((mi, mf, ml), (.94, .94, .1)))
    safe_energy = jnp.where(valid, energy, 1.)
    mkin = mi if hit_invariant_mass is None else jnp.asarray(hit_invariant_mass)
    valid &= jnp.isfinite(mkin) & (mkin>0)
    mkin = jnp.where(valid,mkin,mi)
    low, high, allowed = free_weak.weak_q2_limits(
        safe_energy, mkin, mf, ml, q2_min=jnp.where(valid, q2_min, 1e-4))
    threshold = ((mf + ml)**2 - mkin**2) / (2 * mkin)
    return mi, mf, ml, low, high, allowed, valid, threshold


def _prediction(value, valid, boundary):
    status = jnp.where(~valid, Status.INVALID_INPUT,
        jnp.where((value < 0) | ~jnp.isfinite(value), Status.UNQUALIFIED,
        jnp.where(value == 0, Status.PHYSICAL_ZERO, Status.OK)))
    gradient = jnp.where(status > Status.PHYSICAL_ZERO, status,
                        jnp.where(boundary, Status.UNDEFINED_DERIVATIVE, Status.UNQUALIFIED))
    axis = lambda x: jnp.expand_dims(x, 0)
    return Prediction(axis(jnp.where(valid, value, jnp.nan)), axis(status),
                      axis(gradient), axis(jnp.full_like(value, jnp.nan)))


def differential(parameters, spec, energy, q2, *, initial_mass=None,
                 final_mass=None, lepton_mass=None, q2_min=free_weak.NATIVE_Q2_MIN,
                 constants=sm.Constants(), lab_energy=None, hit_invariant_mass=None,
                 observable='native_hit_dSigma_dQ2'):
    """Raw native one-dimensional dσ/dQ² at hit-rest energy."""
    if set(parameters) != set(spec.form_factors.parameter_keys):
        raise ValueError('Supply exactly the selected Smith–Moniz XML dependencies')
    e, q = jnp.broadcast_arrays(jnp.asarray(energy), jnp.asarray(q2))
    mi, _, ml, low, high, allowed, valid, threshold = _kinematics(
        e, spec, initial_mass, final_mass, lepton_mass, q2_min, hit_invariant_mass)
    valid &= jnp.isfinite(q) & (q >= 0)
    valid &= jnp.all(jnp.isfinite(jnp.stack(tuple(parameters.values()))))
    valid &= (jnp.isfinite(constants.gf) & (constants.gf > 0)
              & jnp.isfinite(constants.w_mass) & (constants.w_mass > 0)
              & jnp.isfinite(constants.pion_mass) & (constants.pion_mass > 0))
    support = valid & allowed & (q >= low) & (q <= high)
    safe_q = jnp.where(support, q, .1)
    safe_e = jnp.where(support, e, 1.)
    ff_energy = safe_e
    if spec.form_factors.axial_model == 'MArun' and spec.target.A > 2 and lab_energy is not None:
        valid &= jnp.isfinite(lab_energy) & (lab_energy > 0)
        support &= valid
        ff_energy = jnp.where(support, lab_energy, 1.)
    f1, f2, fa, fp = jnp.moveaxis(spec.form_factors.evaluate(
        parameters, safe_q, mi, energy=ff_energy, target_a=spec.target.A,
        pion_mass=constants.pion_mass), -1, 0)
    m2, ml2 = mi**2, ml**2
    r = -safe_q / m2
    su = 4 * safe_e * mi - safe_q - ml2
    a = .25 * (ml2 + safe_q) / m2 * (
        (4-r)*fa**2 - (4+r)*f1**2 - r*f2**2*(1+.25*r) - 4*r*f1*f2
        - ml2/m2*((f1+f2)**2 + (fa+2*fp)**2 + (r-4)*fp**2))
    b = -r * fa * (f1 + f2)
    c = .25 * (fa**2 + f1**2 - .25*r*f2**2)
    sign = -1 if spec.probe > 0 else 1
    propagator = (constants.w_mass**2 / (constants.w_mass**2 + safe_q))**2
    prefactor = m2 * constants.gf**2 * parameters['CKM-Vud']**2 * propagator / (8*jnp.pi*safe_e**2)
    value = prefactor * (a + sign*b*su/m2 + c*su**2/m2**2)
    value *= parameters['QEL-CC-XSecScale'] * spec.species_count
    if 1 < spec.target.A < 4:
        value *= 1 - .529 * jnp.exp(((228 - 531*safe_q)*safe_q - 48)*safe_q)
    if spec.target.A == 1 and abs(spec.probe) == 12:
        mp, mn = free_weak.PROTON_MASS, free_weak.NEUTRON_MASS
        electron_mass = free_weak.LEPTON_MASSES[12]
        ee = safe_e + (-safe_q - mn*mn + mp*mp) / (2*mp)
        # Native asserts on the approximate Ee <= 0. Report its undefined
        # part explicitly when requested on physical support.
        good = ee > 0
        safe_ee = jnp.where(good, ee, 1.)
        correction = 6 + 1.5*jnp.log(mp / (2*safe_ee)) + 1.2*(electron_mass/safe_ee)**1.5
        value = jnp.where(good, value*(1 + correction/(137.03599976*jnp.pi)), jnp.nan)
    # KineUtils::Jacobian returns these literal factors for the public
    # phase-space enums. The logarithmic callback has an inverse-Q² factor.
    if observable == 'native_hit_logQ2_response':
        value = value / safe_q
    elif observable == 'native_hit_dSigma_dQD2':
        dipole_scale = .7  # controls::kMQD2, GeV²
        value = value * dipole_scale * (1 + safe_q / dipole_scale)**2
    elif observable != 'native_hit_dSigma_dQ2':
        raise ValueError('Unknown Smith–Moniz hit differential')
    boundary = (e == threshold) | (allowed & ((q == low) | (q == high)))
    for cut in spec.form_factors.transfer_cuts(parameters):
        boundary |= support & (q==cut)
    return _prediction(jnp.where(support, value, 0.), valid, boundary)


def integral(parameters, spec, energy, *, q2_lower=None, q2_upper=None,
             order=64, initial_mass=None, final_mass=None, lepton_mass=None,
             q2_min=free_weak.NATIVE_Q2_MIN, constants=sm.Constants(), lab_energy=None,
             hit_invariant_mass=None):
    """Raw finite-Q² bin or owning total with moving hit-rest support.

    Free electron-flavor intervals crossing the native radiative assertion
    are unsuccessful even when the affected region falls between rule nodes.
    """
    if spec.target.A >= 4:
        raise NotImplementedError('Heavy owning Smith–Moniz total requires the nuclear Q²/nu measure')
    if type(order) is not int or order < 2:
        raise ValueError('The static quadrature order must be >= 2')
    e = jnp.asarray(energy)
    _, _, _, low, high, allowed, valid, threshold = _kinematics(
        e, spec, initial_mass, final_mass, lepton_mass, q2_min, hit_invariant_mass)
    if any(x is not None and jnp.ndim(x) for x in (q2_lower, q2_upper)) or e.ndim:
        raise ValueError('Scalar energy and bin endpoints required')
    if q2_lower is not None:
        valid &= jnp.isfinite(q2_lower) & (q2_lower >= 0)
    if q2_upper is not None:
        valid &= jnp.isfinite(q2_upper) & (q2_upper >= 0)
    if q2_lower is not None and q2_upper is not None:
        valid &= q2_upper >= q2_lower
    left = low if q2_lower is None else jnp.maximum(low, q2_lower)
    right = high if q2_upper is None else jnp.minimum(high, q2_upper)
    occupied = valid & allowed & (right > left)
    x, w = gauss_legendre(order)
    safe_left=jnp.where(occupied,left,.1)
    safe_right=jnp.where(occupied,right,.1)
    cuts=spec.form_factors.transfer_cuts(parameters)
    edges=jnp.sort(jnp.asarray((safe_left,
        *(jnp.clip(q,safe_left,safe_right) for q in cuts),safe_right)))
    anchor=edges[:-1,None]
    span=jnp.diff(edges)[:,None]
    log_rule=(span>0.) & (anchor>0.)
    positive_left=jnp.where(log_rule,anchor,1.)
    positive_right=jnp.where(log_rule,edges[1:,None],1.)
    log_span=jnp.log(positive_right/positive_left)
    log_nodes=positive_left*jnp.exp(log_span*x)
    nodes=jnp.where(log_rule,log_nodes,anchor+span*x)
    jacobian=jnp.where(log_rule,log_span*log_nodes,span)
    child = differential(parameters, spec, e, nodes, initial_mass=initial_mass,
                         final_mass=final_mass, lepton_mass=lepton_mass,
                         q2_min=q2_min, constants=constants, lab_energy=lab_energy,
                         hit_invariant_mass=hit_invariant_mass)
    valid &= jnp.all(child.value_status[0] != Status.INVALID_INPUT)
    good = jnp.all(child.value_status[0] <= Status.PHYSICAL_ZERO)
    if spec.target.A == 1 and abs(spec.probe) == 12:
        mp, mn = free_weak.PROTON_MASS, free_weak.NEUTRON_MASS
        good &= 2*mp*e - mn*mn + mp*mp > right
    value = jnp.sum(w*jacobian*jnp.where(occupied & good, child.values[0], 0.))
    boundary = e == threshold
    if q2_lower is not None:
        boundary |= allowed & ((q2_lower == low) | (q2_lower == high))
    if q2_upper is not None:
        boundary |= allowed & ((q2_upper == low) | (q2_upper == high))
    return _prediction(jnp.where(occupied & ~good, jnp.nan, value), valid, boundary)


def checked_integral(*args, coarse_order=32, fine_order=64, rtol=3e-7, atol=0., **kwargs):
    """Apply paired-rule convergence to a finite Q² bin or owning total."""
    from .nuclear_nieves_stationary_checked import _compare, _rules

    _rules(coarse_order, fine_order)
    coarse = integral(*args, order=coarse_order, **kwargs)
    fine = integral(*args, order=fine_order, **kwargs)
    return _compare(coarse, fine, rtol, atol).prediction
