"""Exact azimuth moments for the fixed nuclear-state LS CC angular total.

At fixed de Forest transfer, the hadronic form factors do not depend on
azimuth. The remaining contraction is affine in the cosine of azimuth,
and each native angular cut gives a linear inequality in that cosine.
"""
import jax.numpy as jnp

from . import free_weak as weak
from . import nuclear_qel_angles as angles
from . import nuclear_qel_bba07 as bba07
from . import nuclear_qel_com as com
from ..core.contracts import Prediction, Status
from ..numerics.moving_boundary import gauss_legendre


def _panels(constraints, lower):
    """Moving roots where a linear angular cut touches the azimuth interval."""
    roots = []
    degenerate = jnp.asarray(False)
    for constant, axis, plane in constraints:
        squared_span = axis * axis + plane * plane
        safe_span = jnp.where(squared_span > 0, squared_span, 1.)
        discriminant = squared_span - constant * constant
        midpoint = -constant * axis / safe_span
        delta = jnp.abs(plane) * com._positive_sqrt(discriminant) / safe_span
        crossing = -constant / jnp.where(axis != 0, axis, 1.)
        crossings = jnp.where(plane == 0,
            jnp.array([jnp.where(axis != 0, crossing, -1.), -1.]),
            jnp.where(discriminant >= 0, jnp.array([midpoint - delta, midpoint + delta]), -1.))
        roots.append(crossings)
        degenerate |= ((plane != 0) & (discriminant == 0) &
                       jnp.any((crossings > lower) & (crossings < 1.)))
    first, second = constraints
    constant = first[0] * second[2] - second[0] * first[2]
    slope = first[1] * second[2] - second[1] * first[2]
    roots.append(jnp.array([jnp.where(slope != 0,
                                    -constant / jnp.where(slope != 0, slope, 1.), -1.)]))
    edges = jnp.sort(jnp.concatenate((jnp.array([lower, 1.]),
                                     jnp.clip(jnp.concatenate(roots), lower, 1.))))
    return edges, degenerate


def _azimuth_moments(axis, constraints):
    """Integrals of (1, cos(phi)) over both reflected intervals."""
    sine = com._positive_sqrt(1 - axis * axis)
    lower, upper = jnp.full_like(axis, -1.), jnp.full_like(axis, 1.)
    active = jnp.ones_like(axis, dtype=bool)
    for constant, longitudinal, transverse in constraints:
        center = constant + longitudinal * axis
        width = transverse * sine
        edge = -center / jnp.where(width != 0, width, 1.)
        lower = jnp.where(width > 0, jnp.maximum(lower, edge), lower)
        upper = jnp.where(width < 0, jnp.minimum(upper, edge), upper)
        active &= (width != 0) | (center >= 0)
    phi_lower = angles._clipped_acos(upper)
    phi_upper = angles._clipped_acos(lower)
    width = jnp.where(active, jnp.maximum(0., phi_upper - phi_lower), 0.)
    mid = (phi_lower + phi_upper) / 2
    return 2 * width, 4 * jnp.cos(mid) * jnp.sin(width / 2)


def _contraction(parameters, t, transfer, moments, *, s, kn, on_shell_energy,
                 shift, mi, mf, ml, energy, probe_pdg, pion_mass, prepared):
    m0, m1 = moments
    transfer0, transfer1 = transfer
    # At fixed t, Q² and lab lepton energy satisfy Q²-2*shift*E_l =
    # t-2*shift*E+shift². Thus n·l, l·qt and n·qt are azimuth independent.
    shift_energy = shift * energy
    shift_squared_half = shift * shift / 2
    nl = (s - mf * mf - t) / 2 + shift_energy - shift_squared_half
    lq = (t - ml * ml) / 2 - shift_energy + shift_squared_half
    nq = kn - nl - shift * on_shell_energy
    kl_integral = (m0 * (transfer0 + ml * ml) + m1 * transfer1) / 2
    kq_integral = -kl_integral - shift_energy * m0

    if prepared is None:
        f1, f2, fa, fp = jnp.moveaxis(
            weak.ls_cc_form_factors(parameters, t, mi, pion_mass=pion_mass), -1, 0)
    else:
        f1, f2, fa, fp = bba07.evaluate(prepared, t, mi, pion_mass)
    mass2 = ((mi + mf) / 2)**2
    tau = t / (4 * mass2)
    h1 = fa * fa * (1 + tau) + tau * (f1 + f2)**2
    h2 = fa * fa + f1 * f1 + tau * f2 * f2
    h3 = 2 * fa * (f1 + f2)
    h4 = .25 * f2 * f2 * (1 - tau) + .5 * f1 * f2 + fa * fp - tau * fp * fp
    l1 = 2 * kl_integral * mass2
    l2 = 2 * kn * nl * m0 - kl_integral * mass2
    l3 = (-1 if probe_pdg > 0 else 1) * (kn * lq * m0 - kq_integral * nl)
    l4 = -t * kl_integral - 2 * kq_integral * lq
    l5 = kn * lq * m0 + nl * kq_integral - kl_integral * nq
    return 2 * (l1 * h1 + (l2 + l5) * h2 + l3 * h3 + l4 * h4)


def integral(parameters, state, spec, energy, *, order=24, initial_mass=None,
             final_mass=None, lepton_mass=None, q2_min=weak.NATIVE_Q2_MIN,
             gf=weak.FERMI_CONSTANT, pion_mass=weak.CHARGED_PION_MASS):
    """Integrate the native COM density by exact azimuth and moving transfer rule.

    The remaining quadrature is in shifted transfer. A positive coordinate
    offset permits logarithmic spacing down to the physical zero boundary.
    No azimuth order or unrecorded physics parameter enters this rule.
    """
    return _integral(parameters, None, state, spec, energy, order=order,
                     initial_mass=initial_mass, final_mass=final_mass,
                     lepton_mass=lepton_mass, q2_min=q2_min, gf=gf, pion_mass=pion_mass)


def _integral(parameters, prepared, state, spec, energy, *, order=24, initial_mass=None,
              final_mass=None, lepton_mass=None, q2_min=weak.NATIVE_Q2_MIN,
              gf=weak.FERMI_CONSTANT, pion_mass=weak.CHARGED_PION_MASS):
    if set(parameters) != set(weak.cc_parameter_keys()):
        raise ValueError('Expected the complete BBA07/Dipole LS CC parameter tree')
    mi = initial_mass
    if mi is None:
        mi = weak.NEUTRON_MASS if spec.target.neutron else weak.PROTON_MASS
    mf = final_mass
    if mf is None:
        mf = weak.PROTON_MASS if spec.target.neutron else weak.NEUTRON_MASS
    ml = weak.LEPTON_MASSES[abs(spec.probe_pdg)] if lepton_mass is None else lepton_mass
    options = dict(initial_mass=mi, final_mass=mf, lepton_mass=ml, q2_min=q2_min)
    frame = angles.frame(state, spec, energy, **options)
    on_shell_energy = jnp.sqrt(mi * mi + jnp.dot(state.momentum, state.momentum))
    shift = frame.energy_shift
    energy0 = frame.gamma * frame.lepton_energy_star
    energy_vector = (frame.gamma * frame.pstar *
                     jnp.array([frame.beta_perpendicular, frame.beta_parallel]))
    transfer_vector = jnp.array([0., -frame.q2_slope])
    t_center = frame.q2_center + shift * (2 * (energy - energy0) - shift)
    t_vector = transfer_vector - 2 * shift * energy_vector
    span = com._positive_sqrt(jnp.dot(t_vector, t_vector))
    safe_span = jnp.where(span > 0, span, 1.)
    polar = t_vector / safe_span
    transverse = jnp.array([polar[1], -polar[0]])
    energy_axis, energy_plane = jnp.dot(energy_vector, polar), jnp.dot(energy_vector, transverse)
    transfer_axis, transfer_plane = (jnp.dot(transfer_vector, polar),
                                     jnp.dot(transfer_vector, transverse))

    on_shell = spec.binding_mode == 'OnShell'
    recoil_limit = jnp.sqrt(mf * mf + state.pauli_kf**2)
    q0_ceiling = energy - shift
    pauli_ceiling = frame.total_energy - recoil_limit
    ceiling = jnp.minimum(q0_ceiling, pauli_ceiling) if spec.do_pauli else q0_ceiling
    lepton_cut = (jnp.array([1., 0., 0.]) if on_shell else
                  jnp.array([ceiling - energy0, -energy_axis, -energy_plane]))
    transfer_cut = jnp.array([frame.q2_center - q2_min, transfer_axis, transfer_plane])
    constraints = jnp.stack((lepton_cut, transfer_cut))
    lower = jnp.clip(-t_center / safe_span, -1., 1.)
    edges, degenerate = _panels(constraints, lower)

    rule = gauss_legendre(order)
    smooth = jnp.sin(jnp.pi * rule.nodes / 2)**2
    smooth_derivative = jnp.pi * jnp.sin(jnp.pi * rule.nodes) / 2
    left, right = edges[:-1, None], edges[1:, None]
    # The fixed positive shift is used only in this quadrature coordinate.
    offset = .02
    t_left = jnp.maximum(t_center + span * left, 0.)
    log_width = jnp.log1p(span * (right - left) / (t_left + offset))
    linear = (t_left + offset) * jnp.expm1(log_width * smooth)
    axis = left + linear / safe_span
    t = t_left + linear
    weights = (t + offset) * log_width * smooth_derivative * rule.weights / safe_span
    moments = _azimuth_moments(axis, constraints)
    active = (weights > 0) & (moments[0] > 0) & frame.above_threshold
    safe_t = jnp.where(active, t, 1.)
    sine = com._positive_sqrt(1 - axis * axis)
    transfer = frame.q2_center + transfer_axis * axis, transfer_plane * sine

    total_momentum = state.momentum + jnp.array([0., 0., energy])
    s = frame.total_energy**2 - jnp.dot(total_momentum, total_momentum)
    root_s = jnp.sqrt(jnp.where(frame.above_threshold, s, 1.))
    kn = energy * (on_shell_energy - state.momentum[2])
    contraction = _contraction(parameters, safe_t, transfer, moments, s=s,
                               kn=kn, on_shell_energy=on_shell_energy, shift=shift,
                               mi=mi, mf=mf, ml=ml, energy=energy,
                               probe_pdg=spec.probe_pdg, pion_mass=pion_mass, prepared=prepared)
    prefactor = (gf * gf * jnp.cos(parameters['CabibboAngle'])**2 /
                 (8 * jnp.pi**2 * on_shell_energy * energy))
    value = (prefactor * frame.pstar / root_s * parameters['QEL-CC-XSecScale'] *
             spec.target.count * jnp.sum(weights * jnp.where(active, contraction, 0.)))

    valid = weak._valid_inputs(parameters, energy, jnp.asarray(0.), mi, mf, ml, q2_min, gf)
    valid &= frame.valid & jnp.isfinite(pion_mass) & (pion_mass > 0)
    valid &= (parameters['QEL-CC-XSecScale'] >= 0) & (parameters['AnomMagnMoment-P'] != 0)
    if spec.do_pauli and not on_shell:
        valid &= jnp.isfinite(state.pauli_kf) & (state.pauli_kf >= 0)
    valid &= jnp.isfinite(value)
    if not on_shell and spec.do_pauli:
        degenerate |= q0_ceiling == pauli_ceiling
    degenerate |= (frame.beta_perpendicular == 0) | (t_center == span)
    unsupported = (span == 0) & frame.above_threshold
    status = jnp.where(~valid, Status.INVALID_INPUT,
        jnp.where(unsupported, Status.UNSUPPORTED,
        jnp.where(value == 0, Status.PHYSICAL_ZERO, Status.OK)))
    gradient = jnp.where((status == Status.OK) | (status == Status.PHYSICAL_ZERO),
                         jnp.where(degenerate, Status.UNDEFINED_DERIVATIVE, Status.OK),
                         status)
    value = jnp.where(valid & ~unsupported, value, jnp.nan)
    return Prediction(jnp.atleast_1d(value), jnp.atleast_1d(status),
                      jnp.atleast_1d(gradient), jnp.full((1,), jnp.nan))
