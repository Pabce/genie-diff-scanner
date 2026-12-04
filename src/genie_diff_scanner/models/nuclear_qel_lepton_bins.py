"""Integral of the Llewellyn-Smith centre-of-mass cross section over a lab lepton bin, at one nuclear state.

NewQELXSec integrates d sigma / d cos* d phi* (nuclear_qel_com.differential) over
the whole centre-of-mass sphere and averages the result over struck nucleons.
The polar axis of that sphere is the boost direction, so the lab lepton energy
is linear in cos* and, at fixed cos*, Q2 (hence the lab lepton angle) is linear
in the cosine of the azimuth. A bin in lab lepton energy and cosine is then a
range of cos* and, inside it, a window of the azimuth. The support conditions
of the cross section (Pauli blocking, positive energy transfer to the nucleon,
the Q2 floor) are limits of the same two kinds, so every edge is a panel edge.

The panel geometry is the one of the Nieves integral (nuclear_nieves_total),
without its Coulomb and RPA parts. The bins of a partition add up to the
integral over the sphere.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from ..core.contracts import Status
from ..numerics.moving_boundary import gauss_legendre
from . import free_weak as weak
from . import nuclear_qel_com as com
from .nuclear_nieves_total import _azimuth_rule, _collapse, _cosine_panels, _cosine_surfaces, _status

# For a nucleon at rest the cross section is a function of Q2 alone and falls over
# decades; cos* panels end at these Q2 (GeV^2), as in the Nieves total.
FORWARD_Q2_CUTS = (0.25, 1., 4., 16., 64.)


def integral(parameters, state, spec, energy, lepton_bin, *, orders=(12, 8), scan=8, **inputs):
    """Prediction of the integral over lepton_bin = (E' low, E' high, cos low, cos high).

    ``orders`` are the Gauss-Legendre orders per panel in cos* and in the azimuth;
    ``scan`` is the number of cells in which a sign change of each edge condition
    is looked for along cos*. ``inputs`` are those of nuclear_qel_com.differential.
    """
    e_low, e_high, c_low, c_high = (jnp.asarray(x, dtype=jnp.float64) for x in lepton_bin)
    mi = inputs.get("initial_mass")
    mf = inputs.get("final_mass")
    ml = inputs.get("lepton_mass")
    if mi is None:
        mi = weak.NEUTRON_MASS if spec.target.neutron else weak.PROTON_MASS
    if mf is None:
        mf = weak.PROTON_MASS if spec.target.neutron else weak.NEUTRON_MASS
    if ml is None:
        ml = weak.LEPTON_MASSES[abs(spec.probe_pdg)]
    q2_min = inputs.get("q2_min", weak.NATIVE_Q2_MIN)
    form_factors = inputs.get("form_factors")
    transfer_cuts = form_factors.transfer_boundaries(parameters) if hasattr(form_factors, "transfer_boundaries") else ()
    on_shell = spec.binding_mode == "OnShell"

    def kinematics(c, phi):
        return com.kinematics(state, spec, energy, c, phi, initial_mass=mi, final_mass=mf, lepton_mass=ml, q2_min=q2_min)

    def density(c, phi):
        return com.differential(parameters, state, spec, energy, c, phi, **inputs)

    # Lab lepton energy = centre + slope cos*.
    forward, backward = kinematics(1., 0.), kinematics(-1., 0.)
    slope = (forward.lepton[3] - backward.lepton[3]) / 2
    centre = (forward.lepton[3] + backward.lepton[3]) / 2
    momentum = jnp.asarray(state.momentum)
    on_shell_energy = jnp.sqrt(mi * mi + jnp.dot(momentum, momentum))
    total = energy + forward.hit[3]
    lowest, highest = e_low, e_high
    if not on_shell:
        highest = jnp.minimum(highest, total - on_shell_energy)                     # energy transfer to the nucleon > 0
        if spec.do_pauli:
            highest = jnp.minimum(highest, total - jnp.sqrt(mf * mf + state.pauli_kf ** 2))
    safe = jnp.where(slope > 0, slope, 1.)
    cmin = jnp.where(slope > 0, jnp.clip(lowest - centre, -safe, safe) / safe, -1.)
    cmax = jnp.where(slope > 0, jnp.clip(highest - centre, -safe, safe) / safe, 1.)
    # A nucleon on the beam axis: Q2 is linear in cos*, and so is the Q2 floor.
    axial = jnp.all(momentum[:2] == 0.)
    q2_centre = (forward.q2 + backward.q2) / 2
    q2_slope = (forward.q2 - backward.q2) / 2
    safe_q2 = jnp.where(q2_slope != 0, q2_slope, 1.)
    floor = (q2_min - q2_centre) / safe_q2
    cmin = jnp.where(axial & (q2_slope > 0), jnp.maximum(cmin, floor), cmin)
    cmax = jnp.where(axial & (q2_slope < 0), jnp.minimum(cmax, floor), cmax)
    bin_valid = (jnp.isfinite(e_low) & jnp.isfinite(e_high) & (e_low >= 0.) & (e_high >= e_low)
                 & jnp.isfinite(c_low) & jnp.isfinite(c_high) & (c_low >= -1.) & (c_high <= 1.) & (c_high >= c_low))
    nonempty = (bin_valid & (e_high > e_low) & (c_high > c_low) & forward.above_threshold & (cmax > cmin)
                & ((slope > 0) | ((centre > lowest) & (centre <= highest))))
    cmin, cmax = (jnp.where(nonempty, c, 0.) for c in (cmin, cmax))

    geometry = dict(energy=energy, potential=0., lepton_mass=ml, on_shell_energy=on_shell_energy, shift=0.,
                    q2_min=q2_min, do_coulomb=False, charge=1 if spec.probe_pdg > 0 else -1, lindhard_pair=None,
                    rpa_medium=None, rpa_scan=0, cosine_bin=(c_low, c_high), transfer_cuts=transfer_cuts)
    edges = _cosine_panels(lambda c: _cosine_surfaces(kinematics, c, **geometry), cmin, cmax, scan)
    cuts = (jnp.asarray(FORWARD_Q2_CUTS) - q2_centre) / safe_q2
    cuts = jnp.where(axial & (q2_slope != 0), jnp.clip(cuts, cmin, cmax), cmin)
    edges = jnp.sort(jnp.concatenate((edges, cuts)))

    # The azimuthal window closes like a square root at a panel end; the sine map removes it.
    c_rule, a_rule = gauss_legendre(orders[0]), gauss_legendre(orders[1])
    nodes = jnp.sin(jnp.pi * c_rule.nodes / 2) ** 2
    weights = c_rule.weights * jnp.pi / 2 * jnp.sin(jnp.pi * c_rule.nodes)

    def row(c):
        phi, measure, tie = _azimuth_rule(kinematics, c, a_rule, **geometry)
        one = _collapse(measure, jax.vmap(lambda angle: density(c, angle))(phi))
        return _status(one.values[0], one.value_status[0] != Status.INVALID_INPUT, one.value_status[0],
                       tie | (one.gradient_status[0] == Status.UNDEFINED_DERIVATIVE))

    def panel(edge):
        low, high = edge
        span = high - low
        return jax.lax.cond(span > 0,
                            lambda _: _collapse(span * weights, jax.lax.map(row, low + span * nodes)),
                            lambda _: _status(jnp.asarray(0.), jnp.asarray(True)), None)

    panels = jax.lax.map(panel, jnp.stack((edges[:-1], edges[1:]), axis=1))
    result = _collapse(jnp.ones_like(edges[:-1]), panels)
    check = density(0., .7)                       # the parameter domain, even when the bin is empty
    valid = (bin_valid & (check.value_status[0] != Status.INVALID_INPUT)
             & (result.value_status[0] != Status.INVALID_INPUT))
    return _status(result.values[0], valid, result.value_status[0],
                   result.gradient_status[0] == Status.UNDEFINED_DERIVATIVE)
