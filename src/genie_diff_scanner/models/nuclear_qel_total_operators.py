"""Selected numerical derivative checks for the owning LocalFGM expectation."""
from typing import NamedTuple
import math

import jax
import jax.numpy as jnp
import numpy as np

from . import nuclear_general as nuclear
from . import nuclear_local_mb as mb
from . import nuclear_qel_local as local_qel
from . import nuclear_qel_radial_boundary as boundary
from . import nuclear_qel_total as total
from . import nuclear_radial as radial
from . import nuclear_vertex_policy as vertex
from . import free_weak as weak
from ..core.contracts import Prediction, Status

CONTROLS = ('pmax', 'cutoff', 'src_fraction', 'removal', 'r0', 'influence_cutoff')
XML_KEYS = (*weak.cc_parameter_keys(), *CONTROLS)
MB_KEYS = ('mb_center', 'mb_sigma')


class Operators(NamedTuple):
    prediction: Prediction
    names: tuple[str, ...]
    derivative: object
    errors: object
    status: object

    def jvp(self, direction):
        direction = jnp.asarray(direction, dtype=jnp.float64)
        if direction.shape != self.derivative.shape or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match the selected coordinates')
        self._check()
        return self.prediction.total, jnp.dot(self.derivative, direction)

    def vjp(self, cotangent):
        cotangent = jnp.asarray(cotangent, dtype=jnp.float64)
        if cotangent.shape or not bool(jnp.isfinite(cotangent)):
            raise ValueError('The owning total requires a finite scalar cotangent')
        self._check()
        return self.prediction.total, cotangent * self.derivative

    def _check(self):
        valid = (self.prediction.value_status == Status.OK) | (self.prediction.value_status == Status.PHYSICAL_ZERO)
        if not bool(jnp.all(valid)) or not bool(jnp.all(self.status == Status.OK)):
            raise ValueError('At least one selected derivative failed the checked numerical contract')


def _domain(name, local, rp, medium, spec, energy, influence_cutoff, mass):
    if not spec.average_over_nucleons:
        return Status.OK
    if name in ('energy', 'influence_cutoff'):
        return Status.UNDEFINED_DERIVATIVE if energy == influence_cutoff else Status.OK
    if name not in CONTROLS:
        return Status.OK
    if (name == 'removal' and rp.removal == 0 and spec.radial.force_positive
            and not spec.radial.momentum_dependent):
        return Status.UNDEFINED_DERIVATIVE
    if energy <= influence_cutoff:
        try:
            radial.derivative_domain(local, rp, spec.interaction.target, mass, spec.radial,
                                     (name,), hbarc=medium.local_hbarc,measure_profile='native_accepted_state')
        except ValueError:
            return Status.UNDEFINED_DERIVATIVE
        return Status.OK
    if name in ('pmax', 'cutoff'):
        kf = float(nuclear.local_fermi_momentum(0., spec.interaction.target, hbarc=medium.local_hbarc))
        try:
            nuclear.derivative_domain(local, kf, spec.radial.histogram, (name,))
        except ValueError:
            return Status.UNDEFINED_DERIVATIVE
    if ((name == 'src_fraction' and local.src_fraction in (0., 1.)) or
            (name == 'cutoff' and local.cutoff == local.pmax)):
        return Status.UNDEFINED_DERIVATIVE
    return Status.OK


def checked_jacobian(parameters, local, rp, medium, spec, energy, influence_cutoff,
                     *, coarse, fine, names=None, held_state=None, value_rtol=3e-7,
                     value_atol=0., gradient_rtol=5e-5, radial_relative=3e-7,
                     maxwell_boltzmann=None, mb_orders=(16, 32), **options):
    """Check two live rules for requested XML or explicit energy derivatives.

    Gradient tolerances scale absolute column changes by parameter units and
    total size. A selected R0 column also has its own relative gate so a
    small tail cannot pass merely because it is small compared to the total.
    """
    if not jax.config.x64_enabled:
        raise ValueError('Checked LocalFGM operators require JAX x64')
    mb_enabled = spec.average_over_nucleons and spec.use_maxwell_boltzmann and not spec.radial.force_positive
    constant_replacement = mb_enabled and not spec.radial.momentum_dependent and rp.removal < 0.
    mb_active = mb_enabled and (spec.radial.momentum_dependent or constant_replacement)
    keys = (*XML_KEYS, *MB_KEYS) if mb_active else XML_KEYS
    names = keys if names is None else tuple(names)
    if len(names) != len(set(names)) or set(names) - {*keys, 'energy'}:
        raise ValueError('Select distinct LocalFGM derivative coordinates')
    if not all(math.isfinite(v) and v >= 0 for v in (gradient_rtol, radial_relative)):
        raise ValueError('Gradient tolerances must be finite and nonnegative')
    args = parameters, local, rp, medium, spec, energy, influence_cutoff
    prediction, flags = total.predict(*args, coarse=coarse, fine=fine, held_state=held_state,
        rtol=value_rtol, atol=value_atol, _mark_switch=False, _boundary_details=True,
        maxwell_boltzmann=maxwell_boltzmann, mb_orders=mb_orders, **options)
    value_status = int(prediction.value_status[0])
    derivatives = np.full(len(names), np.nan)
    errors = np.full(len(names), np.nan)
    statuses = np.full(len(names), value_status)
    if not names or value_status not in (Status.OK, Status.PHYSICAL_ZERO):
        if not names and value_status in (Status.OK, Status.PHYSICAL_ZERO):
            prediction = prediction._replace(gradient_status=jnp.full_like(prediction.gradient_status, Status.OK))
        return Operators(prediction, names, jnp.asarray(derivatives), jnp.asarray(errors),
                         jnp.asarray(statuses))

    mass = options.get('initial_mass')
    if mass is None:
        mass = weak.NEUTRON_MASS if spec.interaction.target.neutron else weak.PROTON_MASS
    if int(prediction.gradient_status[0]) == Status.UNDEFINED_DERIVATIVE and int(flags) == 0:
        raise RuntimeError('Missing cause for a LocalFGM derivative boundary')
    ordinary = energy <= influence_cutoff
    for i, name in enumerate(names):
        statuses[i] = _domain(name, local, rp, medium, spec, energy, influence_cutoff, mass)
        if statuses[i] == Status.OK and int(flags) and bool(total.boundary_affects(
                flags, name, spec, ordinary, constant_replacement=constant_replacement)):
            statuses[i] = Status.UNDEFINED_DERIVATIVE
    if spec.average_over_nucleons and ordinary and 'r0' in names:
        index = names.index('r0')
        clipped = (spec.radial.method == 'density' and bool(
            vertex.realistic_envelope(rp.r0, spec.interaction.target).clipped))
        if statuses[index] == Status.OK and not clipped:
            radius = radial.radius_limit(rp, spec.interaction.target, spec.radial)
            for rule, mb_order in zip((coarse, fine), mb_orders):
                replacement = (total.DEFAULT_MB if maxwell_boltzmann is None
                               else maxwell_boltzmann) if mb_active else None
                endpoint = local_qel.fixed_radius(parameters, local, rp, medium,
                    spec.interaction, spec.radial, energy, radius, momentum_order=rule.momentum,
                    orientation_order=rule.orientation, angular_order=rule.angular, phi_order=rule.phi,
                    angular_method='shifted-transfer', momentum_partition=spec.momentum_partition,
                    maxwell_boltzmann=replacement, mb_order=mb_order, **options)
                endpoint_status = int(boundary.normalized_boundary(local, rp,
                    spec.interaction.target, spec.radial, prediction, endpoint,
                    local_hbarc=medium.local_hbarc).status)
                if endpoint_status != Status.OK:
                    statuses[index] = endpoint_status
                    break

    values = dict(parameters) | dict(zip(CONTROLS, (*local, rp.removal, rp.r0, influence_cutoff)))
    values['energy'] = energy
    if mb_active:
        replacement = total.DEFAULT_MB if maxwell_boltzmann is None else maxwell_boltzmann
        values.update(zip(MB_KEYS, replacement))
    good = [i for i, s in enumerate(statuses) if s == Status.OK]
    selected = tuple(names[i] for i in good)
    start = jnp.asarray([values[key] for key in selected], dtype=jnp.float64)

    def evaluate(vector, rule, mb_order):
        active = values | dict(zip(selected, vector))
        ff = {key: active[key] for key in parameters}
        lp = nuclear.LocalParameters(*(active[name] for name in CONTROLS[:3]))
        rp = radial.RadialParameters(active['r0'], active['removal'])
        replacement = mb.Parameters(*(active[name] for name in MB_KEYS)) if mb_active else maxwell_boltzmann
        return total.predict_rule(ff, lp, rp, medium, spec, active['energy'],
                                  active['influence_cutoff'], rule=rule, held_state=held_state,
                                  maxwell_boltzmann=replacement, mb_order=mb_order, **options).total

    if good:
        coarse_gradient = jax.jit(jax.jacrev(lambda x: evaluate(x, coarse, mb_orders[0])))(start)
        fine_gradient = jax.jit(jax.jacrev(lambda x: evaluate(x, fine, mb_orders[1])))(start)
        error = jnp.abs(fine_gradient - coarse_gradient)
        scale = jnp.maximum(jnp.abs(start), .1)
        allowed = value_atol + gradient_rtol * jnp.abs(prediction.total)
        passes = jnp.isfinite(error) & (error * scale <= allowed)
        if spec.average_over_nucleons and ordinary and 'r0' in selected:
            index = selected.index('r0')
            passes = passes.at[index].set(passes[index] &
                (error[index] <= radial_relative * jnp.abs(fine_gradient[index])))
        statuses[good] = np.where(np.asarray(passes), Status.OK, Status.NONCONVERGED)
        derivatives[good] = np.where(np.asarray(passes), np.asarray(fine_gradient), np.nan)
        errors[good] = np.asarray(error)
    gradient = next((Status(int(s)) for s in statuses if s != Status.OK), Status.OK)
    prediction = prediction._replace(gradient_status=jnp.full_like(prediction.gradient_status, gradient))
    return Operators(prediction, names, jnp.asarray(derivatives), jnp.asarray(errors),
                     jnp.asarray(statuses))
