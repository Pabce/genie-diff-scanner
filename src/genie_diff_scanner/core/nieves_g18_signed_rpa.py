"""Prepared stock C12 antineutrino RPA/Coulomb operator."""
from dataclasses import replace
from functools import lru_cache, partial
import gzip
import hashlib
from importlib.resources import files
import json

import jax
import jax.numpy as jnp
import numpy as np

from .contracts import Current, Interaction, Status, Target
from .nieves_correlated_pieces import with_correlated_pieces
from .nieves_g18_radius import stock_radius_cells
from .nieves_total import TOTAL, compile_nieves_total
from ..models import free_weak, nuclear_general, nuclear_nieves_local_coulomb, nuclear_nieves_total
from ..models import bounded_qag31, nuclear_qel_com

_COULOMB = 'CoulombScale'
_INTERACTION = Interaction(-14, Current.CC, Target(1000060120, 12, 6), 'QEL', 2212)


_MANIFEST_SHA256 = 'f7ea0071dd8d403928b974e49dba4748db0a26e6810982da9972b334b705fdfd'
_PLAN_SHA256 = '6e1dd4cae5b4d34038ee1799f494e6e0e5f80e1c8de3fd1df18563bcf3a7fa50'
_SCALE = 'QEL-CC-XSecScale'
_ANGLE = 'CabibboAngle'
_INACTIVE = ('nuclear::LFG-MomentumCutOff', 'nuclear::SRC-Ermv-C',
             'nuclear::SRC-Ermv-sigma', 'IntegralNuclearInfluenceCutoffEnergy')
_DEFAULT = (_COULOMB, _SCALE, _ANGLE, *_INACTIVE)
_TENSOR = tuple(key for key in free_weak.cc_parameter_keys() if key not in (_SCALE, _ANGLE))
_REMOVAL = 'nuclear::RFG-NucRemovalE@Pdg=1000060120'
_R0 = 'NUCL-R0'
_SRC = 'nuclear::SRC-Fraction'
_PMAX = 'nuclear::LFG-MomentumMax'
_SUPPORTED = (*_DEFAULT, *_TENSOR, _REMOVAL, _R0)
_SELECTABLE = (*_SUPPORTED, _SRC, _PMAX)


def _worst(flags):
    # Zero contributions can coexist with occupied bins. The whole reducer
    # classifies physical zeros after summing the valid contributions.
    return jnp.where(jnp.any(flags == Status.INVALID_INPUT), Status.INVALID_INPUT,
                     jnp.max(jnp.where(flags == Status.PHYSICAL_ZERO, Status.OK, flags)))


def _stock_vertex_geometry(rule, order, target, constants, stock_r0):
    """Move the upper limit of the normalized vertex law and the literal GENIE potential."""
    records = rule['rows']
    radii = jnp.asarray([r['radius'] for r in records])
    masses = jnp.asarray([r['radial_weight'] for r in records])
    volts = jnp.asarray([r['potential'] for r in records])
    if any(r['momenta'] != [0.] for r in records[-order:]):
        raise ValueError('Expected the finite-empty final vertex panel')
    unit = 3 * target.a**(1/3)
    upper = unit * stock_r0
    nodes = (np.polynomial.legendre.leggauss(order)[0] + 1.) / 2.
    lower = float((radii[-order] - upper * nodes[0]) / (1. - nodes[0]))
    np.testing.assert_allclose(radii[-order:], lower + (upper-lower)*nodes, rtol=1e-14)
    factor = -4*jnp.pi*constants['alpha']*constants['hbarc']

    def calculate(r0):
        end = unit*r0
        moved = radii.at[-order:].add((end-upper)*nodes)
        surface = moved[-order:]
        original = radii[-order:]
        ratio = ((end-lower)/(upper-lower) * (surface/original)**2
                 * nuclear_general.density(surface,target)/nuclear_general.density(original,target))
        raw = masses.at[-order:].multiply(ratio)

        def potential(radius):
            def integrand(r):
                return target.z*nuclear_general.density(r,target)*r*jnp.minimum(1., r/radius)
            return factor*bounded_qag31.two_panel(integrand,0.,end,absolute_tolerance=1.,
                                                  relative_tolerance=1e-4).value
        return moved, jax.vmap(potential)(moved), raw/jnp.sum(raw)

    calculate_with_tangent = jax.jit(lambda r: jax.jvp(calculate, (r,), (jnp.ones_like(r),)))

    @lru_cache(maxsize=3)
    def geometry(r0):
        primal, tangent = calculate_with_tangent(r0)
        if not all(np.isfinite(v).all() for v in (*primal,*tangent)):
            raise ValueError('Unresolved stock vertex or literal Coulomb quadrature')
        if r0 == stock_r0:
            np.testing.assert_allclose(primal[1], volts, rtol=3e-13, atol=0.)
        return tuple(map(np.asarray,primal)),tuple(map(np.asarray,tangent))
    return geometry


def compile_stock_signed_rpa_total(spec, *, interaction, observable, numerics=None,
                                   free_parameters=None, asset_root=None):
    """Compile the stock 1 GeV signed owner from its fixed source measure."""
    spec = dict(spec)
    marker = spec.pop('generated_g18_signed_rule', None)
    contact_rule = spec.pop('stock_radius_contact_rule', False)
    if type(contact_rule) is not bool:
        raise ValueError('stock_radius_contact_rule requires a boolean')
    encoded = json.dumps(spec, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if marker is not True or hashlib.sha256(encoded).hexdigest() != _MANIFEST_SHA256:
        raise ValueError('Expected the resolved stock G18 signed manifest')
    if interaction != _INTERACTION or observable != TOTAL:
        raise ValueError('Expected a stock C12 antineutrino CCQE proton total')
    selected = _DEFAULT if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= set(_SELECTABLE):
        raise ValueError('Unsupported or repeated stock G18 signed coordinate')
    response = tuple(k for k in selected if k in (_ANGLE, _COULOMB, _REMOVAL, _R0, *_TENSOR))
    varied_keys = tuple(k for k in response if k != _ANGLE)
    assets = files('genie_diff_scanner.assets')
    contents = assets.joinpath('nieves_g18_signed_plan.json.gz').read_bytes()
    if hashlib.sha256(contents).hexdigest() != _PLAN_SHA256:
        raise ValueError('Unexpected stock G18 signed integration rule')
    plan = json.loads(gzip.decompress(contents))
    if asset_root is None:
        asset_root = assets
    base = {**spec, 'selectors': {**spec['selectors'], 'RPA': False}}
    adapter = compile_nieves_total(base, interaction=interaction, observable=observable,
                                   numerics=numerics, free_parameters=(), asset_root=asset_root)
    target = nuclear_general.Target(12, 6, False)
    profile = nuclear_qel_com.Spec(target, -14, 'UseNuclearModel', True)
    template = nuclear_qel_com.State(*(jnp.asarray(spec['state'][key])
                                       for key in nuclear_qel_com.State._fields))
    physics = {key: spec['constants'][key] for key in ('initial_mass', 'final_mass', 'lepton_mass',
                                                       'gf', 'pion_mass', 'q2_min', 'hbarc')}
    basis = free_weak.cc_parameter_keys()
    nominal = spec['parameters']

    radii = jnp.asarray([row['radius'] for rule in plan['rules'] for row in rule['rows']])
    max_fermi = float(jnp.max(nuclear_general.local_fermi_momentum(radii, target, hbarc=physics['hbarc'])))

    def validate(parameters):
        if adapter.parameter_validator is not None:
            adapter.parameter_validator(parameters)
        if not .99 <= float(parameters[_COULOMB]) <= 1.01:
            raise ValueError('CoulombScale is outside the resolved stock signed interval')
        if abs(float(parameters[_R0]) - nominal[_R0]) > .00101:
            raise ValueError('Radius outside the checked stock surface panel')
        if parameters[_REMOVAL] <= 0.:
            raise ValueError('Expected positive constant stock removal energy')
        if parameters[_SCALE] < 0.:
            raise ValueError('The total scale must be nonnegative')
        if not max_fermi < parameters[_INACTIVE[0]] < parameters['nuclear::LFG-MomentumMax']:
            raise ValueError('Momentum cutoff outside the stock inactive interval')
        if parameters['IntegralNuclearInfluenceCutoffEnergy'] <= 1.:
            raise ValueError('The stock 1 GeV owner requires the nuclear branch')
        if any(float(parameters[key]) != value for key, value in nominal.items() if key not in _SUPPORTED):
            raise ValueError('The stock signed source requires its resolved fixed parameters')

    def available(parameters, points, selected):
        return ((points[:, 0] == 1.) & (_PMAX not in selected)
                & ((_COULOMB not in selected) | (parameters[_COULOMB] == 1.)))

    @partial(jax.jit, static_argnames=('atom',))
    def node(ff, scale, removal, radius, literal, momenta, weights, direction, radial_slope, potential_slope, atom):

        def response_at(ff, momentum, potential, current_removal, r):
            fermi = nuclear_general.local_fermi_momentum(r, target, hbarc=physics['hbarc'])
            state = template._replace(pauli_kf=fermi, removal=current_removal)
            if atom:
                return nuclear_nieves_total.angular_integral(
                    ff, state, profile, 1., radius=r, potential=potential, relative_q_shift=0.,
                    config=nuclear_nieves_total.NativeConfig(do_rpa=True),
                    rule=nuclear_nieves_total.Rule(cosine=64, azimuth=12, cosine_scan=64, rpa_scan=24),
                    **physics)
            return nuclear_nieves_local_coulomb.moving_response(
                ff, state, profile, 1., r, momentum, potential, 0., (32, 32, 16),
                do_rpa=True, split_rpa_outer=True, signed_density=True, **physics)

        def quantity(current_scale, current_ff=ff, current_removal=removal, dr0=0.):
            r = radius + radial_slope * dr0
            potential = (literal + potential_slope * dr0) * current_scale

            def point(row):
                momentum, weight = row

                def occupied():
                    prediction = response_at(current_ff, momentum, potential, current_removal, r)
                    value, gradient = prediction.value_status[0], prediction.gradient_status[0]
                    # The fixed-source controls have explicit owner columns.
                    # Preserve native support or topology failure statuses.
                    gradient = jnp.where((gradient == Status.UNQUALIFIED) & (value <= Status.PHYSICAL_ZERO),
                                         value, gradient)
                    return prediction.total.reshape(()), value, gradient

                def padding():
                    return jnp.asarray(0.), jnp.int64(Status.PHYSICAL_ZERO), jnp.int64(Status.PHYSICAL_ZERO)

                return jax.lax.cond(weight > 0., occupied, padding)

            values, status, gradient = jax.lax.map(point, (momenta, weights))
            return weights @ values, (_worst(status), _worst(gradient))

        if any(key != _COULOMB for key in varied_keys):
            inputs = {**ff, _COULOMB: scale, _REMOVAL: removal, _R0: 0.}
            values = jnp.stack([inputs[key] for key in varied_keys])

            def varied(x):
                current = {**inputs, **dict(zip(varied_keys, x, strict=True))}
                return quantity(current[_COULOMB], {k: current[k] for k in ff}, current[_REMOVAL], current[_R0])

            rate, tangent, flags = jax.jvp(varied, (values,), (direction,), has_aux=True)
            return rate, tangent, *flags
        if _COULOMB not in response:
            rate, flags = quantity(scale)
            return rate, jnp.zeros_like(rate), *flags
        rate, derivative, flags = jax.jvp(
            quantity, (scale,), (jnp.ones_like(scale),), has_aux=True)
        return rate, derivative, *flags

    @lru_cache(maxsize=2)
    def tensor_batch(atom):
        # Tensor parameters enter only the amplitude. Share the geometry and
        # the primal angular integration across a bounded set of directions.
        def batch(ff, scale, removal, radius, literal, momenta, weights, directions):
            def apply(direction):
                return node(ff, scale, removal, radius, literal, momenta, weights,
                            direction, 0., 0., atom)
            return jax.vmap(apply)(directions)
        return jax.jit(batch)

    rows = [rule['rows'] for rule in plan['rules']]
    if len(rows) != 2 or [len(rule) for rule in rows] != [544, 816]:
        raise ValueError('Expected both complete signed source measures')

    @lru_cache(maxsize=2)
    def split_geometry(rule):
        return stock_radius_cells(plan['rules'][rule], rule+2, target, spec['constants'])

    @lru_cache(maxsize=2)
    def fixed_geometry(rule):
        return _stock_vertex_geometry(plan['rules'][rule], rule+2, target, spec['constants'], nominal[_R0])

    def pieces(parameters, points, rule, start, stop):
        if not np.array_equal(np.asarray(points), np.array([[1.]])):
            raise ValueError('The stock signed source is resolved at exactly 1 GeV')
        ff = {key: parameters[key] for key in basis}
        rates, derivatives, stat, grads, masses = [], [], [], [], []
        r0 = float(parameters[_R0])
        moved = None
        if contact_rule:
            moved = split_geometry(rule)(r0)
        elif _R0 in response or r0 != nominal[_R0]:
            primal, tangent = fixed_geometry(rule)(r0)
            moved = [[entry] for entry in zip(*primal, *tangent, strict=True)]
        for i, record in enumerate(rows[rule][start:stop], start):
            entries = (moved[i] if moved is not None else
                       [(record['radius'], record['potential'], record['radial_weight'], 0., 0., 0.)])
            for radius, literal, mass, radius_slope, potential_slope, mass_slope in entries:
                momenta, weights = np.asarray(record['momenta']), np.asarray(record['weights'])
                atom = momenta[0] == 0.
                if not atom:
                    padding = 4 * plan['rules'][rule]['momentum_order'] - len(momenta)
                    momenta, weights = np.pad(momenta, (0, padding)), np.pad(weights, (0, padding))
                args = (ff, parameters[_COULOMB], parameters[_REMOVAL], radius, literal, momenta, weights)
                if len(varied_keys) >= 4 and set(varied_keys).issubset(_TENSOR):
                    directions = np.eye(len(varied_keys))
                    direction_rates, derivative, statuses, gradients = tensor_batch(bool(atom))(*args, directions)
                    rate = direction_rates[0]
                    status = _worst(statuses)
                    gradient = _worst(gradients)
                elif any(key != _COULOMB for key in varied_keys):
                    # Linearizing the full angular fold retains every nested quadrature
                    # intermediate. Stream one forward tangent through that fold at a time.
                    partials = []
                    for direction in np.eye(len(varied_keys)):
                        rate, partial, status, gradient = node(*args, direction, radius_slope, potential_slope, bool(atom))
                        partials.append(partial)
                    derivative = jnp.stack(partials)
                else:
                    rate, derivative, status, gradient = node(*args, None, radius_slope, potential_slope, bool(atom))
                rates.append(mass * rate)
                weighted = mass * derivative
                if _R0 in varied_keys:
                    weighted = weighted.at[varied_keys.index(_R0)].add(mass_slope*rate)
                derivatives.append(weighted)
                stat.append(status)
                grads.append(gradient)
                masses.append(mass)
        total = jnp.sum(jnp.stack(rates))
        summed = jnp.sum(jnp.stack(derivatives), axis=0)
        columns = {_ANGLE: -2 * jnp.tan(parameters[_ANGLE]) * total}
        if any(key != _COULOMB for key in varied_keys):
            columns.update(zip(varied_keys, summed, strict=True))
        else:
            columns[_COULOMB] = summed
        selected_columns = jnp.asarray([columns[k] for k in response], dtype=total.dtype)[None, :]
        return (total[None], selected_columns, _worst(jnp.stack(stat))[None],
                _worst(jnp.stack(grads))[None], jnp.asarray([sum(masses)]))

    def boundary(parameters, points, selected):
        return (((_SCALE in selected) & (parameters[_SCALE] == 0.))
                | ((_SRC in selected) & (parameters[_SRC] == 0.)))

    def checked_only(*args):
        raise ValueError('Use the signed owner through its checked prediction interface')

    registry = tuple(replace(leaf, activity='inactive' if name in _INACTIVE else 'active')
                     if name in _SELECTABLE else leaf
                     for name, leaf in zip(adapter.parameter_names, adapter.parameter_registry, strict=True))
    return with_correlated_pieces(
        replace(adapter, free_parameters=selected, parameter_registry=registry,
                kernel=checked_only, coarse_kernel=checked_only, prediction_kernel=checked_only,
                coarse_prediction_kernel=checked_only, parameter_validator=validate,
                availability_kernel=available, boundary_kernel=boundary),
        piece_kernel=pieces, piece_sizes=tuple(map(len, rows)), response_coordinates=response,
        inactive_coordinates=_INACTIVE, piece_size=4, manifest_identity=_MANIFEST_SHA256 + _PLAN_SHA256 + (':radius-contacts-v1' if contact_rule else ''))
