"""Checked below-cutoff owner for the deterministic signed LocalFGM source."""
from dataclasses import replace
from functools import partial
import hashlib
import json

import jax
import jax.numpy as jnp
import numpy as np

from ..models import nuclear_binding_domain as binding, nuclear_coulomb
from ..models import nuclear_general as general, nuclear_measure as measure
from ..models import nuclear_nieves_local_correlated as correlated
from ..models import nuclear_nieves_local_shape as shape, nuclear_nieves_total as total
from ..models import nuclear_nieves_transfer as transfer, nuclear_qel_forward as forward
from ..models import nuclear_radial as radial
from .contracts import Status
from .nieves_correlated_pieces import with_correlated_pieces


def compile_signed_moving(adapter, *, manifest, resolved, apply_ff, template,
                          spec, config, controls, physics, hbarc):
    child = resolved.child
    if (child.selection.algorithm.name != 'genie::LocalFGM' or
            not child.flags['momentum_dependent'] or child.flags['force_positive'] or
            child.flags['use_mb'] or (child.target.a, child.target.z, child.target.neutron) != (12, 6, True) or
            spec.probe_pdg != 14 or spec.binding_mode != 'UseNuclearModel' or not spec.do_pauli or
            config.do_coulomb or config.do_rpa or
            config.vertex_method != 'density' or config.coulomb_rmax_mode != 'VertexGenerator' or
            not (config.average_over_nucleons and config.lindhard_local and config.pauli_local)):
        raise ValueError('Expected the signed moving C12 LocalFGM density owner')

    names = []
    for role in ('src_fraction', 'removal'):
        matches = [item.coordinate for item in resolved.parameter_fields if item.field == role]
        if len(matches) != 1 or sum(item.coordinate == matches[0] for item in resolved.parameter_fields) != 1:
            raise ValueError('Independent SRC and removal coordinates are required')
        names.append(matches[0])
    response = tuple(name for name in names if name in adapter.free_parameters)
    if set(response) != set(adapter.free_parameters):
        raise ValueError('The signed moving profile qualifies SRC and removal coordinates')
    r0key, cutoff, shift = (controls[key] for key in ('vertex_r0', 'influence_cutoff', 'qvalue_shift'))
    if None in (r0key, cutoff, shift) or len({*names, r0key, cutoff, shift}) != 5:
        raise ValueError('Independent vertex, cutoff and shift controls are required')

    declaration = manifest['local_signed_moving_rule']
    if not isinstance(declaration, dict) or set(declaration) != {'coarse', 'fine', 'piece_size'}:
        raise ValueError('Declare paired signed moving source rules')
    width = declaration['piece_size']
    if type(width) is not int or width < 1:
        raise ValueError('Expected a positive radial piece size')
    rules = []
    for rule in ('coarse', 'fine'):
        settings = declaration[rule]
        if not isinstance(settings, dict) or set(settings) != {'radial', 'inner', 'outer'}:
            raise ValueError('Declare signed moving radial and two angular bands')
        r = tuple(settings['radial'])
        inner, outer = (settings[band] for band in ('inner', 'outer'))
        if any(len(item) != 5 for item in (inner, outer)) or len(r) != 2:
            raise ValueError('Expected two radial and five conditional quadrature settings')
        axes = (*r, *inner, *outer)
        if any(type(a) is not int or a < 2 for a in axes):
            raise ValueError('All signed moving quadrature axes must be at least two')
        rules.append((r, tuple(inner), tuple(outer)))
    for low, high in zip(*rules, strict=True):
        if low == high or any(a > b for a, b in zip(low, high, strict=True)):
            raise ValueError('Paired signed moving quadratures must refine each band')

    p0 = manifest['parameters']
    mi, mf, ml = (physics[key] for key in ('initial_mass', 'final_mass', 'lepton_mass'))
    response_physics = {key: physics[key] for key in ('initial_mass', 'final_mass', 'lepton_mass',
                        'gf', 'pion_mass', 'q2_min')}
    atom = total.Rule(cosine=64, azimuth=8, cosine_scan=64)
    radial_spec = radial.RadialSpec(child.spec, momentum_dependent=True, force_positive=False)
    # Only the two declared differentiable inputs vary. The complete real-support
    # vertex partition is independent of them for the signed no-MB law.
    frozen = {key: value for key, value in p0.items() if key not in names}
    r0 = p0[r0key]
    edge = 3 * r0 * child.target.a ** (1 / 3)
    source_controls = total.Controls(vertex_r0=r0, influence_cutoff=p0[cutoff],
                                    coulomb_parameters=nuclear_coulomb.Parameters(hbarc=hbarc))
    nominal = resolved.rebind(p0)
    partitions = np.asarray(radial.radial_partition(
        nominal.parameters.momentum, radial.RadialParameters(r0, nominal.parameters.removal),
        child.target, mi, radial_spec, hbarc=hbarc))
    outside = partitions[partitions >= 4.]
    if not outside.size or not 4. <= outside[0] < edge:
        raise ValueError('Expected a radial boundary for the outer response band')
    switch = float(outside[0])
    axes = []
    for (regular, central), _, _ in rules:
        rule = shape.refined_vertex_rule(nominal, source_controls, config, mi,
                                        regular_order=regular, first_order=central)
        radius, weights = map(np.asarray, (rule.radius, rule.weights))
        if not bool(rule.valid) or abs(float(weights.sum()) - 1.) >= 5e-14:
            raise ValueError('Invalid signed moving source vertex law')
        active = weights > 0.
        order = np.argsort(radius[active], kind='stable')
        axes.append((radius[active][order], weights[active][order]))

    def validate(p):
        if adapter.parameter_validator is not None:
            adapter.parameter_validator(p)
        if any(not np.array_equal(np.asarray(p[k]), value) for k, value in frozen.items()):
            raise ValueError('This signed moving mesh requires its declared fixed profile coordinates')

    def available(p, points, chosen):
        return ((set(chosen) <= set(names)) & (p[names[0]] > 0.) & (p[names[0]] < 1.)
                & (points[:, 0] > 0.) & (points[:, 0] < p[cutoff]))

    def boundary(p, points, chosen):
        original = adapter.boundary_kernel(p, points, chosen) if adapter.boundary_kernel else False
        return original | ((names[0] in chosen) & ((p[names[0]] == 0.) | (p[names[0]] == 1.)))

    def domain(p, points):
        current = resolved.rebind(p)
        cert = binding.local_correlated_remnant_domain(current, edge, template.nucleus_mass, mi, hbarc=hbarc)
        return available(p, points, response) & cert.valid & ~cert.has_invalid_support & ~cert.touches_lightcone

    @partial(jax.jit, static_argnames=('settings',))
    def calculate(p, points, radii, weights, settings):
        incoming, panels, *angles = settings

        def prediction(row):
            energy = row[0]

            def conditional(values):
                active = dict(p)
                active.update(zip(response, values, strict=True))
                current = resolved.rebind(active)
                params = current.parameters
                certificate = binding.local_correlated_remnant_domain(current, edge, template.nucleus_mass,
                                                                      mi, hbarc=hbarc)
                valid = (certificate.valid & ~certificate.has_invalid_support & ~certificate.touches_lightcone
                         & (energy > 0.) & (energy < active[cutoff]))

                def radius_point(radius):
                    kf = general.local_fermi_momentum(radius, current.target, hbarc=hbarc)
                    held = template._replace(kf_initial=kf, pauli_kf=kf)
                    face = forward.forward_recoil(held, spec, radial_spec, energy, params.removal,
                                                  params.momentum.pmax, initial_mass=mi, final_mass=mf,
                                                  lepton_mass=ml)
                    contacts = (face.join, face.root, transfer.zero_energy_recoil_contact(kf, mi, mf),
                                general.positive_removal_cap(kf, mi, params.removal))
                    edges = jnp.concatenate((jnp.linspace(0., .71, panels + 1), jnp.array(contacts)))
                    law = measure.conditional_rule(current, radius, mass=mi, nucleus_mass=template.nucleus_mass,
                                                    order=incoming, hbarc=hbarc, momentum_boundaries=edges)
                    result = correlated.fixed_radius(apply_ff(active), held, spec, energy, current, radius,
                        config=config, state_panels=panels, state_order=incoming, transfer_orders=tuple(angles),
                        atom_rule=atom, binding_certificate=certificate, relative_q_shift=active[shift],
                        _state_rule=law, split_contacts=False, _split_fermi_witness=True, hbarc=hbarc, **response_physics)
                    mass = jnp.sum(law.weights)
                    vstatus = jnp.where(valid & (jnp.abs(mass - 1.) < 5e-14), result.value_status[0],
                                        jnp.where(valid, Status.INVALID_INPUT, Status.UNSUPPORTED))
                    return result.total.reshape(()), vstatus, jnp.where(valid & (result.gradient_status[0] == Status.UNQUALIFIED),
                        vstatus, result.gradient_status[0]), mass

                rate, values, gradients, mass = jax.lax.map(radius_point, radii)
                value = jnp.dot(weights, rate)
                return value, (value, jnp.max(values), jnp.max(gradients), jnp.dot(weights, mass))

            columns, (rate, status, grad, mass) = jax.jacfwd(conditional, has_aux=True)(
                jnp.asarray([p[key] for key in response]))
            return rate, columns, status, grad, mass

        return jax.lax.map(prediction, points)

    def pieces(p, points, index, start, stop):
        radius, weights = axes[index]
        slice_end = start + int(np.searchsorted(radius[start:stop], switch))
        parts = [calculate(p, points, radius[a:b], weights[a:b], rules[index][band])
                 for a, b, band in ((start, slice_end, 1), (slice_end, stop, 2)) if a < b]
        if len(parts) == 1:
            return parts[0]
        low, high = parts
        return (low[0] + high[0], low[1] + high[1], jnp.maximum(low[2], high[2]),
                jnp.maximum(low[3], high[3]), low[4] + high[4])

    pieces.vertex_axes = tuple(axes)
    source_adapter = replace(adapter, availability_kernel=available, boundary_kernel=boundary,
                      parameter_validator=validate)
    result = with_correlated_pieces(source_adapter, piece_kernel=pieces, piece_sizes=tuple(len(r) for r, _ in axes),
        response_coordinates=response, piece_size=width,
        manifest_identity=hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        raw_derivative_reason='nieves_ordinary_correlated_response', raw_derivative_domain=domain)
    return result
