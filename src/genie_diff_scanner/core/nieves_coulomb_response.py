"""Compile the SRC0 LocalFGM Coulomb total from its original histogram bins."""
from dataclasses import replace
import hashlib
import json
import math

import jax
import jax.numpy as jnp
import numpy as np

from .contracts import Status
from .nieves_coulomb_matrix import with_coulomb_response_columns
from ..models import free_weak
from ..models import nuclear_binding_domain as binding
from ..models import nuclear_qel_com as com
from ..models.nieves_coulomb_atom import complete_correction, make_atom_kernel
from ..models.nieves_coulomb_bins import NAMES, make_kernels


def radial_panels(interior_edges, bins):
    """Build half-open panels over the full normalized radius of each bin."""
    if not isinstance(interior_edges, (tuple, list)) or len(interior_edges) != bins:
        raise ValueError('Every original momentum bin requires a radial partition')
    rows = []
    for edges in interior_edges:
        if not isinstance(edges, (tuple, list)):
            raise ValueError('Radial partition requires an ordered sequence')
        if any(type(x) not in (int, float) or not math.isfinite(x) or not 0 < x < 1 for x in edges):
            raise ValueError('Interior radius fractions must lie strictly between zero and one')
        if any(left >= right for left, right in zip(edges, edges[1:])):
            raise ValueError('Interior radius fractions must increase strictly')
        boundaries = [0., *edges, 1. + 8 * np.finfo(float).eps]
        rows.append(np.column_stack((boundaries[:-1], boundaries[1:])))
    panels = np.zeros((bins, max(map(len, rows)), 2))
    for index, row in enumerate(rows):
        panels[index, :len(row)] = row
    return panels


def _digest(data):
    encoded = json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def compile_bin_correction(adapter, doc, resolved, parsed, edges, config, baseline_rules, controls):
    """Compile paired terms from the configured numerical rules and shared source."""
    front, piece_size, atom_rule, orders = parsed
    expected = dict(vertex_r0='NUCL-R0', coulomb_r0='NUCL-R0', coulomb_scale=NAMES[0],
                    qvalue_shift=NAMES[2], influence_cutoff='IntegralNuclearInfluenceCutoffEnergy')
    child = resolved.child
    unique = {field: [entry.coordinate for entry in resolved.parameter_fields if entry.field == field]
              for field in ('removal', 'pmax')}
    if (controls != expected or unique['removal'] != [NAMES[1]] or
            unique['pmax'] != ['nuclear::LFG-MomentumMax'] or config.coulomb_rmax_mode != 'VertexGenerator' or
            sum(item.coordinate == NAMES[1] for item in resolved.parameter_fields) != 1 or
            child.flags['momentum_dependent'] or (child.flags['use_mb'] and not child.flags['force_positive']) or
            doc.get('form_factor_inputs') is not None):
        raise ValueError('This bin correction requires the resolved stock LocalFGM response controls')
    if front < 24 or piece_size != 1 or atom_rule.cosine < 64 or atom_rule.azimuth < 8 or atom_rule.cosine_scan < 64:
        raise ValueError('Require the resolved shell prefix, stationary-atom rule and single-bin pieces')
    required = ((1, 2, 3, 32, 32, 12, 64), (2, 3, 4, 64, 64, 12, 96))
    if any(any(order < minimum for order, minimum in zip(axis, minima, strict=True))
           for axis, minima in zip(orders, required, strict=True)):
        raise ValueError('The supplied Coulomb rules do not resolve the checked response columns')
    for rule, minimum_d, minimum_scan in zip(baseline_rules, (64, 96), (48, 64), strict=True):
        if (rule.momentum < 3 or rule.transfer_energy < 64 or rule.transfer_momentum < minimum_d or
                rule.transfer_scan < 12 or rule.cosine_scan < minimum_scan):
            raise ValueError('The baseline needs independently refined momentum transfer and azimuthal support')
    cutoff_entries = [entry.coordinate for entry in resolved.parameter_fields if entry.field == 'cutoff']
    inactive = {controls['influence_cutoff']}
    if len(cutoff_entries) == 1 and sum(entry.coordinate == cutoff_entries[0] for entry in resolved.parameter_fields) == 1:
        inactive.add(cutoff_entries[0])
    inactive = tuple(k for k in adapter.free_parameters if k in inactive)
    coordinates = tuple(k for k in adapter.free_parameters
                        if k not in {'QEL-CC-XSecScale', 'CabibboAngle', *inactive})
    if any(k in inactive for k in cutoff_entries):
        original_boundary = adapter.boundary_kernel
        def cutoff_boundary(parameters, points, selected):
            prior = False if original_boundary is None else original_boundary(parameters, points, selected)
            momentum = resolved.rebind(parameters).parameters.momentum
            return prior | (momentum.cutoff == momentum.pmax)
        adapter = replace(adapter, boundary_kernel=cutoff_boundary)
    radius_key = controls['vertex_r0']
    if not set(coordinates).issubset({*NAMES, radius_key, *free_weak.cc_parameter_keys()}):
        raise ValueError('Selected derivatives extend beyond the qualified LocalFGM Coulomb basis')
    nbins = child.spec.nbins
    panels = radial_panels(edges, nbins)
    rules = {label: (*axis, 12) for label, axis in zip(('coarse','fine'), orders, strict=True)}
    prepare, moving = make_kernels(doc, resolved, panels, rules, coordinates)
    atom = make_atom_kernel(doc, resolved, coordinates, potential_order=64)
    complete = complete_correction(moving, atom, nbins)
    state = com.State(*(jnp.asarray(doc['state'][key]) for key in com.State._fields))
    spec = com.Spec(child.target, 14, 'UseNuclearModel', True)
    physics = doc['constants']
    radius_index = coordinates.index(radius_key) if radius_key in coordinates else None
    endpoint = None
    if radius_index is not None:
        from ..models.nieves_coulomb_radius import radius_endpoint
        geometry, endpoint = radius_endpoint(doc, resolved, state, spec, config, controls, atom_rule)
        previous_available = adapter.availability_kernel
        previous_boundary = adapter.boundary_kernel
        def available(parameters, points, selected):
            return previous_available(parameters, points, selected) & geometry(parameters)[2]
        def radius_boundary(parameters, points, selected):
            return previous_boundary(parameters, points, selected) | geometry(parameters)[3]
        adapter = replace(adapter, availability_kernel=available, boundary_kernel=radius_boundary)

    @jax.jit
    def domain(parameters):
        current = resolved.rebind(parameters)
        radius_end = 3. * parameters[controls['vertex_r0']] * child.target.a**(1./3.)
        support = binding.local_constant_momentum_support(current, radius_end, hbarc=physics['hbarc'])
        bound = binding.independent_binding(support, state._replace(removal=current.parameters.removal),
                                            spec, physics['initial_mass'])
        return bound.valid & ~bound.has_invalid_support, bound.touches_lightcone

    def prepare_source(parameters, points, label):
        result = prepare(parameters, points, label), domain(parameters)
        return result if endpoint is None else (*result, endpoint(parameters, points))

    def correction(parameters, points, label, start, stop, prepared):
        source, (valid, boundary) = prepared[:2]
        value, matrix, status, gradient = complete(parameters, points, label, start, stop, source)
        ordinary = points[:,0] < parameters[controls['influence_cutoff']]
        status = jnp.where(ordinary, status, Status.UNSUPPORTED)
        status = jnp.where(valid & (parameters[NAMES[2]] > -1.), status, Status.INVALID_INPUT)
        gradient = jnp.where(status[:,None] <= 1,
                             jnp.where(boundary, Status.UNDEFINED_DERIVATIVE, gradient), status[:,None])
        if radius_index is not None:
            factor, _, signed_edge, endpoint_flags = prepared[2]
            edge_value = signed_edge if start == nbins else 0.
            matrix = matrix.at[:,radius_index].add(factor * (edge_value - value))
            incoming = gradient[:,radius_index]
            gradient = gradient.at[:,radius_index].set(jnp.where(incoming <= 1,
                jnp.where(endpoint_flags == Status.OK, incoming, endpoint_flags), incoming))
        return jnp.where(status <= 1, value, jnp.nan), matrix, status, gradient

    def baseline(kernel):
        active = tuple(k for k in coordinates if k not in (controls['coulomb_scale'], radius_key))
        @jax.jit
        def evaluate(parameters, points):
            def selected(values):
                current = dict(parameters, **dict(zip(active, values, strict=True)))
                result = kernel(current, points)
                return result.total, (result.total, result.value_status[0], result.gradient_status[0])
            vector = jnp.asarray([parameters[k] for k in active], dtype=jnp.float64)
            if active:
                columns, (value, status, gradient) = jax.jacfwd(selected, has_aux=True)(vector)
            else:
                _, (value, status, gradient) = selected(vector)
                columns = jnp.zeros((value.size, 0), dtype=value.dtype)
            ordered = {k: columns[:,i] for i,k in enumerate(active)}
            ordered[controls['coulomb_scale']] = jnp.zeros_like(value)
            if endpoint is not None:
                factor, bare_edge, _, endpoint_flags = endpoint(parameters, points)
                ordered[radius_key] = factor * (bare_edge - value)
            full = jnp.stack([ordered[k] for k in coordinates], axis=1) if coordinates else columns
            flags = jnp.broadcast_to(gradient[:,None], full.shape)
            if radius_index is not None:
                flags = flags.at[:,radius_index].set(jnp.where(gradient <= 1,
                    jnp.where(endpoint_flags == Status.OK, gradient, endpoint_flags), gradient))
            return value, full, status, flags
        return evaluate

    baselines = {'coarse': baseline(adapter.coarse_prediction_kernel), 'fine': baseline(adapter.prediction_kernel)}
    def baseline_columns(parameters, points, label, names):
        if names != coordinates:
            raise ValueError('Baseline and correction coordinates must have identical ordering')
        return baselines[label](parameters, points)

    provenance = {'manifest': _digest(doc)}
    for label in rules:
        provenance[label+'_rule'] = _digest([doc['rules'][label], rules[label], edges, doc['coulomb_correction']['atom_rule']])
    return with_coulomb_response_columns(
        adapter, response_coordinates=coordinates, column_floors={k:.01 for k in coordinates},
        correction_kernel=correction, baseline_column_kernel=baseline_columns, prepare_kernel=prepare_source,
        correction_sizes=(nbins+1, nbins+1), piece_size=1, provenance=provenance,
        cabibbo_coordinate='CabibboAngle', inactive_coordinates=inactive)
