"""Complete normalized correlated LocalFGM pieces and weak response columns."""
from dataclasses import dataclass, fields, replace
import hashlib
import json

import jax.numpy as jnp
import numpy as np

from .contracts import Prediction, Status
from .nieves_local_coulomb_operators import _failure
from .nieves_scaled_operators import ScaledNievesPrediction
from .prediction_adapter import PredictionAdapter, valid_status


@dataclass(frozen=True)
class CorrelatedPiecePrediction(ScaledNievesPrediction):
    piece_kernel: object = None
    piece_sizes: tuple = ()
    piece_size: int = 16
    response_coordinates: tuple = ()
    inactive_coordinates: tuple = ()
    scale_coordinate: str = 'QEL-CC-XSecScale'
    manifest_identity: str = ''
    piece_executor: object = None
    replay_source_sha256: str = ''
    replay_runtime_sha256: str = ''
    raw_derivative_reason: str = ''
    raw_derivative_domain: object = None

    def with_piece_executor(self, executor, *, source_sha256, runtime_sha256):
        """Replay complete packets only after full source/runtime verification.

        The library additionally binds packets to the complete manifest,
        ordered response basis, parameters, points and normalized piece key.
        Every row, column, status and total measure mass remains checked here.
        """
        if not callable(executor):
            raise ValueError('A complete-packet executor is required')
        for digest in (source_sha256, runtime_sha256):
            if (not isinstance(digest, str) or len(digest) != 64 or
                    any(c not in '0123456789abcdef' for c in digest)):
                raise ValueError('Verified source and runtime SHA256 identities are required')
        return replace(self, piece_executor=executor, replay_source_sha256=source_sha256,
                       replay_runtime_sha256=runtime_sha256)

    def _identity(self, parameters, points, key):
        digest = hashlib.sha256()
        digest.update(json.dumps((self.manifest_identity, self.replay_source_sha256, self.replay_runtime_sha256, key, self.response_coordinates)).encode())
        for name in sorted(parameters):
            array = np.ascontiguousarray(np.asarray(parameters[name]))
            digest.update(name.encode())
            digest.update(str((array.dtype.str, array.shape)).encode())
            digest.update(array.tobytes())
        array = np.ascontiguousarray(np.asarray(points))
        digest.update(str((array.dtype.str, array.shape)).encode())
        digest.update(array.tobytes())
        return digest.hexdigest()

    def _rule(self, parameters, points, index):
        nrow = points.shape[0]
        ncol = len(self.response_coordinates)
        rows = []
        may_qualify = jnp.zeros((nrow,), dtype=bool)
        if (self.raw_derivative_reason == 'nieves_ordinary_correlated_response' and
                self.raw_derivative_domain is not None):
            may_qualify = jnp.broadcast_to(jnp.asarray(
                self.raw_derivative_domain(parameters, points), dtype=bool), (nrow,))
        size = self.piece_sizes[index]
        for start in range(0, size, self.piece_size):
            stop = min(start + self.piece_size, size)
            key = (('coarse', 'fine')[index], start, stop, self.response_coordinates)
            if self.piece_executor is None:
                payload = self.piece_kernel(parameters, points, index, start, stop)
            else:
                identity = self._identity(parameters, points, key)
                def checksum(data):
                    digest = hashlib.sha256()
                    for field in data:
                        array = np.ascontiguousarray(np.asarray(field))
                        digest.update(str((array.dtype.str, array.shape)).encode())
                        digest.update(array.tobytes())
                    return digest.hexdigest()
                def evaluate():
                    data = self.piece_kernel(parameters, points, index, start, stop)
                    return dict(identity=identity, payload=data, payload_sha256=checksum(data))
                packet = self.piece_executor(key, evaluate, parameters, points)
                if (not isinstance(packet, dict) or set(packet) != {'identity', 'payload', 'payload_sha256'}
                        or packet['identity'] != identity):
                    raise ValueError('Stale or incomplete correlated piece identity')
                payload = packet['payload']
                if not isinstance(payload, (tuple, list)) or len(payload) != 5:
                    raise ValueError('Complete value, columns, statuses and source mass required')
                if packet['payload_sha256'] != checksum(payload):
                    raise ValueError('Corrupted correlated replay payload')
            if not isinstance(payload, (tuple, list)) or len(payload) != 5:
                raise ValueError('Complete value, columns, statuses and source mass required')
            value, columns, status, gradient, mass = map(jnp.asarray, payload)
            if (value.shape != (nrow,) or status.shape != (nrow,) or gradient.shape != (nrow,)
                    or mass.shape != (nrow,) or columns.shape != (nrow, ncol)):
                raise ValueError('Incomplete correlated piece rows or ordered columns')
            for flag in (status, gradient):
                if (not jnp.issubdtype(flag.dtype, jnp.integer) or
                        not bool(jnp.all((flag >= Status.OK) & (flag <= Status.DIVERGENT)))):
                    raise ValueError('Invalid correlated piece status')
            consistent = jnp.isfinite(value) & (value >= 0.) & ((status != Status.PHYSICAL_ZERO) | (value == 0.))
            status = jnp.where(valid_status(status) & ~consistent, Status.INVALID_INPUT, status)
            if not bool(jnp.all(jnp.isfinite(mass) & (mass >= 0.))):
                raise ValueError('Invalid globally normalized source mass')
            # Raw _status intentionally uses UNQUALIFIED until the owning
            # source profile and paired column gates are checked. Physical
            # undefined/failure flags are never converted or hidden by it.
            gradient = jnp.where(valid_status(status) & may_qualify & (gradient == Status.UNQUALIFIED), status, gradient)
            gradient = jnp.where(valid_status(gradient) & ~jnp.all(jnp.isfinite(columns), axis=1),
                                 Status.UNQUALIFIED, gradient)
            gradient = jnp.where(valid_status(status), gradient, status)
            rows.append((value, columns, status, gradient, mass))
        mass = jnp.sum(jnp.stack([r[4] for r in rows]), axis=0)
        if not bool(jnp.all(jnp.abs(mass - 1.) < 5e-14)):
            raise ValueError('Incomplete whole correlated source measure')
        value = jnp.sum(jnp.stack([r[0] for r in rows]), axis=0)
        columns = jnp.sum(jnp.stack([r[1] for r in rows]), axis=0)
        status = _failure([r[2] for r in rows])
        gradient = _failure([r[3] for r in rows])
        status = jnp.where(valid_status(status),
                           jnp.where(jnp.isfinite(value), jnp.where(value == 0., Status.PHYSICAL_ZERO, Status.OK),
                                     Status.INVALID_INPUT), status)
        gradient = jnp.where(valid_status(status), jnp.where(valid_status(gradient), status, gradient), status)
        prediction = Prediction(value[None, :], status[None, :], gradient[None, :], jnp.zeros_like(value)[None, :])
        return prediction, columns

    def _assemble(self, parameters, points):
        fine, columns = self._rule(parameters, points, 1)
        coarse, other = self._rule(parameters, points, 0)
        valid = valid_status(fine.value_status) & valid_status(coarse.value_status)
        error = jnp.where(valid, jnp.abs(fine.values - coarse.values), jnp.nan)
        tolerance = self.numerics.absolute_tolerance + min(self.numerics.relative_tolerance, 3e-6) * jnp.abs(fine.values)
        status = jnp.where(valid_status(fine.value_status), jnp.where(valid_status(coarse.value_status),
            jnp.where(jnp.isfinite(error) & (error <= tolerance), fine.value_status, Status.NONCONVERGED),
            coarse.value_status), fine.value_status)
        gradient = _failure([fine.gradient_status[0], coarse.gradient_status[0]])[None, :]
        gradient = jnp.where(valid_status(status), jnp.where(valid_status(gradient), status, gradient), status)
        result = self._boundaries(Prediction(fine.values, status, gradient, error), parameters, points)
        scales = jnp.asarray([jnp.maximum(jnp.abs(parameters[k]), .01) for k in self.response_coordinates])
        agreed = jnp.all(self._column_convergence(columns, other, scales, jnp.abs(result.total)[:, None]), axis=1)
        gradient = jnp.where(valid_status(result.gradient_status) & ~agreed,
                             Status.NONCONVERGED, result.gradient_status)
        return result._replace(gradient_status=gradient), columns, other

    def _prediction(self, parameters, points):
        return self._assemble(parameters, points)[0]

    def _checked_columns(self, parameters, points):
        p, x = self._validate(parameters, points)
        result, fine, coarse = self._assemble(p, x)
        if not bool(jnp.all(valid_status(result.value_status) & valid_status(result.gradient_status))):
            raise ValueError('Correlated source, support or column unavailable')
        columns = {key: fine[:, i] for i, key in enumerate(self.response_coordinates)}
        columns.update((key, jnp.zeros_like(result.total)) for key in self.inactive_coordinates)
        if self.scale_coordinate in self.free_parameters:
            if not bool(p[self.scale_coordinate] > 0.):
                raise ValueError('The exact total-scale column requires a positive scale')
            columns[self.scale_coordinate] = result.total / p[self.scale_coordinate]
        if not set(self.free_parameters) <= set(columns):
            raise ValueError('Unqualified correlated response coordinate')
        return result.total, (jnp.stack([columns[key] for key in self.free_parameters], axis=1)
                              if self.free_parameters else jnp.zeros((x.shape[0], 0)))

    def jacobian(self, parameters, points):
        return self._checked_columns(parameters, points)[1]

    def jvp(self, parameters, points, direction):
        direction = jnp.asarray(direction, dtype=jnp.float64)
        if direction.shape != (len(self.free_parameters),) or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        rate, matrix = self._checked_columns(parameters, points)
        return rate, matrix @ direction

    def vjp(self, parameters, points, cotangent):
        rate, matrix = self._checked_columns(parameters, points)
        cotangent = jnp.asarray(cotangent, dtype=jnp.float64)
        if cotangent.shape != rate.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        return rate, cotangent @ matrix


def with_correlated_pieces(adapter, *, piece_kernel, piece_sizes, response_coordinates,
                           inactive_coordinates=(), piece_size=16, manifest_identity,
                           raw_derivative_reason='', raw_derivative_domain=None):
    if not isinstance(adapter, PredictionAdapter) or adapter.coarse_prediction_kernel is None:
        raise ValueError('Paired source-resolved prediction required')
    if (len(piece_sizes) != 2 or any(type(n) is not int or n < 1 for n in piece_sizes)
            or type(piece_size) is not int or piece_size < 1 or not callable(piece_kernel)):
        raise ValueError('A complete normalized static piece plan is required')
    coordinates = tuple(response_coordinates)
    if len(set(coordinates)) != len(coordinates) or not set(coordinates) <= set(adapter.parameter_names):
        raise ValueError('Explicit unique response-coordinate order required')
    values = {f.name: getattr(adapter, f.name) for f in fields(PredictionAdapter)}
    return CorrelatedPiecePrediction(**values, piece_kernel=piece_kernel, piece_sizes=tuple(piece_sizes),
        piece_size=piece_size, response_coordinates=coordinates, inactive_coordinates=tuple(inactive_coordinates),
        manifest_identity=manifest_identity, transpose_from_jacobian=True,
        raw_derivative_reason=raw_derivative_reason, raw_derivative_domain=raw_derivative_domain)


def compile_correlated_profile(adapter, *, declaration, manifest, resolved, apply_ff,
                               template, spec, config, controls, physics, hbarc):
    """Bind the independently reviewed positive-removal ordinary profile."""
    import jax
    from ..models import nuclear_nieves_local_correlated as correlated
    from ..models import nuclear_nieves_local_shape as shape
    from ..models import nuclear_nieves_total as total
    from ..models import nuclear_coulomb, nuclear_binding_domain, nuclear_general, free_weak

    required = {'coarse', 'fine', 'state_panels', 'transfer_orders', 'atom_rule', 'piece_size'}
    if not isinstance(declaration, dict) or set(declaration) - {'pmax_panels'} != required:
        raise ValueError('Declare both complete correlated Local quadrature rules')
    orders = []
    for name in ('coarse', 'fine'):
        row = declaration[name]
        if not isinstance(row, dict) or set(row) != {'radius', 'central', 'momentum'}:
            raise ValueError('Declare correlated radial, central and incoming orders')
        values = tuple(row[k] for k in ('radius', 'central', 'momentum'))
        if any(type(n) is not int for n in values) or values[0] < 1 or min(values[1:]) < 2:
            raise ValueError('Positive correlated quadrature orders required')
        orders.append(values)
    transfer = tuple(declaration['transfer_orders'])
    if (len(transfer) != 3 or any(type(n) is not int or n < 2 for n in transfer)
            or type(declaration['state_panels']) is not int or declaration['state_panels'] < 2
            or type(declaration['piece_size']) is not int or declaration['piece_size'] < 1
            or orders[0] == orders[1] or any(a > b for a, b in zip(*orders, strict=True))):
        raise ValueError('Complete increasing correlated refinement required')
    if (not isinstance(declaration['atom_rule'], dict) or
            set(declaration['atom_rule']) != {'cosine', 'azimuth', 'cosine_scan'}):
        raise ValueError('Declare the stationary correlated atom rule')
    atom = total.Rule(**declaration['atom_rule'])
    response_physics = {key: physics[key] for key in
        ('initial_mass', 'final_mass', 'lepton_mass', 'gf', 'pion_mass', 'q2_min')}
    source = resolved.child
    if (source.selection.algorithm.name != 'genie::LocalFGM' or
            not source.flags['momentum_dependent'] or not source.flags['force_positive'] or
            source.target.a != 12 or source.target.z != 6 or not source.target.neutron or
            spec.probe_pdg != 14 or spec.binding_mode != 'UseNuclearModel' or not spec.do_pauli or
            not config.average_over_nucleons or config.use_averaged_tensor or config.do_rpa or
            config.do_coulomb or not config.lindhard_local or not config.pauli_local or
            config.vertex_method != 'density'):
        raise ValueError('The reviewed correlated ordinary C12 source profile is required')
    panels = declaration.get('pmax_panels')
    if panels is not None:
        if (not isinstance(panels, list) or not panels or
                any(type(k) is not int or not 0 <= k < 4*source.spec.nbins for k in panels) or
                len(set(panels)) != len(panels) or 'local_correlated_vertex_rule' in manifest):
            raise ValueError('Declare distinct regular radial panel indices for the pmax geometry route')
        from ..models import nuclear_nieves_correlated_literal as literal
    roles = {}
    for field in ('src_fraction', 'removal'):
        rows = [item for item in resolved.parameter_fields if item.field == field]
        if len(rows) != 1 or sum(item.coordinate == rows[0].coordinate for item in resolved.parameter_fields) != 1:
            raise ValueError('Independent source SRC and removal coordinates required')
        roles[field] = rows[0].coordinate
    cutoff_fields = [item for item in resolved.parameter_fields if item.field == 'cutoff']
    if len(cutoff_fields) == 1:
        coordinate = cutoff_fields[0].coordinate
        if (sum(item.coordinate == coordinate for item in resolved.parameter_fields) == 1
                and coordinate not in controls.values() and coordinate not in free_weak.cc_parameter_keys()):
            roles['cutoff'] = coordinate
    if panels is not None:
        bindings = [item.coordinate for item in resolved.parameter_fields if item.field == 'pmax']
        if len(bindings)!=1 or sum(item.coordinate==bindings[0] for item in resolved.parameter_fields)!=1:
            raise ValueError('Expected an independent source momentum maximum coordinate')
        roles['pmax'] = bindings[0]
        if tuple(adapter.free_parameters) != (bindings[0],):
            raise ValueError('The refined source geometry profile qualifies the single pmax coordinate')
    scale = 'QEL-CC-XSecScale'
    influence = controls['influence_cutoff']
    ff_fields = set(free_weak.cc_parameter_keys()) - {scale}
    requested=tuple(adapter.free_parameters)
    vertex_declaration=manifest.get('local_correlated_vertex_rule')
    if controls['vertex_r0'] in requested:
        if vertex_declaration is None:
            raise ValueError('Selected correlated R0 requires explicit independent vertex quadratures')
        adapter=replace(adapter,free_parameters=tuple(k for k in requested if k!=controls['vertex_r0']))
    r0key = controls['vertex_r0']
    qkey = controls['qvalue_shift']
    if qkey is None or r0key is None or influence is None:
        raise ValueError('Explicit ordinary correlated vertex, shift and cutoff required')
    if (qkey not in ff_fields and qkey != scale and qkey not in roles.values()
            and all(item.coordinate != qkey for item in resolved.parameter_fields)
            and all(coordinate != qkey for role, coordinate in controls.items()
                    if role != 'qvalue_shift')):
        roles['qvalue_shift'] = qkey
    response = tuple(k for k in adapter.free_parameters if k in set(roles.values()) | ff_fields)
    inactive = tuple(k for k in adapter.free_parameters if k == influence)
    supported = set(roles.values()) | ff_fields | {scale, influence}

    def selected_controls(p):
        return total.Controls(vertex_r0=p[r0key], influence_cutoff=p[influence],
            coulomb_parameters=nuclear_coulomb.Parameters(hbarc=hbarc))

    def cutoff_domain(child, p):
        momentum = child.parameters.momentum
        end = 3 * p[r0key] * child.target.a**(1./3.)
        _, peak = nuclear_binding_domain._local_fermi_range(child.target, end, hbarc)
        initial = physics['initial_mass']
        energy = jnp.hypot(initial, peak) + child.parameters.removal
        cap = jnp.sqrt(jnp.maximum((energy - initial) * (energy + initial), 0.))
        # The ROOT fill coordinate divides by N-1. Physical bin edges
        # divide by N. Bound every occupied fill conservatively by using
        # the next possible bin above the ForcePositive cap.
        count = child.spec.nbins
        fill_bound = (cap + momentum.pmax / count) * count / max(count - 1, 1)
        return ((child.spec.nbins > 1) & jnp.isfinite(fill_bound)
                & (momentum.cutoff > jnp.maximum(peak, fill_bound))
                & (momentum.cutoff < momentum.pmax))

    def available(p, points, selected):
        child = resolved.rebind(p)
        geometry = {roles[k] for k in ('pmax','cutoff') if k in roles}
        regular = cutoff_domain(child,p) if geometry.intersection(selected) else True
        return (set(selected) <= supported and regular and (child.parameters.momentum.src_fraction > 0.)
                & (child.parameters.momentum.src_fraction < 1.) & (child.parameters.removal > 0.)
                & (p[scale] > 0.) & (points[:, 0] > 0.)
                & (points[:, 0] < p[influence]))

    def raw_derivative_domain(p, points):
        child = resolved.rebind(p)
        momentum = child.parameters.momentum
        end = 3*p[r0key]*child.target.a**(1./3.)
        minimum, _ = nuclear_binding_domain._local_fermi_range(child.target, end, hbarc=hbarc)
        initial = physics['initial_mass']
        cap_energy = jnp.hypot(initial, minimum) + child.parameters.removal
        cap = jnp.sqrt(jnp.maximum((cap_energy-initial)*(cap_energy+initial), 0.))
        width = momentum.pmax/child.spec.nbins
        first_fill = nuclear_general._native_fill_grid(jnp.asarray(momentum.pmax), child.spec)[1]
        # If no tail reaches the first fill, nonempty core bins have an
        # accepted interval and finite-empty histograms keep their p=0 atom.
        # Otherwise a strict cap margin retains a positive first-bin slice
        # at every radius, giving the required uniform acceptance bound.
        accepted_margin = (momentum.cutoff <= first_fill) | (cap > width)
        numeric = jnp.all(jnp.isfinite(jnp.asarray((*momentum, child.parameters.removal))))
        source = (numeric & (momentum.pmax > 0.) & (momentum.cutoff <= momentum.pmax)
                  & (jnp.floor(1000*momentum.pmax) == child.spec.nbins)
                  & nuclear_general.local_sampler_configuration_valid(
                      momentum.src_fraction, child.parameters.src_removal_sigma)
                  & nuclear_general.local_histogram_arithmetic_valid(minimum)
                  & jnp.isfinite(p[r0key]) & (p[r0key] > 0.))
        return (source & accepted_margin & (momentum.src_fraction > 0.)
                & (momentum.src_fraction < 1.) & (child.parameters.removal > 0.)
                & (p[scale] > 0.) & jnp.isfinite(points[:, 0])
                & (points[:, 0] > 0.) & (points[:, 0] < p[influence]))

    original_boundary = adapter.boundary_kernel
    def boundary(p, points, selected):
        original = False if original_boundary is None else original_boundary(p, points, selected)
        if roles['src_fraction'] in selected:
            original |= (p[roles['src_fraction']] == 0.) | (p[roles['src_fraction']] == 1.)
        if roles['removal'] in selected:
            original |= p[roles['removal']] == 0.
        return original

    def vertex(p, index):
        radius, central, _ = orders[index]
        if panels is not None:
            return literal.refined_vertex(resolved.rebind(p), selected_controls(p), config,
                physics['initial_mass'], ordinary_order=radius, central_order=central, panel_indices=panels)
        return shape.refined_vertex_rule(resolved.rebind(p), selected_controls(p), config,
            physics['initial_mass'], regular_order=radius, first_order=central)

    sizes = tuple(int(vertex(manifest['parameters'], index).radius.size) for index in range(2))

    def refined_start(index):
        return None if panels is None else sizes[index]-len(panels)*(orders[index][0]+1)

    def point_piece(p, row, index, start, count):
        law = vertex(p, index)
        fixed_law = jax.tree_util.tree_map(jax.lax.stop_gradient, law)
        base = jnp.asarray([p[k] for k in response])
        radius, central, momentum = orders[index]
        def physics_at(values):
            current = dict(p)
            current.update(zip(response, values))
            result = correlated.ordinary_integral(apply_ff(current), template, spec, row[0],
                resolved.rebind(current), config=config, controls=selected_controls(current),
                radial_order=radius, central_order=central, state_panels=declaration['state_panels'],
                state_order=momentum, transfer_orders=transfer, atom_rule=atom,
                relative_q_shift=current[qkey], hbarc=hbarc, part=(start, count),
                _vertex_rule=fixed_law, _literal_rule=panels is not None,
                _literal_refined_start=refined_start(index), **response_physics)
            return result.total, (result.total, result.value_status[0], result.gradient_status[0])
        matrix, (value, status, gradient) = jax.jacfwd(physics_at, has_aux=True)(base)
        mass = jnp.sum(shape._sliced(law.weights, start, count))
        return value, matrix, status, gradient, mass

    from functools import partial
    @partial(jax.jit, static_argnames=('index', 'count'))
    def evaluate_piece(p, points, index, start, count):
        return jax.lax.map(lambda row: point_piece(p, row, index, start, count), points)

    def pieces(p, points, index, start, stop):
        return evaluate_piece(p, points, index, jnp.asarray(start, dtype=jnp.int32), stop-start)

    values = {field.name: getattr(adapter, field.name) for field in fields(PredictionAdapter)}
    def raw_prediction(p, points, index):
        radius, central, momentum = orders[index]
        def at(row):
            return correlated.ordinary_integral(apply_ff(p), template, spec, row[0],
                resolved.rebind(p), config=config, controls=selected_controls(p),
                radial_order=radius, central_order=central, state_panels=declaration['state_panels'],
                state_order=momentum, transfer_orders=transfer, atom_rule=atom,
                relative_q_shift=p[qkey], hbarc=hbarc, _vertex_rule=vertex(p,index) if panels is not None else None,
                _literal_rule=panels is not None, _literal_refined_start=refined_start(index), **response_physics)
        result = jax.lax.map(at, points)
        return jax.tree_util.tree_map(lambda a: a.T, result)

    values.update(availability_kernel=available, boundary_kernel=boundary,
        prediction_kernel=lambda p, x: raw_prediction(p, x, 1),
        coarse_prediction_kernel=lambda p, x: raw_prediction(p, x, 0),
        kernel=lambda p, x: raw_prediction(p, x, 1).total,
        coarse_kernel=lambda p, x: raw_prediction(p, x, 0).total)
    source_adapter = PredictionAdapter(**values)
    identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    result = with_correlated_pieces(source_adapter, piece_kernel=pieces, piece_sizes=sizes,
        response_coordinates=response, inactive_coordinates=inactive,
        piece_size=declaration['piece_size'], manifest_identity=identity,
        raw_derivative_reason='nieves_ordinary_correlated_response',
        raw_derivative_domain=raw_derivative_domain)

    if panels is not None:
        from .nieves_correlated_pmax import attach, jump_operator
        kernel = jump_operator(resolved,config=config,controls=selected_controls,apply_ff=apply_ff,
                                template=template,spec=spec,physics=response_physics,orders=orders,
                                transfer=transfer,atom=atom,hbarc=hbarc,qkey=qkey)
        return attach(result,response,roles['pmax'],kernel,source.spec.nbins-1)
    if vertex_declaration is not None:
        from .nieves_correlated_vertex import connect_vertex
        return connect_vertex(result,manifest=manifest,declaration=vertex_declaration,resolved=resolved,
            template=template,spec=spec,physics=physics,hbarc=hbarc,controls=controls,
            source_rule=declaration,source_orders=orders,requested=requested)
    return result
