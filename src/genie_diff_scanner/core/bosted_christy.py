"""Named Bosted–Christy Fit free density and supported projections."""
import math

import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction, Status
from .prediction_adapter import compile_prediction
from ..models import bosted_christy as response, bosted_christy_integrals, bosted_christy_projection
from ..models import bosted_christy_xsec as point


def _element_keys(key):
    size = response.RESPONSE_VECTORS.get(key.removeprefix(response.PREFIX))
    return (key,) if size is None else tuple(f'{key}[{i}]' for i in range(size))


def flatten_parameters(parameters):
    """Export explicit scalar and element identities from the owning XML vectors."""
    if set(parameters) != point.PARAMETER_KEYS:
        raise ValueError('Exact free Bosted–Christy scalar/vector closure required')
    result = {}
    for key in sorted(parameters):
        names = _element_keys(key)
        value = parameters[key]
        if len(names) == 1:
            result[key] = value
        else:
            if len(value) != len(names):
                raise ValueError('Bosted vector length mismatch: '+key)
            result.update(zip(names, value))
    return result


def compile_bosted_christy(spec, *, interaction, observable, numerics=None, free_parameters=None):
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters', 'assets', 'constants'}
    if set(spec) != fields or spec['assets']:
        raise ValueError('Exact standalone free Bosted–Christy manifest required')
    if spec['configuration'] != 'Fit':
        raise NotImplementedError('Explicit named Bosted–Christy Fit profile required')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    probe, target = interaction.probe_pdg, interaction.target
    if (interaction.current != Current.EM or abs(probe) not in (11, 13, 15) or interaction.process != 'RES' or
            target.kind != 'nucleon' or interaction.hit_pdg != target.pdg or interaction.native_channel is not None):
        raise NotImplementedError('Explicit stationary free charged-lepton Fit interaction required')
    keys = tuple(sorted(point.PARAMETER_KEYS))
    bindings = {key: _element_keys(key) for key in keys}
    if set(spec['parameters']) != {name for values in bindings.values() for name in values}:
        raise ValueError('Exact scalar and vector-element Fit XML coordinates required')

    def unpack(p):
        return {key: p[names[0]] if len(names) == 1 else jnp.asarray([p[name] for name in names])
                for key, names in bindings.items()}

    constants = dict(spec['constants'])
    projected = observable == 'd2Sigma_dEprime_dcostheta'
    expected = {'response', 'alpha', 'free_w2_floor'} | ({'geometry'} if projected else set())
    if set(constants) != expected:
        raise ValueError('Explicit native fit and projection constants required')
    c = dict(constants['response'])
    if set(c) != set(response.Constants._fields):
        raise ValueError('Complete explicit response constants required')
    angular = tuple(c.pop('angular_momenta'))
    if len(angular) != 7 or any(type(n) is not int or n < 0 for n in angular):
        raise ValueError('Seven native resonance angular momenta required')
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
           for v in (*c.values(), constants['alpha'], constants['free_w2_floor'])):
        raise ValueError('Finite positive response constants required')
    fit = point.Constants(response.Constants(**c, angular_momenta=angular), constants['alpha'], constants['free_w2_floor'])
    options = dict(target_z=target.Z, probe=probe, constants=fit)
    geometry = dict(constants['geometry']) if projected else {}
    if projected and (set(geometry) != {'mass', 'incident_mass', 'final_mass'} or any(
            type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in geometry.values())):
        raise ValueError('Explicit positive physical masses for the outgoing projection required')
    numerics = Numerics(order=24, relative_tolerance=3e-6) if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')

    def prediction(raw):
        value, status = raw.value[None], raw.value_status[None]
        return Prediction(value, status, status, jnp.asarray(raw.error)[None])

    coarse = None
    if observable == 'd2Sigma_dW_dQ2':
        coordinates = ('energy_GeV', 'W_GeV', 'Q2_GeV2')
        measure = Measure(('W', 'Q2'), 'GeV^-5', 'per_nucleon')
        fine = lambda p, row: prediction(point.density(unpack(p), *row, **options))
    elif projected:
        coordinates = ('energy_GeV', 'Eprime_GeV', 'costheta_l')
        measure = Measure(('Eprime', 'costheta_l'), 'GeV^-3', 'per_nucleon')
        fine = lambda p, row: prediction(bosted_christy_projection.outgoing_density(unpack(p), *row, **options, **geometry))
    elif observable == 'supported_WQ2_box':
        coordinates = ('energy_GeV', 'W_lower_GeV', 'W_upper_GeV', 'Q2_lower_GeV2', 'Q2_upper_GeV2')
        measure = Measure((), 'GeV^-2', 'per_nucleon', kind='integral', support_description='Regular supported Fit W/Q² box')

        def integrated(order):
            return lambda p, row: prediction(bosted_christy_integrals.supported_box(
                unpack(p), row[0], w_bounds=row[1:3], q2_bounds=row[3:5], w_order=order, q_order=order, **options))

        coarse, fine = integrated(numerics.order), integrated(2*numerics.order)
    else:
        raise NotImplementedError('Native Bosted–Christy Integral dereferences an uninitialized integrator')

    def boundary(p, rows, selection):
        _, a, b, *remaining = rows.T
        q = lambda key: p[response.PREFIX+key]
        active = lambda key: response.PREFIX+key in selection
        if observable == 'supported_WQ2_box':
            lo, hi = remaining
            return ((active('Wmin') & (a == q('Wmin'))) | (active('Wmax') & (b == q('Wmax'))) |
                    (active('Q2min') & (lo == q('Q2min'))) | (active('Q2max') & (hi == q('Q2max'))))
        w, q2 = (bosted_christy_projection.to_wq2(*rows.T, **geometry)[:2] if projected else (a, b))
        w_inside = (w >= q('Wmin')) & (w <= q('Wmax'))
        q_inside = (q2 >= q('Q2min')) & (q2 <= q('Q2max'))
        cuts = (q_inside & ((active('Wmin') & (w == q('Wmin'))) | (active('Wmax') & (w == q('Wmax')))) |
                (w_inside & ((active('Q2min') & (q2 == q('Q2min'))) | (active('Q2max') & (q2 == q('Q2max'))))))
        edges = ((q('MP')+q('Mpi0'), active('MP') or active('Mpi0')),
                 (q('MP')+2*q('Mpi0'), active('MP') or active('Mpi0')),
                 (q('MP')+q('Meta'), active('MP') or active('Meta')))
        for threshold, live in edges:
            cuts |= w_inside & q_inside & live & (w == threshold)
            for name in bindings[response.PREFIX+'ResMass']:
                cuts |= w_inside & q_inside & (live or name in selection) & (p[name] == threshold)
        return cuts

    identities = {name: (key, None if len(names) == 1 else i)
                  for key, names in bindings.items() for i, name in enumerate(names)}
    owner = 'genie::BostedChristyEMPXSec/Fit'
    registry = tuple(Parameter(owner, 'resolved XML', identities[name][0], activity='active', element=identities[name][1])
                     for name in spec['parameters'])
    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=coordinates,
                              measure=measure, fine=fine, coarse=coarse, numerics=numerics,
                              free_parameters=free_parameters, registry=registry, boundary=boundary)
