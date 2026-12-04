"""Checked named Bosted–Christy nuclear Fit densities and regular boxes."""
import math

import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction
from .prediction_adapter import compile_prediction
from ..models import bosted_christy as response, bosted_christy_nuclear as nucleus
from ..models import bosted_christy_nuclear_integrals as integrals, bosted_christy_nuclear_projection as projection
from ..models import bosted_christy_nuclear_xsec as point, bosted_christy_projection as geometry
from ..models import bosted_christy_xsec as free


def _bindings(keys):
    vectors = response.RESPONSE_VECTORS | nucleus.NUCLEAR_VECTORS
    result = {}
    for key in sorted(keys):
        if key not in point.FIXED_KEYS and not key.startswith(point.MAP_PREFIXES):
            raise ValueError('Unknown nuclear Fit parameter: '+key)
        size = vectors.get(key.removeprefix(response.PREFIX))
        result[key] = (key,) if size is None else tuple(f'{key}[{i}]' for i in range(size))
    if not point.FIXED_KEYS <= result.keys():
        raise ValueError('Complete nuclear scalar/vector Fit controls required')
    return result


def flatten_nuclear_parameters(parameters):
    result = {}
    for key, names in _bindings(parameters).items():
        value = parameters[key]
        if len(names) == 1:
            result[key] = value
        else:
            if len(value) != len(names):
                raise ValueError('Native nuclear Fit vector length mismatch: '+key)
            result.update(zip(names, value))
    return result


def _selected_map(keys, prefix, mass_number):
    by_a = {}
    for key in sorted(keys):
        if not key.startswith(prefix):
            continue
        text = key.removeprefix(prefix)
        if not text.isdecimal() or str(int(text)) != text:
            raise ValueError('Canonical positive native ion map key required')
        pdg = int(text)
        a = (pdg // 10) % 1000
        if pdg // 100000000 != 10 or not a:
            raise ValueError('Canonical positive native ion map key required')
        by_a.setdefault(a, key)
    if not by_a:
        raise ValueError('Explicit native A-map inputs required')
    ordered = sorted(by_a)
    return by_a[next((a for a in ordered if a >= mass_number), ordered[-1])]


def compile_bosted_nuclear(spec, *, interaction, observable, numerics=None, free_parameters=None):
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters', 'assets',
              'constants', 'tables', 'UseMEC'}
    if set(spec) != fields or spec['assets'] or spec['configuration'] != 'Fit' or type(spec['UseMEC']) is not bool:
        raise ValueError('Exact named nuclear Bosted Fit declaration required')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    target, probe = interaction.target, interaction.probe_pdg
    if (target.kind != 'nucleus' or target.A < 2 or interaction.process != 'RES' or interaction.current != Current.EM or
            abs(probe) not in (11, 13, 15) or interaction.hit_pdg not in (2212, 2112)):
        raise NotImplementedError('Explicit stationary nuclear charged-lepton Fit interaction required')
    p0 = spec['parameters']
    names = _bindings({key.split('[', 1)[0] for key in p0})
    if set(p0) != {name for group in names.values() for name in group}:
        raise ValueError('Exact declared scalar and vector-element Fit parameter coordinates required')
    selected_maps = tuple(_selected_map(names, prefix, target.A) for prefix in point.MAP_PREFIXES) if target.A > 2 else ()

    def unpack(p):
        return {key: p[group[0]] if len(group) == 1 else jnp.asarray([p[name] for name in group])
                for key, group in names.items()}

    tables = dict(spec['tables'])
    if set(tables) != set(nucleus.SmearingTables._fields) or any(
            len(tables[key]) != count or any(type(v) not in (int, float) or not math.isfinite(v) for v in tables[key])
            for key, count in zip(nucleus.SmearingTables._fields, (99, 99, 20, 20, 20, 200, 200))):
        raise ValueError('Explicit finite native 99/20/200 smearing tables required')
    table = nucleus.SmearingTables(*(jnp.asarray(tables[key], dtype=jnp.float64) for key in nucleus.SmearingTables._fields))
    constants = dict(spec['constants'])
    projected = observable == 'd2Sigma_dEprime_dcostheta'
    expected = {'response', 'alpha', 'free_w2_floor'} | ({'geometry'} if projected else set())
    if set(constants) != expected:
        raise ValueError('Explicit native fit and coordinate constants required')
    response_constants = dict(constants['response'])
    if set(response_constants) != set(response.Constants._fields):
        raise ValueError('Exact response constants required')
    angles = tuple(response_constants.pop('angular_momenta'))
    if len(angles) != 7 or any(type(n) is not int or n < 0 for n in angles):
        raise ValueError('Seven native resonance angular momenta required')
    masses = dict(constants['geometry']) if projected else {}
    if projected and set(masses) != {'mass', 'incident_mass', 'final_mass'}:
        raise ValueError('Explicit physical hit/incident/final masses required for the outgoing map')
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in (
            *response_constants.values(), *masses.values(), constants['alpha'], constants['free_w2_floor'])):
        raise ValueError('Positive finite Fit/kinematic constants required')
    fit = free.Constants(response.Constants(**response_constants, angular_momenta=angles),
                         constants['alpha'], constants['free_w2_floor'])
    options = dict(mass_number=target.A, charge=target.Z, probe=probe, use_mec=spec['UseMEC'], constants=fit, tables=table)
    numerics = Numerics(order=16, relative_tolerance=3e-6) if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')

    def adapt(raw):
        status = raw.value_status[None]
        return Prediction(raw.value[None], status, status, jnp.asarray(raw.error)[None])

    coarse = None
    if observable == 'd2Sigma_dW_dQ2':
        coordinates = ('energy_GeV', 'W_GeV', 'Q2_GeV2')
        measure = Measure(('W', 'Q2'), 'GeV^-5', 'per_nucleus')
        fine = lambda p, row: adapt(point.density(unpack(p), *row, **options))
    elif projected:
        coordinates = ('energy_GeV', 'Eprime_GeV', 'costheta_l')
        measure = Measure(('Eprime', 'costheta_l'), 'GeV^-3', 'per_nucleus')
        fine = lambda p, row: adapt(projection.outgoing_density(unpack(p), *row, **options, **masses))
    elif observable == 'regular_WQ2_box':
        coordinates = ('energy_GeV', 'W_lower_GeV', 'W_upper_GeV', 'Q2_lower_GeV2', 'Q2_upper_GeV2')
        measure = Measure((), 'GeV^-2', 'per_nucleus', kind='integral', support_description='Declared regular nuclear Fit rectangle')

        def integrated(order):
            return lambda p, row: adapt(integrals.integral(unpack(p), row[0], w_lower=row[1], w_upper=row[2],
                q2_lower=row[3], q2_upper=row[4], w_order=order, q2_order=order, **options))

        coarse, fine = integrated(numerics.order), integrated(2*numerics.order)
    else:
        raise NotImplementedError('Native nuclear Fit Integral dereferences an uninitialized integrator')

    def boundary(p, rows, selected):
        live = set(selected)
        val = lambda key: p[response.PREFIX+key]
        varies = lambda key: response.PREFIX+key in live
        guard = jnp.asarray(False)
        if selected_maps:
            guard = ((selected_maps[0] in live) & (p[selected_maps[0]] == 0)) | ((selected_maps[1] in live) & (p[selected_maps[1]] == 0))
        if observable == 'regular_WQ2_box':
            return guard | jnp.any(jnp.asarray([varies(key) & (rows[:, i] == val(key))
                                               for i, key in enumerate(('Wmin', 'Wmax', 'Q2min', 'Q2max'), 1)]), axis=0)
        w, q = geometry.to_wq2(*rows.T, **masses)[:2] if projected else tuple(rows[:, 1:].T)
        valid_w = (w >= val('Wmin')) & (w <= val('Wmax'))
        valid_q = (q >= val('Q2min')) & (q <= val('Q2max'))
        guard |= valid_q & ((varies('Wmin') & (w == val('Wmin'))) | (varies('Wmax') & (w == val('Wmax'))))
        guard |= valid_w & ((varies('Q2min') & (q == val('Q2min'))) | (varies('Q2max') & (q == val('Q2max'))))
        if target.A > 2:
            pm = val('PM')
            nu = (w*w-pm*pm+q)/(2*pm)
            x = q/(2*pm*nu)
            guard |= valid_w & valid_q & varies('PM') & ((x == .0085) | (x == .70))
            kf, removal = (jnp.maximum(p[key], 0.) for key in selected_maps[:2])
            shifted = w[:, None]**2 + table.nuclear_offsets*kf*jnp.sqrt(nu*nu+q)[:, None] - 2*removal*(nu+pm)[:, None]
            live_shift = varies('PM') or bool(live.intersection(selected_maps[:2]))
            guard |= valid_w & valid_q & live_shift & jnp.any(shifted == 1.159, axis=1)
        return guard

    identities = {name: (key, None if len(group) == 1 else i) for key, group in names.items() for i, name in enumerate(group)}
    owner = 'genie::BostedChristyEMPXSec/Fit'
    registry = []
    for name in p0:
        key, element = identities[name]
        active = not key.startswith(point.MAP_PREFIXES) or key in selected_maps
        registry.append(Parameter(owner, 'resolved XML', key, activity='active' if active else 'inactive', element=element))
    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=coordinates,
                              measure=measure, fine=fine, coarse=coarse, numerics=numerics,
                              free_parameters=free_parameters, registry=registry, boundary=boundary)
