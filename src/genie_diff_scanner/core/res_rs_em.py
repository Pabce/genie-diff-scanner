"""Checked stationary ordinary electromagnetic Rein–Sehgal density."""
from dataclasses import replace
import math

import jax.numpy as jnp

from .contracts import Current, Interaction, Parameter, Prediction, Status
from .prediction_adapter import compile_prediction
from .res_nuclear import _context
from .weak_res import _topology, _width_cap
from ..models import maid_xsec, res_em, res_nuclear, res_rs_em, res_weak


def compile_rs_em(spec, *, interaction, observable, numerics=None, free_parameters=None):
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters',
              'assets', 'selectors', 'constants', 'resonance'}
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    target, probe, hit = interaction.target, interaction.probe_pdg, interaction.hit_pdg
    nuclear = target.kind == 'nucleus'
    if set(spec) != fields | ({'nuclear_profile'} if nuclear else set()) or spec['assets']:
        raise ValueError('Exact resolved ordinary electromagnetic RS manifest required')
    if (observable != 'd2Sigma_dW_dQ2' or interaction.current != Current.EM or interaction.process != 'RES'
            or abs(probe) not in (11, 13, 15) or hit not in (2212, 2112)
            or (not nuclear and (target.kind != 'nucleon' or target.pdg != hit))):
        raise NotImplementedError('Ordinary stationary EM RS exposes the selected W/Q² point')
    resonance = spec['resonance']
    if type(resonance) is not int or not 0 <= resonance < len(res_em.NAMES) or interaction.native_channel != f'resonance:{resonance}':
        raise ValueError('Explicit matching native resonance required')
    provider = 'genie::RSHelicityAmplModelEM'+('p' if hit == 2212 else 'n')+'/Default'
    provider_key = 'HelicityAmplEMpAlg' if hit == 2212 else 'HelicityAmplEMnAlg'
    selector = {provider_key: provider, 'UseDRJoinScheme': True, 'BreitWignerWeight': True,
                'BreitWignerNorm': True, 'assume_free_nucleon': not nuclear}
    if dict(spec['selectors']) != selector or any(type(spec['selectors'][key]) is not bool for key in selector if key != provider_key):
        raise ValueError('Exact native ordinary RS electromagnetic response and line-shape selectors required')
    cell_registry = {}
    if nuclear:
        # Reuse the exact native selected Pauli branch and live table cell.
        compatible = {key: value for key, value in spec.items() if key not in ('constants', 'selectors', 'resonance')}
        compatible['stationary_child_manifest'] = {}
        state, _, table, cell_registry = _context(compatible, interaction, 'RS', 'WQ2')
        blocking = state.use_pauli
    else:
        blocking = False
    config = 'EM-WithPauliBlock' if blocking else 'EM-NoPauliBlock'
    if spec['configuration'] != config:
        raise ValueError('Declared native owner must match the selected Pauli profile')
    p0 = spec['parameters']
    if set(p0) != set(res_rs_em.PARAMETERS) | cell_registry.keys():
        raise ValueError('Complete resolved RS electromagnetic controls required')
    constants = dict(spec['constants'])
    if set(constants) != set(res_rs_em.Constants._fields) | {'lepton_mass'} | ({'charged_pion_mass'} if nuclear else set()):
        raise ValueError('Complete native physical and resonance constants required')
    for key, value in constants.items():
        sequence = value if key in ('masses', 'widths') else (value,)
        if (key in ('masses', 'widths') and len(sequence) != len(res_em.NAMES)) or any(
                type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in sequence):
            raise ValueError('Explicit positive finite source constants required')
    ml = constants.pop('lepton_mass')
    pion = constants.pop('charged_pion_mass', None)
    for key in ('masses', 'widths'):
        constants[key] = tuple(constants[key])
    c = res_rs_em.Constants(**constants)
    nominal = {k: p0[k] for k in res_rs_em.PARAMETERS}
    counts = res_weak.normalization_counts(nominal, c)
    if any(n < 3 or n > 25001 for n in counts):
        raise NotImplementedError('Native RS Simpson topology is outside the prepared domain')
    width = res_weak.WIDTH_KEYS[res_em.INDEX[resonance]]
    global_width = res_weak.WIDTH_KEYS[1]
    m = c.proton_mass if hit == 2212 else c.neutron_mass

    def point(p, row):
        pp = {key: p[key] for key in res_rs_em.PARAMETERS}
        raw = res_rs_em.density(pp, *row, hit=hit, probe=probe, lepton_mass=ml, resonance=resonance,
                                counts=counts, constants=c)
        matched, _ = _topology(pp, c, resonance, counts[resonance])
        status = jnp.where(matched | (raw.value_status > Status.PHYSICAL_ZERO), raw.value_status, Status.UNSUPPORTED)
        value = raw.value
        if nuclear:
            active = (status == Status.OK)
            w, q = jnp.where(active, row[1], 1.3), jnp.where(active, row[2], .2)
            pauli = res_nuclear.multiplier(w, q, spec=state, nucleon_mass=m, pion_mass=pion, table=table(p))
            status = jnp.where(pauli.valid | (status > Status.PHYSICAL_ZERO), status, Status.INVALID_INPUT)
            value = jnp.where(active, pauli.value*value, state.count*value)
        gradient = jnp.where(raw.gradient_status == Status.UNQUALIFIED, status, raw.gradient_status)
        return Prediction(value[None], status[None], gradient[None], jnp.zeros((1,)))

    def boundary(p, rows, selected):
        live_width = width in selected or global_width in selected
        guard = ('RES-EM-XSecScale' in selected) & (p['RES-EM-XSecScale'] == 0)
        _, mesh = _topology(p, c, resonance, counts[resonance])
        guard |= (width in selected) & mesh
        guard |= live_width & (width != global_width) & (p[width] == p[global_width])
        e, w, q = rows.T
        inside = maid_xsec.support(c, e, w, q, mass=m, lepton_mass=ml)
        tie = (live_width & (w == _width_cap(p, c, resonance))) | (('Wcut' in selected) & (w == p['Wcut']))
        return guard | (inside & tie)

    owner = spec['algorithm']+'/'+config
    active = {'RES-EM-XSecScale', 'RES-Mv', 'RES-Omega', 'Wcut', width, global_width}
    registry = {key: Parameter(owner, 'resolved XML', key, activity='active' if key in active else 'inactive')
                for key in res_rs_em.PARAMETERS}
    registry.update(cell_registry)
    measure = replace(res_rs_em.MEASURE, normalization='per_nucleus',
                      support_description='Stationary nuclear RS electromagnetic density') if nuclear else res_rs_em.MEASURE
    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=('energy_GeV', 'W_GeV', 'Q2_GeV2'),
                              measure=measure, fine=point, numerics=numerics, free_parameters=free_parameters,
                              registry=tuple(registry[key] for key in p0), boundary=boundary)
