"""Checked named CRPA/HF/PW and SuSAv2-blend tensor QE profiles."""
import math
from pathlib import Path

import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Current, Interaction, Status
from .prediction_adapter import compile_prediction
from .tensor_qe_rectangle import tensor_parameter
from ..assets.manifest import AssetManifest
from ..assets.tensors import read_tensor_bytes
from ..models import nuclear_general, qel_crpa_hybrid as child, qel_crpa_integrals as bins
from ..models import qel_susav2_general as susa, qel_tensor_totals as totals
from ..models.tensor_weak import kinematics
from ..numerics.moving_boundary import gauss_legendre


OBSERVABLES = ('d2Sigma_dTl_dcostheta', 'guard_q0_q3_bin', 'native_MECXSec_domain_projection')


def _load(spec, profile, asset_root):
    if asset_root is None:
        raise ValueError('Explicit microscopic tensor asset root required')
    expected = child.tensor_keys(profile)
    assets = [{**row, 'construction_inputs': [dict(item) for item in row['construction_inputs']]}
              for row in spec['assets']]
    manifest = AssetManifest.from_dict({'schema_version': 1, 'assets': assets})
    records = {rec.id: rec for rec in manifest.records}
    if set(records) != set(expected):
        raise ValueError('Every required named native microscopic/blend asset must be present')
    tensors = []
    for key in expected:
        record = records[key]
        if (record.loader != 'hadron-tensor' or record.policy != 'strict' or record.role != 'nominal'
                or record.construction_inputs):
            raise ValueError('Explicit nominal fixed strict microscopic tensor bytes required')
        try:
            verified, = AssetManifest((record,)).read_verified({record.root: Path(asset_root)})
        except FileNotFoundError:
            tensors.append(None)
            continue
        asset = read_tensor_bytes(verified.payload, expected_sha256=record.sha256, policy=record.policy,
                                  source_name=record.path)
        header = key.split('@', 1)[0].replace('_Medium', '_Mid').replace('QE_CRPAPW', 'QE_PW_CRPA').replace('QE_HFPW', 'QE_PW_HF')
        if '_anu_' in header:
            header = 'anu_'+header.replace('_anu_', '_')
        if header == 'QE_SuSABlend_anu':
            header = 'anu_QE_SuSABlend'
        if (asset.a, asset.z, asset.kind) != (profile.reference.a, profile.reference.z, header):
            raise ValueError('Native selected reference isotope and tensor header do not match')
        tensors.append(asset.tensor)
    if profile.needs_microscopic:
        return child.Tensors(*tensors)
    return child.Tensors(blend=tensors[0])


def compile_microscopic_qe(spec, *, interaction, observable, numerics=None, free_parameters=None, asset_root=None):
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters',
              'assets', 'selectors', 'constants', 'profile'}
    if set(spec) != fields or spec['configuration'] not in child.CONFIGS:
        raise ValueError('Exact explicit named microscopic or blended QE manifest required')
    if observable not in OBSERVABLES:
        raise NotImplementedError('Microscopic QE exposes a point, finite q0/q3 bin, or stationary rectangle')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    target, probe, hit = interaction.target, interaction.probe_pdg, interaction.hit_pdg
    if (target.kind != 'nucleus' or interaction.current != Current.CC or interaction.process != 'QEL'
            or interaction.native_channel is not None or abs(probe) not in (12, 14, 16) or hit != (2112 if probe > 0 else 2212)):
        raise NotImplementedError('Native microscopic tensor profiles require an explicit signed weak CC hit')
    flags = dict(spec['selectors'])
    model = spec['configuration']
    if (set(flags) != {'Model-Config', 'Blend-Mode', 'FermiMomentumTable', 'QvalueShifterAlg'}
            or type(flags['Model-Config']) is not int or flags['Model-Config'] != child.CONFIGS[model]
            or type(flags['Blend-Mode']) is not int or flags['FermiMomentumTable'] not in ('Default', 'SuSA')
            or flags['QvalueShifterAlg'] not in (None, 'genie::QvalueShifter/Default')):
        raise ValueError('Explicit native model, Fermi table, blend and Q-value source selectors required')
    data = dict(spec['profile'])
    if (set(data) != {'target_pdg', 'reference_pdg', 'kf_target_pdg', 'kf_reference_pdg', 'reference_q_value'}
            or data['target_pdg'] != target.pdg or any(type(data[k]) is not int or data[k]//100000000 != 10
                                                      for k in ('kf_target_pdg', 'kf_reference_pdg'))):
        raise ValueError('Resolved native reference and winning Fermi table ion records required')
    shifted = flags['QvalueShifterAlg'] is not None
    if not shifted and data['reference_q_value'] is not None:
        raise ValueError('Inactive reference Q-value must be null')
    nucleus = nuclear_general.Target(target.A, target.Z, hit == 2112)
    profile = child.Profile(nucleus, probe, hit, model, flags['FermiMomentumTable'], data['kf_target_pdg'],
                            data['kf_reference_pdg'], flags['Blend-Mode'], shifted, data['reference_q_value'])
    if data['reference_pdg'] != profile.reference.pdg:
        raise ValueError('Reference isotope differs from the actual native microscopic selector')
    if not profile.hybrid and flags['Blend-Mode'] != 0:
        raise ValueError('Inactive native blend selector is zero')
    full = observable == OBSERVABLES[2]
    integrated = observable != OBSERVABLES[0]
    p0 = spec['parameters']
    keys = child.parameter_keys(profile, p0) | ({'NSV-Q3Max'} if full else set())
    if set(p0) != keys:
        raise ValueError('Every resolved active microscopic XML leaf must be explicit')
    c = dict(spec['constants'])
    mass_names = {'hit_mass', 'recoil_mass'} if full else set()
    if set(c) != {'final_mass', 'alpha', 'fermi_constant'} | mass_names or any(
            type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in c.values()):
        raise ValueError('Explicit finite physical constants required')
    tensors = _load(spec, profile, asset_root)
    numerics = Numerics(order=4, relative_tolerance=3e-6) if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')

    def adapt(raw):
        return raw._replace(gradient_status=jnp.where(raw.gradient_status == Status.UNQUALIFIED,
                                                     raw.value_status, raw.gradient_status))

    coarse = None
    if not integrated:
        coordinates = ('energy_GeV', 'Tl_GeV', 'costheta_l')
        measure = susa.MEASURE
        fine = lambda p, row: adapt(child.differential(tensors, profile, p, *row, incident_mass=0., **c))
    else:
        coordinates = ('energy_GeV',) if full else ('energy_GeV', 'guard_q0_lower_GeV', 'guard_q0_upper_GeV',
                                                     'guard_q3_lower_GeV', 'guard_q3_upper_GeV')
        measure = totals.MEASURE if full else bins.MEASURE

        def build(order):
            rule = gauss_legendre(order)
            if full:
                return lambda p, row: adapt(totals.integral(tensors, profile, p, row[0], rule, incident_mass=0., **c))
            return lambda p, row: adapt(bins.integral(tensors, profile, p, row[0], row[1:], rule, **c))

        coarse, fine = build(numerics.order), build(2*numerics.order)

    def boundary(p, rows, selected):
        if full:
            return ('NSV-Q3Max' in selected) & (rows[:, 0] == p['NSV-Q3Max'])
        if integrated:
            return jnp.asarray(False)
        k = kinematics(*rows.T, 0., c['final_mass'])
        movable = any(key.startswith(('RFG-NucRemovalE', 'QvalueShift')) for key in selected)
        tie = jnp.zeros(len(rows), dtype=bool)
        if movable:
            shifted_q0 = k.q0-child.energy_shift(profile, p)
            for t in tensors:
                if t is not None:
                    tie |= jnp.any(shifted_q0[:, None] == t.q0, axis=1)
        if profile.hybrid and profile.blend_mode == 1:
            tie |= ('q0-Blend-Start' in selected) & (k.q0 == p['q0-Blend-Start'])
            tie |= ('q0-Blend-End' in selected) & (k.q0 == p['q0-Blend-End'])
        return tie

    inactive = set()
    if not shifted and susa.removal_key(profile.reference.a) == susa.removal_key(target.A):
        inactive.add(susa.removal_key(target.A))
    if profile.kf_target_pdg == profile.kf_reference_pdg:
        # The source reads the same named table cell twice. Its ratio
        # remains exactly one as the shared XML value changes.
        inactive.add(susa.kf_key(profile.table_name, profile.kf_reference_pdg))
    registry = tuple(tensor_parameter(spec['algorithm'], model, key, inactive=key in inactive) for key in p0)
    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=coordinates,
                              measure=measure, fine=fine, coarse=coarse, numerics=numerics, registry=registry,
                              boundary=boundary, free_parameters=free_parameters, sequential_rows=integrated)
