"""Checked stationary nuclear RS, BRS and MK routes with source Pauli measures."""
from dataclasses import replace
import math

import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Interaction, Measure, Parameter, Target
from .prediction_adapter import compile_prediction, scalar_prediction
from ..models import res_em, res_mk, res_nuclear, res_nuclear_integrals, res_nuclear_mk_integrals
from ..models import res_nuclear_xsec, res_weak


_MK = 'genie::MKSPPPXSec2020'
_MK_WCUT = 'SPPXSec:Wcut'
_FIELDS = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters', 'assets',
           'nuclear_profile', 'stationary_child_manifest'}


def _context(spec, interaction, family, measure):
    if set(spec) != _FIELDS or spec['assets']:
        raise ValueError('Exact stationary nuclear manifest; dependencies belong to the selected elementary child')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    target, hit = interaction.target, interaction.hit_pdg
    if target.kind != 'nucleus' or target.A < 2 or hit not in (2212, 2112):
        raise NotImplementedError('Explicit stationary nuclear p/n species required')
    flags = dict(spec['nuclear_profile'])
    if (set(flags) != {'UsePauliBlockingForRES', 'UseParametrization', 'FermiMomentumTable', 'table'}
            or any(type(flags[key]) is not bool for key in ('UsePauliBlockingForRES', 'UseParametrization'))):
        raise ValueError('Exact native RES Pauli, Fermi table and parametrization selectors required')
    p = flags['UsePauliBlockingForRES']
    nuclear = res_nuclear.NuclearSpec(family, target.A, target.Z, hit, measure, use_pauli=p,
                                    use_parametrization=flags['UseParametrization'])
    table = {}
    for key, pair in flags['table'].items():
        if (not isinstance(key, str) or not key.isdecimal() or str(int(key)) != key or int(key)//100000000 != 10
                or len(pair) != 2 or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in pair)):
            raise ValueError('Explicit native finite Fermi table cells required')
        table[int(key)] = tuple(pair)
    uses_table = nuclear.pauli_active and (target.A < 6 or not nuclear.use_parametrization)
    if uses_table != bool(table) or (uses_table and flags['FermiMomentumTable'] not in ('Default', 'SuSA')):
        raise ValueError('The actual table and identity are required exactly for the active native table branch')
    if not uses_table and flags['FermiMomentumTable'] is not None:
        raise ValueError('Inactive table identity must be null')
    cell, ion = res_nuclear.fermi_momentum(nuclear, table)
    key = None
    registry = {}
    if ion is not None:
        table_name = flags['FermiMomentumTable']
        key = f"FermiMomentumTable::{table_name}::{'p' if hit == 2212 else 'n'}@Pdg={ion}"
        if spec['parameters'].get(key) != cell:
            raise ValueError('Live Fermi coordinate must match the selected native nominal cell')
        registry[key] = Parameter(spec['algorithm']+'/'+spec['configuration'], 'FermiMomentumTable/'+table_name,
                                  key, activity='active', units='GeV')

    def live_table(parameters):
        if key is None:
            return table
        pair = list(table[ion])
        pair[int(hit == 2112)] = parameters[key]
        return {**table, ion: tuple(pair)}

    elementary = replace(interaction, target=Target(hit, 1, int(hit == 2212), 'nucleon'))
    return nuclear, elementary, live_table, registry


def compile_nuclear_res(spec, *, interaction, observable, numerics=None, free_parameters=None, asset_root=None):
    if spec['algorithm'] == _MK:
        return _compile_mk(spec, interaction=interaction, observable=observable, numerics=numerics,
                           free_parameters=free_parameters)
    return _compile_rs(spec, interaction=interaction, observable=observable, numerics=numerics,
                       free_parameters=free_parameters, asset_root=asset_root)


def _declared_parameters(spec, child, entries, extra=()):
    nom = spec['stationary_child_manifest']['parameters']
    if (set(spec['parameters']) != set(child.parameter_names) | set(entries) | set(extra)
            or any(spec['parameters'][key] != nom[key] for key in child.parameter_names)):
        raise ValueError('Exact stationary child and separate active parent/nuclear coordinates required')


def _compile_mk(spec, *, interaction, observable, numerics, free_parameters):
    from .res_mk import ANGULAR, AZIMUTH, compile_mk

    native, total = observable == 'native_fresh_total', observable in ('native_fresh_total', 'supported_density_total')
    if observable not in (ANGULAR, AZIMUTH, 'native_fresh_total', 'supported_density_total'):
        raise NotImplementedError('MK nuclear route exposes native angular measures and stationary density totals')
    chart = 'WQ2ctpphi' if observable == ANGULAR else 'WQ2ctp'
    nuclear, elementary, table, registry = _context(spec, interaction, 'MK', chart)
    config = 'WithPauliBlock' if nuclear.use_pauli else 'NoPauliBlock'
    child_spec = spec['stationary_child_manifest']
    if spec['configuration'] != config or child_spec['algorithm'] != _MK:
        raise ValueError('Stationary MK native owner and exact matching amplitude factory required')
    child = compile_mk(child_spec, interaction=elementary, observable=ANGULAR, free_parameters=())
    has_cut = _MK_WCUT in spec['parameters']
    if has_cut and not total:
        raise ValueError('The separate SPP cutoff is a total-only input')
    _declared_parameters(spec, child, registry, (_MK_WCUT,) if has_cut else ())
    registry.update({key: replace(item, consumer=item.consumer.replace('/NoPauliBlock', '/'+config))
                     for key, item in zip(child.parameter_names, child.parameter_registry, strict=True)})
    if native:
        registry['MK-WMax'] = replace(registry['MK-WMax'], activity='inactive')
    if has_cut:
        registry[_MK_WCUT] = Parameter('genie::SPPXSec/'+config, 'resolved XML', 'Wcut',
                                       activity='active', units='GeV')
    current = interaction.current.value
    if native and current == 'NC':
        raise NotImplementedError('Native NC SPP total has undefined sqrt(Q²min) geometry')
    constants = res_mk.Constants()
    options = dict(spec=nuclear, channel=child_spec['interaction']['channel'], probe=interaction.probe_pdg,
                   branching=tuple(child_spec['assets']['branching']), constants=constants)
    numerics = Numerics(order=16, relative_tolerance=3e-6) if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')
    coarse = None
    if total:
        integral = res_nuclear_mk_integrals.native_total if native else res_nuclear_mk_integrals.supported_integral
        coordinates = ('energy_GeV',)
        measure = Measure((), 'GeV^-2', 'per_nucleus', kind='total',
                          support_description='Stationary native three-dimensional MK density integral')

        def build(order):
            def evaluate(p, row):
                raw = integral({key: p[key] for key in res_mk.parameter_keys(current)}, row[0],
                    table=table(p), integrator_wcut=p.get(_MK_WCUT, -1.), w_order=order, q_order=order, pion_order=order,
                    **options)
                return scalar_prediction(raw.value)
            return evaluate

        coarse, fine = build(numerics.order), build(2*numerics.order)
    else:
        coordinates = child.point_coordinates if chart == 'WQ2ctpphi' else child.point_coordinates[:-1]
        measure = Measure(('W', 'Q2', 'costheta_pi', 'phi_pi') if chart == 'WQ2ctpphi' else ('W', 'Q2', 'costheta_pi'),
                          'GeV^-5', 'per_nucleus', support_description='Stationary nuclear native MK angular measure')

        def fine(p, row):
            phi = row[4] if chart == 'WQ2ctpphi' else None
            value = res_nuclear_xsec.mk_density({key: p[key] for key in res_mk.parameter_keys(current)},
                                               *row[:4], table=table(p), phi=phi, **options)
            return scalar_prediction(value)

    def boundary(p, rows, selected):
        final = res_mk.LEPTON_MASSES[abs(interaction.probe_pdg)] if current == 'CC' else 0.
        w = jnp.asarray(1.3) if total else rows[:, 1]
        low, high, qlo, qhi = res_mk.bounds(rows[:, 0], w, final_mass=final, constants=constants)
        own, integ = p['MK-WMax'], p.get(_MK_WCUT, -1.)
        if total:
            tie = (_MK_WCUT in selected) & ((integ == low) | (integ == high))
            if not native:
                tie |= ('MK-WMax' in selected) & ((own == low) | (own == high))
                tie |= (('MK-WMax' in selected) or (_MK_WCUT in selected)) & (own == integ) & (own >= low) & (own <= high)
            return tie
        q = rows[:, 2]
        support = (w >= low) & (w <= high) & (q >= qlo) & (q <= qhi)
        tie = ('MK-WMax' in selected) & ((w == own) | (own == low))
        for key in ('MK-NonResBkg-VWmin', 'MK-NonResBkg-VWmax'):
            tie |= (key in selected) & (w == p[key])
        if nuclear.pauli_active and any(k.startswith('FermiMomentumTable::') for k in selected):
            mass = (constants.proton_mass+constants.neutron_mass)/2
            pauli = res_nuclear.multiplier(w, q, spec=nuclear, nucleon_mass=mass, pion_mass=constants.pion_mass, table=table(p))
            tie |= pauli.valid & ~pauli.regular
        return support & tie

    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=coordinates,
                              measure=measure, fine=fine, coarse=coarse, numerics=numerics,
                              free_parameters=free_parameters, registry=tuple(registry[k] for k in spec['parameters']),
                              boundary=boundary)


def _compile_rs(spec, *, interaction, observable, numerics, free_parameters, asset_root):
    from .weak_res import DENSITY, PROFILES, RS, TOTAL, _tau_asset, _topology, _total_geometry, _width_cap, compile_weak_res

    if observable not in (DENSITY, TOTAL):
        raise NotImplementedError('Stationary nuclear weak RS and BRS support native W/Q² density and integral')
    child_spec = spec['stationary_child_manifest']
    algorithm, child_config, profile, _ = PROFILES[child_spec['profile']]
    family = 'RS' if algorithm == RS else 'BSKLN'
    nuclear, elementary, table, registry = _context(spec, interaction, family, 'WQ2')
    config = child_config.replace('NoPauliBlock', 'WithPauliBlock') if nuclear.use_pauli else child_config
    if (spec['algorithm'], spec['configuration']) != (algorithm, config):
        raise ValueError('Selected named nuclear RES owner differs from resolved elementary amplitude profile')
    child = compile_weak_res(child_spec, interaction=elementary, observable=DENSITY, free_parameters=(), asset_root=asset_root)
    _declared_parameters(spec, child, registry)
    registry.update({key: replace(item, consumer=item.consumer.replace('/'+child_config, '/'+config))
                     for key, item in zip(child.parameter_names, child.parameter_registry, strict=True)})
    c = res_weak.Constants()
    current, probe, hit = interaction.current.value, interaction.probe_pdg, interaction.hit_pdg
    resonance = child_spec['resonance']
    counts = res_weak.normalization_counts(child_spec['parameters'], c)
    tau = _tau_asset(child_spec['assets'], probe, family == 'RS' and current == 'CC' and abs(probe) == 16, asset_root)
    options = dict(spec=nuclear, current=current, probe=probe, hit=hit, resonance=resonance, counts=counts, constants=c)
    numerics = Numerics(order=24, relative_tolerance=3e-6) if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')
    width = res_weak.WIDTH_KEYS[res_em.INDEX[resonance]]
    binned = observable == TOTAL
    coarse = None

    def adapt(p, value):
        matched, _ = _topology(p, c, resonance, counts[resonance])
        return scalar_prediction(jnp.where(matched, value, jnp.nan))

    if binned:
        coordinates = ('energy_GeV',)
        measure = Measure((), 'GeV^-2', 'per_nucleus', kind='total',
                          support_description='Stationary single-resonance nuclear W/Q² integral')

        def build(order):
            def evaluate(p, row):
                pp = {key: p[key] for key in child.parameter_names}
                result = res_nuclear_integrals.integral(pp, row[0], table=table(p), w_order=order, q_order=order,
                    **options, **({'tau_table': tau} if family == 'RS' else {'profile': profile}))
                return adapt(pp, result.value)
            return evaluate

        coarse, fine = build(numerics.order), build(2*numerics.order)
    else:
        coordinates = child.point_coordinates
        measure = Measure(('W', 'Q2'), 'GeV^-5', 'per_nucleus',
                          support_description='Stationary single-resonance nuclear W/Q² density')
        kernel = res_nuclear_xsec.rs_density if family == 'RS' else res_nuclear_xsec.bskln_density
        extra = {'tau_table': tau} if family == 'RS' else {'profile': profile}

        def fine(p, row):
            pp = {key: p[key] for key in child.parameter_names}
            return adapt(pp, kernel(pp, *row, table=table(p), **options, **extra))

    def boundary(p, rows, selected):
        _, topology = _topology(p, c, resonance, counts[resonance])
        widths = width in selected or res_weak.WIDTH_KEYS[1] in selected
        cap = _width_cap(p, c, resonance)
        guard = (width in selected) & topology
        guard |= widths & (width != res_weak.WIDTH_KEYS[1]) & (p[width] == p[res_weak.WIDTH_KEYS[1]])
        if binned:
            low, _, high, above = _total_geometry(p, c, rows[:, 0], current, probe, hit, resonance)
            moving = ((('Wcut' in selected) | widths) & (p['Wcut'] == cap)
                      | ('Wcut' in selected) & ((p['Wcut'] == low) | (p['Wcut'] == high))
                      | widths & ((cap == low) | (cap == high)))
            return guard | (above & moving)
        w, q2 = rows[:, 1], rows[:, 2]
        support = res_weak.support(c, rows[:, 0], w, q2, current=current, probe=probe, hit=hit)
        return guard | support & ((('Wcut' in selected) & (w == p['Wcut'])) | (widths & (w == cap)))

    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=coordinates,
                              measure=measure, fine=fine, coarse=coarse, numerics=numerics,
                              free_parameters=free_parameters, registry=tuple(registry[k] for k in spec['parameters']),
                              boundary=boundary)
