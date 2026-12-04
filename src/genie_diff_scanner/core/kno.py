"""Checked native KNO DIS point profiles with live resolved child parameters."""
import jax.numpy as jnp

from .contracts import Current, Interaction, Parameter, Prediction, Status
from .dis import compile_dis
from .kno_integrals import OBSERVABLE as Q2_W_BIN, compile_kno_integral
from .kno_topology import cache_boundary
from .prediction_adapter import compile_prediction, valid_status
from ..models import agky_kno, kno_cached


def compile_kno(spec, *, interaction, observable, numerics=None, free_parameters=None, asset_root=None):
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters', 'assets',
              'selectors', 'dis_manifest', 'share_Wcut'}
    if set(spec) != fields or spec['assets'] or spec['configuration'] != 'Default':
        raise ValueError('Exact KNOTunedQPMDISPXSec/Default declaration required; assets belong to the DIS child')
    if observable not in ('dSigma_dxdy', Q2_W_BIN):
        raise NotImplementedError('KNO exposes resolved d²σ/dxdy and bounded Q²/W bins')
    binned = observable == Q2_W_BIN
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    selectors = dict(spec['selectors'])
    if (set(selectors) != {'DISModel', 'Hadronizer', 'UseCache'} or
            selectors['DISModel'] != 'genie::QPMDISPXSec/Default' or
            selectors['Hadronizer'] != 'genie::AGKYLowW2019/Default' or
            type(selectors['UseCache']) is not bool or type(spec['share_Wcut']) is not bool):
        raise NotImplementedError('Explicit native bare QPM DIS, AGKYLowW2019, UseCache and Wcut binding required')
    bare_spec = spec['dis_manifest']
    if bare_spec['algorithm'] + '/' + bare_spec['configuration'] != selectors['DISModel']:
        raise ValueError('Child model manifest differs from the resolved DIS selector')
    bare = compile_dis(bare_spec, interaction=interaction, observable='dSigma_dxdy', numerics=None if binned else numerics,
                       asset_root=asset_root)
    join = ('Wcut', 'NRB-EM-XSecScale')
    hadronizer = tuple(key for key in agky_kno.KEYS if not (spec['share_Wcut'] and key == 'Wcut'))
    expected = ({'dis:'+key for key in bare.parameter_names} | {'join:'+key for key in join} |
                {'hadronizer:'+key for key in hadronizer})
    if set(spec['parameters']) != expected or any(spec['parameters']['dis:'+key] != bare_spec['parameters'][key]
                                                 for key in bare.parameter_names):
        raise ValueError('Complete resolved KNO consumer inputs required')
    current, probe, hit = interaction.current, interaction.probe_pdg, interaction.hit_pdg
    species = agky_kno.species(probe, hit, current)
    mass = bare_spec['stationary_kinematics']['hit_mass']
    nucleon = bare_spec['stationary_kinematics']['pdg_nucleon_mass']
    constants = agky_kno.Constants()
    threshold = constants.neutron_mass+constants.pion_mass+.001
    use_cache = selectors['UseCache']

    def unpack(p):
        pp = {key: p['dis:'+key] for key in bare.parameter_names}
        top = {key: p['join:'+key] for key in join}
        had = {key: p['hadronizer:'+key] for key in hadronizer}
        if spec['share_Wcut']:
            had['Wcut'] = top['Wcut']
        return pp, top, had

    def w_values(row):
        energy, x, y = row
        increment = 2*energy*y*(1-x)
        return (jnp.sqrt(jnp.maximum(nucleon*nucleon+nucleon*increment, 0.)),
                jnp.sqrt(jnp.maximum(mass*mass+mass*increment, 0.)))

    def point(p, row):
        pp, top, had = unpack(p)
        child = bare._prediction(pp, row[None, :])
        wo, ws = w_values(row)
        if use_cache:
            cache = kno_cached.build(top, had, probe_pdg=probe, hit_pdg=hit, current=current)
            factor = kno_cached.evaluate(cache, top, *row, nucleon_mass=nucleon, current=current)
        else:
            factor = agky_kno.uncached_join(top, had, *row, ws, probe_pdg=probe, hit_pdg=hit,
                                           current=current, nucleon_mass=nucleon)
        child_status = child.value_status[0]
        product = child.values[0]*factor
        value = jnp.maximum(0., product)
        calculated = jnp.where(jnp.isfinite(value), jnp.where(value == 0, Status.PHYSICAL_ZERO, Status.OK), Status.UNQUALIFIED)
        status = jnp.where(top['Wcut'] <= 0, Status.INVALID_INPUT,
                           jnp.where(valid_status(child_status), calculated, child_status))
        gradient = jnp.where(valid_status(status), child.gradient_status[0], status)
        return Prediction(value, status, gradient, child.errors[0])

    def boundary(p, rows, selected):
        _, top, had = unpack(p)
        wo, ws = w_values(rows.T)
        inside = (wo > threshold) & (wo < top['Wcut'])
        joins = ('join:Wcut' in selected) & (wo == top['Wcut']) & (wo > threshold)
        moving_cut = ('hadronizer:Wcut' in selected) or (spec['share_Wcut'] and 'join:Wcut' in selected)
        if use_cache:
            moving_nodes = 'join:Wcut' in selected
            prefix = f'hadronizer:DIS-HMultWgt-{species}-{current.value}-'
            moving_m2, moving_m3 = prefix+'m2' in selected, prefix+'m3' in selected
            moving_shape = any(f'hadronizer:KNO-{key}-{species}' in selected for key in ('Alpha', 'Beta', 'LevyC'))
            if not (moving_nodes or moving_cut or moving_m2 or moving_m3 or moving_shape):
                return joins
            cache = kno_cached.build(top, had, probe_pdg=probe, hit_pdg=hit, current=current)
            boundary = cache_boundary(cache, top, had, wo, probe=probe, hit=hit, current=current,
                                      moves_nodes=moving_nodes, moves_child_cut=moving_cut,
                                      moves_histogram=moving_shape or moving_m2 or moving_m3,
                                      moves_m2=moving_m2, moves_m3=moving_m3)
            return joins | (inside & boundary)
        return joins | (inside & moving_cut & (ws == had['Wcut']))

    def identity(name):
        role, key = name.split(':', 1)
        if role == 'dis':
            return bare.parameter_registry[bare.parameter_names.index(key)]
        owner = selectors['Hadronizer'] if role == 'hadronizer' else 'genie::KNOTunedQPMDISPXSec/Default'
        if role == 'hadronizer':
            active = key == 'Wcut' or key in {f'KNO-{field}-{species}' for field in ('Alpha', 'Beta', 'LevyC')} or key in {
                f'DIS-HMultWgt-{species}-{current.value}-m2', f'DIS-HMultWgt-{species}-{current.value}-m3'}
        else:
            active = key == 'Wcut' or current == Current.EM
        reads = (selectors['Hadronizer']+'/Wcut',) if role == 'join' and key == 'Wcut' and spec['share_Wcut'] else ()
        native_key = key.replace('KNO-', 'KNO-EM-', 1) if role == 'hadronizer' and current == Current.EM and key.startswith('KNO-') else key
        return Parameter(owner, 'resolved XML', native_key, activity='active' if active else 'inactive',
                         units='GeV' if key == 'Wcut' else '1', dependencies=reads)

    registry = tuple(map(identity, spec['parameters']))
    if binned:
        def bind(p):
            pp, top, had = unpack(p)
            tree = {role: {} for role in bare_spec['consumers']}
            for role, key, name in bare.consumer_bindings:
                tree[role][key] = pp[name]
            return {'dis': tree, 'join': top, 'hadronizer': had}

        return compile_kno_integral(spec, interaction=interaction, numerics=numerics, free_parameters=free_parameters,
                                    asset_root=asset_root, bind=bind, registry=registry, normalization=bare.measure.normalization)
    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=bare.point_coordinates,
                              measure=bare.measure, fine=point, numerics=bare.numerics,
                              free_parameters=free_parameters, registry=registry,
                              boundary=boundary)
