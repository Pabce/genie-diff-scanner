"""Checked named charm adapters with an explicit immutable GRV98 asset."""
import math

import jax
import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Current, Interaction, Measure, Parameter, Status
from .dis import _pdf_interpolation_tie
from .prediction_adapter import compile_prediction, scalar_prediction
from ..assets import grv98
from ..assets.manifest import AssetManifest
from ..models import bardin_quadrature, charm_dis, charm_kovalenko, charm_slow, charm_slow_integrals
from ..models import dis_structure, inelastic_phase_space


_PDFS = {'genie::GRV98LO/Default': 'GRV98LO', 'genie::BYPDF/Default': 'BYPDF'}
_COMMON = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters', 'assets', 'selectors', 'constants'}


def _declaration(spec, interaction, asset_root, *, kovalenko):
    fields = _COMMON if kovalenko else _COMMON | {'phase_space'}
    if set(spec) != fields:
        raise ValueError('Exact family manifest required')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    target, probe, hit = interaction.target, interaction.probe_pdg, interaction.hit_pdg
    if (target.kind == 'electron' or abs(probe) not in (12, 14, 16) or hit not in (2212, 2112) or
            interaction.current not in (Current.CC, Current.NC) or (target.kind == 'nucleon' and target.pdg != hit)):
        raise NotImplementedError('Explicit stationary weak p/n charm interaction required')
    selectors = dict(spec['selectors'])
    identity = selectors.pop('PDF-Set', None)
    assume_free = selectors.pop('assume_free_nucleon', None)
    if identity not in _PDFS or type(assume_free) is not bool:
        raise NotImplementedError('Explicit GRV98LO/BYPDF consumer and free-nucleon bit required')
    if target.kind == 'nucleon' and not assume_free:
        raise NotImplementedError('Bare-target profile requires native assume-free bit')
    pdf_model = _PDFS[identity]
    keys = charm_kovalenko.KEYS if kovalenko else charm_dis.KEYS
    pdf_keys = dis_structure.PDF_KEYS if pdf_model == 'BYPDF' else ()
    if set(spec['parameters']) != set(keys) | {'pdf:'+key for key in pdf_keys}:
        raise ValueError('Exact owning charm and independent PDF XML controls required')
    assets = spec['assets']
    if len(assets) != 1:
        raise ValueError('Exactly one immutable GRV98 grid asset record required')
    record, = assets
    payload = {**record, 'construction_inputs': [dict(item) for item in record['construction_inputs']]}
    asset = AssetManifest.from_dict({'schema_version': 1, 'assets': [payload]})
    info, = asset.records
    if (info.id != 'grv98_lo' or info.loader != 'grv98' or info.policy != 'ROOT6.40-log-triangular' or
            info.sha256 != grv98.REFERENCE_SHA256 or info.construction_inputs):
        raise ValueError('Declared asset must be the pinned fixed GRV98 LO grid')
    verified, = asset.read_verified({} if asset_root is None else {info.root: asset_root})
    grid = grv98.prepare(grv98.load_bytes(verified.payload))

    def tree(parameters):
        return {'charm': {key: parameters[key] for key in keys},
                'pdf': {key: parameters['pdf:'+key] for key in pdf_keys}}

    return grid, tree, selectors, identity, pdf_model, assume_free


def _constants(raw, fields, *, may_be_zero=()):
    if set(raw) != set(fields) or any(type(v) not in (int, float) or not math.isfinite(v) or
                                    (v < 0 if k in may_be_zero else v <= 0) for k, v in raw.items()):
        raise ValueError('Explicit finite physical constants required')
    return raw


def _registry(spec, pdf_identity, *, inactive=()):
    owner = spec['algorithm']+'/'+spec['configuration']
    result = []
    for name in spec['parameters']:
        leaf = name.removeprefix('pdf:')
        pdf = name.startswith('pdf:')
        units = ('GeV' if leaf in ('Charm-Mass', 'Res-DeltaM-Lambda', 'Res-DeltaM-Sigma', 'Mo') else
                 'GeV^2' if leaf == 'PDF-Q2min' else '1')
        activity = 'inactive' if name in inactive else 'active'
        result.append(Parameter(pdf_identity if pdf else owner, 'resolved XML', leaf, activity=activity, units=units))
    return tuple(result)


def _pdf_tie(grid, x, lookup, pdf, x_moves, floor_moves):
    if pdf:
        floor = pdf['PDF-Q2min']
        tie = floor_moves & (lookup == floor)
        return tie | _pdf_interpolation_tie(grid, x, jnp.maximum(lookup, floor),
                                            x_moves=x_moves, q2_moves=floor_moves & (lookup <= floor))
    return _pdf_interpolation_tie(grid, x, lookup, x_moves=x_moves, q2_moves=False)


def compile_kovalenko(spec, *, interaction, observable, numerics=None, free_parameters=None, asset_root=None):
    if spec['configuration'] != 'Default' or observable != 'dSigma_dQ2':
        raise NotImplementedError('Kovalenko Default bounded native-QAG Q² density only')
    grid, tree, selectors, identity, pdf_model, assume_free = _declaration(spec, interaction, asset_root, kovalenko=True)
    charm = selectors.pop('charm_pdg', None)
    if (selectors or charm not in charm_kovalenko.CHANNELS or interaction.process != 'QEL' or
            interaction.native_channel != f'charm:{charm}' or interaction.hit_pdg != charm_kovalenko.CHANNELS[charm][0]):
        raise ValueError('Exact native exclusive charm channel and physical hit species required')
    _, scale_key, delta_key = charm_kovalenko.CHANNELS[charm]
    constants = _constants(spec['constants'], ('hit_mass', 'resonance_mass', 'lepton_mass', 'gf'), may_be_zero=('lepton_mass',))
    options = dict(target=interaction.target, hit_pdg=interaction.hit_pdg, probe_pdg=interaction.probe_pdg,
                   current=interaction.current, charm_pdg=charm, assume_free_nucleon=assume_free, pdf_model=pdf_model, **constants)

    def point(p, row):
        result = charm_kovalenko.prediction(grid, tree(p), *row, **options)
        gradient = jnp.where(result.gradient_status == Status.UNQUALIFIED, result.value_status, result.gradient_status)
        return result._replace(gradient_status=gradient)

    def boundary(p, rows, selection):
        x_live = bool({delta_key, 'Mo'} & set(selection))
        floor_live = 'pdf:PDF-Q2min' in selection
        qag_nodes = jnp.asarray((*(-x for x in bardin_quadrature._X[:-1]), 0., *bardin_quadrature._X[:-1]))
        m, resonance, ml = (constants[key] for key in ('hit_mass', 'resonance_mass', 'lepton_mass'))
        pdf = tree(p)['pdf']

        def tie(row):
            energy, q2 = row
            safe_q2 = jnp.where(q2 > 0, q2, .2)
            transfer = ((resonance+p[delta_key])**2-m*m+safe_q2)/(2*m)
            lower = charm_kovalenko.xi_bar(safe_q2, m, transfer, p['Mo'])
            middle = (lower+.999)/2
            edges = jnp.asarray(((lower, .999), (lower, middle), (middle, .999)))
            nodes = (edges[:, :1]+edges[:, 1:])/2 + (edges[:, 1:]-edges[:, :1])/2*qag_nodes
            lookup = jnp.maximum(.3, safe_q2)
            kink = jnp.any(jax.vmap(lambda x: _pdf_tie(grid, x, lookup, pdf, x_live, floor_live))(nodes.ravel()))
            kink |= x_live & jnp.any((nodes == 0) | (nodes == 1))
            kink |= (scale_key in selection) & (p[scale_key] == 0)
            return (q2 > 0) & (energy > ((resonance+ml)**2-m*m)/(2*m)) & kink

        return jax.vmap(tie)(rows)

    measure = Measure(('Q2',), 'GeV^-4', 'per_nucleon' if assume_free else 'per_nucleus',
                      support_description='Native threshold and bounded QAG31 valence PDF integral')
    inactive = set(charm_kovalenko.KEYS) - {scale_key, delta_key, 'Mo'}
    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=('hit_rest_energy_GeV', 'Q2_GeV2'),
                              measure=measure, fine=point, numerics=numerics, free_parameters=free_parameters,
                              registry=_registry(spec, identity, inactive=inactive), boundary=boundary)


def compile_slow_charm(spec, *, interaction, observable, numerics=None, free_parameters=None, asset_root=None):
    if spec['configuration'] not in ('Default', 'CC-Default', 'CC-Tweak-Consts'):
        raise NotImplementedError('Unimplemented slow-rescaling named configuration')
    grid, tree, selectors, identity, pdf_model, assume_free = _declaration(spec, interaction, asset_root, kovalenko=False)
    hit_quark = selectors.pop('hit_quark', None)
    if hit_quark is not None:
        hit_quark = tuple(hit_quark)
    if selectors or interaction.process != 'DIS' or interaction.native_channel != 'inclusive_charm':
        raise ValueError('Explicit weak inclusive-charm DIS interaction required')
    constants = _constants(spec['constants'], ('mass', 'nucleon_mass', 'lepton_mass', 'gf', 'w_mass'), may_be_zero=('lepton_mass',))
    phase = inelastic_phase_space.Constants(**_constants(spec['phase_space'], inelastic_phase_space.Constants._fields,
                                                         may_be_zero=('weak_q2_min', 'em_q2_min')))
    options = dict(target=interaction.target, hit_pdg=interaction.hit_pdg, probe_pdg=interaction.probe_pdg,
                   current=interaction.current, assume_free_nucleon=assume_free, pdf_model=pdf_model, hit_quark=hit_quark,
                   mass=constants['mass'], nucleon_mass=constants['nucleon_mass'], lepton_mass=constants['lepton_mass'],
                   phase_space=phase, constants=charm_dis.Constants(constants['gf'], constants['w_mass']))
    normalization = 'per_nucleon' if assume_free else 'per_nucleus'
    numerics = Numerics(order=4, relative_tolerance=2e-5) if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')

    def point(p, row):
        return scalar_prediction(charm_slow.slow_rescaling_dxy(grid, tree(p), *row, **options))

    def boundary(p, rows, selection):
        if observable != 'd2Sigma_dx_dy' or interaction.current != Current.CC:
            return False
        x_live, floor_live = 'Charm-Mass' in selection, 'pdf:PDF-Q2min' in selection
        e, x, y = rows.T
        mass = options['mass']
        q2_state = 2*mass*e*x*y
        w = jnp.sqrt(jnp.maximum(mass*mass+2*mass*e*y*(1-x), 0.))
        supported = inelastic_phase_space.dis_supported(e, mass, options['lepton_mass'], w, q2_state,
                                                         current=interaction.current, charm=True, constants=phase)
        q2 = 2*options['nucleon_mass']*e*x*y
        xi = x*(1+p['Charm-Mass']**2/jnp.where(q2 > 0, q2, 1.))
        pdf = tree(p)['pdf']
        tie = jax.vmap(lambda a, b: _pdf_tie(grid, a, b, pdf, x_live, floor_live))(xi, q2)
        return supported & (x > 0) & (y > 0) & (((xi == 1) & x_live) | ((xi > 0) & (xi < 1) & tie))

    coarse = None
    if observable == 'd2Sigma_dx_dy':
        coordinates = ('hit_rest_energy_GeV', 'x', 'y')
        measure = Measure(('x', 'y'), 'GeV^-2', normalization)
        fine = point
    elif observable == 'supported_xy_box':
        coordinates = ('hit_rest_energy_GeV', 'x_lower', 'x_upper', 'y_lower', 'y_upper')
        measure = Measure((), 'GeV^-2', normalization, kind='integral', support_description='Support-split slow-rescale density projection')

        def integrated(order):
            return lambda p, row: scalar_prediction(charm_slow_integrals.integral(
                grid, tree(p), row[0], family='CHARM', x_bounds=row[1:3], y_bounds=row[3:5],
                q_order=order, x_order=order, **options))

        coarse, fine = integrated(numerics.order), integrated(2*numerics.order)
    else:
        raise NotImplementedError('Only density and a supported xy projection are implemented for slow rescaling')
    inactive = tuple(spec['parameters']) if interaction.current == Current.NC else ()
    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=coordinates,
                              measure=measure, fine=fine, coarse=coarse, numerics=numerics,
                              free_parameters=free_parameters, registry=_registry(spec, identity, inactive=inactive),
                              boundary=boundary)
