"""Manifest-backed fixed-state Rosenbluth and Ahrens native QELXSec profiles."""
from dataclasses import replace
import hashlib
from pathlib import Path

import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction, Status
from .prediction_adapter import compile_prediction
from ..assets.nuclear_data import read_spline_bytes
from ..models import elastic_outgoing, free_weak, nuclear_elastic, nuclear_general, transverse_enhancement
from ..models.elastic_form_factors import elastic_parameter_keys
from ..numerics.moving_boundary import gauss_legendre


_ELASTIC_MODELS = {
    f'genie::{name}ELFormFactorsModel': name for name in ('Dipole', 'Galster', 'BBA03', 'BBA05', 'BBA07')
}
_ELASTIC_MODELS['genie::ZExpELFormFactorModel'] = 'ZExp'
_STATE_COORDINATES = ('lab_energy_GeV', 'hit_px_GeV', 'hit_py_GeV', 'hit_pz_GeV', 'hit_energy_GeV', 'radius_fm')


def _asset(assets, root):
    if len(assets) != 1 or set(assets[0]) != {'path', 'sha256'} or root is None:
        raise ValueError('One relative asset path and hash under an explicit asset root are required')
    root = Path(root).resolve()
    relative = Path(assets[0]['path'])
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root):
        raise ValueError('Nuclear suppression asset path escapes the declared root')
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != assets[0]['sha256']:
        raise ValueError('Nuclear suppression asset hash mismatch')
    return payload


def _profile_selectors(selectors, em):
    selectors = dict(selectors)
    representation = selectors.pop('state_representation', None)
    if representation not in ('hit_four_vector', 'stationary_free', 'fermi_mover'):
        raise ValueError('Explicit native hit-state representation required')
    if selectors.pop('XSec-Integrator', None) != 'genie::QELXSec/Default':
        raise NotImplementedError('Selected profile requires native QELXSec/Default')
    suppression = selectors.pop('NuclearSuppression', None)
    assume = selectors.pop('assume_free_nucleon', None)
    if type(assume) is not bool or suppression not in ('deuterium', 'local', 'table', 'none'):
        raise ValueError('Explicit assume-free bit and ordinary native suppression route required')
    if not em and set(selectors)-{'FermiMomentumTableCoordinate'}:
        raise ValueError('Ahrens has no elastic provider or enhancement selectors')
    return representation, selectors, suppression, assume


def compile_nuclear_elastic(spec, *, interaction, observable, numerics=None, free_parameters=None, asset_root=None):
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters',
              'assets', 'constants', 'selectors'}
    generated = spec.get('selectors', {}).get('state_representation') == 'fermi_mover'
    if generated:
        fields |= {'nuclear_input', 'fold'}
    if set(spec) != fields or spec['configuration'] != 'Default':
        raise ValueError('Exact fixed-state elastic manifest required')
    owner = spec['algorithm'] + '/' + spec['configuration']
    em = spec['algorithm'] == 'genie::RosenbluthPXSec'
    if not em and spec['algorithm'] != 'genie::AhrensNCELPXSec':
        raise ValueError('Unknown fixed-state elastic algorithm')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    target, hit, probe = interaction.target, interaction.hit_pdg, interaction.probe_pdg
    representation, selectors, suppression, requested_assume = _profile_selectors(spec['selectors'], em)
    table_coordinate = selectors.pop('FermiMomentumTableCoordinate',None)
    if (hit not in (2212, 2112) or interaction.process != 'QEL' or
            interaction.current != (Current.EM if em else Current.NC)):
        raise ValueError('Explicit elastic current and hit nucleon required')
    stationary = representation == 'stationary_free'
    if stationary:
        if target.kind != 'nucleon' or hit != target.pdg or suppression != 'none':
            raise ValueError('Stationary free representation requires its actual free target without suppression')
        species = nuclear_elastic.FreeSpecies(hit == 2112)
    else:
        if target.kind != 'nucleus' or target.A < 2 or suppression == 'none':
            raise ValueError('A>=2 nucleus with its native ordinary suppression route required')
        species = nuclear_general.Target(target.A, target.Z, hit == 2112)
    native_total = observable == 'total'
    assume = requested_assume and not native_total
    if (suppression == 'deuterium') != (species.a == 2):
        raise ValueError('Native A=2 suppression must select the deuterium table')
    constants = dict(spec['constants'])
    coupling = 'alpha' if em else 'gf'
    fields = {'pdg_mass', 'lepton_mass', 'q2_min', 'hbarc', coupling}
    if set(constants) != fields or (not em and constants['lepton_mass'] != 0):
        raise ValueError('Explicit native physical constants are required')
    options = {'hbarc': constants['hbarc']}
    if suppression == 'deuterium' and not assume:
        payload = _asset(spec['assets'], asset_root)
        options['deuterium_table'] = read_spline_bytes(payload, expected_sha256=spec['assets'][0]['sha256'])
    elif suppression == 'table' and not assume:
        if generated:
            if spec['assets']:
                raise ValueError('The generated fold declares its Default Fermi table in nuclear_input')
        else:
            payload = _asset(spec['assets'], asset_root)
            table = nuclear_general.load_fermi_table_bytes(payload)
            table_value, table_ion = nuclear_general.table_fermi_momentum(table, species)
            options['fermi_momentum'] = table_value
    elif spec['assets']:
        raise ValueError('Resolved branch does not read a suppression asset')

    elastic_model = None
    enhancement = None
    consumers = {name: owner for name in free_weak.AHRENS_KEYS}
    if em:
        elastic_owner = selectors.pop('ElasticFormFactorsModel', '')
        if not isinstance(elastic_owner, str) or '/' not in elastic_owner:
            raise ValueError('Explicit elastic child algorithm and configuration required')
        elastic_model = _ELASTIC_MODELS.get(elastic_owner.split('/', 1)[0])
        if elastic_model is None:
            raise NotImplementedError('Unknown elastic form-factor model')
        elastic_options = {}
        if elastic_model == 'Galster':
            isoscalar = selectors.pop('isIsoscalarNucleon', None)
            if type(isoscalar) is not bool:
                raise ValueError('Resolved Galster isoscalar selector required')
            elastic_options['isoscalar'] = isoscalar
        if elastic_model == 'ZExp':
            elastic_options = {'kmax': selectors.pop('QEL-Kmax', None), 'q4_limit': selectors.pop('QEL-Q4limit', None)}
            if type(elastic_options['kmax']) is not int or type(elastic_options['q4_limit']) is not bool:
                raise ValueError('Resolved z-expansion order and Q4 constraint selector required')
        elastic_keys = elastic_parameter_keys(elastic_model, elastic_options.get('kmax', 4))
        options['elastic_options'] = elastic_options
        consumers = {name: elastic_owner for name in elastic_keys}
        cutoff_source = selectors.pop('EM-Q2-min-source', None)
        if cutoff_source == 'Kinematics':
            consumers['EM-Q2-min'] = 'CommonParam/Kinematics'
        elif cutoff_source != 'native_fallback' or constants['q2_min'] != .02:
            raise ValueError('Require the actual Kinematics common list route or native 0.02 fallback')
        if not assume:
            consumers['QEL-EM-XSecScale'] = owner
        use_te = selectors.pop('UseElFFTransverseEnhancement', None)
        if type(use_te) is not bool:
            raise ValueError('Resolved transverse-enhancement switch required')
        if use_te:
            te_owner = selectors.pop('TransverseEnhancement', None)
            map_keys = selectors.pop('TransverseEnhancementMapKeys', None)
            if not isinstance(te_owner, str) or not te_owner.startswith('genie::TransverseEnhancementFFModel/') or not isinstance(map_keys, (tuple, list)):
                raise ValueError('Resolved TE child identity and map topology required')
            enhancement = transverse_enhancement.select(map_keys, target_a=species.a, target_z=species.z)
            consumers.update({key: te_owner for key in enhancement.active_keys})
            enhancement = replace(enhancement, loaded_keys=enhancement.active_keys)
    if table_coordinate is not None:
        if (generated or stationary or assume or suppression!='table' or not isinstance(table_coordinate,str) or
                not table_coordinate.strip() or table_coordinate in consumers):
            raise ValueError('A distinct live coordinate requires the fixed-state Default Fermi table suppression branch')
        if spec['parameters'].get(table_coordinate)!=table_value:
            raise ValueError('The live suppression coordinate must match its verified Default Fermi table cell')
        consumers[table_coordinate]='genie::FermiMomentumTablePool'
    if selectors or (not generated and set(spec['parameters']) != set(consumers)):
        raise ValueError('Manifest must list exactly the active fixed-state controls and selectors')

    profile = nuclear_elastic.Profile(species, probe, 'none' if assume else suppression,
                                     constants['pdg_mass'], constants['lepton_mass'], constants['q2_min'],
                                     constants[coupling], elastic_model, assume)
    numerics = Numerics(order=24, relative_tolerance=2e-6) if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')
    if generated:
        from .nuclear_elastic_folding import compile_generated
        return compile_generated(spec, interaction=interaction, observable=observable, numerics=numerics,
                                 free_parameters=free_parameters, asset_root=asset_root, profile=profile,
                                 rate_options=options, consumers=consumers, enhancement=enhancement)

    def evaluate(parameters, row, rule=None):
        if stationary:
            qrow = row[1:]
            hit_p4 = jnp.array([0., 0., 0., profile.pdg_mass])
            state = nuclear_elastic.State(row[0], profile.pdg_mass, 0., row[0])
        else:
            qrow = row[6:]
            hit_p4 = row[1:5]
            state = nuclear_elastic.from_lab(row[0], hit_p4, row[5], lepton_mass=profile.lepton_mass)
        live_options = options
        if table_coordinate is not None:
            live_options = {**options,'fermi_momentum':parameters[table_coordinate]}
            parameters = {key:value for key,value in parameters.items() if key!=table_coordinate}
        if enhancement is not None:
            live_options = {**live_options, 'enhancement_selection': enhancement,
                            'enhancement_parameters': {k: parameters[k] for k in enhancement.active_keys}}
        if observable == 'dSigma_dQ2':
            raw = nuclear_elastic.differential(parameters, state, qrow[0], profile, **live_options)
        elif observable == 'dSigma_dEprime' and stationary:
            outgoing = qrow[0]
            q2 = 2*profile.pdg_mass*(row[0]-outgoing)
            geometry = elastic_outgoing.geometry(row[0], hit_p4, profile.lepton_mass,
                                                 profile.lepton_mass, profile.pdg_mass)
            qlo, qhi = geometry.q2_bounds
            supported = geometry.open_phase_space & (q2 >= qlo) & (q2 <= qhi) & (outgoing >= profile.lepton_mass)
            raw = nuclear_elastic.differential(parameters, state, jnp.maximum(q2, 0.), profile, **live_options)
            valid = jnp.isfinite(outgoing) & (outgoing >= 0) & jnp.isfinite(raw.value)
            value = jnp.where(valid, jnp.where(supported, 2*profile.pdg_mass*raw.value, 0.), jnp.nan)
            status = jnp.where(valid, jnp.where(supported, raw.value_status, Status.PHYSICAL_ZERO), Status.INVALID_INPUT)
            gradient = jnp.where(valid & supported, raw.gradient_status, status)
            raw = nuclear_elastic.Result(value, status, gradient)
        elif observable == 'dSigma_dEprime':
            geometry = elastic_outgoing.geometry(row[0],hit_p4,profile.lepton_mass,
                                                 profile.lepton_mass,profile.pdg_mass)
            raw = nuclear_elastic.outgoing_energy_density(parameters,state,profile,geometry,qrow[0],rule,**live_options)
        elif observable == 'dSigma_dcostheta':
            cosine = qrow[0]
            outgoing, jacobian, active, caustic = elastic_outgoing.stationary_energy_branches(
                row[0], cosine, profile.lepton_mass, profile.pdg_mass)
            transfer = 2*profile.pdg_mass*(row[0]-outgoing)
            values = nuclear_elastic.differential(parameters, state, jnp.maximum(transfer, 0.), profile, **live_options)
            active &= transfer >= 0
            value = jnp.sum(jnp.where(active, jacobian*values.value, 0.))
            status = jnp.max(jnp.where(active, values.value_status, Status.OK))
            aggregate = jnp.where(value==0.,Status.PHYSICAL_ZERO,Status.OK)
            status = jnp.where(status<=Status.PHYSICAL_ZERO,aggregate,status)
            divergence = jnp.any(active & caustic & (values.value > 0))
            status = jnp.where(divergence, Status.DIVERGENT, status)
            worst = jnp.max(jnp.where(active, values.gradient_status, Status.OK))
            gradient = jnp.where(worst<=Status.PHYSICAL_ZERO,status,jnp.maximum(status,worst))
            valid = jnp.isfinite(cosine) & (jnp.abs(cosine) <= 1) & jnp.isfinite(row[0]) & (row[0] > 0)
            raw = nuclear_elastic.Result(jnp.where(valid, jnp.where(divergence, jnp.inf, value), jnp.nan),
                                         jnp.where(valid, status, Status.INVALID_INPUT),
                                         jnp.where(valid, gradient, Status.INVALID_INPUT))
        elif observable in ('lepton_energy_bin', 'lepton_energy_angle_bin'):
            projection = elastic_outgoing.geometry(row[0], hit_p4, profile.lepton_mass,
                                                   profile.lepton_mass, profile.pdg_mass)
            lower, upper = qrow[:2]
            qlo, qhi = projection.q2_bounds
            valid = projection.valid & jnp.isfinite(lower) & jnp.isfinite(upper) & (lower >= 0) & (lower <= upper)
            if observable == 'lepton_energy_angle_bin':
                coslo, coshi = qrow[2:4]
                valid &= jnp.isfinite(coslo) & jnp.isfinite(coshi) & (coslo >= -1) & (coshi <= 1) & (coslo <= coshi)
                if em:
                    fraction, joins = elastic_outgoing.massive_energy_angle_bin(
                        projection, row[0], profile.lepton_mass, lower, upper, coslo, coshi)
                else:
                    fraction, joins = elastic_outgoing.massless_energy_angle_bin(
                        projection, row[0], lower, upper, coslo, coshi)
            else:
                fraction = lambda q: projection.energy_bin_fraction(q, lower, upper)
                joins = projection.energy_bin_joins(lower, upper)
            raw = nuclear_elastic.integral(parameters, state, profile, rule, lower=qlo, upper=qhi,
                                           projection=fraction, projection_joins=joins, **live_options)
            raw = nuclear_elastic.Result(jnp.where(valid, raw.value, jnp.nan),
                                         jnp.where(valid, raw.value_status, Status.INVALID_INPUT),
                                         jnp.where(valid, raw.gradient_status, Status.INVALID_INPUT))
        else:
            interval = dict(lower=qrow[0], upper=qrow[1]) if observable == 'Q2_bin' else {}
            raw = nuclear_elastic.integral(parameters, state, profile, rule, **interval, **live_options)
        return Prediction(raw.value[None], raw.value_status[None], raw.gradient_status[None], jnp.zeros((1,)))

    normalization = 'per_nucleon' if assume or stationary else 'per_nucleus'
    state_coordinates = ('energy_GeV',) if stationary else _STATE_COORDINATES
    if observable == 'dSigma_dQ2':
        coordinates = (*state_coordinates, 'Q2_GeV2')
        measure = Measure(('Q2',), 'GeV^-4', normalization)
        coarse, fine = None, evaluate
    elif observable == 'dSigma_dEprime':
        coordinates = (*state_coordinates, 'Eprime_GeV')
        description = ('Stationary elastic recoil relation at exact two-body support' if stationary else
                       'Fixed-hit energy density pushed forward from invariant transfer and COM azimuth')
        measure = Measure(('Eprime',), 'GeV^-3', normalization,support_description=description)
        if stationary:
            coarse, fine = None, evaluate
        else:
            rule_coarse,rule_fine = gauss_legendre(numerics.order),gauss_legendre(2*numerics.order)
            coarse = lambda p,row: evaluate(p,row,rule_coarse)
            fine = lambda p,row: evaluate(p,row,rule_fine)
    elif observable == 'dSigma_dcostheta' and stationary:
        coordinates = (*state_coordinates, 'costheta')
        measure = Measure(('costheta',), 'GeV^-2', normalization,
                          support_description='Stationary elastic recoil branches including massive forward folds')
        coarse, fine = None, evaluate
    elif observable in ('total', 'support_split_total', 'Q2_bin', 'lepton_energy_bin', 'lepton_energy_angle_bin'):
        coordinates = state_coordinates
        if observable == 'Q2_bin':
            coordinates += ('Q2_lower_GeV2', 'Q2_upper_GeV2')
        elif observable in ('lepton_energy_bin', 'lepton_energy_angle_bin'):
            coordinates += ('Eprime_lower_GeV', 'Eprime_upper_GeV')
            if observable == 'lepton_energy_angle_bin':
                coordinates += ('costheta_lower', 'costheta_upper')
        description = ('Pinned QELXSec owner; checked deterministic integration over the same fixed-state domain'
                       if native_total else 'Fixed-state support-split quadrature with explicit source branch transitions')
        if observable == 'lepton_energy_bin':
            description = ('Exact fixed-hit two-body outgoing energy with uniform COM azimuth, intersected with '
                           'the native Q² support. The massive EM limits differ slightly from exact recoil geometry.')
        elif observable == 'lepton_energy_angle_bin':
            description = 'Exact fixed-hit outgoing energy/angle rectangle with uniform COM azimuth'
        kind = 'integral' if observable in ('Q2_bin', 'lepton_energy_bin', 'lepton_energy_angle_bin') else 'total'
        measure = Measure((), 'GeV^-2', normalization, kind=kind,
                          support_description=description)

        def build(order):
            rule = gauss_legendre(order)
            return lambda parameters, row: evaluate(parameters, row, rule)
        coarse, fine = build(numerics.order), build(2*numerics.order)
    else:
        raise NotImplementedError('Unsupported fixed-state elastic observable')

    def boundary(parameters,rows,selected):
        if table_coordinate not in selected:
            return jnp.zeros(len(rows),dtype=bool)
        kf=parameters[table_coordinate]
        return jnp.full(len(rows),(kf<=0.) | (kf>=.5) | (kf==.25))

    def leaf(key):
        if key==table_coordinate:
            species_label='n' if species.neutron else 'p'
            return Parameter(consumers[key],'FermiMomentumTable/Default',f'{species_label}@Pdg={table_ion}',
                             activity='active',units='GeV')
        return Parameter(consumers[key],'resolved XML',key,activity='active')

    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=coordinates,
                              measure=measure, fine=fine, coarse=coarse, numerics=numerics,
                              free_parameters=free_parameters, registry=tuple(leaf(key) for key in spec['parameters']),
                              boundary=boundary if table_coordinate is not None else None)
