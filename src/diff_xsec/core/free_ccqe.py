"""Checked free-nucleon COM adapters; no native runtime or nuclear fold.

The named Dipole/BBA07 profile is the full COM contraction, distinct from the
older native Q2 contraction and the unsplit NewQELXSec numerical integrator.
"""
from dataclasses import dataclass, replace
import math

import jax
import jax.numpy as jnp

from .compiled import CompiledModel, Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction, Status
from ..models.elastic_form_factors import elastic_parameter_keys
from ..models import free_weak_com as com
from ..models import free_weak as weak
from ..models import free_weak_projection as projection
from ..models import qel_form_factors as qel, transverse_enhancement as te
from .nuclear_elastic import _ELASTIC_MODELS

SELECTORS = {
    'FormFactorsAlg': 'genie::LwlynSmithFFCC/Dipole',
    'ElasticFormFactorsModel': 'genie::BBA07ELFormFactorsModel/Default',
    'AxialFormFactorModel': 'genie::DipoleAxialFormFactorModel/Default',
    'UseElFFTransverseEnhancement': False,
}
CONSTANTS = ('proton_mass_GeV', 'neutron_mass_GeV', 'electron_mass_GeV',
             'muon_mass_GeV', 'tau_mass_GeV', 'pion_mass_GeV',
             'fermi_constant_GeV_minus2', 'q2_min_GeV2')
AXIAL_ROUTING = {
    'Dipole': ('Dipole', 'genie::LwlynSmithFFCC/Dipole', 'genie::DipoleAxialFormFactorModel/Default'),
    'DipoleAndOldIntegrator': ('Dipole', 'genie::LwlynSmithFFCC/Dipole', 'genie::DipoleAxialFormFactorModel/Default'),
    'ZExp': ('ZExp', 'genie::LwlynSmithFFCC/ZExp', 'genie::ZExpAxialFormFactorModel/Default'),
    'RunningMA': ('MArun', 'genie::LwlynSmithFFCC/RunningMA', 'genie::MArunAxialFormFactorModel/Default'),
}
AXIAL_MODELS = {f'genie::{name}AxialFormFactorModel': name for name in ('Dipole', 'MArun', 'ZExp')}
RATE_KEYS = ('CabibboAngle', 'QEL-CC-XSecScale')


def _grouped_provider(selectors, target, constants, owner):
    """Resolve explicitly identified FF child groups and target TE topology."""
    elastic_owner = selectors.pop('ElasticFormFactorsModel', '')
    axial_owner = selectors.pop('AxialFormFactorModel', '')
    qel_owner = selectors.pop('FormFactorsAlg', '')
    if any(not isinstance(x, str) or '/' not in x for x in (elastic_owner, axial_owner, qel_owner)):
        raise ValueError('Explicit elastic, axial and QEL form-factor child identities required')
    try:
        elastic = _ELASTIC_MODELS[elastic_owner.split('/', 1)[0]]
        axial = AXIAL_MODELS[axial_owner.split('/', 1)[0]]
        current = {'genie::LwlynSmithFFCC': 'LwlynSmithCC', 'genie::MKFFCC': 'MKCC'}[qel_owner.split('/', 1)[0]]
    except KeyError as exc:
        raise NotImplementedError('Unsupported charged-current provider selector') from exc

    def expansion(model, prefix):
        if model != 'ZExp':
            return 4, True
        order = selectors.pop(prefix+'Kmax', None)
        constraint = selectors.pop(prefix+'Q4limit', None)
        if type(order) is not int or order < 1 or type(constraint) is not bool:
            raise ValueError('Explicit per-consumer z-expansion topology required')
        return order, constraint

    ek, eq4 = expansion(elastic, 'Elastic')
    ak, aq4 = expansion(axial, 'Axial')
    isoscalar = selectors.pop('isIsoscalarNucleon', None) if elastic == 'Galster' else False
    if type(isoscalar) is not bool:
        raise ValueError('Resolved Galster mass convention is required')
    definition = qel.Provider(current, elastic, axial, ek, ak, eq4, aq4, isoscalar)
    groups = definition.parameter_keys()
    owners = {'elastic': elastic_owner, 'axial': axial_owner}
    do_te = selectors.pop('UseElFFTransverseEnhancement', None)
    if type(do_te) is not bool:
        raise ValueError('Explicit native TE switch required')
    enhancement = None
    if do_te:
        te_owner = selectors.pop('TransverseEnhancement', '')
        map_keys = selectors.pop('TransverseEnhancementMapKeys', None)
        if not isinstance(te_owner, str) or not te_owner.startswith('genie::TransverseEnhancementFFModel/') or not isinstance(map_keys, (tuple, list)):
            raise ValueError('Resolved native TE child and map topology required')
        selected = te.select(map_keys, target_a=target.A, target_z=target.Z)
        enhancement = replace(selected, loaded_keys=selected.active_keys)
        groups['transverse_enhancement'] = selected.active_keys
        owners['transverse_enhancement'] = te_owner
    if selectors:
        raise ValueError('Unused form-factor group selectors')
    consumers = {k: (owner, k) for k in RATE_KEYS}
    consumers.update({f'{group}::{k}': (owners[group], k) for group, keys in groups.items() for k in keys})
    callback = qel.nuclear_cc_provider(definition, enhancement_selection=enhancement,
        pion_mass=constants['pion_mass_GeV'], pdg_proton_mass=constants['proton_mass_GeV'],
        pdg_neutron_mass=constants['neutron_mass_GeV'])

    def bind(p):
        tree = {key: p[key] for key in RATE_KEYS}
        tree['form_factors'] = {group: {k: p[f'{group}::{k}'] for k in keys}
                                for group, keys in groups.items() if group != 'transverse_enhancement'}
        if enhancement is not None:
            tree['transverse_enhancement'] = {k: p[f'transverse_enhancement::{k}'] for k in enhancement.active_keys}
        return tree

    te_width = (f'transverse_enhancement::{enhancement.width_key}' if enhancement is not None and
                enhancement.active_keys else None)
    return tuple(consumers), bind, consumers, callback, te_width


@dataclass(frozen=True)
class CompiledFreeCCQE(CompiledModel):
    requires_checked_composition = True
    boundary_kernel: object = None
    parameter_registry: tuple = ()

    def _prediction(self, parameters, points):
        result = super()._prediction(parameters, points)
        boundary = (self.boundary_kernel(parameters, points) | (parameters['QEL-CC-XSecScale'] == 0))[None, :]
        gradient = jnp.where((result.value_status <= Status.PHYSICAL_ZERO) & boundary,
                             Status.UNDEFINED_DERIVATIVE, result.gradient_status)
        return result._replace(gradient_status=gradient)

    def raw_prediction(self, parameters, points):
        """Fine-rule values before convergence checking; no qualification claim."""
        p, x = self._validate(parameters, points)
        value = self.kernel(p, x)
        status = jnp.where(jnp.isfinite(value), jnp.where(value == 0, Status.PHYSICAL_ZERO,
                                                       Status.OK), Status.INVALID_INPUT)
        gradient = jnp.where((status <= Status.PHYSICAL_ZERO) & (self.coarse_kernel is not None),
                             Status.UNQUALIFIED, status)
        boundary = self.boundary_kernel(p, x) | (p['QEL-CC-XSecScale'] == 0)
        gradient = jnp.where((status <= Status.PHYSICAL_ZERO) & boundary,
                             Status.UNDEFINED_DERIVATIVE, gradient)
        return Prediction(value[None, :], status[None, :], gradient[None, :],
                          jnp.full((1, value.size), jnp.nan))


def compile_free_ccqe(spec, *, interaction, observable, numerics=None, free_parameters=None):
    """Compile COM/Q2/energy densities, support total or outgoing-lepton bins.

    Operators differentiate selected XML leaves only. Masses and the native Q2
    floor are explicit constants. Threshold/support ties conservatively reject
    derivative requests; open forbidden domains retain physical zeros.
    """
    if not jax.config.x64_enabled:
        raise ValueError('Free CCQE requires JAX x64')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    expected = {'schema_version', 'algorithm', 'configuration', 'reference_profile',
                'parameters', 'selectors', 'assets', 'constants'}
    if set(spec) != expected or spec['schema_version'] != 1:
        raise ValueError('Exact version-1 free CCQE manifest required')
    selectors = dict(spec['selectors'])
    layout = selectors.pop('form_factor_layout', None)
    if layout not in (None, 'grouped'):
        raise ValueError('Unknown free CC form-factor manifest layout')
    grouped = layout == 'grouped'
    allowed_configs = set(AXIAL_ROUTING) | ({'Default'} if grouped else set())
    if spec['algorithm'] != 'genie::LwlynSmithQELCCPXSec' or spec['configuration'] not in allowed_configs:
        raise NotImplementedError('Explicit named LwlynSmithQELCCPXSec profile required')
    if grouped:
        integrator = selectors.pop('XSec-Integrator', None)
        if integrator not in ('genie::QELXSec/Default', 'genie::NewQELXSec/Default'):
            raise ValueError('Explicit native QEL integration child required')
        old_integrator = integrator == 'genie::QELXSec/Default'
    else:
        old_integrator = spec['configuration'] == 'DipoleAndOldIntegrator'
    if old_integrator and observable not in ('native_legacy_dSigma_dQ2', 'total', 'legacy_qelxsec_total',
                                              'dSigma_dEprime', 'lepton_energy_bin', 'lepton_energy_angle_bin'):
        raise NotImplementedError('The old-integrator manifest exposes historical Q², its stationary outgoing projections and fixed free total')
    if not isinstance(spec['reference_profile'], str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit reference profile required')
    owner = f'{spec["algorithm"]}/{spec["configuration"]}'
    callback = width_key = None
    bind = lambda p: p
    if not grouped:
        axial_model, cc_provider, axial_provider = AXIAL_ROUTING[spec['configuration']]
        kmax, q4_limit = 4, True
        if axial_model == 'ZExp':
            kmax, q4_limit = selectors.pop('QEL-Kmax', None), selectors.pop('QEL-Q4limit', None)
            if type(kmax) is not int or kmax < 1 or type(q4_limit) is not bool:
                raise ValueError('Explicit axial z-expansion topology required')
        expected_selectors = {**SELECTORS, 'FormFactorsAlg': cc_provider, 'AxialFormFactorModel': axial_provider}
        if selectors != expected_selectors or selectors['UseElFFTransverseEnhancement'] is not False:
            raise NotImplementedError('Selected named CC profile requires the resolved axial provider and BBA07 without TE')
        keys = tuple(com.cc_parameter_keys(axial_model=axial_model, kmax=kmax))
        elastic = set(elastic_parameter_keys('BBA07'))
        consumers = {k: (SELECTORS['ElasticFormFactorsModel'] if k in elastic else
                         owner if k in RATE_KEYS else axial_provider, k) for k in keys}
    if spec['assets']:
        raise NotImplementedError('This free CCQE profile has no external assets')
    probe, hit = interaction.probe_pdg, interaction.hit_pdg
    if interaction.process != 'QEL' or interaction.current != Current.CC or interaction.native_channel is not None:
        raise ValueError('Explicit QEL charged-current interaction required')
    if probe not in (12, -12, 14, -14, 16, -16) or hit != (2112 if probe > 0 else 2212):
        raise ValueError('CCQE requires neutrino-neutron or antineutrino-proton')
    if interaction.target.kind != 'nucleon' or interaction.target.pdg != hit:
        raise NotImplementedError('Only the actual stationary free hit nucleon is supported')
    constants = dict(spec['constants'])
    if set(constants) != set(CONSTANTS) or not all(
            type(v) in (int, float) and math.isfinite(v) and v > 0 for v in constants.values()):
        raise ValueError('Complete positive finite constants, including a positive Q2 floor, required')
    if grouped:
        keys, bind, consumers, callback, width_key = _grouped_provider(selectors, interaction.target, constants, owner)
    if set(spec['parameters']) != set(keys):
        raise ValueError('Manifest must contain the exact XML coordinates selected by the CC profile')
    if not all(jnp.ndim(v) == 0 and math.isfinite(float(v)) for v in spec['parameters'].values()):
        raise ValueError('Finite scalar XML defaults required')
    join_key = next((key for key, occurrence in consumers.items() if occurrence[1] == 'BBA03-Q2Max'), None)
    active = tuple(k for k in keys if consumers[k][1] != 'QEL-E0')
    selected = active if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= set(active):
        raise ValueError('Select unique active XML coordinates')
    numerics = Numerics(order=64, relative_tolerance=2e-5, absolute_tolerance=1e-28) if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')
    mp, mn = constants['proton_mass_GeV'], constants['neutron_mass_GeV']
    mi, mf = (mn, mp) if probe > 0 else (mp, mn)
    ml = constants[{12: 'electron_mass_GeV', 14: 'muon_mass_GeV', 16: 'tau_mass_GeV'}[abs(probe)]]
    floor = constants['q2_min_GeV2']
    options = dict(probe_pdg=probe, hit_pdg=hit, initial_mass=mi, final_mass=mf,
                   lepton_mass=ml, gf=constants['fermi_constant_GeV_minus2'],
                   pion_mass=constants['pion_mass_GeV'], q2_min=floor)
    if grouped:
        options['form_factors'] = callback
    else:
        options.update(axial_model=axial_model, kmax=kmax, q4_limit=q4_limit)
    coarse = None
    if observable == 'd2Sigma_dcostheta_star_dphi_star':
        raw = lambda p, x: com.com_differential(p, x[:, 0], x[:, 1], **options)
        coordinates = ('energy_GeV', 'costheta_star')
        measure = Measure(('costheta_star', 'phi_star'), 'GeV^-2', 'per_nucleon',
                          support_description='COM outgoing-lepton cosine; azimuth-independent density per unit phi')
    elif observable in ('dSigma_dQ2', 'native_legacy_dSigma_dQ2'):
        if observable == 'native_legacy_dSigma_dQ2':
            raw = lambda p, x: weak.llewellyn_smith_cc(p, x[:, 0], x[:, 1], **options)
            description = 'Native historical LwlynSmithQELCCPXSec::XSec kPSQ2fE contraction'
        else:
            raw = lambda p, x: com.full_dq2(p, x[:, 0], x[:, 1], **options)
            description = 'Full COM contraction transformed to Q2'
        coordinates = ('energy_GeV', 'Q2_GeV2')
        measure = Measure(('Q2',), 'GeV^-4', 'per_nucleon',
                          support_description=description)
    elif observable == 'legacy_qelxsec_total' or (old_integrator and observable == 'total'):
        if not old_integrator:
            raise ValueError('Owning QELXSec/Default total requires the DipoleAndOldIntegrator configuration')

        def integral(order):
            return lambda p, x: jax.vmap(lambda row: weak.q2_integral(
                'LlewellynSmithCC', p, row[0], order=order, **options))(x)
        coarse, raw = integral(numerics.order), integral(2*numerics.order)
        coordinates = ('energy_GeV',)
        measure = Measure((), 'GeV^-2', 'per_nucleon', kind='total',
                          support_description='QELXSec integrates the historical LS Q2 contraction on the stationary free target')
    elif observable == 'support_split_total':
        def integral(order):
            return lambda p, x: jax.vmap(lambda row: com.com_total(p, row[0], order=order,
                                                                coordinate='log_q2', **options))(x)
        coarse, raw = integral(numerics.order), integral(2 * numerics.order)
        coordinates = ('energy_GeV',)
        measure = Measure((), 'GeV^-2', 'per_nucleon', kind='total',
                          support_description='Native COM measure with exact support split; not unsplit NewQELXSec Integral')
    elif observable == 'dSigma_dEprime':
        raw = lambda p, x: projection.energy_density(p, x[:, 0], x[:, 1], historical=old_integrator, **options)
        coordinates = ('energy_GeV', 'Eprime_GeV')
        measure = Measure(('Eprime',), 'GeV^-3', 'per_nucleon',
                          support_description=('Historical native Q2 contraction pushed to outgoing energy; dQ2/dEprime = -2 M_initial'
                                               if old_integrator else 'Two-body energy spectrum with full azimuth; dQ2/dEprime = -2 M_initial'))
    elif observable in ('lepton_energy_bin', 'lepton_energy_angle_bin'):
        angular = observable == 'lepton_energy_angle_bin'
        def integral(order):
            def row_value(p, row):
                angles = dict(cosine_lower=row[3], cosine_upper=row[4]) if angular else {}
                return projection.energy_angle_bin(p, row[0], row[1], row[2], order=order,
                    historical=old_integrator, **angles, **options)
            return lambda p, x: jax.vmap(lambda row: row_value(p, row))(x)
        coarse, raw = integral(numerics.order), integral(2*numerics.order)
        coordinates = ('energy_GeV', 'Eprime_lower_GeV', 'Eprime_upper_GeV')
        if angular:
            coordinates += ('costheta_lower', 'costheta_upper')
        measure = Measure((), 'GeV^-2', 'per_nucleon', kind='integral',
                          support_description=('Historical native Q2 contraction integrated over the exact stationary outgoing curve, full azimuth'
                                               if old_integrator else 'Energy/angle rectangle integral along the exact two-body curve, full azimuth; not a bin average'))
    else:
        raise NotImplementedError('Unsupported free CCQE observable; no ordinary two-dimensional lab density exists')

    def boundary(parameters, x):
        energy = x[:, 0]
        threshold = max(0., ((mf + ml)**2 - mi**2) / (2 * mi))
        low, high, _ = com.weak_q2_limits(energy, mi, mf, ml, q2_min=floor)
        unfloored, _, _ = com.weak_q2_limits(energy, mi, mf, ml, q2_min=0.)
        tie = (energy == threshold) | (high == floor) | (unfloored == floor)
        if width_key is not None:
            width = parameters[width_key]
            effective_width = jnp.where(width != 0.,width,1.)
            max_exponent = jnp.log(jnp.finfo(jnp.float64).max)
            tie |= (width == 0.) | ((width < 0.) & (-high/effective_width > max_exponent))
        if observable in ('dSigma_dQ2', 'native_legacy_dSigma_dQ2', 'd2Sigma_dcostheta_star_dphi_star'):
            q2 = (com.com_kinematics(energy, x[:, 1], mi, mf, ml).q2
                  if observable == 'd2Sigma_dcostheta_star_dphi_star' else x[:, 1])
            tie = tie | (q2 == low) | (q2 == high)
            if join_key is not None:
                tie |= (q2 == parameters[join_key]) & (q2 >= low) & (q2 <= high)
        elif observable == 'dSigma_dEprime':
            q2 = projection.q2_from_energy(energy, x[:, 1], mi, mf)
            tie = tie | (q2 == low) | (q2 == high) | (x[:, 1] == ml)
            if join_key is not None:
                tie |= (q2 == parameters[join_key]) & (q2 >= low) & (q2 <= high)
        elif observable == 'lepton_energy_angle_bin':
            fold = jax.vmap(lambda row: projection.energy_panels(
                row[0], row[1], row[2], row[3], row[4], mi, mf, ml, floor).angle_fold_tie)(x)
            tie = tie | fold
        return tie

    registry = tuple(Parameter(consumer, 'resolved XML', key, activity='inactive' if key == 'QEL-E0' else 'active',
                               units='radians' if key == 'CabibboAngle' else 'GeV' if key in ('QEL-Ma', 'QEL-E0', 'EL-Mv') else
                               'GeV^2' if key in ('QEL-T0', 'QEL-Tcut', 'BBA03-Q2Max') else '1')
                     for consumer, key in (consumers[k] for k in keys))
    def compiled(kernel):
        return jax.jit(lambda p, x: kernel(bind(p), x))
    return CompiledFreeCCQE(spec['algorithm'], spec['configuration'], spec['reference_profile'],
                           interaction, observable, coordinates, measure, keys, selected,
                           compiled(raw), compiled(coarse) if coarse else None, numerics, jax.jit(boundary), registry)
