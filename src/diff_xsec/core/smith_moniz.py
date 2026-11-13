"""Checked Smith–Moniz stationary nuclear density and projected observables."""
import math

import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Current, Interaction, Measure, Parameter, Status
from .prediction_adapter import compile_prediction
from ..models import nuclear_general, nuclear_smith_moniz as sm, nuclear_smith_moniz_projection as projection
from ..models import nuclear_smith_moniz_integrals as integrals, nuclear_smith_moniz_total as total


_FORM_FACTORS = {
    'FormFactorsAlg': 'genie::LwlynSmithFFCC/Dipole',
    'ElasticFormFactorsModel': 'genie::BBA07ELFormFactorsModel/Default',
    'AxialFormFactorModel': 'genie::DipoleAxialFormFactorModel/Default',
}
_OWNER = 'genie::SmithMonizQELCCPXSec/Dipole'
_UTILITY = 'genie::SmithMonizUtils/Default'


def compile_smith_moniz(spec, *, interaction, observable, numerics=None, free_parameters=None):
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters', 'assets',
              'selectors', 'constants', 'medium', 'fermi_cell', 'removal_key'}
    if set(spec) != fields or spec['assets'] or spec['configuration'] != 'Dipole':
        raise NotImplementedError('Only the explicit Smith–Moniz Dipole/BBA07 table-backed profile is available')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    target, probe, hit = interaction.target, interaction.probe_pdg, interaction.hit_pdg
    if (target.kind != 'nucleus' or target.A < 4 or interaction.current != Current.CC or interaction.process != 'QEL' or
            abs(probe) not in (12, 14, 16) or hit != (2112 if probe > 0 else 2212)):
        raise NotImplementedError('Nuclear A>=4 Smith–Moniz profile requires a physical CCQE hit')
    state = sm.Spec(nuclear_general.Target(target.A, target.Z, hit == 2112), probe)
    selectors = dict(spec['selectors'])
    table = selectors.pop('FermiMomentumTable', None)
    if table not in ('Default', 'SuSA') or selectors.pop('UseParametrization', None) is not False or selectors != _FORM_FACTORS:
        raise NotImplementedError('Resolved Default/SuSA table without parametrization and BBA07/Dipole required')
    cell = dict(spec['fermi_cell'])
    species = 'n' if hit == 2112 else 'p'
    if (set(cell) != {'target_pdg', 'species'} or cell['species'] != species or
            type(cell['target_pdg']) is not int or cell['target_pdg'] // 100000000 != 10):
        raise ValueError('Explicit native winning Fermi table isotope/species cell required')
    kf_key = f'FermiMomentumTable::{table}::{species}@Pdg={cell["target_pdg"]}'
    removal = spec['removal_key']
    if not isinstance(removal, str) or not removal.startswith('RFG-NucRemovalE@Pdg='):
        raise ValueError('Explicit native winning removal-energy key required')
    try:
        removal_pdg = int(removal.removeprefix('RFG-NucRemovalE@Pdg='))
    except ValueError as exc:
        raise ValueError('Invalid removal-energy key') from exc
    if removal != f'RFG-NucRemovalE@Pdg={removal_pdg}' or (removal_pdg // 10000) % 1000 != target.Z:
        raise ValueError('Removal-energy key must name the selected target charge')
    if set(spec['parameters']) != set(sm.PARAMETER_KEYS) | {kf_key, removal}:
        raise ValueError('Exact form factors and resolved live nuclear controls required')
    names = ('initial_mass', 'final_mass', 'target_mass', 'lepton_mass')
    medium = dict(spec['medium'])
    binned = observable == 'regular_Q2_bin'
    needs_residual = binned or observable == 'regular_density_total'
    if set(medium) != set(names) | ({'residual_mass'} if needs_residual else set()):
        raise ValueError('Explicit physical masses required')
    constants = dict(spec['constants'])
    if set(constants) != set(sm.Constants._fields) or any(type(v) not in (float, int) or not math.isfinite(v) or v <= 0
                                                        for v in (*constants.values(), *medium.values())):
        raise ValueError('Positive finite masses and model constants required')
    model_constants = sm.Constants(**constants)
    numerics = Numerics(order=16, relative_tolerance=3e-6) if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')

    def apply(child, p, row, **options):
        physics = {key: p[key] for key in sm.PARAMETER_KEYS}
        nuclear = sm.Medium(*(medium[name] for name in names), p[kf_key], jnp.maximum(p[removal], 0.))
        result = child(physics, nuclear, state, *row, constants=model_constants, **options)
        # Raw UNQUALIFIED is the source's external derivative certificate.
        # Keep stronger failures and gate requested operators on refinement.
        gradient = jnp.where(result.gradient_status == Status.UNQUALIFIED, result.value_status, result.gradient_status)
        return result._replace(gradient_status=gradient)

    coarse = None
    if observable == 'd3Sigma_dQ2_dnu_dp':
        coordinates = ('energy_GeV', 'Q2_GeV2', 'nu_GeV', 'momentum_GeV')
        measure = sm.MEASURE
        fine = lambda p, row: apply(sm.density, p, row)
    elif observable in ('native96_d2Sigma_dQ2_dnu', 'refined_d2Sigma_dQ2_dnu'):
        coordinates = ('energy_GeV', 'Q2_GeV2', 'nu_GeV')
        measure = projection.MEASURE

        def projected(order):
            return lambda p, row: apply(projection.density, p, row, order=order)

        if observable == 'native96_d2Sigma_dQ2_dnu':
            fine = projected(96)
        else:
            coarse, fine = projected(numerics.order), projected(2*numerics.order)
    elif binned:
        coordinates = ('energy_GeV', 'Q2_lower_GeV2', 'Q2_upper_GeV2')
        measure = Measure((), 'GeV^-2', 'per_nucleus', kind='integral',
                          support_description='Regular Q² bin over the full source ν interval')
        def binned_rule(order):
            return lambda p, row: apply(integrals.integral, p, (row[0], medium['residual_mass'], *row[1:]),
                                        q_order=order, nu_order=order)
        coarse, fine = binned_rule(numerics.order), binned_rule(2*numerics.order)
    elif needs_residual:
        coordinates = ('energy_GeV',)
        measure = Measure((), 'GeV^-2', 'per_nucleus', kind='total',
                          support_description='Regular density-domain total with native96 momentum projection')

        def integrated(order):
            return lambda p, row: apply(total.integral, p, (*row, medium['residual_mass']),
                                        q_order=order, nu_order=2*order)

        coarse, fine = integrated(numerics.order), integrated(2*numerics.order)
    else:
        raise NotImplementedError('Unimplemented Smith–Moniz observable; native Q² density and adaptive owning total are distinct')

    def boundary(p, _, selected):
        return (p[removal] == 0) if removal in selected else False

    def identity(key):
        if key == kf_key:
            return Parameter(_UTILITY, 'FermiMomentumTable/'+table, key, activity='active', units='GeV')
        if key == removal:
            return Parameter(_UTILITY, 'CommonParamList/FermiGas', key, activity='active', units='GeV')
        if key in ('QEL-Ma', 'QEL-FA0'):
            return Parameter(_FORM_FACTORS['AxialFormFactorModel'], 'resolved XML', key, activity='active',
                             units='GeV' if key == 'QEL-Ma' else '1')
        if key.startswith(('BBA07-', 'AnomMagnMoment-')):
            return Parameter(_FORM_FACTORS['ElasticFormFactorsModel'], 'resolved XML', key, activity='active', units='1')
        inactive = key == 'QEL-CC-XSecScale' and observable == 'd3Sigma_dQ2_dnu_dp'
        return Parameter(_OWNER, 'resolved XML', key, activity='inactive' if inactive else 'active', units='1')

    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=coordinates,
                              measure=measure, fine=fine, coarse=coarse, numerics=numerics,
                              free_parameters=free_parameters, registry=tuple(map(identity, spec['parameters'])),
                              boundary=boundary)
