"""Checked fixed-state LS charged-current COM density and angular integral."""
import math

from .compiled import Numerics
from .contracts import Current, Interaction
from .nieves_stationary import form_factor_registry
from .prediction_adapter import compile_prediction
from ..models import free_weak, nuclear_general, nuclear_qel_angular_integral as angular, nuclear_qel_com as com


POINT = 'fixed_state_d2Sigma_dcostheta_star_dphi_star'
TOTAL = 'fixed_state_angular_total'


def compile_ls_fixed_state(spec, *, interaction, observable, numerics=None, free_parameters=None):
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters', 'assets',
              'selectors', 'fixed_state', 'constants'}
    if set(spec) != fields or spec['assets'] or spec['configuration'] != 'Dipole':
        raise ValueError('Explicit native fixed-state LS Dipole declaration required')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    target, probe, hit = interaction.target, interaction.probe_pdg, interaction.hit_pdg
    if (target.kind != 'nucleus' or target.A <= 1 or interaction.current != Current.CC or interaction.process != 'QEL'
            or abs(probe) not in (12, 14, 16) or hit != (2112 if probe > 0 else 2212)
            or (target.A-target.Z if hit == 2112 else target.Z) <= 0):
        raise NotImplementedError('Explicit nuclear CC hit and signed probe required')
    selectors = dict(spec['selectors'])
    fixed = {'FormFactorsAlg': 'genie::LwlynSmithFFCC/Dipole',
             'ElasticFormFactorsModel': 'genie::BBA07ELFormFactorsModel/Default',
             'AxialFormFactorModel': 'genie::DipoleAxialFormFactorModel/Default'}
    if (set(selectors) != fixed.keys() | {'do_pauli', 'binding_mode'}
            or any(selectors[key] != value for key, value in fixed.items()) or type(selectors['do_pauli']) is not bool):
        raise ValueError('Exact native BBA07/Dipole, binding and Pauli selectors required')
    raw = dict(spec['fixed_state'])
    if set(raw) != set(com.State._fields):
        raise ValueError('Complete held four-vector inputs, target masses and Fermi state required')
    momentum = raw.pop('momentum')
    if (len(momentum) != 3 or any(type(v) not in (int, float) or not math.isfinite(v)
                                  for v in (*momentum, *raw.values()))):
        raise ValueError('Explicit finite held nuclear state required')
    state = com.State(tuple(momentum), **raw)
    profile = com.Spec(nuclear_general.Target(target.A, target.Z, hit == 2112), probe,
                       selectors['binding_mode'], selectors['do_pauli'])
    constants = dict(spec['constants'])
    if (set(constants) != {'initial_mass', 'final_mass', 'lepton_mass', 'gf', 'pion_mass', 'q2_min'}
            or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
                   or (value == 0 and key not in ('lepton_mass', 'q2_min')) for key, value in constants.items())):
        raise ValueError('Complete finite native physical constants required')
    if set(spec['parameters']) != set(free_weak.cc_parameter_keys()):
        raise ValueError('Exact live form-factor and owning rate controls required')
    numerics = Numerics(order=16, relative_tolerance=2e-7) if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')

    coarse = None
    if observable == POINT:
        coordinates, measure = ('energy_GeV', 'costheta_star', 'phi_star'), com.MEASURE
        fine = lambda p, row: com.differential(p, state, profile, *row, **constants)
    elif observable == TOTAL:
        coordinates, measure = ('energy_GeV',), angular.MEASURE
        coordinate = 'log_q2' if constants['q2_min'] > 0 else 'linear_q2'

        def build(order):
            return lambda p, row: angular.integral(p, state, profile, row[0], order=order, phi_order=order,
                                                   coordinate=coordinate, **constants)

        coarse, fine = build(numerics.order), build(2*numerics.order)
    else:
        raise NotImplementedError('Unknown fixed-state LS angular observable')

    def boundary(p, _, selected):
        return ('QEL-CC-XSecScale' in selected) & (p['QEL-CC-XSecScale'] == 0)

    return compile_prediction(spec, interaction=interaction, observable=observable,
                              coordinates=coordinates, measure=measure, fine=fine, coarse=coarse,
                              numerics=numerics, free_parameters=free_parameters,
                              registry=form_factor_registry(spec), boundary=boundary, sequential_rows=coarse is not None)
