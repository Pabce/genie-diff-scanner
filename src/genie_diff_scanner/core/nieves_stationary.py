"""Checked Nieves stationary angular integral, with explicit provider state."""
import math

import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Current, Interaction, Parameter, Status
from .prediction_adapter import compile_prediction
from ..models import free_weak, nuclear_general, nuclear_nieves_fermi, nuclear_nieves_stationary as stationary
from ..models import nuclear_nieves_stationary_medium as medium, nuclear_qel_com


OBSERVABLE = 'stationary_nieves_angular_total'
_FORM_FACTORS = {'FormFactorsAlg': 'genie::LwlynSmithFFCC/Dipole',
                 'ElasticFormFactorsModel': 'genie::BBA07ELFormFactorsModel/Default',
                 'AxialFormFactorModel': 'genie::DipoleAxialFormFactorModel/Default'}


def form_factor_registry(spec):
    owner = spec['algorithm']+'/'+spec['configuration']
    selected = spec.get('selectors',{})
    axial = selected.get('AxialFormFactorModel',_FORM_FACTORS['AxialFormFactorModel'])
    elastic = selected.get('ElasticFormFactorsModel',_FORM_FACTORS['ElasticFormFactorsModel'])
    result = []
    for key in spec['parameters']:
        axial_key = key in ('QEL-Ma','QEL-FA0','QEL-E0','QEL-T0','QEL-Tcut') or key.startswith('QEL-Z_A')
        consumer = axial if axial_key else owner if key in ('CabibboAngle','QEL-CC-XSecScale') else elastic
        units = ('GeV' if key in ('QEL-Ma','QEL-E0') else 'GeV^2' if key in ('QEL-T0','QEL-Tcut')
                 else 'radians' if key == 'CabibboAngle' else '1')
        result.append(Parameter(consumer, 'resolved XML', key, activity='active', units=units))
    return tuple(result)


def compile_nieves_stationary(spec, *, interaction, numerics=None, free_parameters=None):
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters', 'assets',
              'selectors', 'stationary_state', 'constants', 'fermi_table'}
    if set(spec) != fields or spec['assets'] or spec['configuration'] not in ('Dipole', 'DipoleNoCoulomb', 'DipoleNoRPA', 'DipoleNoPauli'):
        raise ValueError('Explicit resolved stationary Nieves BBA07/Dipole state required')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    target, probe = interaction.target, interaction.probe_pdg
    if (target.kind != 'nucleus' or target.A < 4 or not 0 < target.Z < target.A or interaction.process != 'QEL'
            or interaction.current != Current.CC or abs(probe) not in (12, 14, 16)
            or interaction.hit_pdg != (2112 if probe > 0 else 2212)):
        raise NotImplementedError('Explicit stationary bound nuclear CCQE reaction required')
    expected = {**_FORM_FACTORS, 'Coulomb': False, 'PrintDebugData': False, 'QvalueShifterAlg': None}
    selectors = dict(spec['selectors'])
    for key, val in expected.items():
        if key not in selectors or (selectors[key] is not val if val is False or val is None else selectors[key] != val):
            raise NotImplementedError('Stationary support requires BBA07/Dipole without Coulomb, shift or debug averaging')
        selectors.pop(key)
    if set(selectors) != {'RPA', 'DoPauliBlocking', 'binding_mode', 'empty_target_model_type', 'transfer_coordinate'}:
        raise ValueError('Explicit stationary native and integration selectors required')
    rpa, pauli = selectors['RPA'], selectors['DoPauliBlocking']
    if type(rpa) is not bool or type(pauli) is not bool or selectors['binding_mode'] == 'OnShell':
        raise NotImplementedError('Explicit bound-state RPA and Pauli selections required')
    local = selectors['empty_target_model_type'] == 'LocalFermiGas'
    if not local and selectors['empty_target_model_type'] != 'FermiTable':
        raise ValueError('Resolved empty-target local or table branch required')
    coordinate = selectors['transfer_coordinate']
    if coordinate not in ('log_q2', 'linear_q2'):
        raise ValueError('Explicit stationary transfer map required')
    nuclear = nuclear_general.Target(target.A, target.Z, probe > 0)
    profile = nuclear_qel_com.Spec(nuclear, probe, selectors['binding_mode'], pauli)
    state = dict(spec['stationary_state'])
    if set(state) != set(stationary.State._fields) or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in state.values()):
        raise ValueError('Explicit finite stationary state required')
    state = stationary.State(**state)
    constants = dict(spec['constants'])
    required = {'radius', 'hbarc', 'initial_mass', 'final_mass', 'lepton_mass', 'gf', 'pion_mass', 'q2_min'}
    if set(constants) != required or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
        or (v == 0 and key not in ('radius', 'lepton_mass', 'q2_min')) for key, v in constants.items()):
        raise ValueError('Explicit finite stationary physical inputs required')
    if set(spec['parameters']) != set(free_weak.cc_parameter_keys()):
        raise ValueError('Exact form-factor and owning rate XML controls required')
    radius, hbarc = constants.pop('radius'), constants.pop('hbarc')
    table = {}
    for text, pair in spec['fermi_table'].items():
        if (not isinstance(text, str) or not text.isdecimal() or str(int(text)) != text
                or int(text)//100000000 != 10 or len(pair) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in pair)):
            raise ValueError('Explicit finite ion-indexed p/n Fermi table required')
        table[int(text)] = tuple(pair)
    if bool(table) == local:
        raise ValueError('A stationary Fermi table is required exactly for the nonlocal branch')
    inputs = nuclear_nieves_fermi.resolve(nuclear, radius, local_branch=local, hbarc=hbarc, table=table)
    numerics = Numerics(order=64 if rpa else 32, relative_tolerance=3e-7) if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')

    def build(order):
        def evaluate(p, row):
            if rpa:
                result = medium.integral(p, state, profile, row[0], radius=radius, hbarc=hbarc,
                    local_branch=local, table=table, order=order, coordinate=coordinate, **constants)
            else:
                result = stationary.integral(p, state, profile, row[0], lindhard_kf_initial=inputs.kf_initial,
                    lindhard_kf_final=inputs.kf_final, order=order, coordinate=coordinate, **constants)
            return result._replace(gradient_status=jnp.where(result.gradient_status == Status.UNQUALIFIED,
                                                            result.value_status, result.gradient_status))
        return evaluate

    def boundary(p, _, selected):
        return 'QEL-CC-XSecScale' in selected and p['QEL-CC-XSecScale'] == 0

    return compile_prediction(spec, interaction=interaction, observable=OBSERVABLE, coordinates=('energy_GeV',),
                              measure=medium.MEASURE if rpa else stationary.MEASURE,
                              fine=build(2*numerics.order), coarse=build(numerics.order), numerics=numerics,
                              free_parameters=free_parameters, registry=form_factor_registry(spec), boundary=boundary)
