"""Checked ordinary and averaged fixed-state native Nieves provider profiles."""
from functools import partial
import math

import jax
import jax.numpy as jnp

from .contracts import Current, Interaction, Parameter, Status
from .nieves_stationary import form_factor_registry
from .prediction_adapter import compile_prediction, valid_status
from ..models import free_weak, nuclear_general, nuclear_nieves_averaged_provider, nuclear_nieves_provider
from ..models import nuclear_qel_com as com
from ..models.mec_controls import qvalue_shift_key


AVERAGED = 'averaged_fixed_state_d2Sigma_dcostheta_star_dphi_star'
ORDINARY = 'fixed_state_d2Sigma_dcostheta_star_dphi_star'


def compile_nieves_held(spec, *, interaction, observable, numerics=None, free_parameters=None):
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters', 'assets',
              'selectors', 'fixed_state', 'constants', 'fermi_table'}
    if set(spec) != fields or type(spec['schema_version']) is not int or spec['assets'] or spec['configuration'] not in (
            'Dipole', 'DipoleNoCoulomb', 'DipoleNoPauli', 'DipoleNoRPA'):
        raise ValueError('Explicit native fixed-state Nieves declaration required')
    if observable not in (AVERAGED, ORDINARY):
        raise NotImplementedError('Native held providers expose their explicit COM angular density')
    averaged = observable == AVERAGED
    model = nuclear_nieves_averaged_provider if averaged else nuclear_nieves_provider
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    target, probe, hit = interaction.target, interaction.probe_pdg, interaction.hit_pdg
    if (target.kind != 'nucleus' or target.A < 4 or not 0 < target.Z < target.A
            or interaction.current != Current.CC or interaction.process != 'QEL'
            or abs(probe) not in (12, 14, 16) or hit != (2112 if probe > 0 else 2212)):
        raise NotImplementedError('Native held Nieves requires an explicit nuclear CCQE hit state')
    selectors = dict(spec['selectors'])
    fixed = {'FormFactorsAlg': 'genie::LwlynSmithFFCC/Dipole',
             'ElasticFormFactorsModel': 'genie::BBA07ELFormFactorsModel/Default',
             'AxialFormFactorModel': 'genie::DipoleAxialFormFactorModel/Default', 'PrintDebugData': averaged}
    if (set(selectors) != fixed.keys() | {'binding_mode', 'do_rpa', 'do_coulomb', 'do_pauli', 'empty_target_model_type',
                                         'FermiMomentumTable', 'QvalueShifterAlg', 'registry_overrides'}
            or any(selectors[key] != value for key, value in fixed.items()) or selectors['PrintDebugData'] is not averaged
            or any(type(selectors[key]) is not bool for key in ('do_rpa', 'do_coulomb', 'do_pauli'))):
        raise ValueError('Exact native BBA07/Dipole, debug tensor and medium selectors required')
    config = spec['configuration']
    named = {'RPA': config != 'DipoleNoRPA', 'Coulomb': config != 'DipoleNoCoulomb',
             'DoPauliBlocking': config != 'DipoleNoPauli', 'PrintDebugData': False}
    actual = {'RPA': selectors['do_rpa'], 'Coulomb': selectors['do_coulomb'],
              'DoPauliBlocking': selectors['do_pauli'], 'PrintDebugData': selectors['PrintDebugData']}
    overrides = dict(selectors['registry_overrides'])
    if (overrides != {key: value for key, value in actual.items() if value is not named[key]}
            or any(type(value) is not bool for value in overrides.values())):
        raise ValueError('Native medium selectors require exact explicit overrides from the named configuration')
    on_shell = selectors['binding_mode'] == 'OnShell'
    if averaged and on_shell:
        raise NotImplementedError('Native free/OnShell averaged moments are uninitialized')
    shifter, table_name = selectors['QvalueShifterAlg'], selectors['FermiMomentumTable']
    local = selectors['empty_target_model_type'] == 'LocalFermiGas'
    if ((local and table_name is not None) or (not local and (
            selectors['empty_target_model_type'] != 'FermiTable' or table_name not in ('Default', 'SuSA')))
            or shifter not in (None, 'genie::QvalueShifter/Default')):
        raise ValueError('Resolved native empty-target provider and QvalueShifter required')
    fixed_state = dict(spec['fixed_state'])
    if set(fixed_state) != set(com.State._fields):
        raise ValueError('Complete held four-vector inputs, target masses and Fermi state required')
    momentum = tuple(fixed_state.pop('momentum'))
    if len(momentum) != 3 or any(type(v) not in (float, int) or not math.isfinite(v)
                                 for v in (*momentum, *fixed_state.values())):
        raise ValueError('Explicit finite held nuclear state required')
    state = com.State(momentum, **fixed_state)
    profile = com.Spec(nuclear_general.Target(target.A, target.Z, hit == 2112), probe,
                       selectors['binding_mode'], selectors['do_pauli'])
    constants = dict(spec['constants'])
    if (set(constants) != {'initial_mass', 'final_mass', 'lepton_mass', 'gf', 'pion_mass', 'q2_min',
                           'radius', 'potential', 'hbarc'}
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in constants.values())):
        raise ValueError('Explicit finite held potential, vertex and physical constants required')
    p0 = spec['parameters']
    ff_names = set(free_weak.cc_parameter_keys())
    qkey = qvalue_shift_key(p0, target.pdg) if shifter else None
    table = {}
    for key, values in spec['fermi_table'].items():
        if (not isinstance(key, str) or not key.isdecimal() or str(int(key)) != key
                or int(key)//100000000 != 10 or len(values) != 2
                or any(type(v) not in (float, int) or not math.isfinite(v) or v < 0 for v in values)):
            raise ValueError('Explicit finite ion-indexed native p/n Fermi table required')
        table[int(key)] = tuple(values)
    table_live = not local and not on_shell
    if bool(table) != table_live:
        raise ValueError('The table is required only for the actual bound nonlocal empty-target branch')
    moving = () if qkey is None else (qkey,)
    cells = ()
    if table_live:
        _, selected = nuclear_general.table_fermi_momentum(table, profile.target)
        cells = tuple(f'FermiMomentumTable::{table_name}::{species}@Pdg={selected}' for species in ('p', 'n'))
        if any(p0.get(key) != value for key, value in zip(cells, table[selected], strict=True)):
            raise ValueError('Live selected table cells must bind their native winning row')
        moving += cells
    if set(p0) != ff_names | set(moving):
        raise ValueError('Complete active native held tensor controls required')

    def point(p, row):
        inputs = {**table, selected: (p[cells[0]], p[cells[1]])} if table_live else None
        result = model.differential_at_potential({key: p[key] for key in free_weak.cc_parameter_keys()},
            state, profile, *row, relative_q_shift=0. if qkey is None else p[qkey], table=inputs,
            local_branch=local, do_rpa=selectors['do_rpa'], do_coulomb=selectors['do_coulomb'], **constants)
        # Geometry is fixed when the selection contains only amplitude controls.
        gradient = jnp.where(result.gradient_status == Status.UNQUALIFIED, result.value_status, result.gradient_status)
        return result._replace(gradient_status=gradient)

    def boundary(p, _, selection):
        tie = ('QEL-CC-XSecScale' in selection) & (p['QEL-CC-XSecScale'] == 0)
        for key in cells:
            if key in selection:
                tie |= p[key] == 0
        return tie

    @partial(jax.jit, static_argnums=2)
    def check_moving_cell(p, rows, selected):
        def one(row):
            center = point(p, row)
            stable = valid_status(center.value_status[0])
            for name in selected:
                value = p[name]
                coordinate_scale = jnp.maximum(jnp.abs(value), .1)

                def shifted(x):
                    return point({**p, name: x}, row)

                slope = jax.jvp(lambda x: shifted(x).total, (value,), (jnp.ones_like(value),))[1]
                for fraction in (2e-5, 1e-5):
                    step = fraction*coordinate_scale
                    lower, upper = shifted(value-step), shifted(value+step)
                    stable &= ((lower.value_status[0] == center.value_status[0])
                               & (upper.value_status[0] == center.value_status[0]))
                    scale = jnp.maximum(jnp.max(jnp.abs(jnp.stack((center.total, lower.total, upper.total)))), 1e-28)
                    left, right = (center.total-lower.total)/step, (upper.total-center.total)/step
                    # One-sided slopes must also agree. A symmetric stencil
                    # alone can hide an unresolved support/interpolation tie.
                    discrepancy = jnp.maximum(jnp.abs(left-slope), jnp.abs(right-slope))
                    stable &= jnp.isfinite(slope) & (discrepancy*coordinate_scale <= 3e-5*scale)
            return stable
        return jax.vmap(one)(rows)

    def available(p, rows, selection):
        selected = tuple(key for key in selection if key in moving)
        return check_moving_cell(p, rows, selected) if selected else True

    ff_parameters = {key: p0[key] for key in p0 if key in ff_names}
    registry = dict(zip(ff_parameters, form_factor_registry({**spec, 'parameters': ff_parameters}), strict=True))
    for key in moving:
        registry[key] = Parameter(shifter if key == qkey else 'genie::FermiMomentumTable',
                                 'resolved XML' if key == qkey else table_name, key,
                                 activity='active', units='1' if key == qkey else 'GeV')
    return compile_prediction(spec, interaction=interaction, observable=observable,
                              coordinates=('energy_GeV', 'costheta_star', 'phi_star'), measure=model.MEASURE,
                              fine=point, numerics=numerics, free_parameters=free_parameters,
                              registry=tuple(registry[key] for key in p0), boundary=boundary, available=available)
