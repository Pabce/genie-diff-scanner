"""Common fixed-state dark elastic point with native nuclear suppression."""
import math

import jax.numpy as jnp

from .contracts import Current, Interaction, Measure, Parameter, Status
from .prediction_adapter import compile_prediction
from ..models import dark_elastic, dark_elastic_nuclear, nuclear_general


def compile_nuclear_dark_elastic(spec, *, interaction, observable, numerics=None, free_parameters=None):
    from .dark_elastic import HIT_MASSES, INACTIVE, MODES, PROBES

    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters', 'assets',
              'constants', 'selectors', 'fermi_table'}
    if set(spec) != fields or spec['assets'] or spec['configuration'] not in MODES:
        raise ValueError('Exact dark elastic nuclear velocity manifest required')
    if observable != 'dSigma_dQ2':
        raise NotImplementedError('The fixed-state nuclear Ahrens dark elastic adapter exposes dσ/dQ²')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    target, hit, probe = interaction.target, interaction.hit_pdg, interaction.probe_pdg
    if (target.kind != 'nucleus' or target.A < 3 or hit not in HIT_MASSES or probe not in PROBES
            or interaction.current != Current.EXOTIC or interaction.process != 'DarkMatterElastic'):
        raise NotImplementedError('Explicit nuclear A>=3 stationary dark matter hit required')
    nucleus = nuclear_general.Target(target.A, target.Z, hit == 2112)
    selectors = dict(spec['selectors'])
    mode = MODES[spec['configuration']]
    provider = selectors.pop('GlobalNuclearModelType', None)
    local = provider == 'LocalFermiGas'
    if (provider not in ('LocalFermiGas', 'FermiTable') or
            selectors != {'velocity-mode': mode, 'assume_free_nucleon': False, 'XSec-Integrator': 'genie::DMELXSec/Default'}
            or type(selectors['velocity-mode']) is not int or selectors['assume_free_nucleon'] is not False):
        raise ValueError('Resolved explicit global suppression branch and stationary native flags required')
    constants = dict(spec['constants'])
    if set(constants) != {'dark_mass', 'mediator_mass', 'hit_mass', 'hbarc', 'radius', 'q2_min'} or any(
        type(v) not in (int, float) or not math.isfinite(v) or v < 0 or (v == 0 and k not in ('radius', 'q2_min'))
        for k, v in constants.items()):
        raise ValueError('Explicit physical constants and radius required')
    table = {}
    for key, pair in spec['fermi_table'].items():
        if (not isinstance(key, str) or not key.isdecimal() or str(int(key)) != key or int(key)//100000000 != 10
                or len(pair) != 2 or any(type(v) not in (float, int) or not math.isfinite(v) or not 0 < v <= .5 for v in pair)):
            raise ValueError('Explicit native ion-indexed finite Fermi table rows required')
        table[int(key)] = tuple(pair)
    if bool(table) == local:
        raise ValueError('Resolved table is required exactly for the nonlocal branch')
    cell_key = None
    if not local:
        nominal, ion = nuclear_general.table_fermi_momentum(table, nucleus)
        cell_key = f"KF@{ion}:{'n' if nucleus.neutron else 'p'}"
        if spec['parameters'].get(cell_key) != nominal:
            raise ValueError('The live selected Fermi cell must match the resolved nominal table')
    if set(spec['parameters']) != set(dark_elastic.KEYS) | ({cell_key} if cell_key else set()):
        raise ValueError('Complete owning dark couplings and selected live Fermi cell required')
    owner = spec['algorithm']+'/'+spec['configuration']
    registry = {k: Parameter(owner, 'resolved XML', k, activity='inactive' if k in INACTIVE[mode] else 'active')
                for k in dark_elastic.KEYS}
    if cell_key:
        registry[cell_key] = Parameter('genie::NuclearUtils::NuclQELXSecSuppression', 'FermiMomentumTable/Default',
                                       cell_key, activity='active', units='GeV')

    def point(p, row):
        tab = table
        if cell_key:
            pair = list(table[ion])
            pair[int(nucleus.neutron)] = p[cell_key]
            tab = {**table, ion: tuple(pair)}
        raw = dark_elastic_nuclear.prediction({k: p[k] for k in dark_elastic.KEYS}, *row, target=nucleus,
                                             probe_pdg=probe, local_branch=local, table=tab, velocity_mode=mode,
                                             **constants)
        return raw._replace(gradient_status=jnp.where(raw.gradient_status == Status.UNQUALIFIED,
                                                     raw.value_status, raw.gradient_status))

    measure = Measure(('Q2',), 'GeV^-4', 'per_nucleus',
                      support_description='Fixed stationary nuclear hit with literal LocalFGM or Fermi table suppression')
    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=('energy_GeV', 'Q2_GeV2'),
                              measure=measure, fine=point, numerics=numerics, free_parameters=free_parameters,
                              registry=tuple(registry[key] for key in spec['parameters']))
