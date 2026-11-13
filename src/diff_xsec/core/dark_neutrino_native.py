"""Checked literal COHDNuXSec Default bounded native-QAG total."""
import math

import jax.numpy as jnp

from .contracts import Current, Interaction, Measure, Parameter, Status
from .dark_neutrino import ALGORITHM, KEYS, MIXINGS, TARGET_MASSES, unpack
from .prediction_adapter import compile_prediction
from ..models import dark_neutrino_totals


OBSERVABLE = 'native_default_total'
_EXTRA = ('pdg:Dark-NeutrinoMass', 'integrator:Dark-NeutrinoMass')


def compile_native_dark_neutrino(spec, *, interaction, numerics=None, free_parameters=None):
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters', 'assets',
              'constants', 'selectors'}
    if set(spec) != fields or spec['assets'] or spec['configuration'] != 'Default':
        raise ValueError('Explicit native COHDNuXSec Default manifest required')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    target, probe = interaction.target, interaction.probe_pdg
    if (target.kind != 'nucleus' or str(target.pdg) not in TARGET_MASSES or abs(probe) not in (12, 14, 16)
            or interaction.current != Current.EXOTIC or interaction.process != 'DarkNeutrinoCoherent'
            or interaction.hit_pdg is not None or interaction.native_channel is not None):
        raise NotImplementedError('Explicit retained coherent dark-neutrino total interaction required')
    selectors = dict(spec['selectors'])
    if (set(selectors) != {'force_unitarity', 'mass_binding', 'XSec-Integrator'}
            or selectors['XSec-Integrator'] != 'genie::COHDNuXSec/Default'
            or type(selectors['force_unitarity']) is not bool
            or selectors['mass_binding'] not in ('shared', 'separate')):
        raise ValueError('Explicit native total integrator, mixing and mass-consumer binding required')
    shared = selectors['mass_binding'] == 'shared'
    names = KEYS if shared else (*KEYS, *_EXTRA)
    if set(spec['parameters']) != set(names):
        raise ValueError('Every native model, mixing, PDG and integrator control must be bound')
    constants = dict(spec['constants'])
    if (set(constants) != {'alpha_em', 'fm_unit', 'native_xsec_unit', 'relative_tolerance'}
            or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in constants.values())):
        raise ValueError('Explicit positive native GSL and physical constants required')
    mass = TARGET_MASSES[str(target.pdg)]
    force = selectors['force_unitarity']
    flavor = (abs(probe)-12)//2
    inactive = (MIXINGS[3],) if force else tuple(name for i, name in enumerate(MIXINGS[:3]) if i != flavor)

    def point(p, row):
        model = unpack(p)
        pm, im = (p['Dark-NeutrinoMass'],)*2 if shared else tuple(p[key] for key in _EXTRA)
        result = dark_neutrino_totals.native_default_total(
            model, row[0], target=target, target_mass=mass, pdg_dark_mass=pm, integrator_mass=im,
            probe_pdg=probe, force_unitarity=force, **constants)
        # UNQUALIFIED here denotes a regular native-QAG decision branch.
        # Keep the raw unsupported/nonconverged and branch-tie states.
        gradient = jnp.where(result.gradient_status == Status.UNQUALIFIED,
                             result.value_status, result.gradient_status)
        return result._replace(gradient_status=gradient)

    def boundary(p, rows, selected):
        pm_key = 'Dark-NeutrinoMass' if shared else _EXTRA[0]
        pm = p[pm_key]
        return (pm_key in selected) & (rows[:, 0] == pm+.5*pm*pm/mass)

    def identity(name):
        if name in _EXTRA:
            owner = 'genie::PDGLibrary' if name == _EXTRA[0] else 'genie::COHDNuXSec/Default'
            return Parameter(owner, 'resolved native input', 'Dark-NeutrinoMass', activity='active', units='GeV')
        index = MIXINGS.index(name) if name in MIXINGS else None
        dependencies = ('genie::PDGLibrary', 'genie::COHDNuXSec/Default') if shared and name == 'Dark-NeutrinoMass' else ()
        return Parameter(ALGORITHM+'/Default', 'CommonDark/Masses' if name.endswith('Mass') else 'CommonDark/Mixing',
                         name if index is None else 'Dark-Mixings2', element=index,
                         activity='inactive' if name in inactive else 'active',
                         units='GeV' if name.endswith('Mass') else '1', dependencies=dependencies)

    return compile_prediction(spec, interaction=interaction, observable=OBSERVABLE, coordinates=('energy_GeV',),
                              measure=Measure((), 'GeV^-2', 'per_nucleus', kind='total',
                                  support_description='Literal bounded native Default skip-kinematics QAG algorithm'),
                              fine=point, numerics=numerics, registry=tuple(map(identity, spec['parameters'])),
                              boundary=boundary, free_parameters=free_parameters)
