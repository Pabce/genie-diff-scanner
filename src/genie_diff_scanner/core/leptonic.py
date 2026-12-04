"""Checked native-y, two-body lepton spectra and electron-target total profiles."""
from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp

from .compiled import CompiledModel, Numerics
from .contracts import Interaction, Measure, Parameter, Prediction, Status
from ..models import leptonic as model

NUE = 'genie::NuElectronPXSec'
ANNIHILATION = 'genie::IMDAnnihilationPXSec'
DEFAULT_OWNERS = {NUE: 'genie::NuElectronXSec/Default', ANNIHILATION: 'genie::IMDXSec/Default'}
POINT = 'dSigma_dy'
Y_BIN = 'y_bin'
SPECTRUM = 'dSigma_drecoil'
LEPTON_SPECTRUM = 'dSigma_dlepton_energy'
LEPTON_BIN = 'lepton_energy_bin'
LEPTON_RECT = 'lepton_energy_angle_bin'
RECOIL_RECT = 'recoil_bin'
NATIVE_TOTAL = 'native_total'
NATIVE_CUT = 'native_cut_total'
FULL = 'full_support_total'
COMMON_OBSERVABLES = (POINT, Y_BIN, NATIVE_TOTAL, NATIVE_CUT, FULL)
KEYS = ('WeinbergAngle',)


@dataclass(frozen=True)
class CompiledLeptonic(CompiledModel):
    requires_checked_composition = True
    parameter_registry: tuple[Parameter, ...] = ()
    native_count_zero_diagnostic: bool = False

    def raw_prediction(self, parameters, points):
        p,x = self._validate(parameters, points)
        return super()._prediction(p,x)

    def _prediction(self, parameters, points):
        raw = super()._prediction(parameters,points)
        if not self.native_count_zero_diagnostic:
            return raw
        # A literal bare target has no centers after native cloning. Keep
        # the observable zero visible without treating it as a physical rate.
        status = jnp.where(raw.value_status == Status.PHYSICAL_ZERO,
                           Status.NATIVE_PLACEHOLDER, raw.value_status)
        return Prediction(raw.values,status,status,raw.errors)

    def _selected(self, parameters, points):
        if len(self.free_parameters) != len(set(self.free_parameters)) or not set(self.free_parameters) <= set(self.parameter_names):
            raise ValueError('Select unique owning leptonic XML coordinates')
        return super()._selected(parameters,points)


def compile_leptonic(spec, *, interaction, observable, numerics=None, free_parameters=None):
    """Compile the explicit electron-rest-frame source-defined physics graph."""
    if not jax.config.x64_enabled:
        raise ValueError('Leptonic models require JAX x64')
    required = {'schema_version','family_contract','algorithm','configuration','reference_profile',
                'parameters','assets','constants','selectors'}
    if (set(spec)!=required or type(spec['schema_version']) is not int or spec['schema_version']!=1
            or spec['family_contract']!='heading16-v1'):
        raise ValueError('Explicit heading16-v1 leptonic manifest required')
    algorithm = spec['algorithm']
    if algorithm not in DEFAULT_OWNERS or spec['configuration']!='Default':
        raise NotImplementedError('Only source-defined Default leptonic owners are supported')
    if not isinstance(spec['reference_profile'],str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit reference profile required')
    if not isinstance(interaction,Interaction):
        raise TypeError('Typed Interaction required')
    nue = algorithm == NUE
    process = 'NuElectron' if nue else 'IMDAnnihilation'
    if (interaction.process!=process or interaction.hit_pdg is not None or
            interaction.native_channel is not None or type(interaction.probe_pdg) is not int):
        raise NotImplementedError(f'Explicit electron-scattering {process} interaction required')
    model._check_probe(interaction.probe_pdg,interaction.current,model=process)
    controls = spec['selectors']
    if (set(controls)!={'XSec-Integrator','assume_free_electron'} or
            controls['XSec-Integrator']!=DEFAULT_OWNERS[algorithm] or type(controls['assume_free_electron']) is not bool):
        raise ValueError('Explicit owning integrator and free-electron bit required')
    if spec['assets']:
        raise ValueError('This algebraic leptonic density has no external assets')
    names = KEYS if nue else ()
    if set(spec['parameters'])!=set(names) or any(type(v) not in (int,float) or not math.isfinite(v)
                                                  for v in spec['parameters'].values()):
        raise ValueError('Exact finite leptonic XML coordinates required')
    selected = names if free_parameters is None else tuple(free_parameters)
    if len(set(selected))!=len(selected) or not set(selected)<=set(names):
        raise ValueError('Select unique owning leptonic XML coordinates')
    constants = dict(spec['constants'])
    constant_names = {'electron_mass','fermi_constant','final_lepton_mass','epsilon'}
    if not nue:
        constant_names.add('muon_mass')
    if set(constants)!=constant_names or any(type(v) not in (int,float) or not math.isfinite(v)
                                            or v<=0 for v in constants.values()):
        raise ValueError('Explicit positive finite compiled and phase-space inputs required')
    me = constants['electron_mass']
    if not nue and (constants['muon_mass']<=me or constants['final_lepton_mass']<=me):
        raise ValueError('IMD requires a massive outgoing muon')
    if numerics is not None and (type(numerics) is not Numerics or numerics != Numerics()):
        raise ValueError('This algebraic density and its analytic integrals have no quadrature override')
    allowed = COMMON_OBSERVABLES + ((SPECTRUM,RECOIL_RECT) if nue else
                                    (LEPTON_SPECTRUM,LEPTON_BIN,LEPTON_RECT))
    if observable not in allowed:
        raise NotImplementedError('Observable is outside the defined native-y or two-body measure')
    target = interaction.target
    free = controls['assume_free_electron'] or target.kind=='electron'
    literal = observable==NATIVE_TOTAL
    target_count = target.Z if target.kind=='nucleus' else 0
    electrons = 1 if free and not literal else target_count
    normalization = ('per_electron' if target.kind=='electron' or (free and not literal)
                     else 'per_nucleon' if target.kind=='nucleon' else 'per_nucleus')
    options = {k:constants[k] for k in constant_names - {'final_lepton_mass','epsilon'}}
    options.update(probe=interaction.probe_pdg,current=interaction.current,electrons=electrons)
    totals = {'final_lepton_mass':constants['final_lepton_mass'],'epsilon':constants['epsilon']}
    density = model.nu_electron_dy if nue else model.imd_annihilation_dy
    integral = model.nu_electron_integral if nue else model.imd_annihilation_integral
    full = model.nu_electron_full_support_total if nue else model.imd_annihilation_full_support_total
    native = model.nu_electron_native_total if nue else model.imd_annihilation_native_total
    coordinates, measure_coordinates, units, kind = (), (), 'GeV^-2', 'integral'
    if observable==POINT:
        coordinates,measure_coordinates,kind=('y_native',),('y_native',),'density'
        one = lambda p,x: density(p,x[0],x[1],**options)
    elif observable==Y_BIN:
        coordinates=('y_lower','y_upper')
        one = lambda p,x: integral(p,*x,**options)
    elif observable==SPECTRUM:
        coordinates,measure_coordinates,units,kind=('recoil_GeV',),('T_e',),'GeV^-3','density'
        one = lambda p,x: model.nu_electron_recoil_measure(p,*x,**options).dsigma_dT
    elif observable==RECOIL_RECT:
        coordinates=('recoil_lower_GeV','recoil_upper_GeV','cosine_lower','cosine_upper')
        def one(p,x):
            valid = (x[3]>=-1)&(x[4]<=1)&(x[3]<=x[4])
            value = model.nu_electron_recoil_bin(p,*x[:3],cosine_lower=jnp.maximum(x[3],0.),
                                                 cosine_upper=jnp.maximum(x[4],0.),**options)
            return jnp.where(valid,value,jnp.nan)
    elif observable==LEPTON_SPECTRUM:
        coordinates,measure_coordinates,units,kind=('lepton_energy_GeV',),('E_mu',),'GeV^-3','density'
        one = lambda p,x: model.imd_annihilation_lepton_density(p,*x,**options)
    elif observable in (LEPTON_BIN,LEPTON_RECT):
        coordinates=('lepton_energy_lower_GeV','lepton_energy_upper_GeV')
        if observable==LEPTON_RECT:
            coordinates+=('cosine_lower','cosine_upper')
            one = lambda p,x: model.imd_annihilation_lepton_bin(p,*x[:3],cosine_lower=x[3],
                                                              cosine_upper=x[4],**options)
        else:
            def one(p,x):
                e,lo,hi=x
                valid=(lo>=constants['muon_mass'])&(hi>=lo)
                value=integral(p,e,1-hi/e,1-lo/e,**options)
                return jnp.where(valid,value,jnp.nan)
    else:
        kind='total'
        if observable==FULL:
            one = lambda p,x: full(p,x[0],**options)
        else:
            one = lambda p,x: native(p,x[0],**totals,**options)
    registry = tuple(Parameter(algorithm+'/Default','CommonParamList/WeakInt',k,activity='active') for k in names)
    return CompiledLeptonic(
        algorithm,'Default',spec['reference_profile'],interaction,observable,('energy_GeV',)+coordinates,
        Measure(measure_coordinates,units,normalization,kind=kind,
                support_description='Electron-rest native-y or physical two-body pushforward'),
        names,selected,jax.jit(lambda p,x:jax.vmap(lambda row:one(p,row))(x)),
        parameter_registry=registry,native_count_zero_diagnostic=literal and target.kind=='electron',
    )
