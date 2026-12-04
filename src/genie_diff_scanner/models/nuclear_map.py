"""Immutable native NuclearModelMap selection and child probability dispatch.

Input registries must already have native inheritance/global precedence resolved.
A map routes by Z, with the first sorted isotope key winning. It never converts
one child's probability measure into another or supplies a missing model.
"""
from dataclasses import dataclass,replace
from types import MappingProxyType
from typing import NamedTuple
import re
import jax.numpy as jnp
from . import nuclear_general as n,nuclear_effective as effective
from . import nuclear_spectral as spectral,nuclear_spectral1d as spectral1d


@dataclass(frozen=True)
class Algorithm:
    name: str
    config: str

    @classmethod
    def read(cls,value):
        if isinstance(value,cls):return value
        if not isinstance(value,dict) or set(value)!= {'name','config'}:raise ValueError('Expected resolved native algorithm/config pair')
        if not all(isinstance(value[k],str) and value[k] for k in ('name','config')):raise ValueError('Empty native algorithm/config')
        return cls(**value)

@dataclass(frozen=True)
class Selection:
    algorithm: Algorithm
    key: str

@dataclass(frozen=True)
class ModelMap:
    default: Selection
    refinements: tuple

    @classmethod
    def from_registry(cls,registry):
        if 'NuclearModel' not in registry:raise ValueError('Native map requires its default NuclearModel')
        selected={}
        for key in sorted(registry):
            if not key.startswith('NuclearModel@Pdg='):continue
            match=re.fullmatch(r'NuclearModel@Pdg=(10\d{8})',key)
            if match is None:raise ValueError('Malformed nuclear map ion key')
            code=int(match[1]);z=(code//10000)%1000;a=(code//10)%1000
            if not 0<z<=a:raise ValueError('Malformed nuclear map ion')
            selected.setdefault(z,Selection(Algorithm.read(registry[key]),key))
        return cls(Selection(Algorithm.read(registry['NuclearModel']),'NuclearModel'),tuple(sorted(selected.items())))

    def select(self,target):
        return next((selection for z,selection in self.refinements if z==target.z),self.default)

    def select_empty_target(self):
        """Native ModelType(Target()) dispatch used by several QE consumers.

        A default-constructed Target has no charge refinement. This is distinct
        from selecting the model for the actual interacting isotope.
        """
        return self.default

    def resolve(self,target,child_registries,*,global_fermi_table=None):
        selected=self.select(target)
        try:registry=child_registries[selected.algorithm]
        except KeyError:raise NotImplementedError(f'Missing resolved child registry: {selected.algorithm}') from None
        return resolve_child(selected,registry,target,global_fermi_table=global_fermi_table)


class LocalParameters(NamedTuple):
    momentum: n.LocalParameters
    removal: object
    src_removal_center: object
    src_removal_sigma: object

class BRParameters(NamedTuple):
    momentum: n.BRParameters
    removal: object

@dataclass(frozen=True)
class Child:
    selection: Selection
    target: n.Target
    parameters: object
    spec: object
    keys: object
    flags: object
    fermi_table: str
    model_type: int
    probability_measure: str
    profiles: tuple

    def require_profile(self,profile):
        if profile not in self.profiles:
            raise NotImplementedError(f'{self.selection.algorithm.name} does not provide qualified {profile}; available profiles: {self.profiles}')


def validate_configuration(algorithm, registry):
    if algorithm.name == 'genie::LocalFGM':
        frac = registry.get('SRC-Fraction', 0.)
        sigma = registry.get('SRC-Ermv-sigma', .100)
        n.validate_local_sampler_configuration(frac, sigma)


def resolve_child(selection,registry,target,*,global_fermi_table=None):
    name=selection.algorithm.name;keys={};flags={};table=registry.get('FermiMomentumTable',global_fermi_table)
    if not isinstance(table,str) or not table:raise ValueError('Resolved FermiMomentumTable or global fallback is required')
    if name=='genie::LocalFGM':
        validate_configuration(selection.algorithm, registry)
        momentum=n.LocalParameters(*(jnp.asarray(x,dtype=jnp.float64) for x in (registry.get('LFG-MomentumMax',1.),registry['LFG-MomentumCutOff'],registry.get('SRC-Fraction',0.))))
        removal,key=n.resolve_removal_energy(registry,target,model='local')
        p=LocalParameters(momentum,removal,jnp.asarray(registry.get('SRC-Ermv-C',.120)),jnp.asarray(registry.get('SRC-Ermv-sigma',.100)))
        spec=n.HistogramSpec.at(float(momentum.pmax));keys={'pmax':'LFG-MomentumMax','cutoff':'LFG-MomentumCutOff','src_fraction':'SRC-Fraction','removal':key,'src_removal_center':'SRC-Ermv-C','src_removal_sigma':'SRC-Ermv-sigma'}
        flags=dict(momentum_dependent=bool(registry['LFG-MomentumDependentErmv']),force_positive=bool(registry['LFG-ForcePositiveErmv']),use_mb=bool(registry.get('LFG-UseMBDistForNegativeErmv',False)))
        kind=1;measure='native_histogram_bin_mass';profiles=('native_public_probability','conditional_momentum')
        if not flags['use_mb'] or flags['force_positive']:profiles+=('joint_momentum_removal','joint_radial',)
    elif name=='genie::FGMBodekRitchie':
        momentum=n.BRParameters(*(jnp.asarray(x,dtype=jnp.float64) for x in (registry.get('MomentumMax',4.),registry['RFG-MomentumCutOff'])))
        flags={'use_parametrization':bool(registry['RFG-UseParametrization'])};removal,key=n.resolve_removal_energy(registry,target,model='br',use_parametrization=flags['use_parametrization']);p=BRParameters(momentum,removal);spec=n.HistogramSpec.at(float(momentum.pmax));keys={'pmax':'MomentumMax','cutoff':'RFG-MomentumCutOff','removal':key};kind=0;measure='native_histogram_bin_mass';profiles=('native_public_probability','conditional_momentum','joint_momentum_removal')
    elif name=='genie::EffectiveSF':
        p,keys=effective.resolve(registry,target);spec=effective.Spec(n.HistogramSpec.at(float(p.pmax)),bool(registry['UseElFFTransverseEnhancement']),bool(registry.get('EjectSecondNucleon2p2h',False)));kind=3;measure='native_histogram_bin_mass';profiles=('native_public_probability','conditional_momentum','initial_channel_measure')
    elif name=='genie::SpectralFunc':
        p=();spec=None;kind=2;measure='native_raw_joint_spectral_weight';profiles=('native_public_probability','joint_momentum_removal')
        if (target.a,target.z) not in ((12,6),(56,26)):
            flags['native_missing_target_reset']=True
            measure='native_failed_generation_zero_state'
            profiles=('native_public_probability','native_generated_reset_state')
    elif name=='genie::SpectralFunc1d':
        p,spec,keys=spectral1d.resolve(registry,target);kind=0;measure='native_raw_momentum_weight';profiles=('native_public_probability','explicit_public_shape_projection')
        if target.z not in (6,26):
            flags['native_missing_target_reset']=True
            measure='native_failed_generation_zero_state'
            profiles=('native_public_probability','native_generated_reset_state')
    else:raise NotImplementedError(f'Unported nuclear model {name}/{selection.algorithm.config}')
    return Child(selection,target,p,spec,MappingProxyType(keys),MappingProxyType(flags),table,kind,measure,profiles)


def fermi_momenta(child,radius,table, *, neutron=None):
    """Native delegated (global, local) kF; table values remain caller supplied."""
    if child.selection.algorithm.name=='genie::FGMBodekRitchie' and child.flags['use_parametrization'] and child.target.a>=6:
        kf=n.parameterized_fermi_momentum(child.target,neutron=neutron)
    else:
        if table is None:raise ValueError(f'Missing portable Fermi table {child.fermi_table}')
        kf,_=n.table_fermi_momentum(table,child.target,neutron=neutron)
    local=n.local_fermi_momentum(radius,child.target,neutron=neutron) if child.model_type==1 else kf
    return kf,local


def with_xml(child, values):
    """Rebind selected continuous XML leaves without freezing derived caches.

    Selection, inherited source keys, discrete switches and histogram topology
    stay fixed. Histogram/spline/state construction is performed by the live
    consuming rule. This function is JIT-safe; it confers no derivative-domain
    or numerical qualification and does not turn source-inactive leaves active.
    """
    keys={key for key in child.keys.values() if key is not None and '::' not in key}
    if set(values)-keys:
        raise ValueError('Unknown or source-derived nuclear XML key')
    changed={field:values[key] for field,key in child.keys.items() if key in values}
    name=child.selection.algorithm.name
    p=child.parameters
    if name in ('genie::LocalFGM','genie::FGMBodekRitchie'):
        momentum={field:changed.pop(field) for field in p.momentum._fields if field in changed}
        if 'removal' in changed:
            changed['removal']=jnp.maximum(changed['removal'],0.)
        return replace(child,parameters=p._replace(momentum=p.momentum._replace(**momentum),**changed))
    if name=='genie::EffectiveSF':
        return replace(child,parameters=p._replace(**changed))
    if name=='genie::SpectralFunc1d':
        if 'removal' in changed:
            changed['removal']=jnp.maximum(changed['removal'],0.)
        return replace(child,parameters=p._replace(**changed))
    if name=='genie::SpectralFunc' and not values:
        return child
    raise NotImplementedError('No continuous nuclear XML rebinder for '+name)


def public_probability(child,momentum,removal,radius,*,table=None,assets=None):
    """Delegate native public Prob semantics, retaining each child's measure tag.

    For the three histogram models, native w>=0 is a constant-one interface
    stub; only w<0 requests bin mass. This is not a joint density. This API
    never normalizes raw weights or divides bin masses by widths.
    """
    child.require_profile('native_public_probability');name=child.selection.algorithm.name
    if child.flags.get('native_missing_target_reset',False):
        # Native Prob is zero, whereas GenerateNucleon resets p,w and returns
        # false. Consumers that ignore that return observe a unit state atom.
        p=jnp.asarray(momentum,dtype=jnp.float64)
        if name=='genie::SpectralFunc':
            # Retain the supported joint interface's p,w broadcasting. The
            # one-dimensional model ignores removal on both target routes.
            p,_=jnp.broadcast_arrays(p,jnp.asarray(removal))
        return jnp.zeros_like(p)
    if name=='genie::LocalFGM':
        hist=n.local_histogram(child.parameters.momentum,n.local_fermi_momentum(radius,child.target),child.spec)
        return _histogram_prob(hist,momentum,removal)
    if name=='genie::FGMBodekRitchie':
        kf,_=fermi_momenta(child,radius,table);hist=n.br_histogram(child.parameters.momentum,kf,child.spec)
        return _histogram_prob(hist,momentum,removal)
    if name=='genie::EffectiveSF':return _histogram_prob(effective.histogram(child.parameters,child.spec),momentum,removal)
    if assets is None:raise ValueError('Selected spectral model requires its verified external assets')
    if name=='genie::SpectralFunc':return spectral.probability(assets,momentum,removal)
    if name=='genie::SpectralFunc1d':return spectral1d.probability(assets,child.parameters,momentum,child.spec)
    raise NotImplementedError(name)


def _histogram_prob(histogram,momentum,removal):
    value=jnp.where(jnp.asarray(removal)<0,n.bin_probability(histogram,momentum),1.)
    return jnp.where(jnp.isfinite(momentum)&jnp.isfinite(removal),value,jnp.nan)
