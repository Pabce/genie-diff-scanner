"""Checked Bardin native-y density and ordinary projections; zero physics XML."""
from dataclasses import dataclass
import hashlib
import json
import platform
import sys

import jax
import jaxlib
import jax.numpy as jnp

from .compiled import CompiledModel, Numerics
from .contracts import Current, Interaction, Measure, Prediction, Status
from ..models import bardin_imd as density, bardin_integrals as integrals

ALGORITHM='genie::BardinIMDRadCorPXSec'
POINT='dSigma_dy'
BIN='y_bin'
RANGE='full_support_integral'
CONSTANTS={'electron_mass':.0005109989461,'muon_mass':.1056583745,
           'fermi_constant':1.16639e-5,'alpha':.007297352533285885,
           'final_mass':.1056583745,'epsilon':1e-6}
QUALIFIED=frozenset(['f65b934c70b2a6ab98622602e22a2b47ae6e896bbdd3b951b80960d907d908a1', '83539c5ad95bb188fc38fc611a11f17c88e6cb87e61c3af48ecc45fc6e4030e5', 'e2eaf7ce2c081acfe226e545e138060091fe40faf80dcaba5df5aeaeeea25cae'])


def digest(spec):
    return hashlib.sha256(json.dumps({k:v for k,v in spec.items() if k!='assets'},sort_keys=True,separators=(',',':'),default=dict).encode()).hexdigest()


@dataclass(frozen=True)
class BardinNumerics(Numerics):
    order: int = 64
    fine_order: int = 128
    li2_order: int = 128
    relative_tolerance: float = 2e-8
    absolute_tolerance: float = 1e-40

    def __post_init__(self):
        super().__post_init__()
        if any(type(v) is not int for v in (self.order,self.fine_order,self.li2_order)) or (self.order,self.fine_order,self.li2_order)!=(64,128,128):
            raise ValueError('Use the retained 64/128 integration rules and 128-point converged Li2 rule')
        if self.relative_tolerance>2e-8 or self.absolute_tolerance>1e-40:
            raise ValueError('Use retained or tighter value refinement gates')


@dataclass(frozen=True)
class CompiledBardin(CompiledModel):
    requires_checked_composition=True
    prediction_kernel: object=None
    qualification_kernel: object=None
    inactive_parameters: tuple=()
    parameter_registry: tuple=()

    def raw_prediction(self,parameters,points):
        p,x=self._validate(parameters,points)
        return self.prediction_kernel(p,x)

    def _prediction(self,parameters,points):
        raw=self.prediction_kernel(parameters,points)
        status,error=raw.value_status,raw.errors
        if self.coarse_kernel is not None:
            coarse=self.coarse_kernel(parameters,points)[None,:]
            error=jnp.abs(raw.values-coarse)
            valid=status<=Status.PHYSICAL_ZERO
            budget=self.numerics.relative_tolerance*jnp.maximum(jnp.abs(raw.values),self.numerics.absolute_tolerance)
            status=jnp.where(valid&(~jnp.isfinite(error)|(error>budget)),Status.NONCONVERGED,status)
        eligible=self.qualification_kernel(parameters,points)
        status=jnp.where((status==Status.OK)&~eligible,Status.UNQUALIFIED,status)
        # This is the derivative of a function of ZERO XML coordinates. It
        # certifies neither energy/boundary AD nor the native helper branch.
        gradient=status
        return Prediction(raw.values,status,gradient,error)

    def _selected(self,parameters,points):
        if self.free_parameters or self.parameter_names:
            raise ValueError('Bardin owns no continuous physics XML coordinates')
        return super()._selected(parameters,points)


def compile_bardin(spec,*,interaction,observable,numerics=None,free_parameters=None):
    if spec.get('family_contract')=='heading16-v1':
        return _compile_broad(spec,interaction,observable,numerics,free_parameters)
    if not jax.config.x64_enabled:raise ValueError('Bardin requires JAX x64')
    fields={'schema_version','algorithm','configuration','reference_profile','parameters','selectors','constants','anchors','assets'}
    if set(spec)!=fields or type(spec['schema_version']) is not int or spec['schema_version']!=1:
        raise ValueError('Exact version-one Bardin manifest required')
    if (spec['algorithm'],spec['configuration'])!=(ALGORITHM,'Default'):
        raise NotImplementedError('Only explicit Bardin Default is supported')
    if not isinstance(spec['reference_profile'],str) or not spec['reference_profile'].strip():raise ValueError('Reference profile required')
    if not isinstance(interaction,Interaction):raise TypeError('Typed interaction required')
    if (type(interaction.probe_pdg) is not int or interaction.probe_pdg!=14 or interaction.current!=Current.CC
            or interaction.process!='IMD' or interaction.hit_pdg is not None or interaction.native_channel is not None):
        raise NotImplementedError('Physical nu_mu CC IMD without extra hit/channel selectors only')
    target=interaction.target
    if target.kind!='nucleus' or target.pdg not in (1000010010,1000060120,1000260560):
        raise NotImplementedError('Retained H1, C12 and Fe56 ion density targets only')
    if observable not in (POINT,BIN,RANGE):raise NotImplementedError('Native-y density and ordinary projections only; native IMDXSec total is separate')
    selectors=spec['selectors']
    if (set(selectors)!={'li2_profile','integrator','assume_free_electron'}
            or selectors['li2_profile'] not in ('converged','native_qk31')
            or selectors['integrator']!='ordinary_density_projection' or type(selectors['assume_free_electron']) is not bool):
        raise ValueError('Explicit numerical profile and ordinary-density electron-count policy required')
    profile=selectors['li2_profile'];free=selectors['assume_free_electron']
    if free and target.pdg!=1000060120:raise NotImplementedError('Retained free-electron override uses C12')
    if observable!=POINT and (target.pdg!=1000010010 or free):raise NotImplementedError('Retained ordinary integrals use H1 with target electron count')
    if spec['parameters']!={} or spec['assets']!={}:raise ValueError('Bardin owns no physics XML parameters or external assets')
    if spec['constants']!=CONSTANTS:raise ValueError('Pinned physical constants, final PDG mass and phase-space epsilon required')
    if free_parameters is not None and tuple(free_parameters):raise ValueError('Only an empty XML selection is valid')
    n=BardinNumerics() if numerics is None else numerics
    if not isinstance(n,BardinNumerics):raise TypeError('Typed BardinNumerics required')
    if set(spec['anchors'])!={POINT,BIN,RANGE}:raise ValueError('Complete explicit anchor groups required')
    rows=spec['anchors'][observable];size=4 if observable==POINT else 3 if observable==BIN else 1
    import math
    if not rows or any(len(r)!=size or any(type(v) not in (int,float) or not math.isfinite(v) for v in r) for r in rows):
        raise ValueError('Explicit finite anchor rows required')
    anchors=tuple(tuple(r[1:3]) for r in rows if r[0]==target.pdg and r[3]==int(free)) if observable==POINT else tuple(tuple(r) for r in rows)
    if not anchors:raise NotImplementedError('No retained rows for requested target/electron policy')
    certified=digest(spec) in QUALIFIED and (observable!=POINT or profile=='native_qk31')
    # All captures are immutable scalars/tuples; caller mutations cannot alter
    # either the numerical calculation or the exact certificate after compile.
    opts=dict(constants=density.Constants(**{k:CONSTANTS[k] for k in density.Constants._fields}),
              final_mass=CONSTANTS['final_mass'],epsilon=CONSTANTS['epsilon'],
              li2_order=n.li2_order,li2_profile=profile,electrons=1 if free else target.Z)
    def batch(order):
        def one(p,row):
            if observable==POINT:return density.density(p,row[0],row[1],**opts)
            if observable==BIN:return integrals.integral(p,*row,order=order,**opts)
            return integrals.full_support_total(p,row[0],order=order,**opts)
        return jax.jit(lambda p,x:jax.vmap(lambda row:one(p,row))(x))
    fine=batch(n.fine_order);coarse=None if observable==POINT else batch(n.order)
    def raw(p,x):
        value=fine(p,x)
        valid=jnp.all(jnp.isfinite(x),axis=1)&(x[:,0]>0)
        if observable==BIN:valid=valid&(x[:,1]<=x[:,2])
        status=jnp.where(~valid,Status.INVALID_INPUT,
                         jnp.where(~jnp.isfinite(value),Status.NONCONVERGED,
                         jnp.where(value==0,Status.PHYSICAL_ZERO,jnp.where(value>0,Status.OK,Status.UNQUALIFIED))))
        return Prediction(value[None,:],status[None,:],jnp.full((1,x.shape[0]),Status.UNQUALIFIED),jnp.full((1,x.shape[0]),jnp.nan))
    def qualified(p,x):return (certified&jnp.any(jnp.all(x[:,None,:]==jnp.asarray(anchors)[None,:,:],axis=2),axis=1))[None,:]
    coordinates=('energy_GeV','native_y') if observable==POINT else ('energy_GeV','y_lower','y_upper') if observable==BIN else ('energy_GeV',)
    measure=Measure(('y_native',) if observable==POINT else (),'GeV^-2','per_electron' if free else 'per_nucleus',
                    kind='density' if observable==POINT else 'integral',support_description='Ordinary native-y radiative IMD; no angular density or native adaptive total certificate')
    return CompiledBardin(ALGORITHM,'Default',spec['reference_profile'],interaction,observable,coordinates,measure,(),(),fine,coarse,n,jax.jit(raw),jax.jit(qualified))


LEPTON_SPECTRUM='dSigma_dlepton_energy'
LEPTON_BIN='lepton_energy_bin'
NATIVE_TOTAL='native_total'
NATIVE_CUT='native_cut_total'


@dataclass(frozen=True)
class BroadBardin(CompiledBardin):
    """Separately versioned source-domain profile with runtime value checks."""
    literal_bare_target: bool=False

    def _prediction(self,parameters,points):
        checked=super()._prediction(parameters,points)
        if not self.literal_bare_target:
            return checked
        status=jnp.where(checked.value_status==Status.PHYSICAL_ZERO,
                         Status.NATIVE_PLACEHOLDER,checked.value_status)
        return checked._replace(value_status=status,gradient_status=status)


def _compile_broad(spec,interaction,observable,numerics,free_parameters):
    if not jax.config.x64_enabled:
        raise ValueError('Bardin requires JAX x64')
    fields={'schema_version','family_contract','algorithm','configuration','reference_profile',
            'parameters','selectors','constants','assets'}
    if (set(spec)!=fields or type(spec['schema_version']) is not int or spec['schema_version']!=1 or
            (spec['algorithm'],spec['configuration'])!=(ALGORITHM,'Default')):
        raise ValueError('Explicit heading16-v1 Bardin manifest required')
    if not isinstance(spec['reference_profile'],str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit reference profile required')
    if not isinstance(interaction,Interaction):
        raise TypeError('Typed Interaction required')
    if (type(interaction.probe_pdg) is not int or interaction.probe_pdg!=14 or interaction.current!=Current.CC
            or interaction.process!='IMD' or interaction.hit_pdg is not None or interaction.native_channel is not None):
        raise NotImplementedError('Bardin is physical nu_mu CC IMD without extra hit/channel selectors')
    if spec['parameters'] or spec['assets'] or spec['constants']!=CONSTANTS:
        raise ValueError('Bardin requires the pinned constants and owns no XML leaves or assets')
    selectors=spec['selectors']
    if (set(selectors)!={'li2_profile','XSec-Integrator','assume_free_electron'} or
            selectors['li2_profile'] not in ('converged','native_qk31') or
            selectors['XSec-Integrator']!='genie::IMDXSec/Default' or type(selectors['assume_free_electron']) is not bool):
        raise ValueError('Explicit Bardin Li2, native owner and free-electron policies required')
    if free_parameters is not None and tuple(free_parameters):
        raise ValueError('Bardin owns no continuous physics XML coordinates')
    if observable not in (POINT,BIN,RANGE,LEPTON_SPECTRUM,LEPTON_BIN,NATIVE_TOTAL,NATIVE_CUT):
        raise NotImplementedError('Bardin defines the native-y spectrum, not an outgoing angular measure')
    profile=selectors['li2_profile']
    if observable==NATIVE_TOTAL and profile!='native_qk31':
        raise NotImplementedError('The literal owning numerical profile uses native_qk31')
    n=BardinNumerics() if numerics is None else numerics
    if type(n) is not BardinNumerics:
        raise TypeError('Typed retained Bardin numerical rules required')

    target=interaction.target
    literal=observable==NATIVE_TOTAL
    free=selectors['assume_free_electron'] or target.kind=='electron'
    count=1 if free and not literal else target.Z if target.kind=='nucleus' else 0
    normalization=('per_electron' if target.kind=='electron' or (free and not literal)
                   else 'per_nucleon' if target.kind=='nucleon' else 'per_nucleus')
    constants=density.Constants(**{k:CONSTANTS[k] for k in density.Constants._fields})
    physical=dict(constants=constants,final_mass=CONSTANTS['final_mass'],
                  epsilon=CONSTANTS['epsilon'],electrons=count)
    coordinates,axes,units,kind=(),(),'GeV^-2','total'
    point=observable in (POINT,LEPTON_SPECTRUM)
    if observable==POINT:
        coordinates,axes,kind=('native_y',),('y_native',),'density'
    elif observable==LEPTON_SPECTRUM:
        coordinates,axes,units,kind=('lepton_energy_GeV',),('E_mu',),'GeV^-3','density'
    elif observable==BIN:
        coordinates,kind=('y_lower','y_upper'),'integral'
    elif observable==LEPTON_BIN:
        coordinates,kind=('lepton_energy_lower_GeV','lepton_energy_upper_GeV'),'integral'

    installed_arithmetic=(sys.platform=='darwin' and platform.machine()=='arm64'
                          and platform.mac_ver()[0]=='27.0.1' and jax.default_backend()=='cpu'
                          and (jax.__version__,jaxlib.__version__)==('0.12.0.1','0.12.0.1'))
    ordered=point and profile=='native_qk31' and installed_arithmetic

    def kernel(order,li2_order):
        opts=dict(**physical,li2_order=li2_order,
                  li2_profile='native_qk31_ordered' if ordered else profile)
        def one(p,x):
            e=x[0]
            if observable==POINT:
                return density.density(p,e,x[1],**opts)
            if observable==LEPTON_SPECTRUM:
                v=integrals.energy_density(p,e,x[1],**opts)
                return jnp.where(jnp.isfinite(x[1])&(x[1]>=CONSTANTS['final_mass']),v,jnp.nan)
            if observable==BIN:
                return integrals.integral(p,e,x[1],x[2],order=order,**opts)
            if observable==LEPTON_BIN:
                v=integrals.energy_bin(p,e,x[1],x[2],order=order,**opts)
                return jnp.where(x[1]>=CONSTANTS['final_mass'],v,jnp.nan)
            if observable in (NATIVE_TOTAL,NATIVE_CUT):
                return integrals.native_cut_total(p,e,order=order,**opts)
            return integrals.full_support_total(p,e,order=order,**opts)
        if ordered:
            return jax.jit(lambda p,x:jax.lax.map(lambda row:one(p,row),x))
        return jax.jit(lambda p,x:jax.vmap(lambda row:one(p,row))(x))

    fine=kernel(n.fine_order,n.li2_order)
    coarse=(None if point and profile=='native_qk31' else
            kernel(n.order,n.li2_order//2 if point else n.li2_order))

    @jax.jit
    def raw(p,x):
        value=fine(p,x)[None,:]
        e=x[:,0]
        valid=jnp.all(jnp.isfinite(x),axis=1)&(e>0)
        if observable in (BIN,LEPTON_BIN):
            valid &= x[:,1]<=x[:,2]
        if observable in (LEPTON_SPECTRUM,LEPTON_BIN):
            valid &= x[:,1]>=CONSTANTS['final_mass']
        if observable in (NATIVE_TOTAL,NATIVE_CUT):
            lower,upper=density.leptonic.native_leptonic_y_bounds(
                e,CONSTANTS['final_mass'],electron_mass=constants.electron_mass,epsilon=CONSTANTS['epsilon'])
            threshold=(constants.muon_mass**2-constants.electron_mass**2)/(2*constants.electron_mass)
            valid &= (e<=threshold)|(upper>=lower)
        status=jnp.where(~valid[None,:],Status.INVALID_INPUT,
                         jnp.where(~jnp.isfinite(value),Status.NONCONVERGED,
                                   jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
        return Prediction(value,status,jnp.full_like(status,Status.UNQUALIFIED),jnp.full_like(value,jnp.nan))

    @jax.jit
    def eligible(p,x):
        if profile!='native_qk31' or not point or ordered:
            return jnp.ones((1,x.shape[0]),dtype=bool)
        e=x[:,0]
        y=x[:,1] if observable==POINT else 1-x[:,1]/e
        envelope=jax.vmap(lambda ei,yi:density.native_mesh_density_envelope(ei,yi,**physical))(e,y)
        if observable==LEPTON_SPECTRUM:
            envelope/=e
        values=fine(p,x)
        return (envelope<=n.relative_tolerance*jnp.maximum(jnp.abs(values),n.absolute_tolerance))[None,:]

    return BroadBardin(ALGORITHM,'Default',spec['reference_profile'],interaction,observable,
                       ('energy_GeV',)+coordinates,Measure(axes,units,normalization,kind=kind),
                       (),(),fine,coarse,n,raw,eligible,literal_bare_target=literal and target.kind=='electron')
