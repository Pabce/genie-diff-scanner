"""Checked shared-mass Bertuzzo density and ordinary-density projections."""
from dataclasses import dataclass
import hashlib
import json
import math

import jax
import jax.numpy as jnp

from .compiled import CompiledModel, Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction, Status
from ..models import dark_neutrino as density, dark_neutrino_integrals as integrals

ALGORITHM = 'genie::BertuzzoDNuCOHPXSec'
POINT = 'dSigma_dEout'
BIN = 'Q2_bin'
RANGE = 'native_range_integral'
SCALARS = ('Dark-KineticMixing', 'Dark-Alpha', 'Dark-NeutrinoMass', 'Dark-MediatorMass')
MIXINGS = tuple(f'Dark-Mixings2-{i}' for i in range(4))
KEYS = SCALARS+MIXINGS
TARGET_MASSES = {'1000060120':11.1748631, '1000180400':37.2155259, '1000822080':193.6871218}
CONSTANTS = {'target_masses':TARGET_MASSES, 'alpha_em':.007297352533285885, 'fm_unit':5.067730717679395}
QUALIFIED = frozenset(['9531f19f1a4e4dcc21e7246d0ccb6685e4fec616cbd110f1fd854ae46ca8d8b2', 'ed278eea4af906acf7eb7c080f31ab1406a780f724d0b60c7fb7d8d30fe0221a'])


def digest(spec):
    data={k:v for k,v in spec.items() if k!='assets'}
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':'), default=dict).encode()).hexdigest()


def unpack(parameters):
    return {**{k:parameters[k] for k in SCALARS}, 'Dark-Mixings2':jnp.asarray([parameters[k] for k in MIXINGS])}


@dataclass(frozen=True)
class DarkNeutrinoNumerics(Numerics):
    order: int = 16
    relative_tolerance: float = 2e-7
    absolute_tolerance: float = 1e-40
    fine_order: int = 32
    panels: int = 4
    derivative_tolerance: float = 2e-6

    def __post_init__(self):
        super().__post_init__()
        if any(type(v) is not int for v in (self.order,self.fine_order,self.panels)) or (self.order,self.fine_order,self.panels)!=(16,32,4):
            raise ValueError('Only the retained 16/32 orders and four live panels are supported')
        if (not math.isfinite(self.derivative_tolerance) or not 0<self.derivative_tolerance<=2e-6
                or self.relative_tolerance>2e-7 or self.absolute_tolerance>1e-40):
            raise ValueError('Use retained or tighter refinement gates')


@dataclass(frozen=True)
class CompiledDarkNeutrino(CompiledModel):
    requires_checked_composition = True
    prediction_kernel: object = None
    coarse_prediction_kernel: object = None
    qualification_kernel: object = None
    inactive_parameters: tuple = ()
    parameter_registry: tuple = ()

    def raw_prediction(self, parameters, points):
        p,x=self._validate(parameters,points)
        return self.prediction_kernel(p,x)

    def _prediction(self, parameters, points):
        result=self.prediction_kernel(parameters,points)
        status,error=result.value_status,result.errors
        eligible=self.qualification_kernel(parameters,points)
        if self.coarse_prediction_kernel is not None:
            other=self.coarse_prediction_kernel(parameters,points)
            valid=(status<=Status.PHYSICAL_ZERO)&(other.value_status<=Status.PHYSICAL_ZERO)
            error=jnp.where(valid,jnp.abs(result.values-other.values),jnp.nan)
            budget=self.numerics.relative_tolerance*jnp.maximum(jnp.abs(result.values),self.numerics.absolute_tolerance)
            status=jnp.where((status<=Status.PHYSICAL_ZERO)&~valid,other.value_status,status)
            status=jnp.where(valid&(~jnp.isfinite(error)|(error>budget)),Status.NONCONVERGED,status)
        status=jnp.where((status==Status.OK)&~eligible,Status.UNQUALIFIED,status)
        gradient=jnp.where((status<=Status.PHYSICAL_ZERO)&eligible,status,result.gradient_status)
        gradient=jnp.where(status>Status.PHYSICAL_ZERO,status,gradient)
        return Prediction(result.values,status,gradient,error)

    def _selected(self, parameters, points):
        if len(set(self.free_parameters))!=len(self.free_parameters) or not set(self.free_parameters)<=set(KEYS)-set(self.inactive_parameters):
            raise ValueError('Select unique structurally active XML coordinates')
        return super()._selected(parameters,points)

    def _operators(self, parameters, points):
        fine,vector,coarse=self._selected(parameters,points)
        scale=jnp.maximum(jnp.abs(vector),1e-12)
        budget=None if coarse is None else self.numerics.derivative_tolerance*jnp.maximum(jnp.abs(fine(vector)),self.numerics.absolute_tolerance)
        return fine,vector,coarse,scale,budget

    def _refined(self, result, other=None, budget=None):
        if other is not None and not bool(jnp.all(jnp.isfinite(other)&(jnp.abs(result-other)<=budget))):
            raise ValueError('Parameter/value-scaled derivative refinement did not converge')
        return self._checked_derivative(result,None)

    def jacobian(self, parameters, points):
        fine,v,coarse,scale,budget=self._operators(parameters,points)
        return self._refined(jax.jacfwd(fine)(v),jax.jacfwd(coarse)(v) if coarse else None,budget[:,None]/scale if coarse else None)

    def jvp(self, parameters, points, direction):
        fine,v,coarse,scale,budget=self._operators(parameters,points)
        d=jnp.asarray(direction,dtype=jnp.float64)
        if d.shape!=v.shape or not bool(jnp.all(jnp.isfinite(d))):raise ValueError('JVP direction must match selected XML coordinates')
        value,tangent=jax.jvp(fine,(v,),(d,))
        other=jax.jvp(coarse,(v,),(d,))[1] if coarse else None
        return value,self._refined(tangent,other,budget*jnp.sum(jnp.abs(d)/scale) if coarse else None)

    def vjp(self, parameters, points, cotangent):
        fine,v,coarse,scale,budget=self._operators(parameters,points)
        value=fine(v);c=jnp.asarray(cotangent,dtype=jnp.float64)
        if c.shape!=value.shape or not bool(jnp.all(jnp.isfinite(c))):raise ValueError('VJP cotangent must match prediction rows')
        result=c@jax.jacfwd(fine)(v);other=c@jax.jacfwd(coarse)(v) if coarse else None
        return value,self._refined(result,other,jnp.dot(jnp.abs(c),budget)/scale if coarse else None)


def compile_dark_neutrino(spec, *, interaction, observable, numerics=None, free_parameters=None):
    if observable == 'native_default_total':
        from .dark_neutrino_native import compile_native_dark_neutrino
        return compile_native_dark_neutrino(spec, interaction=interaction, numerics=numerics,
                                            free_parameters=free_parameters)
    if not jax.config.x64_enabled:raise ValueError('Dark-neutrino interface requires JAX x64')
    fields={'schema_version','algorithm','configuration','reference_profile','parameters','selectors','constants','anchors','assets'}
    if set(spec)!=fields or type(spec['schema_version']) is not int or spec['schema_version']!=1:
        raise ValueError('Exact version-one dark-neutrino manifest required')
    if not isinstance(interaction,Interaction):raise TypeError('Typed Interaction required')
    if (spec['algorithm'],spec['configuration'])!=(ALGORITHM,'Default'):
        raise NotImplementedError('Only explicitly resolved Bertuzzo Default profile is supported')
    if not isinstance(spec['reference_profile'],str) or not spec['reference_profile'].strip():raise ValueError('Explicit reference profile required')
    if (interaction.current!=Current.EXOTIC or interaction.process!='DarkNeutrinoCoherent'
            or interaction.hit_pdg is not None or interaction.native_channel is not None):
        raise ValueError('Coherent dark-neutrino interaction without hit/channel selectors required')
    if type(interaction.probe_pdg) is not int or interaction.probe_pdg not in (-16,-14,-12,12,14,16):
        raise NotImplementedError('Six signed neutrino flavors only')
    if interaction.target.kind!='nucleus' or str(interaction.target.pdg) not in TARGET_MASSES:
        raise NotImplementedError('Only retained C12, Ar40 and Pb208 ion targets are supported')
    if observable not in (POINT,BIN,RANGE):raise NotImplementedError('Ordinary density/projections only; literal native Default total is separate')
    if observable!=POINT and (interaction.target.pdg==1000822080 or abs(interaction.probe_pdg)!=14):
        raise NotImplementedError('Retained ordinary integrals use C12/Ar40 and signed muon-neutrino probes')
    selectors=spec['selectors']
    if spec['assets']!={}:raise ValueError('This shared-mass profile requires an explicitly empty asset mapping')
    if (set(selectors)!={'force_unitarity','mixing_elements','mass_consumers','integrator'}
            or type(selectors['force_unitarity']) is not bool or type(selectors['mixing_elements']) is not int
            or selectors['mixing_elements']!=4 or selectors['mass_consumers']!='shared_model_PDG_integrator'
            or selectors['integrator']!='ordinary_checked_density'):
        raise ValueError('Explicit four-element mixing and shared consumers required')
    if spec['constants']!=CONSTANTS:raise ValueError('Pinned target masses and electromagnetic constants required')
    nominal=dict(spec['parameters'])
    if set(nominal)!=set(KEYS) or any(type(v) not in (int,float) or not math.isfinite(v) for v in nominal.values()):
        raise ValueError('All eight scalar XML coordinates required, including four mixing elements')
    force=selectors['force_unitarity'];flavor=(abs(interaction.probe_pdg)-12)//2
    inactive=(MIXINGS[3],) if force else tuple(MIXINGS[i] for i in range(3) if i!=flavor)
    active=tuple(k for k in KEYS if k not in inactive)
    selected=active if free_parameters is None else tuple(free_parameters)
    if len(set(selected))!=len(selected) or not set(selected)<=set(active):raise ValueError('Select unique structurally active XML coordinates')
    n=DarkNeutrinoNumerics() if numerics is None else numerics
    if not isinstance(n,DarkNeutrinoNumerics):raise TypeError('Typed DarkNeutrinoNumerics required')
    if set(spec['anchors'])!={POINT,BIN,RANGE}:raise ValueError('Complete explicit anchor groups required')
    size=2 if observable==POINT else 3 if observable==BIN else 1
    rows=spec['anchors'][observable]
    if not rows or any(len(row)!=size+2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in row) for row in rows):
        raise ValueError('Explicit finite target/probe/coordinate anchor rows required')
    anchors=tuple(tuple(row[2:]) for row in rows if tuple(row[:2])==(interaction.target.pdg,interaction.probe_pdg))
    if not anchors:raise NotImplementedError('No retained anchors for this interaction')
    certified=digest(spec) in QUALIFIED
    opts=dict(target=interaction.target,target_mass=TARGET_MASSES[str(interaction.target.pdg)],probe_pdg=interaction.probe_pdg,
              force_unitarity=force,alpha_em=CONSTANTS['alpha_em'],fm_unit=CONSTANTS['fm_unit'])
    def batch(order):
        def one(p,row):
            pars=unpack(p)
            if observable==POINT:return density.prediction(pars,row[0],row[1],pdg_dark_mass=pars['Dark-NeutrinoMass'],**opts)
            return integrals.prediction(pars,row[0],q2_bounds=row[1:] if observable==BIN else None,order=order,panels=n.panels,**opts)
        return jax.jit(lambda p,x:jax.vmap(lambda row:one(p,row),out_axes=1)(x))
    fine=batch(n.fine_order);coarse=None if observable==POINT else batch(n.order)
    def qualified(p,x):
        nominal_vector=jnp.all(jnp.asarray([p[k]==nominal[k] for k in active]))
        return (certified&nominal_vector&jnp.any(jnp.all(x[:,None,:]==jnp.asarray(anchors)[None,:,:],axis=2),axis=1))[None,:]
    registry=tuple(Parameter('CommonDark/Mixing' if k not in ('Dark-NeutrinoMass','Dark-MediatorMass') else 'CommonDark/Masses',
        'resolved XML',k,activity='inactive' if k in inactive else 'active',
        dependencies=('model mass','PDG mass','integrator mass') if k=='Dark-NeutrinoMass' else ()) for k in KEYS)
    coordinates=('energy_GeV','outgoing_dark_energy_GeV') if observable==POINT else ('energy_GeV','Q2_lower_GeV2','Q2_upper_GeV2') if observable==BIN else ('energy_GeV',)
    measure=Measure(('E_dark',) if observable==POINT else (),'GeV^-3' if observable==POINT else 'GeV^-2','per_nucleus',
                    kind='density' if observable==POINT else 'integral',support_description='Ordinary checked density with shared masses; native literal total is separate')
    return CompiledDarkNeutrino(ALGORITHM,'Default',spec['reference_profile'],interaction,observable,coordinates,measure,KEYS,selected,
        jax.jit(lambda p,x:fine(p,x).values[0]),jax.jit(lambda p,x:coarse(p,x).values[0]) if coarse else None,n,
        fine,coarse,jax.jit(qualified),inactive,registry)
