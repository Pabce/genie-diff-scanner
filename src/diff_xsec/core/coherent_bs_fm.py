"""Checked finite-mass Berger–Sehgal coherent pion density and projections."""
from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp

from .coherent_ar import target_mass
from .coherent_current import is_native_weak_mix
from .coherent_bs import CompiledCoherentBS, CoherentBSNumerics, CONSTANTS, LEPTON_MASSES, _load_asset
from .contracts import Current, Interaction, Measure, Parameter, Prediction, Status
from ..models import coherent_bs_fm as point, coherent_bs_fm_integrals as integrals

ALGORITHM='genie::BergerSehgalFMCOHPiPXSec2015'
INTEGRATOR='genie::COHXSec/Default'
POINT='d3Sigma_dQ2dydt'
NATIVE_POINT='native_d3Sigma_dQ2dydt'
BIN='q2yt_bin'
TOTAL='full_support_total'
OWNER='support_split_total'


@dataclass(frozen=True)
class CoherentBSFMNumerics(CoherentBSNumerics):
    order: int=12
    fine_order: int=16


@dataclass(frozen=True)
class CompiledCoherentBSFM(CompiledCoherentBS):
    parameter_registry: tuple=()

    def _operators(self, parameters, points):
        selected=self.free_parameters
        if len(set(selected))!=len(selected) or not set(selected)<=set(self.parameter_names):
            raise ValueError('Select unique owning finite-mass Berger–Sehgal coordinates')
        return super()._operators(parameters,points)

    def vjp(self, parameters, points, cotangent):
        fine,coarse,vector,scale,budget=self._operators(parameters,points)
        value=fine(vector)
        weights=jnp.asarray(cotangent,dtype=jnp.float64)
        if weights.shape!=value.shape or not bool(jnp.all(jnp.isfinite(weights))):
            raise ValueError('VJP cotangent must match finite prediction points')
        product=weights@jax.jacfwd(fine)(vector)
        other=weights@jax.jacfwd(coarse)(vector) if coarse else None
        return value,self._check_operator(product,other,jnp.dot(jnp.abs(weights),budget)/scale)


def compile_coherent_bs_fm(spec, *, interaction, observable, numerics=None, free_parameters=None):
    if not jax.config.x64_enabled:
        raise ValueError('Finite-mass Berger–Sehgal requires JAX x64')
    expected={'schema_version','family_contract','algorithm','configuration','reference_profile',
              'parameters','selectors','assets','target_catalogue'}
    if (set(spec)!=expected or type(spec['schema_version']) is not int or spec['schema_version']!=1
            or spec['family_contract']!='heading14-bs-fm-v1' or
            (spec['algorithm'],spec['configuration'])!=(ALGORITHM,'Default')):
        raise ValueError('Explicit heading14-bs-fm-v1 manifest required')
    if not isinstance(spec['reference_profile'],str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit FM reference profile required')
    if set(spec['selectors'])!={'COH-UseRSPionXSec','XSec-Integrator'}:
        raise ValueError('Explicit pion response and owner selectors required')
    use_rs=spec['selectors']['COH-UseRSPionXSec']
    if type(use_rs) is not bool or spec['selectors']['XSec-Integrator']!=INTEGRATOR:
        raise ValueError('Exact finite-mass Berger–Sehgal selector identities required')
    if not isinstance(interaction,Interaction):
        raise TypeError('Typed coherent interaction required')
    mixed=is_native_weak_mix(interaction)
    current=Current.NC if mixed else interaction.current
    probe,target=interaction.probe_pdg,interaction.target
    if (current not in (Current.CC,Current.NC) or type(probe) is not int or abs(probe) not in LEPTON_MASSES
            or target.kind!='nucleus' or target.A<2 or interaction.process!='COH'
            or interaction.hit_pdg is not None or (interaction.native_channel is not None and not mixed)):
        raise NotImplementedError('A native nuclear ion and signed weak coherent current are required')
    if observable not in (POINT,NATIVE_POINT,BIN,TOTAL,OWNER):
        raise NotImplementedError('Unknown finite-mass Berger–Sehgal observable')
    integrated=observable in (BIN,TOTAL,OWNER)
    physical=observable in (POINT,BIN,TOTAL)
    keys=integrals.PARAMETER_KEYS if observable==OWNER else point.PARAMETER_KEYS
    defaults=spec['parameters']
    if set(defaults)!=set(integrals.PARAMETER_KEYS) or any(type(v) not in (int,float) or not math.isfinite(v) for v in defaults.values()):
        raise ValueError('Explicit five finite model/owner defaults required')
    owner_defaults={key:defaults[key] for key in integrals.PARAMETER_KEYS[-2:]}
    inactive=('CabibboAngle',) if current==Current.NC else ()
    active=tuple(k for k in keys if k not in inactive)
    selected=active if free_parameters is None else tuple(free_parameters)
    if len(set(selected))!=len(selected) or not set(selected)<=set(active):
        raise ValueError('Select unique active finite-mass Berger–Sehgal coordinates')
    n=CoherentBSFMNumerics() if numerics is None else numerics
    if type(n) is not CoherentBSFMNumerics:
        raise TypeError('Explicit CoherentBSFMNumerics required')
    fit,table=_load_asset(spec['assets'])
    mass=target_mass(spec['target_catalogue'],target)
    pion=CONSTANTS.pion_mass if current==Current.CC else CONSTANTS.neutral_pion_mass
    options=dict(mass_number=target.A,target_mass=mass,lepton_mass=LEPTON_MASSES[abs(probe)] if current==Current.CC else 0.,
                 current=current.value,use_rs_pion_xsec=use_rs,fit=fit,nucleus_table=None if use_rs else table,constants=CONSTANTS)

    def batch(order):
        @jax.jit
        def evaluate(p,points):
            def at_row(row):
                if integrated:
                    params=dict(p)
                    if physical:
                        params.update(owner_defaults)
                    return integrals.integral(params,row[0],physical=physical,
                              bounds=row[1:] if observable==BIN else None,allow_literal_continuation=True,
                              signed_native_compatibility=True,t_order=order,y_order=order,q_order=order,**options)
                r=point.density(p,*row,signed_native_compatibility=True,
                                literal_angular=observable==NATIVE_POINT,physical_angular=physical,**options)
                if not physical:
                    return r
                excluded=(row[0]*row[2]-row[3]/(2*mass))<pion
                zero=excluded&(r.value_status!=Status.INVALID_INPUT)
                return r._replace(value=jnp.where(zero,0.,r.value),
                                  value_status=jnp.where(zero,Status.PHYSICAL_ZERO,r.value_status),
                                  gradient_status=jnp.where(zero,Status.PHYSICAL_ZERO,r.gradient_status))
            rows=jax.lax.map(at_row,points)
            return Prediction(*(field[None,:] for field in rows))
        return evaluate

    def owner_value(order):
        q_cap,t_cap=integrals.PARAMETER_KEYS[-2:]

        def rule(parameters, row, **faces):
            return integrals.integral(parameters,row[0],allow_literal_continuation=True,
                     signed_native_compatibility=True,t_order=order,y_order=order,q_order=order,
                     **options,**faces).value

        @jax.custom_jvp
        def scalar(parameters,row):
            return rule(parameters,row)

        def derivative(primals,tangents):
            parameters,row=primals
            directions,row_direction=tangents
            symbolic_zero=jax.custom_derivatives.SymbolicZero
            smooth={key:parameters[key] for key in point.PARAMETER_KEYS}
            seed={key:jnp.zeros_like(value) if isinstance(directions[key],symbolic_zero) else directions[key]
                  for key,value in smooth.items()}
            value,tangent=jax.jvp(lambda p:rule({**parameters,**p},row),(smooth,),(seed,))
            if not isinstance(directions[q_cap],symbolic_zero):
                tangent+=directions[q_cap]*rule(parameters,row,fixed_q=True)
            if not isinstance(directions[t_cap],symbolic_zero):
                tangent+=directions[t_cap]*rule(parameters,row,fixed_t=True)
            if not isinstance(row_direction,symbolic_zero):
                tangent+=jax.jvp(lambda x:rule(parameters,x),(row,),(row_direction,))[1]
            return value,tangent

        scalar.defjvp(derivative,symbolic_zeros=True)
        return jax.jit(lambda p,x:jax.lax.map(lambda row:scalar(p,row),x))

    fine=batch(n.fine_order)
    coarse=batch(n.order) if integrated else None
    fine_value=lambda p,x:fine(p,x).total
    coarse_value=None if coarse is None else lambda p,x:coarse(p,x).total
    if observable==OWNER:
        fine_value,coarse_value=owner_value(n.fine_order),owner_value(n.order)
    coordinates=('energy_GeV',)
    if observable==BIN:
        coordinates+=('Q2_lower_GeV2','Q2_upper_GeV2','y_lower','y_upper','t_lower_GeV2','t_upper_GeV2')
    elif not integrated:
        coordinates+=('Q2_GeV2','y','abs_t_GeV2')
    axes=() if integrated else ('Q2','y','abs_t')
    registry=tuple(Parameter(ALGORITHM+'/Default','resolved XML',key,activity='inactive' if key in inactive else 'active')
                   for key in point.PARAMETER_KEYS)
    if observable==OWNER:
        registry+=tuple(Parameter(INTEGRATOR,'resolved XML',key,activity='active',units='GeV^2')
                        for key in integrals.PARAMETER_KEYS[-2:])
        registry+=(Parameter(INTEGRATOR,'resolved XML','COH-Q2-min',activity='inactive',units='GeV^2'),)
    kind='integral' if observable==BIN else 'total' if integrated else 'density'
    return CompiledCoherentBSFM(ALGORITHM,'Default',spec['reference_profile'],interaction,observable,coordinates,
                  Measure(axes,'GeV^-2' if integrated else 'GeV^-6','per_nucleus',kind=kind),
                  keys,selected,fine_value,coarse_value,
                  n,fine,coarse,inactive,None,registry)
