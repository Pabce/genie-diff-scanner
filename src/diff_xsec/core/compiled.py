"""Standalone family adapters with explicit measures and selected AD operators.

This layer checks structure outside JIT and compiles only pure numerical
functions. A successful evaluation does not extend a family's qualification
domain. Native-reference receipt metadata stays separate from numeric validity.
"""
from dataclasses import dataclass
from typing import Callable
import math

import jax
import jax.numpy as jnp

from .contracts import Interaction, Measure, Prediction, Status, Current


@dataclass(frozen=True)
class Numerics:
    order: int = 64
    relative_tolerance: float = 1e-7
    absolute_tolerance: float = 1e-30

    def __post_init__(self):
        if isinstance(self.order,bool) or not isinstance(self.order,int) or self.order<2:
            raise ValueError('Quadrature order must be an integer of at least two')
        if not all(math.isfinite(v) and v>0 for v in
                   (self.relative_tolerance,self.absolute_tolerance)):
            raise ValueError('Refinement tolerances must be finite and positive')


@dataclass(frozen=True)
class CompiledModel:
    algorithm: str
    configuration: str
    reference_profile: str
    interaction: Interaction
    observable: str
    point_coordinates: tuple[str,...]
    measure: Measure
    parameter_names: tuple[str,...]
    free_parameters: tuple[str,...]
    kernel: Callable
    coarse_kernel: Callable | None = None
    numerics: Numerics = Numerics()

    def _validate(self,parameters,points):
        if set(parameters)!=set(self.parameter_names):
            raise ValueError('Parameters must exactly match resolved active XML dependencies')
        for value in parameters.values():
            if jnp.ndim(value)!=0 or not math.isfinite(float(value)):
                raise ValueError('This adapter requires finite scalar XML coordinates')
        points=jnp.asarray(points,dtype=jnp.float64)
        if points.ndim!=2 or points.shape[0]==0 or points.shape[1]!=len(self.point_coordinates):
            raise ValueError(f'Points require nonempty shape (N,{len(self.point_coordinates)}): {self.point_coordinates}')
        return {k:jnp.asarray(parameters[k],dtype=jnp.float64) for k in self.parameter_names},points

    def _prediction(self,parameters,points):
        value=self.kernel(parameters,points)
        status=jnp.where(jnp.isfinite(value),jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK),Status.INVALID_INPUT)
        error=jnp.zeros_like(value)
        if self.coarse_kernel is not None:
            coarse=self.coarse_kernel(parameters,points)
            error=jnp.abs(value-coarse)
            converged=jnp.isfinite(error)&(error<=self.numerics.absolute_tolerance+self.numerics.relative_tolerance*jnp.abs(value))
            status=jnp.where(jnp.isfinite(value)&~converged,Status.NONCONVERGED,status)
        return Prediction(value[None,:],status[None,:],status[None,:],error[None,:])

    def evaluate(self,parameters,points):
        """Values and fixed-rule refinement diagnostics, not rigorous error bounds."""
        p,x=self._validate(parameters,points)
        return self._prediction(p,x)

    def _selected(self,parameters,points):
        p,x=self._validate(parameters,points)
        result=self._prediction(p,x)
        if not bool(jnp.all((result.gradient_status==Status.OK)|(result.gradient_status==Status.PHYSICAL_ZERO))):
            raise ValueError('Derivative unavailable for invalid or nonconverged prediction')
        vector=jnp.asarray([p[k] for k in self.free_parameters],dtype=jnp.float64)
        def function(kernel):
            def selected(v):
                resolved=dict(p);resolved.update(zip(self.free_parameters,v))
                return kernel(resolved,x)
            return selected
        return function(self.kernel),vector,(function(self.coarse_kernel) if self.coarse_kernel else None)

    def _checked_derivative(self,result,coarse):
        if not bool(jnp.all(jnp.isfinite(result))):
            raise ValueError('Nonfinite derivative in requested domain')
        if coarse is not None:
            allowed=self.numerics.absolute_tolerance+self.numerics.relative_tolerance*jnp.abs(result)
            if not bool(jnp.all(jnp.isfinite(coarse)&(jnp.abs(result-coarse)<=allowed))):
                raise ValueError('Derivative quadrature refinement did not converge')
        return result

    def jacobian(self,parameters,points):
        fn,v,coarse=self._selected(parameters,points)
        return self._checked_derivative(jax.jacfwd(fn)(v),jax.jacfwd(coarse)(v) if coarse else None)

    def jvp(self,parameters,points,direction):
        fn,v,coarse=self._selected(parameters,points)
        direction=jnp.asarray(direction,dtype=jnp.float64)
        if direction.shape!=v.shape or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        value,tangent=jax.jvp(fn,(v,),(direction,))
        other=jax.jvp(coarse,(v,),(direction,))[1] if coarse else None
        return value,self._checked_derivative(tangent,other)

    def vjp(self,parameters,points,cotangent):
        fn,v,coarse=self._selected(parameters,points)
        value,pull=jax.vjp(fn,v)
        cotangent=jnp.asarray(cotangent,dtype=jnp.float64)
        if cotangent.shape!=value.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        other=jax.vjp(coarse,v)[1](cotangent)[0] if coarse else None
        return value,self._checked_derivative(pull(cotangent)[0],other)


def _common(spec,interaction,free_parameters,keys):
    if not jax.config.x64_enabled:raise ValueError('Compiled family profiles require JAX x64')
    if not isinstance(interaction,Interaction):raise TypeError('Typed Interaction required')
    if spec['configuration']!='Default':raise NotImplementedError('Unimplemented named configuration')
    if not spec['reference_profile']:raise ValueError('Explicit reference profile required')
    if set(spec['parameters'])!=set(keys):raise ValueError('Manifest active XML parameter closure mismatch')
    if spec.get('selectors',{}):raise NotImplementedError('Unimplemented selector/dependency')
    if spec['assets']:raise NotImplementedError('This adapter has no external asset contract')
    selected=keys if free_parameters is None else tuple(free_parameters)
    if len(set(selected))!=len(selected) or not set(selected)<=set(keys):
        raise ValueError('Select unique supported active XML coordinates')
    return selected


def compile_model(spec, *, interaction, observable, numerics=None, free_parameters=None):
    """Compile an explicit family profile; unsupported families fail closed.

    Initial generic adapters cover H3 total-only, free SV IBD and NuElectron.
    Existing free Rosenbluth remains available through compile_free_elastic.
    All constants are explicit manifest inputs; none is mislabeled XML physics.
    """
    if spec['algorithm'] == 'genie::AlvarezRusoCOHPiPXSec':
        from .coherent_ar import compile_coherent_ar
        return compile_coherent_ar(spec, interaction=interaction, observable=observable,
                                   numerics=numerics, free_parameters=free_parameters)
    if spec['algorithm'] == 'genie::BergerSehgalFMCOHPiPXSec2015':
        from .coherent_bs_fm import compile_coherent_bs_fm
        return compile_coherent_bs_fm(spec, interaction=interaction, observable=observable,
                                      numerics=numerics, free_parameters=free_parameters)
    if spec['algorithm'] in ('genie::GLRESPXSec', 'genie::HENuElPXSec'):
        from .high_energy_lepton import compile_high_energy_lepton
        return compile_high_energy_lepton(spec, interaction=interaction, observable=observable,
                                          numerics=numerics, free_parameters=free_parameters)
    if (spec['algorithm'] == 'genie::H3AMNuGammaPXSec'
            and spec.get('family_contract') == 'heading18-v1'):
        from .anomaly_gamma import compile_anomaly_gamma
        return compile_anomaly_gamma(spec, interaction=interaction, observable=observable,
                                     numerics=numerics, free_parameters=free_parameters)
    if spec['algorithm'] == 'genie::LwlynSmithQELCCPXSec':
        from .free_ccqe import compile_free_ccqe
        return compile_free_ccqe(spec, interaction=interaction, observable=observable,
                                 numerics=numerics, free_parameters=free_parameters)
    if spec['algorithm'] in ('genie::QPMDISPXSec', 'genie::AivazisCharmPXSecLO'):
        if observable in ('dis_xy_bin', 'dis_fresh_density_total'):
            from .dis_integrals import compile_dis_integral
            return compile_dis_integral(spec, interaction=interaction, observable=observable,
                                        numerics=numerics, free_parameters=free_parameters)
        from .dis import compile_dis
        return compile_dis(spec, interaction=interaction, observable=observable,
                           numerics=numerics, free_parameters=free_parameters)
    if spec['algorithm'] == 'genie::BergerSehgalCOHPiPXSec2015':
        from .coherent_bs import compile_coherent_bs
        return compile_coherent_bs(spec, interaction=interaction, observable=observable,
                                   numerics=numerics, free_parameters=free_parameters)
    if spec['algorithm'] == 'genie::ReinSehgalCOHPiPXSec':
        from .coherent_rs import compile_coherent_rs
        return compile_coherent_rs(spec, interaction=interaction, observable=observable,
                                   numerics=numerics, free_parameters=free_parameters)
    if spec['algorithm'] == 'genie::ReinDFRPXSec':
        from .diffractive import compile_diffractive
        return compile_diffractive(spec, interaction=interaction, observable=observable,
                                  numerics=numerics, free_parameters=free_parameters)
    if spec['algorithm'] == 'genie::HEDISPXSec':
        from .hedis import compile_hedis
        return compile_hedis(spec, interaction=interaction, observable=observable,
                             numerics=numerics, free_parameters=free_parameters)
    if spec['algorithm'] == 'genie::AlamSimoAtharVacasSKPXSec2014':
        from .strange_kaon import compile_strange_kaon
        return compile_strange_kaon(spec, interaction=interaction, observable=observable,
                                   numerics=numerics, free_parameters=free_parameters)
    if spec['algorithm'] == 'genie::PattonCEvNSPXSec':
        from .cevns import compile_cevns
        return compile_cevns(spec, interaction=interaction, observable=observable,
                             numerics=numerics, free_parameters=free_parameters)
    if spec['algorithm'] in ('genie::ReinSehgalRESPXSec', 'genie::BergerSehgalRESPXSec2014'):
        from .weak_res import compile_weak_res
        return compile_weak_res(spec, interaction=interaction, observable=observable,
                                numerics=numerics, free_parameters=free_parameters)
    if spec['algorithm'] in ('genie::PhotonRESPXSec', 'genie::PhotonCOHPXSec'):
        from .photon import compile_photon
        return compile_photon(spec, interaction=interaction, observable=observable,
                              numerics=numerics, free_parameters=free_parameters)
    if spec['algorithm'] == 'genie::DMElectronPXSec':
        from .dark_electron import compile_dark_electron
        return compile_dark_electron(spec, interaction=interaction, observable=observable,
                                     numerics=numerics, free_parameters=free_parameters)
    if spec['algorithm'] == 'genie::MKSPPPXSec2020':
        from .res_mk import compile_mk
        return compile_mk(spec, interaction=interaction, observable=observable,
                          numerics=numerics, free_parameters=free_parameters)
    if spec['algorithm'] == 'genie::QPMDMDISPXSec':
        from .dark_dis import compile_dark_dis
        return compile_dark_dis(spec, interaction=interaction, observable=observable,
                                numerics=numerics, free_parameters=free_parameters)
    if spec['algorithm'] == 'genie::BertuzzoDNuCOHPXSec':
        from .dark_neutrino import compile_dark_neutrino
        return compile_dark_neutrino(spec, interaction=interaction, observable=observable,
                                     numerics=numerics, free_parameters=free_parameters)
    if spec['algorithm'] == 'genie::IMDAnnihilationPXSec' or (spec['algorithm'] == 'genie::NuElectronPXSec' and spec.get('family_contract') == 'heading16-v1'):
        from .leptonic import compile_leptonic
        return compile_leptonic(spec, interaction=interaction, observable=observable,
                                numerics=numerics, free_parameters=free_parameters)
    if spec['algorithm'] in ('genie::KLVOxygenIBDPXSec', 'genie::IBDXSecMap') or (spec['algorithm'] == 'genie::StrumiaVissaniIBDPXSec' and spec.get('family_contract') == 'heading16-v1'):
        from .ibd import compile_ibd
        return compile_ibd(spec, interaction=interaction, observable=observable,
                           numerics=numerics, free_parameters=free_parameters)
    if spec['algorithm'] == 'genie::AhrensDMELPXSec':
        from .dark_elastic import compile_dark_elastic
        return compile_dark_elastic(spec, interaction=interaction, observable=observable,
                                    numerics=numerics, free_parameters=free_parameters)
    if spec['algorithm'] == 'genie::PaisQELLambdaPXSec':
        from .strange_pais import compile_strange_pais
        return compile_strange_pais(spec, interaction=interaction, observable=observable,
                                    numerics=numerics, free_parameters=free_parameters)
    if spec['algorithm'] == 'genie::BardinIMDRadCorPXSec':
        from .bardin import compile_bardin
        return compile_bardin(spec, interaction=interaction, observable=observable,
                              numerics=numerics, free_parameters=free_parameters)
    from diff_xsec.models import anomaly_gamma,ibd,leptonic
    algorithm=spec['algorithm'];numerics=Numerics() if numerics is None else numerics
    if not isinstance(numerics,Numerics):raise TypeError('Typed Numerics required')
    raw=coarse=None
    if algorithm=='genie::H3AMNuGammaPXSec':
        keys=('AMNuGamma-Gw',)
        selected=_common(spec,interaction,free_parameters,keys)
        if observable!='total':raise NotImplementedError('H3 is total-only; native XSec is a placeholder')
        if interaction.process!='AMNuGamma' or interaction.current!=Current.NC:
            raise ValueError('H3 requires the AMNuGamma neutral-current process')
        if interaction.probe_pdg not in (12,-12,14,-14,16,-16) or interaction.hit_pdg not in (2212,2112) or interaction.target.kind=='electron':
            raise ValueError('H3 requires a neutrino probe and a nucleon hit')
        options=dict(spec['constants'])
        if set(options)!={'mean_nucleon_mass','cm2_in_gev_minus2'}:raise ValueError('H3 constants must be explicit')
        raw=lambda p,x:anomaly_gamma.total(p,x[:,0],target=interaction.target,hit_pdg=interaction.hit_pdg,
                                          probe_pdg=interaction.probe_pdg,**options)
        coordinates=('hit_nucleon_rest_energy_GeV',)
        normalization='per_nucleon' if interaction.target.A==1 else 'per_nucleus'
        measure=Measure((),'GeV^-2',normalization,kind='total',support_description='Requested hit-species contribution; sum allowed species for complete nucleus')
    elif algorithm=='genie::StrumiaVissaniIBDPXSec':
        keys=ibd.KEYS;selected=_common(spec,interaction,free_parameters,keys)
        if interaction.process!='IBD' or interaction.current!=Current.CC:
            raise ValueError('SV IBD requires the IBD charged-current process')
        ibd._channel(interaction.probe_pdg,interaction.hit_pdg)
        expected_z=1 if interaction.hit_pdg==2212 else 0
        if interaction.target.A!=1 or interaction.target.Z!=expected_z:
            raise NotImplementedError('SV adapter supports the requested free hit nucleon only')
        if set(spec['constants'])!=set(ibd.Constants._fields) or set(spec['phase_space'])!=set(ibd.PhaseSpace._fields):
            raise ValueError('Complete formula and phase-space constants required')
        opts=dict(probe=interaction.probe_pdg,hit=interaction.hit_pdg,constants=ibd.Constants(**spec['constants']),
                  phase_space=ibd.PhaseSpace(**spec['phase_space']),epsilon=spec['numerical_assertion_epsilon'])
        if observable in ('native_dSigma_dQ2','supported_dSigma_dQ2'):
            fn=ibd.strumia_vissani_native_dq2 if observable.startswith('native') else ibd.strumia_vissani_supported_dq2
            raw=lambda p,x:fn(p,x[:,0],x[:,1],**opts)
            coordinates=('energy_GeV','Q2_GeV2');measure=Measure(('Q2',),'GeV^-4','per_nucleon')
        elif observable in ('total','Q2_bin','lepton_energy_bin'):
            def kernel(order):
                if observable=='total':
                    return lambda p,x:jax.vmap(lambda row:ibd.strumia_vissani_integral(p,row[0],order=order,**opts))(x)
                if observable=='Q2_bin':
                    return lambda p,x:jax.vmap(lambda row:ibd.strumia_vissani_integral(p,row[0],q2_lower=row[1],q2_upper=row[2],order=order,**opts))(x)
                return lambda p,x:jax.vmap(lambda row:ibd.strumia_vissani_energy_bin(p,row[0],row[1],row[2],order=order,**opts))(x)
            raw,coarse=kernel(2*numerics.order),kernel(numerics.order)
            coordinates=(('energy_GeV',) if observable=='total' else
                         ('energy_GeV','Q2_lower_GeV2','Q2_upper_GeV2') if observable=='Q2_bin' else
                         ('energy_GeV','total_lepton_energy_lower_GeV','total_lepton_energy_upper_GeV'))
            measure=Measure((),'GeV^-2','per_nucleon',kind='total' if observable=='total' else 'integral')
        else:raise NotImplementedError('Unsupported SV observable; its two-dimensional lepton measure is a delta distribution')
    elif algorithm=='genie::NuElectronPXSec':
        keys=('WeinbergAngle',);selected=_common(spec,interaction,free_parameters,keys)
        if interaction.process!='NuElectron':raise ValueError('NuElectron process required')
        leptonic._check_probe(interaction.probe_pdg,interaction.current)
        constants=dict(spec['constants'])
        required={'electron_mass','fermi_constant','final_lepton_mass','epsilon'}
        if set(constants)!=required:raise ValueError('Explicit NuElectron constants and native total cuts required')
        opts={k:constants[k] for k in ('electron_mass','fermi_constant')}
        opts.update(probe=interaction.probe_pdg,current=interaction.current,electrons=leptonic.target_electrons(interaction.target))
        norm='per_electron' if interaction.target.kind=='electron' else 'per_nucleus'
        if observable=='dSigma_dy':
            raw=lambda p,x:leptonic.nu_electron_dy(p,x[:,0],x[:,1],**opts)
            coordinates=('energy_GeV','y_native');measure=Measure(('y_native',),'GeV^-2',norm)
        elif observable in ('native_total','full_support_total'):
            if observable=='native_total':
                if interaction.target.kind=='electron':
                    raise NotImplementedError('Native total discards the free-electron bit and has target Z=0; use full_support_total for a physical electron-target integral')
                raw=lambda p,x:leptonic.nu_electron_native_total(p,x[:,0],final_lepton_mass=constants['final_lepton_mass'],epsilon=constants['epsilon'],**opts)
            else:raw=lambda p,x:leptonic.nu_electron_full_support_total(p,x[:,0],**opts)
            coordinates=('energy_GeV',);measure=Measure((),'GeV^-2',norm,kind='total')
        elif observable=='recoil_bin':
            raw=lambda p,x:leptonic.nu_electron_recoil_bin(p,x[:,0],x[:,1],x[:,2],cosine_lower=x[:,3],cosine_upper=x[:,4],**opts)
            coordinates=('energy_GeV','recoil_lower_GeV','recoil_upper_GeV','cosine_lower','cosine_upper')
            measure=Measure((),'GeV^-2',norm,kind='integral')
        else:raise NotImplementedError('Unsupported NuElectron observable')
    else:raise NotImplementedError(f'No standalone adapter for {algorithm}')
    # Trace once at evaluation time; structural validation stays outside JIT.
    return CompiledModel(algorithm,spec['configuration'],spec['reference_profile'],interaction,observable,
                         coordinates,measure,tuple(keys),tuple(selected),jax.jit(raw),jax.jit(coarse) if coarse else None,numerics)
