"""Checked GLRES and HENuEl native radiative charts and deterministic projections."""
from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Current,Interaction,Measure,Parameter,Prediction,Status
from .photon import CompiledPhoton,_batch,_direct_outgoing
from ..models import high_energy_born as born
from ..models import high_energy_lepton as density
from ..models import high_energy_lepton_complete as complete
from ..models import high_energy_lepton_integrals as inner
from ..models import high_energy_lepton_totals as outer

GLRES='genie::GLRESPXSec'
HENUEL='genie::HENuElPXSec'
INTEGRATOR='genie::HELeptonXSec/Default'
POINT='d2Sigma_dn1dn2'
LITERAL_POINT='literal_native_density'
INNER='dSigma_dn1'
LITERAL_INNER='literal_native_n2_integral'
BIN='n1n2_bin'
TOTAL='support_split_total'
LITERAL_CUT='native_count_cut_total'
ME=.0005109989461
MASSES={11:ME,13:.1056583745,15:1.77686,211:.13957018}

BORN=born.Constants(1.16639e-5,80.385,91.1876,2.07002,2.48009)


@dataclass(frozen=True)
class HELeptonNumerics(Numerics):
    order:int=8
    inner_order:int=128
    log_panels:int=16
    relative_tolerance:float=2e-7
    absolute_tolerance:float=1e-28
    derivative_tolerance:float=3e-6

    def __post_init__(self):
        super().__post_init__()
        if type(self.inner_order) is not int or self.inner_order<2 or type(self.log_panels) is not int or self.log_panels<1:
            raise ValueError('Positive typed quadrature orders and panel count required')
        if not math.isfinite(self.derivative_tolerance) or self.derivative_tolerance<=0:
            raise ValueError('Positive finite derivative tolerance required')


@dataclass(frozen=True)
class CompiledHELepton(CompiledPhoton):
    selection_tie_kernel:object=None

    def _prediction(self,parameters,points):
        result=super()._prediction(parameters,points)
        if self.free_parameters and self.selection_tie_kernel is not None:
            tie=self.selection_tie_kernel(parameters,points)
            status=jnp.where(tie&(result.value_status<=Status.PHYSICAL_ZERO),
                             Status.UNDEFINED_DERIVATIVE,result.gradient_status)
            return result._replace(gradient_status=status)
        return result



def compile_high_energy_lepton(spec,*,interaction,observable,numerics=None,free_parameters=None):
    if not jax.config.x64_enabled:
        raise ValueError('High-energy lepton requires JAX x64')
    fields={'schema_version','family_contract','algorithm','configuration','reference_profile',
            'parameters','selectors','constants','assets'}
    if (set(spec)!=fields or type(spec['schema_version']) is not int or spec['schema_version']!=1 or
            spec['family_contract']!='heading18-v1'):
        raise ValueError('Explicit heading18-v1 high-energy lepton manifest required')
    algorithm=spec['algorithm']
    if algorithm not in (GLRES,HENUEL) or spec['configuration']!='Default':
        raise NotImplementedError('Only source-defined Default high-energy lepton algorithms')
    if not isinstance(spec['reference_profile'],str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit reference profile required')
    if not isinstance(interaction,Interaction):
        raise TypeError('Typed interaction required')
    if interaction.process!='GlashowResonance' or interaction.hit_pdg is not None:
        raise ValueError('Native Glashow scattering code and no hit species required')
    s=spec['selectors']
    if set(s)-{'direct_outgoing_mass_GeV'}!={'XSec-Integrator','assume_free_electron'} or s['XSec-Integrator']!=INTEGRATOR or type(s['assume_free_electron']) is not bool:
        raise ValueError('Explicit native integrator and discrete free-electron bit required')
    tag,mass=_direct_outgoing(interaction.native_channel,s.get('direct_outgoing_mass_GeV'))
    channel=density.Channel('GLRES' if algorithm==GLRES else 'HENuEl',interaction.probe_pdg,
                           interaction.current.value,tag)
    if not density.valid_direct_channel(channel):
        raise NotImplementedError('Interaction is rejected by the owning native process predicate')
    direct=channel not in density.channels()
    pion=density.pion_proxy(channel)
    if spec['assets'] or spec['constants']!={'born':BORN._asdict(),'electron_mass':ME,
                                           'outgoing_masses_GeV':{str(k):v for k,v in MASSES.items()}}:
        raise ValueError('Pinned high-energy lepton constants and no external assets required')
    keys=('Xsec-Wmin',) if algorithm==GLRES else ()
    inactive=keys if not pion else ()
    p=spec['parameters']
    if set(p)!=set(keys) or any(type(v) not in (int,float) or not math.isfinite(v) for v in p.values()):
        raise ValueError('Exact finite owning XML coordinates required')
    active=tuple(k for k in keys if k not in inactive)
    selected=active if free_parameters is None else tuple(free_parameters)
    if len(set(selected))!=len(selected) or not set(selected)<=set(active):
        raise ValueError('Select unique active high-energy lepton XML coordinates')
    if observable not in (POINT,LITERAL_POINT,INNER,LITERAL_INNER,BIN,TOTAL,LITERAL_CUT):
        raise NotImplementedError('Observable must use the ordinary native radiative chart')
    n=HELeptonNumerics() if numerics is None else numerics
    if not isinstance(n,HELeptonNumerics):
        raise TypeError('Typed HELeptonNumerics required')
    target=interaction.target
    literal=observable==LITERAL_CUT
    point=observable in (POINT,LITERAL_POINT)
    fixed_n1=observable in (INNER,LITERAL_INNER)
    free=(s['assume_free_electron'] or (target.kind=='electron' and observable not in (LITERAL_POINT,LITERAL_INNER))) and not literal
    centers=1 if free else target.Z if target.kind=='nucleus' else 0
    normalization=('per_electron' if free or target.kind=='electron'
                   else 'per_nucleon' if target.kind=='nucleon' else 'per_nucleus')
    options=dict(constants=BORN,electron_mass=ME,outgoing_mass=mass)
    bare_literal=literal and target.kind=='electron'

    def scale(result):
        val=result.values*centers
        status=result.value_status
        status=jnp.where((status<=Status.PHYSICAL_ZERO)&(val==0),Status.PHYSICAL_ZERO,status)
        if bare_literal:
            status=jnp.where(status==Status.PHYSICAL_ZERO,Status.NATIVE_PLACEHOLDER,status)
        grad=jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status)
        return Prediction(val,status,grad,result.errors)

    def normalized_params(params):
        return {'Xsec-Wmin':jnp.maximum(params['Xsec-Wmin'],0.)} if keys else {}

    if point:
        primary=_batch(lambda p,x:complete.point(p,channel,*x,count=centers,**options))
        other=None
        axes=('n1','n2');coord=axes;kind='density'
    else:
        if fixed_n1:
            axes=('n1',);coord=axes;kind='density'
        elif observable==BIN:
            axes=();coord=('n1_lower','n1_upper','n2_lower','n2_upper');kind='integral'
        else:
            axes=();coord=();kind='total'

        def batch(outer_order,inner_order):
            def row(p,x):
                p=normalized_params(p)
                base=dict(**options,target=target,assume_free_electron=True,allow_direct=direct)
                if fixed_n1:
                    ordinary=scale(inner.n2_prediction(p,channel,*x,order=inner_order,resolve_exchange=True,**base))
                    s,t,zeta=complete.radiator(*x,**options)
                    valid=jnp.all(jnp.isfinite(x))&(x[0]>0)&(abs(x[1])<=1)
                    no_open_support=(t==0)|(t>0)|(zeta<=0)
                    zero_status=jnp.where(valid,Status.PHYSICAL_ZERO,Status.INVALID_INPUT)
                    alternate=Prediction(jnp.asarray([0.]),zero_status[None],zero_status[None],
                                         jnp.asarray([jnp.nan]))
                    if observable==LITERAL_INNER:
                        middle=complete.point(p,channel,*x,.5,count=centers,**options)
                        # At t=0 and a surviving Born amplitude, the exact
                        # native fibre is a nonzero constant times 1/n2.
                        singular=(t==0)&(middle.value_status[0]==Status.OK)
                        alt_status=jnp.where(singular,Status.DIVERGENT,zero_status)
                        alt_value=jnp.where(singular,jnp.nan,0.)
                        alternate=Prediction(alt_value[None],alt_status[None],alt_status[None],
                                             alternate.errors)
                        alternate=jax.lax.cond(zeta==0,lambda:middle,lambda:alternate)
                    return jax.lax.cond(no_open_support,lambda:alternate,lambda:ordinary)
                b1=x[1:3] if observable==BIN else (-1.,1.)
                b2=x[3:5] if observable==BIN else (0.,1.)
                return scale(outer.prediction(p,channel,x[0],outer_order=outer_order,inner_order=inner_order,
                                              log_panels=n.log_panels,n1_bounds=b1,n2_bounds=b2,
                                              split_n2=observable==BIN,resolve_exchange=True,**base))
            return _batch(row)
        primary,other=batch(2*n.order,2*n.inner_order),batch(n.order,n.inner_order)

    def close(a,b):
        return jnp.abs(a-b)<=32*jnp.finfo(jnp.float64).eps*jnp.maximum(abs(a),abs(b))

    @jax.jit
    def ties(p,points):
        w=p['Xsec-Wmin']
        energy=points[:,0]
        invariant=born.s_invariant(ME,energy)
        if point:
            invariant,_,zeta=complete.radiator(energy,points[:,1],**options)
            sr=invariant*(1-points[:,2]**(1/zeta))
            return (close(w*w,sr)&(w>0))[None,:]
        closes=close(w*w,invariant)&(w>0)
        if fixed_n1:
            q=-born.t_invariant(ME,mass,invariant,points[:,1])
            lo,hi=born.phase_bounds(ME,mass,energy)
            lower_clip=jnp.clip((2*ME*energy*hi-ME*ME)/q,0.,1.)
            upper_clip=jnp.clip((2*ME*energy*lo-ME*ME)/q,0.,1.)
            at_cut=w*w/invariant
            native_endpoint=(close(at_cut,lower_clip)|close(at_cut,upper_clip))&(lower_clip>upper_clip)
            closes |= native_endpoint&(q>jnp.e*ME*ME)&(w>0)
        return closes[None,:]

    registry=tuple(Parameter(algorithm+'/Default','resolved XML',k,
                             activity='inactive' if k in inactive else 'active',units='GeV') for k in keys)
    return CompiledHELepton(algorithm,'Default',spec['reference_profile'],interaction,observable,
                           ('energy_GeV',)+coord,Measure(axes,'GeV^-2',normalization,kind=kind),
                           keys,selected,jax.jit(lambda p,x:primary(p,x).values[0]),
                           jax.jit(lambda p,x:other(p,x).values[0]) if other else None,
                           n,primary,other,None,inactive,registry,
                           selection_tie_kernel=ties if pion else None)
