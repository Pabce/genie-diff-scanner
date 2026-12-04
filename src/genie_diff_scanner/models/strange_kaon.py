"""Developing ordinary Alam–Simo–Athar–Vacas single-kaon density.

Literal reaction-specific matrix polynomials and static nuclear species counts.
The model's load-time magnetic denominators use the neutron mass in all three
reactions; the event-time PP matrix mass is the proton mass. These consumers
remain distinct. Native negative matrix results are retained, not clipped.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from . import strange_kaon_matrix as matrix
from ..core.contracts import Target,Prediction,Status

KEYS=('CKM-Vus','PionDecayConstant','SU3-D','SU3-F','AnomMagnMoment-P','AnomMagnMoment-N')

class Constants(NamedTuple):
    gf: object
    neutron_mass: object
    proton_mass: object
    kaon_charged_mass: object
    kaon_neutral_mass: object
    sigma_minus_mass: object
    sigma_zero_mass: object
    lambda_mass: object
    eta_mass: object
    pion_neutral_mass: object
    pion_charged_mass: object
    form_factor_mass_nn: object=1.
    form_factor_mass_np_pp: object=1.1


def geometry(energy,lepton_kinetic,kaon_kinetic,costheta,*,reaction,hit_mass,lepton_mass,constants):
    """Native stationary-hit thresholds and constrained kaon direction cosine."""
    if reaction not in ('NN','NP','PP'):raise ValueError('Explicit NN/NP/PP reaction required')
    c=constants;e,tl,tk,cth,mi,ml=map(jnp.asarray,(energy,lepton_kinetic,kaon_kinetic,costheta,hit_mass,lepton_mass))
    m=c.proton_mass if reaction=='PP'else c.neutron_mass
    mf=c.neutron_mass if reaction=='NN'else c.proton_mass
    mk=c.kaon_neutral_mass if reaction=='NP'else c.kaon_charged_mass
    ms=c.sigma_minus_mass if reaction=='NN'else c.sigma_zero_mass
    mpi=c.pion_charged_mass if reaction=='NP'else c.pion_neutral_mass
    el=tl+ml;ek=tk+mk;pl=jnp.sqrt(jnp.maximum(el*el-ml*ml,0.));pk=jnp.sqrt(jnp.maximum(ek*ek-mk*mk,0.))
    q0=e-el;q=jnp.sqrt(jnp.maximum(pl*pl+e*e-2*e*pl*cth,0.));a1=q0+m-ek
    denominator=2*q*pk
    check=(q*q+pk*pk+m*m-a1*a1)/jnp.where(denominator!=0,denominator,1.)
    threshold=((mf+ml+mk)**2-mi*mi)/(2*mi)
    early=(e<=threshold)|(tk>e-mk-ml-tl)
    feasible=(~early)&(denominator!=0)&(jnp.abs(check)<=1)&(pl>0)
    return dict(Enu=e,Elep=el,Ekaon=ek,alepvec=pl,pkvec=pk,aq0=q0,aqvec=q,angkq=check,am=m,aml=ml,amk=mk,amSig=ms,ampi=mpi),threshold,early,feasible


def prediction(parameters,energy,lepton_kinetic,kaon_kinetic,costheta,phi,*,reaction,
               target,probe_pdg,hit_mass,lepton_mass,constants,assume_free_nucleon=False):
    """Raw GeV^-4 per nucleus per dTl dTk dcos(theta_l) dphi_kq.

    The native assume-free bit is ignored by this density. Raw derivatives are
    unqualified, including positive interior values, until checked separately.
    """
    if set(parameters)!=set(KEYS):raise ValueError('All six owning XML controls required')
    if not isinstance(target,Target) or target.kind!='nucleus':raise ValueError('Explicit nuclear target required')
    if probe_pdg not in (-16,-14,-12,12,14,16):raise NotImplementedError('Six signed neutrino probes represented')
    if type(assume_free_nucleon)is not bool:raise ValueError('Discrete native flag required')
    scalars=tuple(parameters.values())+tuple(constants)+(energy,lepton_kinetic,kaon_kinetic,costheta,phi,hit_mass,lepton_mass)
    if any(jnp.asarray(x).ndim for x in scalars):raise ValueError('Scalar state required; use vmap')
    valid=jnp.all(jnp.isfinite(jnp.asarray(scalars)))&(energy>0)&(lepton_kinetic>=0)&(kaon_kinetic>=0)&(costheta>=-1)&(costheta<=1)&(hit_mass>0)&(lepton_mass>0)&(parameters['PionDecayConstant']>0)&jnp.all(jnp.asarray(constants)>0)
    context,threshold,early,feasible=geometry(energy,lepton_kinetic,kaon_kinetic,costheta,reaction=reaction,hit_mass=hit_mass,lepton_mass=lepton_mass,constants=constants)
    p=parameters;c=constants;amup=p['AnomMagnMoment-P']-1
    context.update(Fm1=-(amup+2*p['AnomMagnMoment-N'])/(2*c.neutron_mass),Fm2=-3*amup/(2*c.neutron_mass),Vus=p['CKM-Vus'],fpi=p['PionDecayConstant'],d=p['SU3-D'],f=p['SU3-F'],g=c.gf,amLam=c.lambda_mass,amEta=c.eta_mass)
    # Mask only the infeasible branch's square-root argument. No live physical
    # cosine or matrix element is clipped or detached.
    context['angkq']=jnp.where(feasible,context['angkq'],0.)
    fn={'NN':matrix.matrix_nn,'NP':matrix.matrix_np,'PP':matrix.matrix_pp}[reaction]
    ffm=c.form_factor_mass_nn if reaction=='NN'else c.form_factor_mass_np_pp
    def evaluate(_):
        amplitude=fn(context,jnp.arccos(costheta),phi,form_factor_mass=ffm)
        pl=context['alepvec'];el=context['Elep'];q=context['aqvec'];m=context['am']
        raw=pl*pl*amplitude/(32*(2*jnp.pi)**4*m*energy*el*q)
        return raw*(el/pl)
    value=jax.lax.cond(valid&feasible,evaluate,lambda _:jnp.asarray(0.),operand=None)
    # Native derived p_l=0 reaches its final E_l/p_l multiplication after all geometry
    # checks unless an earlier veto fired, yielding an unqualified nonfinite.
    singular=(~early)&(context['alepvec']==0)
    value=jnp.where(singular,jnp.nan,value)
    value*=target.Z if reaction=='PP'else target.A-target.Z
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    boundary=(energy==threshold)|(context['alepvec']==0)|(kaon_kinetic==0)|(jnp.abs(context['angkq'])==1)|(jnp.abs(costheta)==1)
    gradient=jnp.where(status>=Status.INVALID_INPUT,status,jnp.where(boundary,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED))
    return Prediction(jnp.where(valid,value,jnp.nan)[None],status[None],gradient[None],jnp.asarray([jnp.nan]))
