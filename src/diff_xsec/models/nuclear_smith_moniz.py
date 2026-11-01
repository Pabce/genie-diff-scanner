"""Unvalidated Smith--Moniz interior three-dimensional CCQE dependency.

Owning source: GENIE b230cbdd SmithMonizQELCCPXSec::d3sQES_dQ2dvdkF_SM,
by Igor Kakorin and the GENIE Collaboration, adapted from the Kuzmin,
Lyubushkin and Naumov implementation. The Fermi gas occupation and analytic
azimuth/flux measure are expressed directly; no LocalFGM histogram is used.
Resolved utility kF/removal and native masses are explicit portable inputs.
"""
from dataclasses import dataclass
from typing import NamedTuple
import jax
import jax.numpy as jnp
from diff_xsec.core.contracts import Measure,Prediction,Status
from diff_xsec.models import free_weak
from diff_xsec.models.nuclear_general import Target


PARAMETER_KEYS=tuple('CKM-Vud' if k=='CabibboAngle' else k for k in free_weak.cc_parameter_keys())
MEASURE=Measure(('Q2','nu','p'),'GeV^-6','per_nucleon',
                support_description='Native interior 3D density before momentum projection and species factor')


class Medium(NamedTuple):
    initial_mass: float
    final_mass: float
    target_mass: float
    lepton_mass: float
    fermi_momentum: float
    binding_energy: float


class Constants(NamedTuple):
    gf: float = 1.16639e-5
    mean_nucleon_mass: float = (.938272081+.939565413)/2
    w_mass: float = 80.385
    pion_mass: float = .13957018
    final_fermi_temperature: float = .01


@dataclass(frozen=True)
class Spec:
    target: Target
    probe: int

    def __post_init__(self):
        if self.target.a<4 or self.probe not in (12,-12,14,-14,16,-16):
            raise NotImplementedError('Initial Smith-Moniz scope requires A>=4 and a weak neutrino probe')
        if self.target.neutron != (self.probe>0):
            raise ValueError('Native CC process requires neutron for neutrino and proton for antineutrino')


@jax.custom_jvp
def _fermi_empty(exponent):
    """Exact native primal with the analytic derivative evaluated stably.

    Native exp overflow leaves a finite empty-state occupation of one. Its
    analytic derivative is exp(-abs(x))/(1+exp(-abs(x)))², which also preserves
    the finite limiting tangent without an inf/inf in automatic differentiation.
    No physical boundary, occupation value or temperature is modified.
    """
    return 1-1/(1+jnp.exp(exponent))


@_fermi_empty.defjvp
def _fermi_empty_jvp(primals,tangents):
    exponent,=primals;tangent,=tangents
    small=jnp.exp(-jnp.abs(exponent))
    return _fermi_empty(exponent),small/(1+small)**2*tangent


def _raw(parameters,medium,constants,energy,q2,nu,momentum,sign):
    """Literal tensor contraction, returning its explicit native support tests."""
    mi,mf,mt,ml,kf,binding=medium;c=constants;mn=c.mean_nucleon_mass
    p=momentum;p2=p*p;ep=jnp.sqrt(mi*mi+p2)-binding
    q3sq=nu*nu+q2;q3=jnp.sqrt(q3sq)
    cp=((nu-binding)*(2*ep+nu+binding)-q3sq+mi*mi-mf*mf)/(2*p*q3)
    el=energy-nu;pl2=el*el-ml*ml;pl=jnp.sqrt(jnp.where(pl2>0,pl2,1.))
    k6=(q2+ml*ml)/(2*energy)
    cl=(el-k6)/pl;ck=(nu+k6)/q3
    supported=(jnp.abs(cp)<=1)&(el>=ml)&(jnp.abs(cl)<=1)&(jnp.abs(ck)<=1)
    # Native returns before these expressions outside its angular support.
    sp=jnp.where(supported,cp,0.);sk=jnp.where(supported,ck,0.)
    pf2=p2+2*p*q3*sp+q3sq
    pf=jnp.sqrt(jnp.where(pf2>0,pf2,1.))
    flux=(ep-p*sk*sp)**2-p2*(1-sp*sp)*(1-sk*sk)
    root=jnp.sqrt(jnp.where(flux>0,flux,1.))
    final_empty=_fermi_empty((pf-kf)/c.final_fermi_temperature)
    factor=parameters['CKM-Vud']**2*mn*mn*jnp.pi*(mt*p/((4*jnp.pi/3)*kf**3*q3*root))*(p<=kf)*final_empty
    a2=p2/(mn*mn);a3=a2*sp*sp;a6=p*sp/mn;a7=ep/mn
    a4=a7*a7;a5=2*a7*a6;k3=nu/q3;k4=(3*a3-a2)/q3sq;k5=(a7-a6*k3)*mt/mn
    f1,f2,fa,fp=jnp.moveaxis(free_weak.ls_cc_form_factors(parameters,q2,mi,pion_mass=c.pion_mass),-1,0)
    tau=q2/(4*mn*mn)
    w1=fa*fa*(1+tau)+tau*(f1+f2)**2
    w2=fa*fa+f1*f1+tau*f2*f2;w3=-2*fa*(f1+f2)
    w4=-.5*f1*f2-fa*fp+tau*fp*fp-.25*(1-tau)*f2*f2
    w5=f1*f1+tau*f2*f2+fa*fa
    t1=w1+.5*(a2-a3)*w2
    t2=((a2-a3)*q2/(2*q3sq)+a4-k3*(a5-k3*a3))*w2
    t3=k5*w3;t4=mt*mt*(.5*w2*k4+w4/(mn*mn)+a6*w5/(mn*q3))
    t5=k5*w5+mt*(a5/q3-nu*k4)*w2
    k2=ml*ml/(2*mt*mt);k7=pl*cl
    contraction=(el-k7)*(t1+k2*t4)/mt+(el+k7)*t2/(2*mt)
    contraction+=sign*t3*((energy+el)*(el-k7)/(2*mt*mt)-k2)-k2*t5
    raw=c.gf*c.gf*factor*contraction*(c.w_mass*c.w_mass/(c.w_mass*c.w_mass+q2))**2/(energy*jnp.pi)
    regular=(ep>0)&(pf2>0)&(flux>0)&(pl2>0)&jnp.isfinite(raw)
    # Nonfinite derived arithmetic must not be confused with an angular zero.
    # Preserve the native early-return order for an already excluded cp or el.
    finite=jnp.isfinite(ep)&jnp.isfinite(q3sq)&jnp.isfinite(cp)
    finite&=(jnp.abs(cp)>1)|(el<ml)|(jnp.isfinite(pl2)&jnp.isfinite(cl)&jnp.isfinite(ck))
    return raw,supported,regular,(p==kf)|(jnp.abs(cp)==1)|(jnp.abs(cl)==1)|(jnp.abs(ck)==1),finite


def density(parameters,medium,spec,energy,q2,nu,momentum,*,constants=Constants()):
    """Raw d³sigma/dQ²/dnu/dp for supplied interior nuclear utility values.

    QEL-CC-XSecScale and species count are deliberately absent in native 3D;
    they belong to the subsequent momentum projection. BBA07/Dipole is the
    only initial form-factor profile. Zero momentum and singular boundary
    evaluations are outside this initial numerical domain. Raw errors and
    gradients are unqualified; no native-value acceptance is asserted yet.
    """
    if set(parameters)!=set(PARAMETER_KEYS):raise ValueError('All Smith-Moniz BBA07/Dipole XML coordinates required')
    e,q,v,p=jnp.broadcast_arrays(jnp.asarray(energy),jnp.asarray(q2),jnp.asarray(nu),jnp.asarray(momentum))
    mi,mf,mt,ml,kf,binding=medium
    valid=jnp.all(jnp.isfinite(jnp.asarray(medium)))&(mi>0)&(mf>0)&(mt>0)&(ml>=0)&(kf>0)&(binding>=0)
    valid&=jnp.all(jnp.isfinite(jnp.asarray(constants)))&jnp.all(jnp.asarray(constants)>0)
    valid&=jnp.all(jnp.isfinite(jnp.stack(tuple(parameters.values()))))
    valid&=jnp.isfinite(e)&(e>0)&jnp.isfinite(q)&(q>0)&jnp.isfinite(v)&(v>=0)&jnp.isfinite(p)&(p>0)
    raw,supported,regular,tie,finite=_raw(parameters,medium,constants,jnp.where(valid,e,5.),jnp.where(valid,q,.2),jnp.where(valid,v,.15),jnp.where(valid,p,.1),1 if spec.probe>0 else -1)
    domain=valid&finite&(~supported|regular)
    value=jnp.where(domain,jnp.where(supported,raw,0.),jnp.nan)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~domain,Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    gradient=jnp.where(status>1,status,jnp.where(supported&tie,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED))
    return Prediction(value[None,...],status[None,...],gradient[None,...],jnp.full_like(value[None,...],jnp.nan))
