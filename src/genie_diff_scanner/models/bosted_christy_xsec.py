"""Developing free-target Bosted–Christy W/Q² density, without native totals.

GENIE b230cbdd BostedChristyEMPXSec::XSec, Igor Kakorin / GENIE and the
Christy–Bosted fits. The fit mass MP and laboratory mass PM remain distinct.
This module is not yet numerically qualified; every raw gradient is unqualified.
"""
from typing import NamedTuple
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status
from . import bosted_christy as response

FREE_SCALARS=('PM','Wmin','Wmax','Q2min','Q2max')
PARAMETER_KEYS=frozenset(response.PREFIX+k for k in (*response.RESPONSE_SCALARS,*response.RESPONSE_VECTORS,*FREE_SCALARS))


class Constants(NamedTuple):
    response: response.Constants
    alpha: float
    free_w2_floor: float=1.155


class Result(NamedTuple):
    value: object
    value_status: object
    gradient_status: object
    error: object


def raw_free(parameters,energy,w,q2,*,target_z,constants):
    """Literal source algebra, d²σ/dW dQ² in GeV^-5 per A=1 target.

    Unchecked helper: W²>1.155, nonzero Q²/E/Eprime/sigmaT and finite fit
    arithmetic are required. Target Z, rather than hit PDG, selects neutron.
    """
    if target_z not in (0,1) or type(target_z) is not int:raise ValueError('Static A=1 target Z must be0 or1')
    p=lambda key:jnp.asarray(parameters[response.PREFIX+key]);c=constants
    e,ww,q=jnp.broadcast_arrays(jnp.asarray(energy),jnp.asarray(w),jnp.asarray(q2))
    mp=p('MP');mn=p('PM');nu=(ww*ww-mn*mn+q)/(2*mn)
    st=response.sigma_resonance(parameters,q,ww,constants=c.response)+response.sigma_nonresonance(parameters,q,ww,constants=c.response)
    sl=response.sigma_resonance(parameters,q,ww,constants=c.response,polarization=1)+response.sigma_nonresonance(parameters,q,ww,constants=c.response,polarization=1)
    f1=st*(ww*ww-mp*mp)/(8*jnp.pi*jnp.pi*c.alpha);ratio=sl/st
    if target_z==0:
        sd=response.sigma_resonance(parameters,q,ww,constants=c.response,is_deuterium=True)+response.sigma_nonresonance(parameters,q,ww,constants=c.response,is_deuterium=True)
        f1=2*sd*(ww*ww-mp*mp)/(8*jnp.pi*jnp.pi*c.alpha)-f1
    w1=f1/mn;ep=e-nu;sin2=q/(4*e*ep);cos2=1-sin2
    w2=w1*(1+ratio)/(1+nu*nu/q)
    lab=4*ep*ep*c.alpha*c.alpha/(q*q)*(2*w1*sin2+w2*cos2)
    jacobian=ww*jnp.pi/(e*ep*mn)
    return lab*jacobian,st,ep


def density(parameters,energy,w,q2,*,target_z,probe,constants):
    """Raw named free e-/e+ profile with the native configured W/Q² cuts.

    No generic RES lepton phase-space veto is added: native ValidKinematics
    checks only those four bounds. Undefined low-W free algebra is rejected,
    and zero denominators are not replaced by algebraic finite continuations.
    This is an inclusive fit alternative, not an additive exclusive RES term.
    """
    if set(parameters)!=PARAMETER_KEYS:raise ValueError('All represented free Bosted scalar/vector XML controls required')
    if probe not in (-11,11,-13,13,-15,15):raise NotImplementedError('Explicit charged-lepton electromagnetic profile required')
    if type(target_z) is not int or target_z not in (0,1):raise ValueError('Static A=1 target Z must be0 or1')
    if any(jnp.shape(parameters[response.PREFIX+k])!=(n,) for k,n in response.RESPONSE_VECTORS.items()):raise ValueError('Native seven-resonance/vector dimensions required')
    p=lambda key:jnp.asarray(parameters[response.PREFIX+key]);c=constants
    e,ww,q=jnp.broadcast_arrays(jnp.asarray(energy),jnp.asarray(w),jnp.asarray(q2))
    finite=jnp.all(jnp.stack([jnp.all(jnp.isfinite(v)) for v in parameters.values()]))
    positive=(p('PM')>0)&(p('MP')>0)&(p('Mpi0')>0)&(p('Meta')>0)&jnp.all(p('ResMass')>0)&jnp.all(p('ResWidth')>0)
    ordered=(p('Wmax')>=p('Wmin'))&(p('Q2max')>=p('Q2min'))
    cv=jnp.asarray((c.alpha,c.free_w2_floor,*c.response[:1],*c.response[2:]))
    constants_valid=jnp.all(jnp.isfinite(cv))&jnp.all(cv>0)
    constants_valid &= jnp.all(jnp.isfinite(jnp.asarray(c.response.angular_momenta)))
    valid=finite&positive&ordered&constants_valid&jnp.isfinite(e)&(e>0)&jnp.isfinite(ww)&jnp.isfinite(q)
    supported=valid&(ww>=p('Wmin'))&(ww<=p('Wmax'))&(q>=p('Q2min'))&(q<=p('Q2max'))
    defined=supported&(ww*ww>c.free_w2_floor)&(q>0)
    raw,st,ep=raw_free(parameters,jnp.where(defined,e,5.),jnp.where(defined,ww,1.232),jnp.where(defined,q,.3),target_z=target_z,constants=c)
    defined &= (st!=0)&(ep!=0)&jnp.isfinite(raw)
    value=jnp.where(supported,jnp.where(defined,raw,jnp.nan),0.)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    return Result(jnp.where(valid,value,jnp.nan),status,jnp.where(status>1,status,Status.UNQUALIFIED),jnp.nan)


def native_total(*args,**kwargs):
    raise NotImplementedError('Pinned native Integral dereferences an uninitialized integrator; use a separately qualified supported-density observable')
