"""Literal native PhotonCOH chart using the pinned CPU libm operation order.

This diagnostic is distinct from the stable physical, device-only chart. The
native endpoint signs and NaNs can depend on one ulp in exp(log(edge)). Only
the literal point chart uses a standard-library host calculation. The owning
model has no continuous XML arguments and this path supplies no kinematic AD.
"""
import ctypes
from fractions import Fraction
import hashlib
import math
from pathlib import Path
import platform

import jax
import jax.numpy as jnp
import numpy as np

from . import high_energy_born as born, he_native_arithmetic as native
from ..core.contracts import Prediction, Status


def _fused_fraction(a,b,c):
    if not all(map(math.isfinite,(a,b,c))):
        return a*b+c
    try:
        return float(Fraction(a)*Fraction(b)+Fraction(c))
    except OverflowError:
        return a*b+c


_fma=getattr(math,'fma',_fused_fraction)
BORN_SOURCE='0de83f7fb737deb3d03d75e0d6a95843ffb3041c93c4306c5787721705b0f727'


def load_arithmetic(asset):
    expected={'path','sha256','source_sha256','platform','machine','kernel_release','os_release'}
    if set(asset)!=expected or asset['source_sha256']!=BORN_SOURCE:
        raise ValueError('Explicit pinned native Born arithmetic identity required')
    runtime=(platform.system(),platform.machine(),platform.release(),platform.mac_ver()[0])
    if (runtime!=tuple(asset[k] for k in ('platform','machine','kernel_release','os_release'))
            or runtime[:2]!=('Darwin','arm64') or jax.default_backend()!='cpu'):
        raise NotImplementedError('Literal PhotonCOH arithmetic requires the declared pinned CPU libm runtime')
    path=Path(asset['path'])
    with path.open('rb') as stream:
        actual=hashlib.file_digest(stream,'sha256').hexdigest()
    if actual!=asset['sha256']:
        raise ValueError('Literal PhotonCOH arithmetic asset hash mismatch')
    library=ctypes.CDLL(str(path.resolve()))
    routines=tuple(getattr(library,'diff_xsec_photon_'+name) for name in ('transverse','longitudinal'))
    for routine in routines:
        routine.argtypes=[ctypes.c_double]*7
        routine.restype=ctypes.c_double
    return routines


def _log(x):
    return math.log(x) if x>0 else -math.inf if x==0 else math.nan


def _geometry(values, *, target, ml, c, arithmetic, alpha2, sw2):
    e,n1,n2,n3=map(float,values)
    mw=c.born.mass_w
    mass=_fma(target.Z,c.proton_mass,(target.A-target.Z)*c.neutron_mass)
    t=ml+mw
    beam=2*e
    d=_fma(beam,mass,-(t*t))
    mt=mass*t
    delta=_fma(-4.,mt*mt,d*d)
    if delta<0:
        return np.zeros(9,dtype=np.float64)
    try:
        root=math.sqrt(delta)
        r=e/_fma(2.,e,mass)
        summed=_fma(t,t,beam*mass)
        slo=r*(summed-root)
        shi=r*(summed+root)
        logs=_log(shi)-_log(slo)
        s12=math.exp(_fma(logs,n2,_log(slo)))
        qlo=s12*s12*mass/2/e/_fma(beam,mass,-s12)
        qhi=_fma(-t,t,s12)
        logq=_log(qhi)-_log(qlo)
        q2=math.exp(_fma(logq,n3,_log(qlo)))
        s=s12-q2
        b,a=mw*mw/s,ml*ml/s
        lam=_fma(1.,1.,b*b)
        lam=_fma(a,a,lam)
        lam=_fma(-2.,b,lam)
        lam=_fma(-2.,a,lam)
        lam=_fma(-2*b,a,lam)
        sqrt_lam=math.sqrt(lam)
        s13=s12/2*_fma(-sqrt_lam,n1,1+b-a)
        q=math.sqrt(q2)
        radius=1.126*c.fermi_unit*math.pow(target.A,1/3)
        diffuseness=.523*c.fermi_unit
        pa=math.pi*diffuseness
        xq=math.pi*q*diffuseness
        qr=q*radius
        try:
            sinh=math.sinh(xq)
        except OverflowError:
            sinh=math.inf
        ff=3*pa/(radius*radius+pa*pa)/(qr*sinh)
        ff*=_fma(pa*(1/math.tanh(xq)),math.sin(qr),-radius*math.cos(qr))
        t_weight=1-s12/2/e/mass-(s12/2/e)**2/q2
        l_weight=(1-s12/4/e/mass)**2
        phase=1/32/math.pi**2/s12*sqrt_lam*logq*logs
        amplitudes=[f(s12,s13,q2,ml*ml,mw*mw,alpha2,sw2) for f in arithmetic]
        return np.asarray([s12,s13,q2,t_weight,l_weight,phase,ff*ff,*amplitudes],dtype=np.float64)
    except (ValueError,OverflowError,ZeroDivisionError):
        return np.full(9,np.nan,dtype=np.float64)


def prediction(parameters, energy,n1,n2,n3, *,target,probe_pdg,constants,arithmetic,amplitude_constants,assume_free_nucleon=False):
    if parameters:
        raise ValueError('PhotonCOH has no continuous owning XML controls')
    coords=jnp.asarray([energy,n1,n2,n3],dtype=jnp.float64)
    valid=(jnp.all(jnp.isfinite(coords))&(energy>0)&(abs(n1)<=1)&
           (n2>=0)&(n2<=1)&(n3>=0)&(n3<=1))
    c=constants
    ml={12:c.electron_mass,14:c.muon_mass,16:c.tau_mass}.get(abs(probe_pdg),0.)

    def read():
        alpha2,sw2=amplitude_constants
        g=jax.pure_callback(lambda x:_geometry(x,target=target,ml=ml,c=c,arithmetic=arithmetic,
                                               alpha2=alpha2,sw2=sw2),
                            jax.ShapeDtypeStruct((9,),jnp.float64),coords,vmap_method='sequential')
        _,_,_,tw,lw,phase,ff,t,l=g
        amplitude=native.fused(t,tw,l*lw)
        factor=jnp.real(born.couplings(c.born).alpha)*target.Z**2*ff
        return amplitude*phase*factor

    value=jax.lax.cond(valid,read,lambda:jnp.asarray(jnp.nan))
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~jnp.isfinite(value),Status.UNQUALIFIED,
                     jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    return Prediction(value[None],status[None],status[None],jnp.full((1,),jnp.nan))
