"""Free-target Rosenbluth measure, preserving the native massless formula.

Native RosenbluthPXSec uses a massless scattering formula even for a charged
lepton. This adapter is restricted to electron/positron and free p/n. It does
not turn the elastic delta measure in (Eprime,cosine) into a point density.
"""
from __future__ import annotations
from typing import NamedTuple
import jax.numpy as jnp
import numpy as np
from .elastic_form_factors import elastic_form_factors


class ElasticMeasure(NamedTuple):
    outgoing_energy: object
    dsigma_dcosine: object  # GeV^-2 per unit cosine, azimuth integrated
    valid: object


def elastic_energy(energy, cosine, mass, lepton_mass=.0005109989461):
    """Physical free-target two-body outgoing energy, positive elastic root."""
    p2=energy**2-lepton_mass**2
    numerator=(energy+mass)*(mass*energy+lepton_mass**2)+p2*cosine*jnp.sqrt(mass**2-lepton_mass**2*(1-cosine**2))
    return numerator/((energy+mass)**2-p2*cosine**2)


def q2_from_cosine(energy, cosine, mass, lepton_mass=.0005109989461):
    return 2*mass*(energy-elastic_energy(energy,cosine,mass,lepton_mass))


def native_em_q2_limits(energy,mass,lepton_mass=.0005109989461,q2_min=.02,*,recoil_mass=None):
    """Pinned electromagnetic::InelQ2Lim_W with explicit recoil mass.

    This native support prescription differs slightly from exact two-body
    kinematics. Keep its identity distinct from the physical angle projection.
    """
    if recoil_mass is None:
        recoil_mass = mass
    s=mass**2+2*mass*energy+lepton_mass**2
    c=.5*(s-mass**2-lepton_mass**2)/s
    a=s+lepton_mass**2-recoil_mass**2
    discriminant = a*a-4*s*lepton_mass**2
    b = jnp.where(discriminant > 0, jnp.sqrt(jnp.where(discriminant > 0, discriminant, 1.)), 0.)
    low=jnp.maximum(jnp.maximum(-lepton_mass**2+c*(a-b),0.),q2_min)
    high=jnp.maximum(-lepton_mass**2+c*(a+b),0.)
    return low,high


def rosenbluth_contraction(energy, q2, mass, form_factors, *, proton, alpha):
    """Elementary massless Rosenbluth factor at fixed hit-rest energy."""
    ep = energy-q2/(2*mass)
    sh = q2/(4*energy*ep)
    tau = q2/(4*mass**2)
    ge, gm = (form_factors[..., 0], form_factors[..., 1]) if proton else (form_factors[..., 2], form_factors[..., 3])
    return 4*jnp.pi*alpha**2*ep/(energy*q2**2)*((1-sh)*(ge**2+tau*gm**2)/(1+tau)+2*tau*sh*gm**2)


def rosenbluth_dq2(energy, q2, mass, form_factors, *, proton: bool,
                    alpha, scale=1., assume_free_nucleon: bool = False,
                    lepton_mass=.0005109989461, q2_min=.02, check_kinematics: bool = True):
    """dσ/dQ² in GeV^-4; physical forbidden q2 is zero, malformed input NaN.

    Native kIAssumeFreeNucleon returns before QEL-EM-XSecScale. An actual free
    p/n target without that flag retains scale. Checked evaluation preserves the
    native cut and massive-lepton limits. Only the explicit unchecked kernel
    exposes the Q²=0 Coulomb singularity and an unqualified massless backward
    endpoint (NaN). Negative scales are outside this physical adapter domain.
    """
    energy,q2,mass = map(jnp.asarray,(energy,q2,mass))
    qmax = 4*energy**2/(1+2*energy/mass)
    support = (q2>0)&(q2<qmax)
    if check_kinematics:
        low,high=native_em_q2_limits(energy,mass,lepton_mass,q2_min)
        threshold=lepton_mass+.5*lepton_mass**2/mass
        support=support&(q2>=low)&(q2<=high)&(energy>threshold)
    safeq = jnp.where(support,q2,qmax/2)
    # Cancel epsilon's backward-angle infinity analytically.
    result = rosenbluth_contraction(energy,safeq,mass,form_factors,proton=proton,alpha=alpha)
    if not assume_free_nucleon:
        result = result*scale
    result = jnp.where(support,result,0.)
    valid = (jnp.isfinite(energy)&jnp.isfinite(q2)&jnp.isfinite(mass)
             &(energy>=lepton_mass)&(energy>0)&(mass>0)&(q2>=0)&jnp.isfinite(alpha)&(alpha>0)
             &jnp.isfinite(scale)&(scale>=0)&jnp.all(jnp.isfinite(form_factors),axis=-1))
    # Native backward-angle expression is 0*infinity at exactly qmax. The
    # algebraic continuation above is not promoted as native endpoint parity.
    if not check_kinematics:
        result=jnp.where(q2==0,jnp.inf,jnp.where(q2==qmax,jnp.nan,result))
    valid=valid&jnp.isfinite(lepton_mass)&(lepton_mass>=0)&jnp.isfinite(q2_min)&(q2_min>=0)
    return jnp.where(valid,result,jnp.nan)


def rosenbluth_elastic_measure(model, p, energy, cosine, mass, *, proton: bool,
                               alpha, scale=1., q2_min=.02, lepton_mass=.0005109989461, **form_factor_options):
    """Return δ(Eprime-Eelastic) dσ/dcosine, never an ordinary 2D density."""
    q2=q2_from_cosine(energy,cosine,mass,lepton_mass)
    ep=elastic_energy(energy,cosine,mass,lepton_mass)
    ff=elastic_form_factors(model,p,q2,mass,**form_factor_options)
    momentum=jnp.sqrt(energy**2-lepton_mass**2);outgoing=jnp.sqrt(ep**2-lepton_mass**2)
    dqdc=2*mass*momentum*outgoing**2/((energy+mass)*outgoing-momentum*cosine*ep)
    value=rosenbluth_dq2(energy,q2,mass,ff,proton=proton,alpha=alpha,scale=scale,lepton_mass=lepton_mass,q2_min=q2_min)*dqdc
    valid=(jnp.isfinite(cosine)&(cosine>=-1)&(cosine<=1)&(energy>lepton_mass)
           &(mass>0)&(q2_min>=0)&jnp.isfinite(ep)&jnp.isfinite(value))
    value=jnp.where(q2>=q2_min,value,0.)
    return ElasticMeasure(ep,jnp.where(valid,value,jnp.nan),valid)


def rosenbluth_bin(model, p, energy, ep_lower, ep_upper, cosine_lower,
                    cosine_upper, mass, *, proton: bool, alpha, scale=1.,
                    q2_min=0.02, order: int=64, lepton_mass=.0005109989461, **form_factor_options):
    """Integrate the elastic measure over an Eprime/cosine rectangle (GeV^-2).

    Integrating in Q² exposes all moving endpoints to AD. Derivatives at equal
    competing boundaries are one-sided numerical conventions, not certified
    two-sided derivatives. A finite positive Q² cut avoids the forward pole.
    """
    if order<2:
        raise ValueError("Quadrature order must be >= 2")
    native_lo,native_hi=native_em_q2_limits(energy,mass,lepton_mass,q2_min)
    lo=jnp.maximum(jnp.maximum(native_lo,2*mass*(energy-ep_upper)),q2_from_cosine(energy,cosine_upper,mass,lepton_mass))
    hi=jnp.minimum(jnp.minimum(2*mass*(energy-ep_lower),q2_from_cosine(energy,cosine_lower,mass,lepton_mass)),native_hi)
    width=jnp.maximum(hi-lo,0.)
    x,w=np.polynomial.legendre.leggauss(order)
    q2=lo+0.5*width*(jnp.asarray(x)+1)
    ff=elastic_form_factors(model,p,q2,mass,**form_factor_options)
    values=rosenbluth_dq2(energy,q2,mass,ff,proton=proton,alpha=alpha,scale=scale,lepton_mass=lepton_mass,q2_min=q2_min)
    total=jnp.where(width>0,0.5*width*jnp.dot(jnp.asarray(w),values),0.)
    valid=(jnp.isfinite(energy)&jnp.isfinite(mass)&jnp.isfinite(ep_lower)
           &jnp.isfinite(ep_upper)&jnp.isfinite(cosine_lower)&jnp.isfinite(cosine_upper)
           &jnp.isfinite(lepton_mass)&(lepton_mass>=0)&jnp.isfinite(q2_min)
           &jnp.isfinite(lo)&jnp.isfinite(hi)&jnp.isfinite(width)
           &(energy>lepton_mass)&(mass>0)&(ep_lower<=ep_upper)&(cosine_lower>=-1)
           &(cosine_upper<=1)&(cosine_lower<=cosine_upper)&(q2_min>0)
           &jnp.isfinite(alpha)&(alpha>0)&jnp.isfinite(scale)&(scale>=0)
           &jnp.all(jnp.isfinite(jnp.stack(tuple(p.values())))))
    return jnp.where(valid,total,jnp.nan)
