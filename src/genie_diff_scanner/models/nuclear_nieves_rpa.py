"""Developing literal Nieves RPA dependencies; no numerical qualification.

GENIE b230cbdd NievesQELCCPXSec, adapted by GENIE from the Valencia routines.
Complex logarithm branches and asymptotic expansion interfaces are retained;
removable value limits remain explicit derivative ties.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .nuclear_nieves_tensor import imaginary_lindhard


class DeltaConstants(NamedTuple):
    nucleon: float=4.7592
    delta: float=6.2433
    pion: float=.7045
    coupling: float=2.13


class ComplexResult(NamedTuple):
    value: object
    valid: object
    tie: object


def _real_sum(q, p, k, m):
    """Combine the two energy signs before evaluating their Fermi logs."""
    q2 = (q - p) * (q + p)
    ef = jnp.hypot(m, k)
    d = jnp.sqrt(1 - 4 * m * m / q2)
    energy = jnp.array([q, -q])
    signs = jnp.array([1., -1.])
    fermi_offset = k*k/(ef+m)
    a = ((q2 + 2*m*energy) + 2*fermi_offset*energy)[:,None] + 2*k*p*signs
    b = 2 * ef + energy

    # The odd logarithm cancels between q and -q. For the remaining
    # logarithm, Y+Y- = (m/q2)^4 times the four Fermi factors.
    # E_F² d² - (2m²p/q²)² + k². Factor the density-independent
    # term so the vacuum on-shell resonance cancels before evaluation.
    vacuum = m*m*((q2-2*m*q)/q2)*((q2+2*m*q)/q2)
    y_center = k*k*(1+d*d) + vacuum
    y_half_gap = 2 * k * ef * d
    # Y± = y_center ± y_half_gap. The selected magnitude remains
    # strictly positive even when y_center cancels near vanishing kF.
    sigma = jnp.where(y_center >= 0., 1., -1.)
    y_large_abs = jnp.abs(y_center) + y_half_gap
    constant = 4 * (jnp.log(m) - jnp.log(-q2)) - 2 * jnp.log(y_large_abs)

    # Rationalize a small log coefficient using
    # (2EF±q)^2 - (p*d)^2 = A+*A-/q2.
    base = b[:, None] * signs / p
    coefficient = base - sigma * d
    conjugate = base + sigma * d
    rationalize = jnp.abs(coefficient) < jnp.abs(conjugate)
    denominator = jnp.where(rationalize, conjugate, 1.)
    rationalized = jnp.prod(a, axis=1)[:, None] / (q2 * p * p * denominator)
    coefficient = jnp.where(rationalize, rationalized, coefficient)
    zero = a == 0
    continuous_limit = zero & rationalize
    logs = jnp.log(jnp.where(continuous_limit, 1., jnp.abs(a)))
    value = m * m / (2 * jnp.pi**2) * (
        -4 * jnp.arcsinh(k / m) + jnp.sum(coefficient * logs) - sigma * d * constant
    )
    return value, jnp.any(zero)


def relativistic_lindhard(q0,momentum,kf,mass,*,hbarc,is_neutrino):
    """Native real Lindhard sum plus twice the symmetric imaginary part."""
    data=jnp.asarray((q0,momentum,kf,mass,hbarc))
    if data.shape!=(5,):raise ValueError('Scalar Lindhard inputs required')
    valid=jnp.all(jnp.isfinite(data))&(momentum>jnp.abs(q0))&(kf>=0)&(mass>0)&(hbarc>0)
    x=jnp.where(valid,data,jnp.asarray((.1,.6,.22,.94,.197)))
    q,dq,k,m,h=x
    real, tie = jax.lax.cond(k > 0, lambda _: _real_sum(q, dq, k, m),
                             lambda _: (jnp.zeros_like(q), jnp.asarray(False)), None)
    im=imaginary_lindhard(q,dq,k,k,m,is_neutrino=is_neutrino)
    value=real+2j*im.imaginary;valid=valid&im.valid&jnp.isfinite(value)
    return ComplexResult(jnp.where(valid,value,jnp.nan+1j*jnp.nan),valid,valid & (im.tie | tie))


def _width(invariant,constants):
    m,md,mpi,f=constants;threshold=(m+mpi)**2
    def open_width(s):
        expanded=s*s+mpi**4+m**4-2*(s*mpi*mpi+s*m*m+mpi*mpi*m*m)
        # An already-open invariant can round the expanded threshold
        # radicand to zero. The factored Källén polynomial keeps the
        # positive width and its tangent finite on that same branch.
        positive_rounding=(s>threshold)&(expanded<=0.)
        factored=(s-threshold)*(s-(m-mpi)**2)
        radicand=jnp.where(positive_rounding,factored,expanded)
        root=jnp.sqrt(s);q=jnp.sqrt(radicand)/(2*root)
        return (1/3)*(1/(4*jnp.pi))*f*f*q**3/root*(m+jnp.sqrt(m*m+q*q))/(mpi*mpi)
    return jax.lax.cond(invariant>threshold,open_width,lambda _:jnp.asarray(0.),invariant)


def _p_zeta(z):
    """Three native complex branches; exact interfaces remain explicit."""
    def logarithmic(z):
        endpoint = (z == 1) | (z == -1)
        safe = jnp.where(endpoint, jnp.asarray(2., dtype=z.dtype), z)
        return z + (1 - z) * (1 + z) * jnp.log((safe + 1) / (safe - 1)) / 2

    return jax.lax.cond(jnp.abs(z)>50,
        lambda z:2/(3*z)+2/(15*z*z*z),
        lambda z:jax.lax.cond(jnp.abs(z)<1e-2,
            lambda z:2*z-(2/3)*z*z*z-1j*jnp.pi/2*(1-z*z),
            logarithmic,z),z)


def delta_lindhard(q0,momentum,density,kf,*,hbarc,constants=DeltaConstants()):
    """Native Delta-hole function; its three masses are literal fm^-1 inputs."""
    data=jnp.asarray((q0,momentum,density,kf,hbarc,*constants))
    if data.shape!=(9,):raise ValueError('Scalar Delta-Lindhard inputs required')
    valid=jnp.all(jnp.isfinite(data))&(momentum>0)&(density>=0)&(kf>0)&(hbarc>0)&jnp.all(jnp.asarray(constants)>0)
    x=jnp.where(valid,data,jnp.asarray((.1,.6,.1,.22,.197,*DeltaConstants())))
    q0,dq,rho,kf,h,m,md,mpi,f=x;constants=DeltaConstants(m,md,mpi,f)
    q=q0/h;p=dq/h;k=kf/h;ef=jnp.sqrt(m*m+.6*k*k)
    invariant=m*m+q*q-p*p+2*q*ef;reverse=m*m+q*q-p*p-2*q*ef
    width=_width(invariant,constants);width_reverse=_width(reverse,constants)
    z=md/(p*k)*(q-p*p/(2*md)-(md-m)+1j*width/2)
    zp=md/(p*k)*(-q-p*p/(2*md)-(md-m)+1j*width_reverse/2)
    value=(2/3)*rho*md/(p*k)*(_p_zeta(z)+_p_zeta(zp))*f*f*h*h
    valid=valid&jnp.isfinite(value)
    tie=(invariant==(m+mpi)**2)|(reverse==(m+mpi)**2)|(jnp.abs(z)==50)|(jnp.abs(z)==1e-2)|(jnp.abs(zp)==50)|(jnp.abs(zp)==1e-2)
    tie |= (z == 1) | (z == -1) | (zp == 1) | (zp == -1)
    return ComplexResult(jnp.where(valid,value,jnp.nan+1j*jnp.nan),valid,valid&tie)


class Polarization(NamedTuple):
    coefficients: object
    imaginary: object
    t0: object
    r00: object
    valid: object
    tie: object


def integration_interfaces(q0,momentum,kf,hbarc,*,delta_constants=DeltaConstants()):
    """Signed margins of the Delta complex branches at fixed transfer.

    The analytic Fermi log roots and Delta width openings are already
    supplied by the angular geometry. This helper adds the remaining
    complex magnitude interfaces without duplicating those roots.
    """
    d=momentum
    regular=(d-q0)*(d+q0)>0
    m,md,mpi,_=delta_constants
    p=d/hbarc
    k=kf/hbarc
    q=jnp.array([-q0,q0])/hbarc
    ef=jnp.sqrt(m*m+.6*k*k)
    invariant=m*m+q*q-p*p+2*q*ef
    wd=jax.vmap(lambda s:_width(s,delta_constants))(invariant)
    prefactor=md/jnp.where((p>0)&(k>0),p*k,1.)
    real=q-p*p/(2*md)-(md-m)
    magnitude_squared=prefactor**2*(real**2+wd**2/4)
    output=jnp.concatenate((magnitude_squared-50.**2,magnitude_squared-1e-4))
    return jnp.where(regular,output,jnp.ones_like(output))


def polarization(q0,momentum,density,central_density,kf_initial,kf_final,mass,*,
                 hbarc,pion_mass,is_neutrino,delta_constants=DeltaConstants()):
    """Native CNCTCLimUcalc for explicit nuclear densities/ordered kF pair.

    density and central_density are per-volume A*rho(r), in fm^-3. The species
    inputs preserve CNCTCL's prior initial/final ordering before relLindhardIm's
    sign-dependent swap. This function neither applies the positive-imU veto
    nor performs the owning RPA=false reset; those are tensor-call policies.
    """
    data=jnp.asarray((q0,momentum,density,central_density,kf_initial,kf_final,mass,hbarc,pion_mass))
    if data.shape!=(9,):raise ValueError('Scalar nuclear polarization inputs required')
    valid=jnp.all(jnp.isfinite(data))&(momentum>jnp.abs(q0))&(density>=0)&(central_density>0)&(kf_initial>=0)&(kf_final>=0)&(mass>0)&(hbarc>0)&(pion_mass>0)
    x=jnp.where(valid,data,jnp.asarray((.1,.6,.1,.16,.22,.22,.94,.197,.139)))
    q,dq,rho,rho0,first,second,m,h,mpi=x
    imaginary=imaginary_lindhard(q,dq,first,second,m,is_neutrino=is_neutrino)
    kf=(1.5*jnp.pi*jnp.pi*rho)**(1/3)*h
    def active(_):
        rel=relativistic_lindhard(q,dq,kf,m,hbarc=h,is_neutrino=is_neutrino)
        delta=delta_lindhard(q,dq,rho,kf,hbarc=h,constants=delta_constants)
        return rel.value,delta.value,rel.valid&delta.valid,rel.tie|delta.tie
    rel,delta,regular,tie=jax.lax.cond(imaginary.imaginary<0,active,
        lambda _:(jnp.asarray(0j),jnp.asarray(0j),jnp.asarray(True),jnp.asarray(False)),None)
    q2=q*q-dq*dq;fp=(.33*rho/rho0+.45*(1-rho/rho0))*(.380/h)
    vt=.08*4*jnp.pi/(mpi*mpi)*(2*((6.25-.5929)/(6.25-q2))**2*dq*dq/(q2-.5929)+.63)
    vl=.08*4*jnp.pi/(mpi*mpi)*(((1.44-mpi*mpi)/(1.44-q2))**2*dq*dq/(q2-mpi*mpi)+.63)
    coefficients=jnp.asarray((1/jnp.abs(1-fp*rel/(h*h))**2,
        1/jnp.abs(1-(rel+delta)*vt)**2,1/jnp.abs(1-(rel+delta)*vl)**2))
    valid=valid&imaginary.valid&regular&jnp.all(jnp.isfinite(coefficients))
    tie=valid&(tie|imaginary.tie|(imaginary.imaginary==0))
    return Polarization(jnp.where(valid,coefficients,jnp.nan),jnp.where(valid,imaginary.imaginary,jnp.nan),
        jnp.where(valid,imaginary.t0,jnp.nan),jnp.where(valid,imaginary.r00,jnp.nan),valid,tie)
