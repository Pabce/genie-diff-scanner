"""Raw Born weak amplitudes used by GENIE's high-energy lepton models.

The complex-mass prescription uses explicit native constants and PDG widths,
not the XML weak-angle/coupling controls of the low-energy lepton models.
These helpers do not qualify GLRES/HENuEl densities or their radiative measure.
"""
from typing import NamedTuple
import jax.numpy as jnp


class Constants(NamedTuple):
    fermi_constant:float
    mass_w:float
    mass_z:float
    width_w:float
    width_z:float


class Couplings(NamedTuple):
    mw2:object
    mz2:object
    sw2:object
    cw2:object
    alpha:object
    gae:object
    gbe:object
    gav:object


NAMES=('CCR','CCV','CCRNC','CCVNC','NCVnu','NCVnubar')


def couplings(constants):
    """Native complex squared masses have positive imaginary widths."""
    c=constants
    mw2=c.mass_w*c.mass_w+1j*c.width_w*c.mass_w
    mz2=c.mass_z*c.mass_z+1j*c.width_z*c.mass_z
    sw2=1.-mw2/mz2;cw2=1.-sw2
    alpha=jnp.sqrt(2.)*c.fermi_constant/jnp.pi*mw2*sw2
    return Couplings(mw2,mz2,sw2,cw2,alpha,-.5+2.*sw2,-.5,.5)


def rho2(z):
    return jnp.real(z)*jnp.real(z)+jnp.imag(z)*jnp.imag(z)


def triangle(a,b,c):
    return a*a+b*b+c*c-2*a*b-2*a*c-2*b*c


def s_invariant(incoming_mass,energy):
    return 2.*incoming_mass*energy+incoming_mass*incoming_mass


def t_invariant(incoming_mass,outgoing_mass,s,cosine):
    mi2=incoming_mass*incoming_mass;mo2=outgoing_mass*outgoing_mass
    return ((jnp.sqrt(triangle(s,0.,mi2)*triangle(s,mo2,0.))*cosine+mi2*mo2)/s+mi2+mo2-s)/2.


def u_invariant(incoming_mass,outgoing_mass,s,t):
    return incoming_mass*incoming_mass+outgoing_mass*outgoing_mass-s-t


def phase_bounds(incoming_mass,outgoing_mass,energy):
    """Native bounds on outgoing-neutrino energy divided by incoming energy."""
    mi=incoming_mass;difference=outgoing_mass*outgoing_mass-mi*mi
    return (mi/(mi+2.*energy)+difference/2./energy/(mi+2.*energy),
            1.-difference/2./energy/mi)


def in_phase_space(incoming_mass,outgoing_mass,energy,outgoing_energy):
    lower,upper=phase_bounds(incoming_mass,outgoing_mass,energy)
    fraction=outgoing_energy/energy
    return (fraction>=lower)&(fraction<=upper)


def matrix_elements(s,t,incoming_mass,outgoing_mass,*,constants):
    """Return the six native squared-amplitude expressions, before clipping.

    Final axis follows NAMES. These low-level algebraic helpers accept explicit
    invariants; physical support and input/status checking belong to consumers.
    """
    c=couplings(constants);u=u_invariant(incoming_mass,outgoing_mass,s,t)
    ts=(t-outgoing_mass*outgoing_mass)*(t-incoming_mass*incoming_mass)
    ss=(s-outgoing_mass*outgoing_mass)*(s-incoming_mass*incoming_mass)
    ccr=ts*rho2(c.alpha/c.sw2/(s-c.mw2))
    ccv=ss*rho2(c.alpha/c.sw2/(t-c.mw2))
    weak_a=c.gav*(c.gae+c.gbe)/(u-c.mz2)/c.cw2/c.sw2
    weak_b=c.gav*(c.gae-c.gbe)/(u-c.mz2)/c.cw2/c.sw2
    ccrnc=rho2(c.alpha)*(ts*rho2(weak_a+1./(s-c.mw2)/c.sw2)+ss*rho2(weak_b))
    ccvnc=rho2(c.alpha)*(ts*rho2(weak_b)+ss*rho2(weak_a+1./(t-c.mw2)/c.sw2))
    ncvnu=rho2(c.alpha)*(ts*rho2(weak_b)+ss*rho2(weak_a))
    # Preserve the separate /|sw2|² position in the antineutrino expression.
    antinu_b=c.gav*(c.gae+c.gbe)/(u-c.mz2)/c.cw2
    ncvnubar=rho2(c.alpha)*(ts*rho2(antinu_b)/rho2(c.sw2)+ss*rho2(weak_b))
    return jnp.stack((ccr,ccv,ccrnc,ccvnc,ncvnu,ncvnubar),axis=-1)
