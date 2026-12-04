"""Developing Alvarez–Ruso five-fold density in its direct native units.

Input beam/lepton energies are GeV and angles radians. Output is per final
lepton energy and two solid angles, in 10^-38 cm²/(GeV sr²), matching the direct
AlvarezRusoCOHPiPDXSec::DXSec method. No coherent wrapper/total qualification yet.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status
from .coherent_ar_current import hadronic_current


class Electroweak(NamedTuple):
    gf_fermi_units: object
    cos_cabibbo: object
    cm38_conversion: object = 1e12


class Result(NamedTuple):
    value: object
    hadronic_current: object
    value_status: object
    gradient_status: object


def _contract(current,q,beam_energy,*,probe_sign):
    h=jnp.conj(current[:,None])*current[None,:]
    i=probe_sign*1j;q0,q1,_,q3=q
    t1=q1*(h[0,1]-i*h[0,2]+h[1,0]-h[1,3]+i*h[2,0]-i*h[2,3]-h[3,1]+i*h[3,2])
    t2=q3*(-h[0,0]+h[0,3]+h[1,1]-i*h[1,2]+i*h[2,1]+h[2,2]+h[3,0]-h[3,3])
    t3=2*beam_energy*(h[0,0]-h[0,3]-h[3,0]+h[3,3])
    t4=-q0*(h[0,0]-h[0,3]+h[1,1]-i*h[1,2]+i*h[2,1]+h[2,2]-h[3,0]+h[3,3])
    return jnp.real(8*beam_energy*(t1+t2+t3+t4))


def density(energy,lepton_energy,theta_lepton,theta_pion,relative_phi,*,
            mass_number,charge,current,probe_sign,lepton_mass,pion_mass,
            geometry,constants,electroweak,normalization_rule):
    """Raw direct five-fold density for one point; masses use fm^-1.

    Only intrinsic direct support is represented, not Interaction wrapper's
    additional phase-space check. Exact threshold and collinear derivatives are
    outside this raw scope. All numerical/derivative statuses remain unqualified.
    """
    if (not isinstance(mass_number,int) or mass_number<2 or not isinstance(charge,int)
            or not 0<=charge<=mass_number):
        raise ValueError('Integer nuclear A/Z required')
    if current not in ('CC','NC') or probe_sign not in (-1,1):
        raise ValueError('Explicit weak current and signed neutrino required')
    if current=='NC':
        # A nonzero supplied NC lepton mass would differ from SetFlavour.
        ml=jnp.asarray(lepton_mass)
        mass_valid=ml==0
    else:
        ml=jnp.asarray(lepton_mass);mass_valid=ml>=0
    flat=jax.tree_util.tree_leaves((constants,electroweak,geometry))
    finite=jnp.all(jnp.stack([jnp.all(jnp.isfinite(jnp.asarray(x))) for x in flat]))
    finite &= jnp.all(jnp.isfinite(jnp.asarray([energy,lepton_energy,theta_lepton,theta_pion,relative_phi,ml,pion_mass])))
    positive=jnp.all(jnp.asarray(constants.optical)>0)
    positive &= (constants.axial_mass_nucleon_GeV>0)&(constants.vector_mass_nucleon_GeV>0)
    positive &= (constants.axial_mass_delta_GeV>0)&(constants.vector_mass_delta_GeV>0)
    positive &= (constants.pion_decay_constant>0)&(constants.ca5_b>0)
    positive &= (geometry.radius>0)&(geometry.radius_max>0)&(geometry.diffuseness>=0)&(geometry.mean_radius_squared>=0)
    valid=finite&mass_valid&positive&(energy>0)&(pion_mass>0)
    valid &= (theta_lepton>=0)&(theta_lepton<=jnp.pi)&(theta_pion>=0)&(theta_pion<=jnp.pi)
    hb=constants.optical.hbar;e=energy/hb;el=lepton_energy/hb
    support=(e>=pion_mass+ml)&(el>=ml)&(e-el>=pion_mass)
    # Evaluate a regular interior chart for inactive states; selection retains
    # native zeros without differentiating square roots of rejected energies.
    ee=jnp.where(support,e,pion_mass+ml+2.)
    ll=jnp.where(support,el,ml+.5)
    kl=jnp.sqrt(jnp.maximum(ll*ll-ml*ml,0.));epi=ee-ll
    kp=jnp.sqrt(jnp.maximum(epi*epi-pion_mass*pion_mass,0.))
    q=jnp.asarray([epi,-kl*jnp.sin(theta_lepton),0.,ee-kl*jnp.cos(theta_lepton)])
    pion=jnp.asarray([epi,kp*jnp.sin(theta_pion)*jnp.cos(relative_phi),
                     kp*jnp.sin(theta_pion)*jnp.sin(relative_phi),kp*jnp.cos(theta_pion)])
    transfer=jnp.sum((q[1:]-pion[1:])**2)
    support &= transfer<=(2./hb)**2
    regular=(kp>0)&(kl>0)
    def calculate(_):
        j=hadronic_current(q,pion,mass_number=mass_number,charge=charge,pion_mass=pion_mass,
                           geometry=geometry,constants=constants,normalization_rule=normalization_rule,current=current)
        amp=_contract(j,q,ee,probe_sign=probe_sign)
        factor=.5*electroweak.gf_fermi_units**2
        if current=='CC':factor*=electroweak.cos_cabibbo**2
        value=factor/8.*kl*kp/ee/(32*jnp.pi**4*jnp.pi)*amp*electroweak.cm38_conversion/hb
        return value,j
    value,j=jax.lax.cond(support&regular,calculate,
                         lambda _: (jnp.asarray(0.),jnp.zeros(4,dtype=jnp.complex128)),operand=None)
    status=jnp.where(~valid,Status.INVALID_INPUT,
                      jnp.where(~support,Status.PHYSICAL_ZERO,
                      jnp.where(regular&jnp.isfinite(value)&jnp.all(jnp.isfinite(j)),Status.OK,Status.UNQUALIFIED)))
    accepted=(status==Status.OK)|(status==Status.PHYSICAL_ZERO)
    return Result(jnp.where(accepted,value,jnp.nan),j,
                  status,jnp.where(accepted,Status.UNQUALIFIED,status))
