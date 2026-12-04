"""Developing live AR wave preparation; no projection qualification yet.

The current arithmetic is the sealed direct implementation with the five
wavefunction evaluations factored out. Preparation is pure and parameterized;
call it inside the differentiated graph when energy, geometry or constants vary.
All supplied arrays must share the same physical input/construction identity.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status
from .coherent_ar import Result,_contract
from . import coherent_ar_nucleus as nucleus,coherent_ar_eikonal as eikonal
from .coherent_ar_bessel import j0_j1
from .coherent_ar_diagrams import diagram_polynomials
from .coherent_ar_current import form_factors,decay_vertex,delta_coupling,_integrate_two_panels


class Wavefields(NamedTuple):
    energy: object
    wave: object
    radial: object
    angular: object


def prepare(pion_energy,*,mass_number,charge,pion_mass,geometry,constants,normalization_rule):
    """Native spatial-grid wave/stencil fields at one live energy in fm^-1."""
    epi=jnp.asarray(pion_energy);rmax=geometry.radius_max;opt=constants.optical
    b=nucleus.sample_points(0.,rmax)[:,None];z=nucleus.sample_points(-rmax,rmax)[None,:]
    radius=jnp.sqrt(b*b+z*z);cosine=z/radius
    options=dict(mass_number=mass_number,charge=charge,geometry=geometry,pion_mass=pion_mass,
                 constants=opt,normalization_rule=normalization_rule)
    wave=lambda r,c:eikonal.element(r,c,epi,**options).value
    uwave=wave(radius,-cosine)
    dr=jnp.minimum(.0001,radius)
    dcos=jnp.where(cosine-.0001<=-1,cosine+1.-1e-12,
                   jnp.where(cosine+.0001>=1,1.-cosine-1e-12,.0001))
    radial=(wave(radius+dr,-cosine)-wave(radius-dr,-cosine))/(2*dr)
    angular=(wave(radius,-(cosine+dcos))-wave(radius,-(cosine-dcos)))/(2*dcos)
    return Wavefields(epi,uwave,radial,angular)


def hadronic_current(q,pion,fields,*,mass_number,charge,pion_mass,geometry,constants,
                     normalization_rule,current):
    """Raw current with explicitly live, matching pion-energy wavefields."""
    if current not in ('CC','NC'):raise ValueError('CC or NC required')
    c=constants;opt=c.optical;mn=opt.nucleon_mass;md=opt.delta_mass
    q0,q1,_,q3=q;epi,p1,p2,p3=pion;pp2=p1*p1+p2*p2+p3*p3;pp=jnp.sqrt(pp2)
    transverse2=p1*p1+p2*p2;transverse=jnp.sqrt(transverse2)
    qspace2=q1*q1+q3*q3;dot=q1*p1+q3*p3;qper2=jnp.maximum(qspace2-dot*dot/pp2,0.)
    qper=jnp.sqrt(qper2);qpar=dot/pp;rmax=geometry.radius_max
    b=nucleus.sample_points(0.,rmax)[:,None];z=nucleus.sample_points(-rmax,rmax)[None,:]
    radius=jnp.sqrt(b*b+z*z);cosine=z/radius
    uwave,radial,angular=fields.wave,fields.radial,fields.angular
    aa=1j*(radial-z/(radius*radius)*angular)*b/radius
    bb=1j*(radial*z+b*b/(radius*radius)*angular)/radius
    bj0,bj1=j0_j1(qper*b)
    # Branch-specific safe denominators retain native collinear limits.
    safeq=jnp.where(qper!=0,qper,1.);safet=jnp.where(transverse!=0,transverse2,1.)
    angular_factor=jnp.where(qper!=0,1j*bj1/safeq,1j*b/2.)
    dp1=(q1*(p1*p1*p3*p3+p2*p2*pp2)-q3*p1*p3*transverse2)/(pp2*safet)*aa*angular_factor+p1/pp*bb*bj0
    dp2=-p2*(p1*q1+p3*q3)/pp2*aa*angular_factor+p2/pp*bb*bj0
    dp3=-(q1*p1*p3-q3*transverse2)/pp2*aa*angular_factor+p3/pp*bb*bj0
    dp1=jnp.where(transverse==0,q1*aa*angular_factor,dp1)
    dp2=jnp.where(transverse==0,0j,dp2);dp3=jnp.where(transverse==0,bb*bj0,dp3)
    args=form_factors(q0*q0-qspace2,pion_mass=pion_mass,constants=c,current=current)
    args.update(I=1j,twoI=2j,mn=mn,mn2=mn*mn,mn3=mn**3,mdel=md,mdel2=md*md,mdel3=md**3,
                q0=q0,q02=q0*q0,q03=q0**3,q04=q0**4,q05=q0**5,q1=q1,q12=q1*q1,q13=q1**3,q14=q1**4,
                q3=q3,q32=q3*q3,q33=q3**3,q34=q3**4,ppi1d=dp1,ppi2d=dp2,ppi3d=dp3,bej0=bj0,uwavefunc=uwave)
    diagrams=diagram_polynomials(**args)
    dens=nucleus.density(radius,mass_number=mass_number,geometry=geometry,rule=normalization_rule).centres
    proton=dens*charge/mass_number;neutron=dens*(mass_number-charge)/mass_number
    pdsq=((q1+p1)**2+p2*p2+(q3+p3)**2)/4
    sd=(mn+q0)**2-pdsq;sc=(mn-q0)**2-pdsq
    dd=delta_coupling(sd,mn+q0,dens,epi,pp2,pion_mass=pion_mass,constants=c)
    dc=delta_coupling(sc,mn-q0,dens,epi,pp2,pion_mass=pion_mass,constants=c)
    nd=1./(sd-mn*mn+1j*mn*10/(1000*opt.hbar));nc=1./(sc-mn*mn+1j*mn*10/(1000*opt.hbar))
    fd=decay_vertex(epi,pp2,md,constants=c);fc=decay_vertex(-epi,pp2,md,constants=c)
    fnd=decay_vertex(epi,pp2,mn,constants=c);fnc=decay_vertex(-epi,pp2,mn,constants=c)
    mod=1. if current=='CC' else jnp.sqrt(2.);alp=3. if current=='CC' else 1.
    phase=jnp.exp(1j*qpar*z);delta_pref=mod*1j*(opt.fstar/pion_mass)/jnp.sqrt(3.)*phase*jnp.pi/(3*mn*mn*md*md)
    nuc_pref=-1j/mod*(c.axial_coupling/jnp.sqrt(2.)/c.pion_decay_constant)*phase*jnp.pi
    factors=jnp.stack((delta_pref*(alp*proton+neutron)*dd*fd,
                       delta_pref*(proton+alp*neutron)*dc*fc,
                       nuc_pref*neutron*nd*fnd,nuc_pref*proton*nc*fnc),axis=-1)
    weighted=diagrams*factors[...,None]
    summed=weighted[...,0,:]+weighted[...,1,:]+weighted[...,2,:]+weighted[...,3,:]
    int_z=_integrate_two_panels(summed,-rmax,rmax)*b
    value=_integrate_two_panels(int_z,0.,rmax)
    return jnp.where(fields.energy==epi,value,jnp.nan+0j)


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
        fields=prepare(q[0],mass_number=mass_number,charge=charge,pion_mass=pion_mass,geometry=geometry,constants=constants,normalization_rule=normalization_rule)
        j=hadronic_current(q,pion,fields,mass_number=mass_number,charge=charge,pion_mass=pion_mass,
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
