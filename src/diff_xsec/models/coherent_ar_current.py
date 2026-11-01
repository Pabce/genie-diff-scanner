"""Developing native Alvarez–Ruso hadronic current; not yet qualified.

The current includes direct/crossed Delta and nucleon diagrams, the native
finite-difference wavefunction stencil and the two-panel spatial contraction.
All masses/energies here are fm^-1 except the named GeV form-factor masses.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from . import coherent_ar_nucleus as nucleus,coherent_ar_eikonal as eikonal
from .coherent_ar_bessel import j0_j1
from .coherent_ar_diagrams import diagram_polynomials


class Constants(NamedTuple):
    optical: eikonal.Constants
    axial_mass_nucleon_GeV: object
    vector_mass_nucleon_GeV: object
    axial_mass_delta_GeV: object
    vector_mass_delta_GeV: object
    axial_coupling: object
    ca5_a: object
    ca5_b: object
    pion_decay_constant: object
    sin_weinberg: object


def form_factors(q_squared,*,pion_mass,constants,current):
    c=constants;mn=c.optical.nucleon_mass;md=c.optical.delta_mass;hb=c.optical.hbar
    t=q_squared*hb*hb;nc=1.-2*c.sin_weinberg*c.sin_weinberg if current=='NC' else 1.
    cv3=2.05/(1.-t/c.vector_mass_delta_GeV**2)**2*nc;cv4=-mn/md*cv3
    ca5=1.2*(1.-c.ca5_a*t/(c.ca5_b-t))/(1.-t/c.axial_mass_delta_GeV**2)**2
    ca4=-ca5/4.;ca6=ca5*mn*mn/(pion_mass*pion_mass-t/(hb*hb))
    q=-t;tau=q/(4*(mn*hb)**2)
    gep=1./(1.+3.253*q+1.422*q**2+.08582*q**3+.3318*q**4-.09371*q**5+.01076*q**6)
    gmp=2.793/(1.+3.104*q+1.428*q**2+.1112*q**3-.006981*q**4+.0003705*q**5-7.063e-6*q**6)
    gen=(1.913*.942*tau)/(1.+4.61*tau)/(1.+q/c.vector_mass_nucleon_GeV**2)**2
    gmn=-1.913/(1.+3.043*q+.8548*q**2+.6806*q**3-.1287*q**4+.008912*q**5)
    f1=((gep-gen)+tau*(gmp-gmn))/(1.+tau)*nc
    f2=((gmp-gmn)-(gep-gen))/(1.+tau)*nc
    fa=c.axial_coupling/(1.+q/c.axial_mass_nucleon_GeV**2)**2
    fp=2*(mn*hb)**2/((pion_mass*hb)**2+q)*fa/mn
    return dict(C3v=cv3,C4v=cv4,C5v=0.,C5a=ca5,C4a=ca4,C6a=ca6,F1=f1,F2=f2,FA=fa,FP=fp)


def decay_vertex(pion_energy,pion_momentum_squared,mass,*,constants):
    c=constants.optical;lam4=(1./c.hbar)**4
    off=(pion_energy+c.nucleon_mass)**2-pion_momentum_squared-mass*mass
    return lam4/(lam4+off*off)


def _delta_imaginary(density,energy,mpi,c):
    # This current helper intentionally differs from the eikonal Deltamed.
    hb=c.hbar;en=jnp.minimum(energy,mpi+.315/hb)
    def cc(a,b,d,e):
        x=e/mpi-1.
        return a*x*x+b*x+d
    cq=cc(-5.19,15.35,2.06,en)/(1000*hb)
    ca2=cc(1.06,-6.64,22.66,en)/(1000*hb)
    ca3=jnp.where(en<=mpi+.085/hb,
                  cc(-13.46,46.17,-20.34,mpi+.085/(1000*hb))/85.*(en-mpi),
                  cc(-13.46,46.17,-20.34,en)/(1000*hb))
    alpha=cc(.382,-1.322,1.466,en);beta=cc(-.038,.204,.613,en)
    ratio=density/c.rho0
    return -(cq*ratio**alpha+ca2*ratio**beta+ca3*ratio**(2*beta))


def delta_coupling(s,energy,density,pion_energy,pion_momentum_squared,*,pion_mass,constants):
    c=constants.optical;mn=c.nucleon_mass;md=c.delta_mass;mpi=pion_mass
    active=(s>=(mn+mpi)**2)&(energy>=0)
    ss=jnp.where(active,s,(mn+mpi+1.)**2);w=jnp.sqrt(ss)
    q=jnp.sqrt(((ss-mpi*mpi-mn*mn)**2-4*mpi*mpi*mn*mn)/ss)/2.
    pf=jnp.cbrt(1.5*jnp.pi*jnp.pi*density)
    r=q/jnp.where(pf>0,pf,1.);inv=pf/q
    suppression=jnp.where(q>pf,1.-2./(5.)*inv**2+9./35*inv**4-2./21*inv**6,
                           34./35*r-22./105*r*r*r)
    width=1./(6*jnp.pi)*(c.fstar/mpi)**2*mn/w*q**3*suppression
    real=.04/c.hbar*(density/c.rho0);imaginary=_delta_imaginary(density,pion_energy,mpi,c)
    off=decay_vertex(pion_energy,pion_momentum_squared,md,constants=constants)
    value=1./((w-md+off*off*(1j*width)/2-real-1j*imaginary)*(w+md))
    return jnp.where(s<(mn+mpi)**2,1./(s-md*md)+0j,jnp.where(energy<0,0j,value))


def _integrate_two_panels(values,lower,upper):
    """Contract sample axis -2 in literal RG202D pair/accumulation order."""
    _,weights=nucleus.native_rule20()
    def body(index,carry):
        panel=index//10;j=index%10
        return carry+weights[j]*(values[...,panel*20+j,:]+values[...,panel*20+19-j,:])
    initial=jnp.zeros_like(values[...,0,:])
    return jax.lax.fori_loop(0,20,body,initial)*.5*(upper-lower)/2.


def hadronic_current(q,pion,*,mass_number,charge,pion_mass,geometry,constants,
                     normalization_rule,current):
    """Raw four-current; q/pion arrays are (energy,px,py,pz), one point."""
    if current not in ('CC','NC'):raise ValueError('CC or NC required')
    c=constants;opt=c.optical;mn=opt.nucleon_mass;md=opt.delta_mass
    q0,q1,_,q3=q;epi,p1,p2,p3=pion;pp2=p1*p1+p2*p2+p3*p3;pp=jnp.sqrt(pp2)
    transverse2=p1*p1+p2*p2;transverse=jnp.sqrt(transverse2)
    qspace2=q1*q1+q3*q3;dot=q1*p1+q3*p3;qper2=jnp.maximum(qspace2-dot*dot/pp2,0.)
    qper=jnp.sqrt(qper2);qpar=dot/pp;rmax=geometry.radius_max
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
    return _integrate_two_panels(int_z,0.,rmax)
