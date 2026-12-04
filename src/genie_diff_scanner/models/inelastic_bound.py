"""Scanner-compatible RES/DIS at a specified bound-nucleon state.

No radial/angular averaging here. Phase space uses the off-shell mass; native
RES amplitudes and DIS photon/leptonic factors use the PDG mass separately.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.models import res_em,dis_em,nuclear_c12
from genie_diff_scanner.models.inelastic_common import mass
from genie_diff_scanner.models.tensor_em import GEV2_TO_NB


class NuclearDIS(NamedTuple):
    x_cap: float = .75
    deuterium_scale: float = .985
    deuterium_polynomial: tuple = (1.,.422,-2.745,7.570,-10.335,5.422)
    a0: float = 1.096
    a1: float = -.364
    exponential_scale: float = -.278
    exponential_slope: float = -21.94
    power_scale: float = 2.722
    power: float = 14.417


def nuclear_factor(p,x):
    x=jnp.minimum(x,p.x_cap)
    fd=p.deuterium_scale*jnp.polyval(jnp.asarray(p.deuterium_polynomial)[::-1],x)
    return fd*(p.a0+p.a1*x+p.exponential_scale*jnp.exp(p.exponential_slope*x)+p.power_scale*x**p.power)


def minimum_energy(c,m,w,q2,neutron,dis):
    """Invert the scanner's native EM W/Q2 phase-space and threshold tests."""
    ml=c.electron_mass; k=q2+ml*ml
    a=2*m*q2/k;b=m*m+ml*ml-q2-w*w;cc=(m*m+ml*ml)*k/(2*m)
    qlimit=(-b+jnp.sqrt(b*b+4*a*cc))/(2*a)
    wlimit=((w+ml+1e-6)**2-m*m-ml*ml)/(2*m)
    threshold_w=(c.proton_mass+c.neutron_mass)/2+jnp.where(dis,c.charged_pion_mass,1e-6)
    threshold=jnp.maximum(0.,((threshold_w+ml)**2-m*m)/(2*m))
    return jnp.maximum(jnp.maximum(qlimit,wlimit),jnp.maximum(threshold,ml))


def dis_raw(grid,p,c,nd,energy,m,w,q2,neutron,join=None,quarks=False):
    """The DIS density of a bound nucleon; with ``quarks`` struck quark by struck quark (dis_em.quark_structure), eight values."""
    pdg=mass(c,neutron)
    x=jnp.clip(q2/(w*w-m*m+q2),0.,1.)
    y=jnp.clip((w*w-m*m+q2)/(2*m*energy),0.,1.)
    if quarks:(f1,f2,f5),shares=dis_em.quark_structure(grid,p,c,x,q2,neutron)
    else:f1,f2,f5=dis_em.structure_functions(grid,p,c,x,q2,neutron)
    ml2=c.electron_mass**2
    photon_q2=2*pdg*energy*x*y
    front=c.alpha**2*jnp.pi*pdg*energy/(2*jnp.sin(p.weinberg_angle)**4*photon_q2**2)
    terms=y*(x*y+ml2/(2*energy*pdg))*f1+(1-y-pdg*x*y/(2*energy)-ml2/(4*energy**2))*f2-ml2/(2*pdg*energy)*f5
    jac=w/(2*m*m*energy*energy*y)
    bare=jnp.maximum(front*terms*nuclear_factor(nd,x),0.)*jac*p.scale*GEV2_TO_NB
    wo=jnp.sqrt(pdg*pdg+2*pdg*energy*y*(1-x))
    threshold=c.neutron_mass+c.charged_pion_mass+.001
    # The outer join uses Wo reconstructed with PDG mass. The hadronizer uses
    # physical W. Its invalid below-pion interaction returns a null histogram
    # (outer code treats that as R=1). Both Wcut surfaces must be resolved.
    inner=jnp.where((w<c.wcut)&(w>c.neutron_mass+c.charged_pion_mass),
                    dis_em.multiplicity_suppression(p,c,w,neutron),1.)
    if join is not None:
        from genie_diff_scanner.models.dis_join import evaluate
        inner=evaluate(join,wo)
    suppression=jnp.where(wo<c.wcut,p.nrb_scale*inner,1.)
    # KPhaseSpace adds a physical pion W floor specifically for DIS, even EM.
    value=jnp.where((wo>threshold)&(w>=c.neutron_mass+c.charged_pion_mass),bare*suppression,0.)
    return value*shares if quarks else value


def lab_kinematics(c,e,ep,cosine):
    ki=jnp.sqrt(e*e-c.electron_mass**2);kf=jnp.sqrt(ep*ep-c.electron_mass**2)
    qvec=jnp.array([-kf*jnp.sqrt(1-cosine*cosine),0.,ki-kf*cosine])
    q0=e-ep;q3=jnp.sqrt(jnp.dot(qvec,qvec));q2=q3*q3-q0*q0
    return ki,kf,q0,q3,q2,qvec


def state(grid,p,nuclear,nd,e,ep,cosine,p3,neutron,norms,join=None):
    """Per-nucleus [RES,DIS], nb/(GeV unit cosine), at one nuclear state."""
    c=p.common;ki,kf,q0,q3,q2,qvec=lab_kinematics(c,e,ep,cosine)
    pn=jnp.sqrt(jnp.dot(p3,p3));en=nuclear_c12.bound_energy(nuclear,pn,neutron)
    m2=en*en-pn*pn;m=jnp.sqrt(jnp.maximum(m2,1e-30))
    w2=m2+2*en*q0-q2-2*jnp.dot(p3,qvec);w=jnp.sqrt(jnp.maximum(w2,1e-30))
    er=(en*e-p3[2]*ki)/m
    allowed=(m2>0)&(q2>=c.q2_min)&(w>c.neutron_mass+2e-6)
    def calculate():
        jac=2*m*jnp.sqrt(jnp.maximum(er*er-c.electron_mass**2,0.))*kf/w
        rr=jax.lax.cond(er>minimum_energy(c,m,w,q2,neutron,False),
                        lambda:jnp.sum(res_em.raw_channels(p.res,c,er,w,q2,neutron,norms)),lambda:jnp.asarray(0.))
        dd=jax.lax.cond(er>minimum_energy(c,m,w,q2,neutron,True),
                        lambda:dis_raw(grid,p.dis,c,nd,er,m,w,q2,neutron,join),lambda:jnp.asarray(0.))
        return 6*jac*jnp.stack([rr,dd])
    return jax.lax.cond(allowed,calculate,lambda:jnp.zeros(2))
