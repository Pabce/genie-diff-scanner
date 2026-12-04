"""Ground-remnant contacts of the actual-mass RQEFG transfer faces."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .elastic_outgoing import _positive_root


class ContactRule(NamedTuple):
    momentum: object
    valid: object
    regular: object


@jax.custom_jvp
def _roots(coefficients):
    return jnp.roots(coefficients[::-1],strip_zeros=False)


@_roots.defjvp
def _roots_jvp(primals,tangents):
    coefficients,=primals
    derivative,=tangents
    roots=_roots(coefficients)
    slope=jnp.polyval((jnp.arange(1,coefficients.size)*coefficients[1:])[::-1],roots)
    safe=jnp.where(jnp.abs(slope)>0.,slope,jnp.ones_like(slope))
    return roots,-jnp.polyval(derivative[::-1],roots)/safe


def ground_remnant_suppression_contacts(beam,outgoing,lepton,recoil,nucleus,remnant,ki,kf,qfloor):
    """Split p where an RQEFG face first meets the fixed-Eprime surface.

    T is remnant kinetic energy and m²=(MA-Mr)²-2MA*T. A face with
    fixed hit-rest transfer magnitude t obeys Q²+4m²*Q-4m²*t²=0,
    where Q denotes positive Q². Recoil-shell contact obeys
    (B-(MA+omega)T-Q/2)²-T(2Mr+T)(omega²+Q)=0. Eliminating Q yields
    a quintic. Roots use T/T_lightcone, with an implicit polynomial JVP.
    No physical support is clipped or normalized by this numerical partition.
    """
    m0=nucleus-remnant
    omega=beam-outgoing
    physical=(outgoing>=lepton)&(m0+omega>=recoil)&(nucleus>remnant)&(remnant>0.)
    scale=m0*m0/(2*nucleus)
    mass2=jnp.array([m0*m0,-2*nucleus*scale])
    ts=jnp.array([kf,.5-kf,.5+kf,jnp.abs(ki-kf),ki+kf])
    base=m0*omega+(m0*m0-recoil*recoil)/2
    plane=jnp.array([base,-(nucleus+omega)*scale])
    p2=jnp.array([0.,2*remnant*scale,scale*scale])
    square=jnp.convolve(plane,plane)
    linear=-jnp.pad(mass2,(0,1))-jnp.pad(plane,(0,1))-p2
    lab_center=2*beam*outgoing-lepton*lepton
    lab_width=2*beam*_positive_root((outgoing-lepton)*(outgoing+lepton))
    qends=jnp.array([jnp.maximum(qfloor,jnp.maximum(0.,lab_center-lab_width)),lab_center+lab_width])

    def one(t):
        usable=physical&(t>0.)
        safe_t=jnp.where(usable,t,1.)
        constant=jnp.pad(mass2*safe_t**2,(0,1))+square-p2*omega**2
        coeff=(jnp.pad(jnp.convolve(constant,constant),(0,1))
               -4*jnp.convolve(mass2,jnp.convolve(constant,linear))
               -4*safe_t**2*jnp.convolve(mass2,jnp.convolve(linear,linear)))
        coeff=coeff/jnp.maximum(jnp.max(jnp.abs(coeff)),jnp.finfo(jnp.float64).tiny)
        finite=jnp.all(jnp.isfinite(coeff))&(coeff[-1]!=0.)
        fallback=jnp.array([1.,0.,0.,0.,0.,1.])
        roots=_roots(jnp.where(finite,coeff,fallback))
        u=jnp.real(roots)
        candidate=usable&finite&(jnp.abs(jnp.imag(roots))<1e-9)&(u>0.)&(u<1.)
        safe_u=jnp.where(candidate,u,.5)
        kinetic=scale*safe_u
        invariant2=m0*m0-2*nucleus*kinetic
        q=2*safe_t**2/(jnp.hypot(1.,safe_t/jnp.sqrt(invariant2))+1.)
        denominator=jnp.polyval(linear[::-1],safe_u)
        inferred=-jnp.polyval(constant[::-1],safe_u)/jnp.where(denominator!=0.,denominator,1.)
        candidate &= (inferred>=0.)&(q>=qends[0])&(q<=qends[1])&((m0-kinetic+omega)>=recoil)
        residue=(base-(nucleus+omega)*kinetic-q/2)**2-kinetic*(2*remnant+kinetic)*(omega*omega+q)
        good=jnp.isfinite(residue)&(jnp.abs(residue)<5e-10)&(jnp.abs(inferred-q)<1e-7)
        slope=jnp.polyval((jnp.arange(1,6)*coeff[1:])[::-1],roots)
        regular=jnp.abs(slope)>1e-10
        nodes=_positive_root(kinetic*(2*remnant+kinetic))
        nodes=jnp.where(candidate&good,nodes,0.)
        # Also split a face crossing either external laboratory transfer bound.
        difference=safe_t**2-qends
        desired_mass2=qends*qends/(4*jnp.where(difference>0.,difference,1.))
        boundary_t=(m0*m0-desired_mass2)/(2*nucleus)
        edge_valid=usable&(difference>0.)&(boundary_t>0.)&(boundary_t<scale)
        edges=_positive_root(jnp.where(edge_valid,boundary_t,0.)*(2*remnant+jnp.where(edge_valid,boundary_t,0.)))
        return (jnp.concatenate((nodes,edges)),(~usable)|(finite&jnp.all(~candidate|good)),
                (~usable)|jnp.all(~candidate|regular))
    nodes,valid,regular=jax.vmap(one)(ts)
    return ContactRule(nodes.ravel(),jnp.all(valid),jnp.all(regular))
