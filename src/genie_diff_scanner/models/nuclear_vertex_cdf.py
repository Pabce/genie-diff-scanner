"""Live accepted vertex probability for a radius-dependent Pauli veto.

This integrates only the vertex law. An owning cross section may use the CDF
only after proving that its remaining state/response is radius independent.
MHO and uniform-volume masses are analytic; Woods-Saxon requires refinement.
"""
from dataclasses import dataclass
from functools import partial
import math
import jax
from jax.scipy.special import erf, erfc
from typing import NamedTuple
import jax.numpy as jnp
from . import nuclear_general as nuclear, nuclear_radial as radial
from . import nuclear_radial_cell_mass as cells, nuclear_vertex_policy as vertex
from ..numerics.moving_boundary import gauss_legendre


class Probability(NamedTuple):
    value: object
    valid: object
    derivative_boundary: object


@partial(jax.custom_jvp,nondiff_argnums=(2,3))
def _mho_mass(left,right,size,shape):
    """Half-integer incomplete-gamma identity using fast erf/erfc primitives."""
    a,b=left/size,right/size
    denominator=5.568+8.353*shape
    constant=jnp.sqrt(jnp.pi)*(2+3*shape)/(8*denominator)
    def term(x):
        return x*jnp.exp(-x*x)*(2+3*shape+2*shape*x*x)/(4*denominator)
    def lower(x):
        square=x*x
        series=jnp.zeros_like(x)
        for k in range(12,-1,-1):
            coefficient=(-1.)**k/math.factorial(k)*(1/(2*k+3)+shape*square/(2*k+5))
            series=coefficient+square*series
        return jnp.where(x<.25,x**3*series/denominator,constant*erf(x)-term(x))
    upper=lambda x:constant*erfc(x)+term(x)
    value=jnp.where(a>1,upper(a)-upper(b),lower(b)-lower(a))
    # A short exact-density Gauss rule avoids cancellation of close endpoints.
    rule=gauss_legendre(8);width=right-left
    x=(left[...,None]+width[...,None]*rule.nodes)/size
    density=x*x*(1+shape*x*x)*jnp.exp(-x*x)/(size*denominator)
    short=width*jnp.sum(rule.weights*density,axis=-1)
    return jnp.where(width<=1e-5*size,short,value)


@_mho_mass.defjvp
def _mho_mass_jvp(size,shape,primals,tangents):
    left,right=primals;dl,dr=tangents
    def density(r):
        x=r/size
        return x*x*(1+shape*x*x)*jnp.exp(-x*x)/(size*(5.568+8.353*shape))
    return _mho_mass(left,right,size,shape),density(right)*dr-density(left)*dl


def _mass(left,right,target,method,envelope,order):
    if method=='uniform_volume':
        return cells.interval_mass(left,right,target,method=method)
    kind,(size,shape)=nuclear.density_parameters(target)
    if kind=='mho':
        normal=_mho_mass(left,right,size,shape)
    else:
        # Fixed service breakpoints resolve the surface and the decaying tail;
        # the physical interval endpoints and normalization stay live.
        marks=size+shape*jnp.array([-8.,-4.,0.,4.,8.,12.,16.,24.,32.,48.,64.])
        edges=jnp.sort(jnp.concatenate((left[...,None],right[...,None],
            jnp.clip(marks,left[...,None],right[...,None])),axis=-1))
        low,width=edges[...,:-1],jnp.diff(edges,axis=-1)
        rule=gauss_legendre(order)
        r=low[...,None]+width[...,None]*rule.nodes
        normal=jnp.sum(width*jnp.sum(rule.weights*r*r*nuclear.density(r,target),axis=-1),axis=-1)
    plateau=envelope.clipped&(left>=envelope.left)&(right<=envelope.right)
    return jnp.where(plateau,(right-left)*envelope.height,normal)


def accepted_normalization(end, target, method, envelope, order):
    edges = jnp.sort(jnp.array([0., envelope.left, envelope.right, end]))
    return jnp.sum(_mass(edges[:-1], edges[1:], target, method, envelope, order))


class DensityRadiusVariation(NamedTuple):
    weight_derivative: object
    endpoint_coefficient: object
    valid: object
    boundary: object


def density_radius_variation(r0, target, vertices, *, order=32):
    """Interior and endpoint terms of the normalized VertexGenerator density law.

    On a clipped interval the unnormalized measure is constant at the sampled
    rejection-envelope height. The moving ends of that interval contribute
    cancelling terms because the two measures agree at contact.
    """
    envelope = vertex.realistic_envelope(r0, target)
    speed = 3 * target.a**(1/3)
    end = speed * r0
    norm = accepted_normalization(end, target, 'density', envelope, order)
    safe_norm = jnp.where(norm > 0., norm, 1.)
    endpoint_density = jnp.minimum(end**2 * nuclear.density(end, target), envelope.height)
    coefficient = speed * endpoint_density / safe_norm
    plateau = envelope.clipped & (vertices.radius > envelope.left) & (vertices.radius < envelope.right)
    weights = jnp.where(plateau, vertices.weights, 0.)
    mass = jnp.sum(weights)
    hat = weights / jnp.where(mass > 0., mass, 1.)
    height_speed = jax.jvp(lambda r: vertex.realistic_envelope(r, target).height,
                           (r0,), (jnp.ones_like(r0),))[1]
    strength = jnp.where(envelope.clipped, height_speed * (envelope.right-envelope.left) / safe_norm, 0.)
    slope = strength * (hat-vertices.weights)
    valid = (vertices.valid & envelope.valid & jnp.isfinite(norm) & (norm > 0.)
             & (~envelope.clipped | (mass > 0.)) & jnp.isfinite(coefficient)
             & jnp.all(jnp.isfinite(slope)))
    return DensityRadiusVariation(slope, coefficient, valid, envelope.derivative_boundary)


def pauli_probability(momentum,r0,target,*,method='density',hbarc=.1973269804,order=24):
    """P[kF_species(r) <= momentum] under the accepted native vertex law.

    Both roots of a central-depression MHO density are retained. The result
    flags a Fermi-density tangency; consumers must resolve that moving support
    before claiming an integrated derivative. No cross-section status is implied.
    """
    if method not in ('density','uniform_volume'):
        raise ValueError('Unknown vertex measure')
    if type(order) is not int or order<2:raise ValueError('CDF quadrature order must be >=2')
    momentum=jnp.asarray(momentum,dtype=jnp.float64)
    control_valid=jnp.isfinite(r0)&(r0>0)&jnp.isfinite(hbarc)&(hbarc>0)
    positive=jnp.isfinite(momentum)&(momentum>=0)
    r0=jnp.where(control_valid,r0,1.)
    hbarc=jnp.where(control_valid,hbarc,.1973269804)
    p=jnp.where(positive,momentum,0.)
    end=r0*target.a**(1/3)*(3 if method=='density' else 1)
    envelope=(vertex.realistic_envelope(r0,target) if method=='density' else
              vertex.Envelope(jnp.asarray(0.),jnp.asarray(False),jnp.asarray(0.),jnp.asarray(0.),jnp.asarray(True),jnp.asarray(False)))
    roots=radial.fermi_crossings(p,target,end,hbarc=hbarc)
    fixed=jnp.broadcast_arrays(jnp.zeros_like(p),p*0+end,p*0+envelope.left,p*0+envelope.right)
    edges=jnp.sort(jnp.stack((*fixed,roots[0],roots[1]),axis=-1),axis=-1)
    left,right=edges[...,:-1],edges[...,1:]
    mass=_mass(left,right,target,method,envelope,order)
    accepted=nuclear.local_fermi_momentum((left+right)/2,target,hbarc=hbarc)<=p[...,None]
    norm = accepted_normalization(end, target, method, envelope, order)
    value=jnp.sum(jnp.where(accepted,mass,0.),axis=-1)/jnp.where(norm>0,norm,1.)
    kind,(size,shape)=nuclear.density_parameters(target)
    peak=(size*jnp.sqrt(max(0.,1-1/shape)) if kind=='mho' and shape>0 else 0.)
    maxkf=nuclear.local_fermi_momentum(jnp.minimum(peak,end),target,hbarc=hbarc)
    boundary=(p==maxkf)|envelope.derivative_boundary
    valid=control_valid&positive&envelope.valid&jnp.isfinite(norm)&(norm>0)&jnp.isfinite(value)
    return Probability(jnp.where(valid,value,jnp.nan),valid,boundary)


@dataclass(frozen=True)
class PauliMeasure:
    """Opt-in weighted-azimuth hook; caller owns radius-independence proof."""
    r0: object
    target: object
    hbarc: object = .1973269804
    method: str = 'density'
    order: int = 24

    def __call__(self,momentum):
        return pauli_probability(momentum,self.r0,self.target,method=self.method,
                                 hbarc=self.hbarc,order=self.order).value

    def recoil_boundaries(self):
        end=self.r0*self.target.a**(1/3)*(3 if self.method=='density' else 1)
        kind,(size,shape)=nuclear.density_parameters(self.target)
        peak=size*(max(0.,1-1/shape)**.5) if kind=='mho' and shape>0 else 0.
        radii=[jnp.asarray(0.),jnp.minimum(peak,end),end]
        if self.method=='density':
            envelope=vertex.realistic_envelope(self.r0,self.target)
            radii += [envelope.left,envelope.right]
        return tuple(nuclear.local_fermi_momentum(r,self.target,hbarc=self.hbarc) for r in radii)
