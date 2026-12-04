"""Alvarez–Ruso sampled nucleus, with the literal native density normalization.

Lengths are fm and densities fm^-3. Geometry is an explicit low-level input;
the pinned native implementation does not read these coefficients from XML.
The harmonic-oscillator normalization deliberately retains the native finite
radius expression, including its unequal-to-an-exact-integral tail term.
"""
from typing import NamedTuple
import jax.numpy as jnp
from jax.scipy.special import erf
from genie_diff_scanner.core.contracts import Status


class Geometry(NamedTuple):
    radius: object
    diffuseness: object
    radius_max: object
    mean_radius_squared: object = .69


class Density(NamedTuple):
    matter: object
    centres: object
    value_status: object
    gradient_status: object


def native_geometry(mass_number):
    """Discrete native A lookup; callers can replace every continuous leaf."""
    if not isinstance(mass_number, int) or mass_number < 2:
        raise ValueError('Integer nuclear A >= 2 required')
    a = mass_number
    if a > 20:
        radius, diffuse = {27:(3.07,.52),28:(3.07,.54),40:(3.53,.54),
                           56:(4.10,.56),208:(6.62,.55)}.get(a,(a**.35,.54))
    else:
        radius, diffuse = {7:(1.77,.327),12:(1.692,1.083),14:(1.76,1.23),
                           16:(1.83,1.54)}.get(a,(1.344,0.) if a<=4 else (1.75,-.4+.12*a))
    return Geometry(radius,diffuse,3.*a**(1./3.))


def centre_geometry(g, *, harmonic):
    r,d,_,m = g
    if harmonic:
        rc = jnp.sqrt(r*r-m/1.5)
        x = d*r*r/((1+1.5*d)*rc*rc)
        return rc,2*x/(2-3*x)
    rc = r+5*m*r/(15*r*r+7*jnp.pi**2*d*d)
    dc = jnp.sqrt((r**3+jnp.pi**2*d*d*rc-rc**3)/(jnp.pi**2*rc))
    return rc,dc


def relative_density(r, radius, diffuse, *, harmonic):
    if harmonic:
        u2 = r*r/(radius*radius)
        return (1+diffuse*u2)*jnp.exp(-u2)
    # This form preserves native exp arithmetic on the finite declared domain.
    return 1/(1+jnp.exp((r-radius)/diffuse))


def normalization(g, radius, diffuse, rule, *, harmonic):
    """Native denominator; Fermi-liquid rule uses nodes and weights on [0,1]."""
    end = g.radius_max
    if harmonic:
        u = end/radius
        dterm = 3*diffuse+2
        term1 = jnp.sqrt(jnp.pi)*dterm*radius**3*jnp.exp(u*u)*erf(u)
        term2 = 2*end*(dterm*radius*radius+2*diffuse*radius*radius)
        return .5*jnp.pi*jnp.exp(-u*u)*(term1-term2)
    nodes,weights = rule
    r = end*jnp.asarray(nodes)
    return end*jnp.sum(jnp.asarray(weights)*4*jnp.pi*r*r*
                         relative_density(r,radius,diffuse,harmonic=False))


def density(radius, *, mass_number, geometry, rule):
    if not isinstance(mass_number,int) or mass_number<2:
        raise ValueError('Integer nuclear A >= 2 required')
    g=geometry; harmonic=mass_number<=20
    r=jnp.asarray(radius); rc,dc=centre_geometry(g,harmonic=harmonic)
    nm=normalization(g,g.radius,g.diffuseness,rule,harmonic=harmonic)
    nc=normalization(g,rc,dc,rule,harmonic=harmonic)
    valid=(jnp.all(jnp.isfinite(jnp.asarray(g))) & (g.radius>0) &
           (g.diffuseness>=0 if harmonic else g.diffuseness>0) &
           (g.radius_max>0) & (g.mean_radius_squared>=0) &
           jnp.isfinite(r) & (r>=0))
    nodes,weights=map(jnp.asarray,rule)
    valid &= (jnp.all(jnp.isfinite(nodes)) & jnp.all(jnp.isfinite(weights)) &
              jnp.all((nodes>=0)&(nodes<=1)) & jnp.all(weights>0))
    supported=(jnp.isfinite(rc)&(rc>0)&jnp.isfinite(dc)&(dc>=0 if harmonic else dc>0)&
               jnp.isfinite(nm)&(nm>0)&jnp.isfinite(nc)&(nc>0))
    matter=mass_number/nm*relative_density(r,g.radius,g.diffuseness,harmonic=harmonic)
    centres=mass_number/nc*relative_density(r,rc,dc,harmonic=harmonic)
    supported &= jnp.isfinite(matter)&jnp.isfinite(centres)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(supported,Status.OK,Status.UNQUALIFIED))
    return Density(jnp.where(status==Status.OK,matter,jnp.nan),
                   jnp.where(status==Status.OK,centres,jnp.nan),status,
                   jnp.where(status==Status.OK,Status.UNQUALIFIED,status))


def native_rule20():
    """Literal 10-decimal SG20R/RG201D abscissas and paired weights."""
    return (jnp.asarray([.9931285991,.9639719272,.9122344282,.8391169718,.7463319064,
                         .6360536807,.5108670019,.3737060887,.2277858511,.0765265211]),
            jnp.asarray([.0176140071,.0406014298,.0626720483,.0832767415,.1019301198,
                         .1181945319,.1316886384,.1420961093,.1491729864,.1527533871]))


def sample_points(lower,upper,*,panels=2):
    """Native SG20R point ordering, preserving its reflected upper nodes."""
    y,_=native_rule20(); width=(upper-lower)/panels;half=width*.5
    origin=lower-half;pieces=[]
    for _ in range(panels):
        origin=origin+width
        left=origin-half*y
        pieces.append(jnp.concatenate((left,(origin+origin-left)[::-1])))
    return jnp.concatenate(pieces)
