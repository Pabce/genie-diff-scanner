"""Live mean-mass geometry for rectangular outgoing-lepton MK bins.

This geometry resolves both massive lepton branches. At fixed outgoing energy
W² is affine in lepton cosine; its boundary intersections with either cosine
edge are the two roots of a quadratic in outgoing energy. The final density
and numerical quadrature qualification belong to the consuming profile.
"""
import jax.numpy as jnp


def _interior_cuts(cuts,lower,upper):
    # A mapped artificial boundary equal to a bin endpoint is redundant.
    # Sharing lower's tangent avoids clip's half-tangent at a collapsed panel.
    return jnp.where((cuts>lower)&(cuts<upper),cuts,lower)


def cosine_at_w(energy,eprime,w,*,mass,final_mass):
    """Lepton cosine at a specified hadronic mass; requires pprime>0."""
    p2=eprime*eprime-final_mass*final_mass
    momentum=jnp.sqrt(jnp.where(p2>0,p2,1.))
    d=mass*mass+2*mass*(energy-eprime)-2*energy*eprime+final_mass*final_mass
    return (w*w-d)/(2*energy*momentum)


def energy_crossings(energy,w,cosine,*,mass,final_mass,lower,upper):
    """Two strict-interior physical cuts and a regular-topology flag.

    Absent roots are placed at the lower integration endpoint. Exact massive
    tangent roots inside the interval are flagged as a topology boundary;
    ordinary boundary differentiation requires regular=True.
    """
    energy,w,cosine=jnp.broadcast_arrays(energy,w,cosine)
    a=mass+energy;b=energy*cosine;d=(mass*mass+2*mass*energy+final_mass*final_mass-w*w)/2
    if final_mass==0.:
        root=d/(a-b);roots=jnp.stack((root,root),axis=-1)
        valid=root>=0
        return _interior_cuts(jnp.where(valid[...,None],roots,lower),lower,upper),jnp.ones_like(root,dtype=bool)
    z=a*a-b*b;rad=d*d-z*final_mass*final_mass
    # Signed B labels the ordinary physical plus root continuously through
    # cosine=0. Using |B| would exchange its derivative with the extraneous
    # squared-equation root at that regular point.
    disc=b*jnp.where(rad>0,jnp.sqrt(jnp.where(rad>0,rad,1.)),0.)
    roots=jnp.stack(((a*d-disc)/z,(a*d+disc)/z),axis=-1)
    lhs=a[...,None]*roots-d[...,None]
    valid=(rad>=0)[...,None]&(roots>=final_mass)&(lhs*b[...,None]>=0)
    valid &= jnp.stack((b!=0,jnp.ones_like(b,dtype=bool)),axis=-1)
    tangent=(rad==0)&(a*d/z>lower)&(a*d/z<upper)&(jnp.abs(b)>0)&jnp.any(valid,axis=-1)
    return _interior_cuts(jnp.where(valid,roots,lower),lower,upper),~tangent


def energy_panels(energy,w_edges,cosine_lower,cosine_upper,*,mass,final_mass,energy_lower,energy_upper):
    """Split Eprime at every W-boundary/cosine-edge crossing, both branches."""
    targets=jnp.asarray(w_edges)
    low,regular_low=energy_crossings(energy,targets,jnp.full_like(targets,cosine_lower),mass=mass,final_mass=final_mass,lower=energy_lower,upper=energy_upper)
    high,regular_high=energy_crossings(energy,targets,jnp.full_like(targets,cosine_upper),mass=mass,final_mass=final_mass,lower=energy_lower,upper=energy_upper)
    edges=jnp.sort(jnp.concatenate((jnp.array([energy_lower,energy_upper]),low.ravel(),high.ravel())))
    return edges,jnp.all(regular_low&regular_high)


def cosine_panels(energy,eprime,w_edges,cosine_lower,cosine_upper,*,mass,final_mass):
    """Split cosine at all live W boundaries strictly inside the physical bin."""
    cuts=cosine_at_w(energy,eprime,jnp.asarray(w_edges),mass=mass,final_mass=final_mass)
    return jnp.sort(jnp.concatenate((jnp.array([cosine_lower,cosine_upper]),_interior_cuts(cuts,cosine_lower,cosine_upper))))
