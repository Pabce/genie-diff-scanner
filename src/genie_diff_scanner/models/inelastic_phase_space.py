"""Pinned native DIS phase-space boundaries, including massive EM conventions."""
from typing import NamedTuple
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Current


class Constants(NamedTuple):
    proton_mass:float=.938272081
    neutron_mass:float=.939565413
    pion_mass:float=.13957018
    lightest_charm_hadron_mass:float=1.870
    small_number:float=1e-6
    photon_test:float=1e-6
    weak_q2_min:float=1e-4
    em_q2_min:float=.02


def positive_sqrt(x):
    return jnp.where(x>0,jnp.sqrt(jnp.where(x>0,x,1.)),0.)


def dis_limits(energy,mass,lepton_mass,w,*,current,charm=False,constants=Constants()):
    """Return W lower/upper, Q² lower/upper and strict energy-threshold flag.

    Energy and hit mass refer to the struck-nucleon rest frame. EM retains the
    native incoming-mass term in s and its native Q² formula; it is not silently
    replaced by an alternative exact two-mass scattering convention.
    """
    if current not in (Current.EM,Current.CC,Current.NC):raise ValueError('CC/NC/EM current required')
    c=constants;e,m,ml,w=map(jnp.asarray,(energy,mass,lepton_mass,w))
    incoming2=ml*ml if current==Current.EM else 0.
    s=m*m+2*m*e+incoming2
    root=positive_sqrt(s)
    base=c.neutron_mass+c.photon_test
    wlo=jnp.maximum(base+c.small_number,c.neutron_mass+(c.lightest_charm_hadron_mass if charm else c.pion_mass))
    whi=root-ml-c.small_number
    valid_w=(root-ml>base)&(whi>=wlo)
    wlo,whi=jnp.where(valid_w,wlo,-1.),jnp.where(valid_w,whi,-1.)
    a=.5*(s-m*m-incoming2)/s
    b=s+ml*ml-w*w
    discriminant=b*b-4*s*ml*ml
    delta=positive_sqrt(discriminant)
    qmin=c.em_q2_min if current==Current.EM else c.weak_q2_min
    qlo=jnp.maximum(qmin,jnp.maximum(0.,-ml*ml+a*(b-delta)))
    qhi=jnp.maximum(0.,-ml*ml+a*(b+delta))
    valid_q=qhi>=qlo
    qlo,qhi=jnp.where(valid_q,qlo,-1.),jnp.where(valid_q,qhi,-1.)
    threshold_w=(c.proton_mass+c.neutron_mass)/2+(c.lightest_charm_hadron_mass if charm else c.pion_mass)
    threshold=jnp.maximum(0.,((threshold_w+ml)**2-m*m)/(2*m))
    return wlo,whi,qlo,qhi,e>threshold


def dis_supported(energy,mass,lepton_mass,w,q2,**options):
    lo,hi,qlo,qhi,above=dis_limits(energy,mass,lepton_mass,w,**options)
    return above&(lo>=0)&(hi>=lo)&(qlo>=0)&(qhi>=qlo)&(w>=lo)&(w<=hi)&(q2>=qlo)&(q2<=qhi)
