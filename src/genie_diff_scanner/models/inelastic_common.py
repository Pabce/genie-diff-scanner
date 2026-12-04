"""Explicit shared inputs for the audited G21 electron elementary kernels."""
from typing import NamedTuple
import jax.numpy as jnp


class Common(NamedTuple):
    wcut: float = 1.7
    alpha: float = 1/137.03599976
    electron_mass: float = 0.0005109989461
    proton_mass: float = 0.938272081
    neutron_mass: float = 0.939565413
    charged_pion_mass: float = 0.13957018
    neutral_pion_mass: float = 0.1349766
    q2_min: float = 0.02


def mass(c, neutron):
    return jnp.where(neutron, c.neutron_mass, c.proton_mass)


def kinematic_edges(c, energy, w, q2, neutron):
    """Native electromagnetic W,Q2 phase-space convention (including margins).

    The W lower limit is neutron_mass + photon_test + small_number, not the
    pion threshold. The running BW and DIS suppression enforce their own zeros.
    """
    m=mass(c,neutron)
    v=(w*w-m*m+q2)/(2*m)
    ep=energy-v
    # Q2 limits in the lepton + hadron centre-of-mass frame.
    s=m*m+2*m*energy+c.electron_mass**2
    root=jnp.sqrt(jnp.maximum(s,1e-30))
    incoming=(s-m*m-c.electron_mass**2)/(2*root)
    outgoing=(s+c.electron_mass**2-w*w)/(2*root)
    momentum=jnp.sqrt(jnp.maximum(outgoing*outgoing-c.electron_mass**2,0.))
    low=2*incoming*(outgoing-momentum)-c.electron_mass**2
    high=2*incoming*(outgoing+momentum)-c.electron_mass**2
    return jnp.asarray([w-(c.neutron_mass+2e-6),root-c.electron_mass-1e-6-w,
                        q2-jnp.maximum(c.q2_min,low),high-q2,ep-c.electron_mass])


def supported(c,energy,w,q2,neutron):
    return jnp.all(kinematic_edges(c,energy,w,q2,neutron)>=0)


def on_boundary(c,energy,w,q2,neutron):
    return jnp.any(jnp.abs(kinematic_edges(c,energy,w,q2,neutron))<16*jnp.finfo(jnp.float64).eps)


def common_valid(c):
    return jnp.all(jnp.isfinite(jnp.asarray(c))) & jnp.all(jnp.asarray(c)>0)
