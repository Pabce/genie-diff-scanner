"""Pure native Rosenbluth tensor contractions for MEC EM and weak CC.

GENIE TabulatedLabFrameHadronTensor.cxx at b230cbdd defines the response order,
signs, EM transverse factor, CKM normalization and weak nonnegative clamp.
"""
from typing import NamedTuple
import jax.numpy as jnp
from genie_diff_scanner.assets.tensors import interpolate


class Kinematics(NamedTuple):
    q0: object
    guard_q3: object
    tensor_q3: object
    q2: object
    final_energy: object
    final_momentum: object


def kinematics(energy, kinetic, cosine, incident_mass, final_mass):
    ep = kinetic+final_mass
    ki = jnp.sqrt(jnp.maximum(energy*energy-incident_mass**2, 0.))
    kf = jnp.sqrt(jnp.maximum(kinetic*kinetic+2*final_mass*kinetic, 0.))
    q0 = energy-ep
    guard2 = energy*energy+kf*kf-2*energy*kf*cosine
    tensor2 = ki*ki+kf*kf-2*ki*kf*cosine
    return Kinematics(q0, jnp.sqrt(jnp.maximum(guard2, 0.)), jnp.sqrt(jnp.maximum(tensor2, 0.)),
                      tensor2-q0*q0, ep, kf)


def rosenbluth_contraction(tensor, energy, kinetic, cosine, shift, *, probe,
                          incident_mass, final_mass, ckm_vud=1.,
                          alpha=1/137.03599976, fermi_constant=1.16639e-5):
    """Native d²sigma/(dTl dcos) in GeV^-3, before model support/scaling."""
    k = kinematics(energy, kinetic, cosine, incident_mass, final_mass)
    entry = interpolate(tensor, k.q0-shift, k.tensor_q3)
    if probe == 11:
        c2, s2 = (1+cosine)/2, (1-cosine)/2
        q32 = k.tensor_q3**2
        mott = (2*k.final_energy*alpha/k.q2)**2
        response = (k.q2/q32)**2*entry[0]*c2+(2*s2+k.q2*c2/q32)*entry[2]/2
        return 2*jnp.pi*mott*response
    if abs(probe) not in (12, 14, 16):
        raise NotImplementedError('Native tensor contraction supports electron or neutrino probes only')
    q0, q3, q2, ep = k.q0, k.tensor_q3, k.q2, k.final_energy
    v0 = 4*ep*energy-q2
    delta2 = final_mass**2/q2
    rho = q2/q3**2
    rhop = q3/(ep+energy)
    tangent = q2/v0
    vcc = 1-delta2*tangent
    vcl = q0/q3+tangent*delta2/rhop
    vll = q0*q0/q3**2+delta2*tangent*(1+2*q0/q3/rhop+rho*delta2)
    vt = rho/2+tangent-tangent*delta2/rhop*(q0/q3+delta2*rho*rhop/2)
    vtp = tangent/rhop*(1-q0/q3*rhop*delta2)
    rtp = -entry[3] if probe>0 else entry[3]
    response = vcc*entry[0]-2*vcl*entry[1]+vll*entry[4]+2*vt*entry[2]+2*vtp*rtp
    sigma0 = fermi_constant**2*ckm_vud**2*v0*k.final_momentum/(4*jnp.pi*energy)
    return jnp.maximum(0., sigma0*response)
