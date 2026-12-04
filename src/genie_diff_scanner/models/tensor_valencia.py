"""GENIE's original Valencia tensor contraction, independent of ROOT.

This is TabulatedLabFrameHadronTensor::dSigma_dT_dCosTheta, not its later
Rosenbluth variant. The factor-two structure functions and absence of an
additional CKM factor are native conventions (GENIE Collaboration).
"""
import jax.numpy as jnp
from genie_diff_scanner.assets.tensors import interpolate
from .tensor_weak import kinematics


def contraction(tensor, energy, kinetic, cosine, shift, *, probe, final_mass,
                incident_mass=0., fermi_constant=1.16639e-5):
    if abs(probe) not in (12,14,16):
        raise NotImplementedError('Valencia weak tensor profile requires a neutrino probe')
    k=kinematics(energy,kinetic,cosine,incident_mass,final_mass)
    q0,q3,ep,kf=k.q0,k.tensor_q3,k.final_energy,k.final_momentum
    entry=interpolate(tensor,q0-shift,q3)
    w1=entry[2]/2
    w2=(entry[0]+entry[2]+q0*q0/(q3*q3)*(entry[4]-entry[2])-2*q0*entry[1]/q3)/2
    w3=entry[3]/q3*(1 if probe>0 else -1)
    w4=(entry[4]-entry[2])/(2*q3*q3)
    w5=(entry[1]-q0*(entry[4]-entry[2])/q3)/q3
    s2=(1-cosine)/2;c2=1-s2
    first=2*w1*s2+w2*c2-w3*(energy+ep)*s2
    second=(w1*cosine-w2/2*cosine+w3/2*(ep+kf-(energy+ep)*cosine)
            +w4/2*(final_mass**2*cosine+2*ep*(ep+kf)*s2)-w5/2*(ep+kf))
    response=first+final_mass**2*second/(ep*(ep+kf))
    return 2/jnp.pi*kf*ep*fermi_constant**2*response
