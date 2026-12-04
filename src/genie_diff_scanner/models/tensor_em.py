"""Common lab-frame electron tensor contraction and status conventions.

Channel normalization and energy shifts belong to each model, not this kernel.
Native G21 conventions and attribution are documented in docs/QE_C12.md.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.assets.tensors import interpolate

OK, NONSMOOTH, INVALID, NONCONVERGED = 0, 1, 2, 3
GEV2_TO_NB=(1.973269804e-16)**2/1e-37


class Parameters(NamedTuple):
    scale: float = 1.
    carbon_removal_energy: float = 0.02
    alpha: float = 1/137.03599976
    electron_mass: float = 5.109989461e-4
    q2_min: float = 0.02


class Prediction(NamedTuple):
    species: jax.Array
    status: jax.Array

    @property
    def channels(self):
        return self.species

    @property
    def total(self):
        return jnp.sum(self.species)


def parameters_valid(p):
    return (jnp.all(jnp.isfinite(jnp.asarray(p))) & (p.scale>=0) &
            (p.carbon_removal_energy>=0) & (p.alpha>0) & (p.electron_mass>0) & (p.q2_min>0))


def momenta(p, energy, eprime, cosine):
    ki=jnp.sqrt(energy**2-p.electron_mass**2)
    kf=jnp.sqrt(eprime**2-p.electron_mass**2)
    q0=energy-eprime
    # Compatibility: MECUtils uses E rather than ki in the outer support/cut.
    guard_q3sq=energy**2+kf**2-2*energy*kf*cosine
    tensor_q3sq=ki**2+kf**2-2*ki*kf*cosine
    return q0,guard_q3sq,tensor_q3sq


def tensor_density(tensors, normalizations, p: Parameters, shift, energy, eprime, cosine) -> Prediction:
    valid=(parameters_valid(p) & jnp.isfinite(energy) & jnp.isfinite(eprime) &
           jnp.isfinite(cosine) & (energy>p.electron_mass) &
           (eprime>p.electron_mass) & (eprime<=energy) & (jnp.abs(cosine)<=1))
    def evaluate():
        q0,g3sq,t3sq=momenta(p,energy,eprime,cosine)
        g3=jnp.sqrt(jnp.maximum(g3sq,0.));t3=jnp.sqrt(jnp.maximum(t3sq,0.))
        x=q0-shift;t=tensors[0]
        supported=((x>=t.q0[0]) & (x<=t.q0[-1]) & (g3>=t.q3[0]) &
                   (g3<=t.q3[-1]) & (g3sq-q0*q0>=p.q2_min))
        def contract():
            q2=t3sq-q0*q0;c2=(1+cosine)/2;s2=(1-cosine)/2
            mott=(2*eprime*p.alpha/q2)**2
            def channel(table, normalization):
                w=interpolate(table,x,t3)
                response=(q2/t3sq)**2*w[0]*c2+(2*s2+q2*c2/t3sq)*w[2]/2
                return normalization*2*jnp.pi*mott*response*p.scale*GEV2_TO_NB
            return jnp.stack([channel(t,n) for t,n in zip(tensors,normalizations)])
        values=jax.lax.cond(supported,contract,lambda:jnp.zeros(len(tensors),dtype=jnp.float64))
        # A point Jacobian at a knot/cut is not generally well defined.
        # Roundoff-scale proximity is diagnostic only: no value is smoothed.
        near=lambda a,b:jnp.abs(a-b)<=16*jnp.finfo(jnp.float64).eps*jnp.maximum(1.,jnp.maximum(jnp.abs(a),jnp.abs(b)))
        boundary=(near(g3sq-q0*q0,p.q2_min) | jnp.any(near(x,t.q0)) |
                  jnp.any(near(t3,t.q3)) | near(g3,t.q3[0]) | near(g3,t.q3[-1]))
        return Prediction(values,jnp.where(supported & boundary,NONSMOOTH,OK))
    return jax.lax.cond(valid,evaluate,lambda:Prediction(jnp.full(len(tensors),jnp.nan),jnp.asarray(INVALID)))


