"""Current-parameter derived quantities shared by all C12 quadrature batches.

This is reuse within one evaluation, not a frozen response cache. The exact
Jacobian of each shared quantity is contracted with the summed kernel adjoints.
Nuclear weights used for topology are compiled once; their physics derivatives
remain in the moving-geometry and atom calculations.
"""
from dataclasses import dataclass
from typing import NamedTuple
import jax
import numpy as np
from diff_xsec.models import nuclear_c12,res_em,dis_join


class Values(NamedTuple):
    norms: object
    joins: tuple


@dataclass(frozen=True)
class Snapshot:
    z: object
    values: Values
    jacobian: object
    weights: object


class SharedParameters:
    def __init__(self,bound,normalization):
        def build(z):
            p=bound.unpack(z).inelastic
            return Values(res_em.normalizations(p.res,p.common,normalization),
                          tuple(dis_join.build(p.dis,p.common,n) for n in (False,True)))
        self.value=jax.jit(build)
        self.value_jac=jax.jit(lambda z:(build(z),jax.jacfwd(build)(z)))
        self.weights=jax.jit(lambda z:nuclear_c12.momentum_weights(bound.unpack(z).inelastic.nuclear)[0])

    def prepare(self,z,gradient=True):
        if gradient:
            value,jac=self.value_jac(z)
            jac=tuple(np.asarray(x) for x in jax.tree.leaves(jac))
        else:value=self.value(z);jac=None
        return Snapshot(np.asarray(z).copy(),value,jac,np.asarray(self.weights(z)))
