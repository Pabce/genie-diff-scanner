"""Boundary causes carried by the checked LocalFGM QE expectation."""
from enum import IntFlag

import jax.numpy as jnp


class Boundary(IntFlag):
    MOMENTUM = 1
    ANGULAR = 2
    MB_ACTIVATION = 4
    VERTEX = 8
    MB_CONSTANT_ACTIVATION = 16


def marker(condition, boundary):
    return jnp.where(condition, jnp.int32(boundary), jnp.int32(0))
