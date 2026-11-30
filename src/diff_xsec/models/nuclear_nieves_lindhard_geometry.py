"""Moving imaginary-Lindhard veto in the fixed-energy-transfer dimension."""
from typing import NamedTuple

import jax
import jax.numpy as jnp


class Interval(NamedTuple):
    lower: object
    upper: object
    open: object
    tie: object


def _condition(kinematics, momentum):
    energy, initial_fermi_energy, mass, tolerance = kinematics
    space = (momentum-energy)*(momentum+energy)
    return momentum*jnp.sqrt(1+4*mass*mass/space)-energy-2*initial_fermi_energy-2*tolerance*momentum


def _slope(kinematics, momentum):
    energy, _, mass, tolerance = kinematics
    space = (momentum-energy)*(momentum+energy)
    root = jnp.sqrt(1+4*mass*mass/space)
    return (1-4*mass*mass*energy*energy/(space*space))/root-2*tolerance


def _bracket(fn, kinematics, lo, hi):
    left_negative = fn(kinematics, lo) <= 0

    def step(_, ends):
        lo, hi = ends
        mid = (lo+hi)/2
        same = (fn(kinematics, mid) <= 0) == left_negative
        return jnp.where(same, mid, lo), jnp.where(same, hi, mid)

    lo, hi = jax.lax.fori_loop(0, 52, step, (lo, hi))
    return (lo+hi)/2


@jax.custom_jvp
def _root(kinematics, lo, hi):
    return _bracket(_condition, kinematics, lo, hi)


@_root.defjvp
def _root_jvp(primals, tangents):
    kinematics, lo, hi = primals
    dk, _, _ = tangents
    value = _root(kinematics, lo, hi)
    slope = _slope(kinematics, value)
    change = jax.jvp(lambda k: _condition(k, value), (kinematics,), (dk,))[1]
    return value, -change/jnp.where(slope != 0, slope, 1.)


def interval(energy, initial_kf, final_kf, mass, imag_tolerance, dlow, dhigh):
    """Intersect native imU<=tolerance with a positive spacelike momentum box.

    In the ordered-species convention of relLindhardIm, the mass term in eps
    always passes its maximum bound and the final-Fermi-energy term contributes
    one lower limit. The remaining on-shell branch is convex in |q|. Its norm
    pairs the linear |q| with the positive convex
    2*m*|q|/sqrt(|q|²-q0²), then subtracts a linear tolerance term.
    """
    ef1 = jnp.sqrt(mass*mass + initial_kf*initial_kf)
    ef2 = jnp.sqrt(mass*mass + final_kf*final_kf)
    tolerance = 2*jnp.pi*imag_tolerance/(mass*mass)
    setup = jnp.array([energy, ef1, mass, tolerance])
    threshold = ef2-energy-ef1
    tol = jnp.where(tolerance>0,tolerance,1.)
    low = jnp.maximum(dlow,jnp.where(tolerance>0,threshold/tol,dlow))
    applies = (tolerance>0) | (threshold<=0.)
    active = applies & (low < dhigh) & (dhigh > jnp.abs(energy))
    a = jnp.where(active, low, jnp.abs(energy)+1.)
    b = jnp.where(active, dhigh, jnp.abs(energy)+2.)
    fa, fb = _condition(setup, a), _condition(setup, b)
    slope_a, slope_b = _slope(setup, a), _slope(setup, b)
    minimum = jax.lax.cond(slope_a >= 0, lambda _: a,
        lambda _: jax.lax.cond(slope_b <= 0, lambda _: b,
            lambda _: _bracket(_slope, setup, a, b), None), None)
    fm = _condition(setup, minimum)
    occupied = active & (fm < 0)
    lo = jax.lax.cond(occupied & (fa > 0), lambda _: _root(setup, a, minimum), lambda _: a, None)
    hi = jax.lax.cond(occupied & (fb > 0), lambda _: _root(setup, minimum, b), lambda _: b, None)
    tie = active & ((fa == 0) | (fb == 0) | (fm == 0)) | (low == dhigh)
    return Interval(lo, hi, occupied, tie)
