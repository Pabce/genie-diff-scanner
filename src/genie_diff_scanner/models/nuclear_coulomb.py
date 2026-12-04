"""Nieves nuclear Coulomb potential, in GeV, without a GENIE runtime.

Source: pinned NievesQELCCPXSec::{vcr,LoadConfig} and
NievesQELvcrIntegrand::DoEval. This is a potential dependency, not the full
Nieves cross section or its lepton Coulomb factor. Density parameters are the
native NuclearUtils constants, reused from nuclear_general.
"""
from typing import NamedTuple
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Prediction, Status
from genie_diff_scanner.models.nuclear_general import density


class Parameters(NamedTuple):
    r0: float = 1.4
    scale: float = 1.
    alpha: float = 1/137.03599976
    hbarc: float = .1973269804


def maximum_radius(parameters, target, *, mode='VertexGenerator'):
    """Native fm upper limit; R0 is inactive in the Nieves mode."""
    if mode == 'VertexGenerator':
        return 3*parameters.r0*target.a**(1/3)
    if mode == 'Nieves':
        return target.a**.35+9.25*.54 if target.a>20 else 20**.5*1.75
    raise NotImplementedError('Native Coulomb RmaxMode must be VertexGenerator or Nieves')


def literal_potential(parameters, target, radius, *, mode='VertexGenerator'):
    """Scalar native QAG31 potential, retaining failed refinement status."""
    from .bounded_qag31 import two_panel
    end = maximum_radius(parameters, target, mode=mode)
    vertex = jnp.minimum(radius, end)
    def charge(r):
        ratio = r / jnp.where(vertex > 0., vertex, 1.)
        shell = jnp.where(vertex > 0., jnp.minimum(1., ratio), 1.)
        return target.z * density(r, target) * r * shell

    panel = two_panel(charge, 0., end, absolute_tolerance=1., relative_tolerance=1e-4)
    factor = -4*jnp.pi*parameters.alpha*parameters.hbarc*parameters.scale
    valid = (jnp.isfinite(radius) & (radius >= 0.) & jnp.isfinite(end) & (end > 0.)
             & jnp.isfinite(factor) & (parameters.alpha > 0.) & (parameters.hbarc > 0.))
    value = jnp.where(valid, factor*panel.value, jnp.nan)
    status = jnp.where(~valid, Status.INVALID_INPUT,
                       jnp.where(~panel.defined, Status.NONCONVERGED,
                                 jnp.where(value == 0., Status.PHYSICAL_ZERO, Status.OK)))
    boundary = (radius == end) | ~panel.derivative_branch_defined
    gradient = jnp.where(status > Status.PHYSICAL_ZERO, status,
                         jnp.where(boundary, Status.UNDEFINED_DERIVATIVE, Status.UNQUALIFIED))
    return Prediction(*(jnp.atleast_1d(x) for x in
                        (value, status, gradient, jnp.abs(factor)*panel.estimated_error)))


def potential(parameters, target, radius, rule, *, mode='VertexGenerator'):
    """Raw fixed-rule potential, with one component axis and radius point axes.

    The inner spherical-charge contribution is transformed before division by
    radius, giving R² integral rho(R*u)*u² du. This is finite at the center
    without an epsilon or a modified density. The outside contribution is
    integrated separately, retaining both moving endpoints in AD.

    Radius must be finite/nonnegative. A negative finite CoulombScale is allowed
    because native LoadConfig does not clamp it. Values at radius==Rmax are
    defined, but ordinary derivatives at that native clamp are not. All other
    raw gradients remain UNQUALIFIED until independently refined. Errors are
    unavailable (NaN), including at scale zero.
    """
    rmax=maximum_radius(parameters,target,mode=mode)
    radius=jnp.asarray(radius)
    r=jnp.where(radius>=rmax,rmax,radius)
    inner_r=r[...,None]*rule.nodes
    inner=r*r*jnp.sum(rule.weights*density(inner_r,target)*rule.nodes**2,axis=-1)
    width=rmax-r
    outer_r=r[...,None]+width[...,None]*rule.nodes
    outer=width*jnp.sum(rule.weights*density(outer_r,target)*outer_r,axis=-1)
    raw=-4*jnp.pi*parameters.alpha*parameters.hbarc*parameters.scale*target.z*(inner+outer)
    valid=(jnp.isfinite(radius)&(radius>=0)&jnp.isfinite(parameters.scale)
           &jnp.isfinite(parameters.alpha)&(parameters.alpha>0)
           &jnp.isfinite(parameters.hbarc)&(parameters.hbarc>0)
           &jnp.isfinite(rmax)&(rmax>0)&jnp.isfinite(raw))
    value=jnp.where(valid,raw,jnp.nan)[None,...]
    status=jnp.where(~valid,Status.INVALID_INPUT,
                     jnp.where(raw==0,Status.PHYSICAL_ZERO,Status.OK))[None,...]
    gradient=jnp.where(~valid,Status.INVALID_INPUT,
                       jnp.where(radius==rmax,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED))[None,...]
    return Prediction(value,status,gradient,jnp.full_like(value,jnp.nan))


PARAMETER_DISPOSITIONS={
    'CoulombScale':'active multiplicative potential control, including at zero',
    'NUCL-R0':'active cutoff and clamp control only for RmaxMode=VertexGenerator',
    'RmaxMode':'discrete cutoff prescription: VertexGenerator or Nieves',
    'Coulomb':'cross-section caller switch; not consumed by vcr itself',
    'RPA':'inactive in the isolated potential',
    'density parameters':'native internal constants; not XML fit controls',
}
