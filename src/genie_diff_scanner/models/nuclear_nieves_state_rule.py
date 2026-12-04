"""LocalFGM state quadrature split at the physical recoil-ceiling joins."""
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import free_weak
from . import nuclear_general as nuclear
from . import nuclear_histogram_quadrature as histogram
from . import nuclear_measure as measure
from . import nuclear_qel_angular_integral as angular
from . import nuclear_qel_com as com
from . import nuclear_qel_forward as forward
from . import nuclear_radial as radial


def local_response_rule(child, initial, channel, radius, energy, *, order, initial_mass,
                        final_mass, lepton_mass, hbarc):
    """Split the same accepted deterministic-removal law into momentum panels.

    The ForcePositive cap clips uniform-bin probabilities before the response
    split. The accepted finite-empty sampler atom stays a point mass. The
    kinematic joins change integration coordinates and remove no state mass.
    """
    dependent=child.flags['momentum_dependent']
    force=child.flags['force_positive']
    if child.selection.algorithm.name!='genie::LocalFGM' or (child.flags['use_mb'] and not force):
        raise ValueError('Select the deterministic LocalFGM removal law')
    params = child.parameters
    kf = nuclear.local_fermi_momentum(radius,child.target,hbarc=hbarc)
    initial = initial._replace(kf_initial=kf)
    source = nuclear.local_histogram(params.momentum,kf,child.spec)
    low, high, probability = source.edges[:-1],source.edges[1:],source.masses
    acceptance = jnp.asarray(1.)
    if force:
        low,high,probability,acceptance=nuclear.positive_removal_histogram(
            source,kf,initial_mass,params.removal,momentum_dependent=dependent)
    cap = jnp.max(jnp.where(probability>0.,high,0.))
    radial_policy = radial.RadialSpec(child.spec,momentum_dependent=dependent,force_positive=force)
    geometry = forward.forward_recoil(initial,channel,radial_policy,energy,params.removal,cap,
        initial_mass=initial_mass,final_mass=final_mass,lepton_mass=lepton_mass)
    root = jnp.where(geometry.has_root,geometry.root,geometry.join)
    joins = jnp.array([geometry.join,root])
    edges = jnp.sort(jnp.concatenate((source.edges[:1],source.edges[-1:],
                                     jnp.clip(joins,0.,cap))))
    tie = geometry.certified & geometry.degenerate
    tie |= jnp.any((joins>0.)[:,None] & (joins<cap)[:,None] &
                   (joins[:,None]==source.edges[None,:]))
    empty = nuclear.local_empty_histogram(params.momentum,kf,child.spec)
    valid = (jnp.isfinite(radius)&(radius>=0.)&jnp.isfinite(hbarc)&(hbarc>0.)&
             jnp.isfinite(initial_mass)&(initial_mass>0.)&jnp.isfinite(params.removal)&
             nuclear.local_sampler_configuration_valid(params.momentum.src_fraction,params.src_removal_sigma))

    def continuous():
        def panel(interval):
            left,right = interval
            lo = jnp.maximum(low,left)
            hi = jnp.maximum(lo,jnp.minimum(high,right))
            weight = probability*(hi-lo)/jnp.where(high>low,high-low,1.)
            return jax.lax.cond(jnp.sum(weight)>0.,
                lambda:histogram.uniform_bins(lo,hi,weight,order=order,fixed_support=True),
                lambda:histogram.HistogramRule(jnp.zeros(order),jnp.zeros(order),
                                             jnp.asarray(0.),jnp.asarray(True)))

        panels = jax.lax.map(panel,(edges[:-1],edges[1:]))
        p = panels.nodes.ravel()
        w = nuclear.local_removal_energy(p,kf,initial_mass,params.removal,
                                         momentum_dependent=dependent)
        weights = panels.weights.ravel()
        total = jnp.sum(weights)
        accepted = (valid & source.valid & jnp.all(panels.valid) & (total>0.) &
                    jnp.isfinite(acceptance) & (acceptance>0.))
        return measure.StateRule(p,w,weights,acceptance,accepted)

    def atom():
        return measure.local_empty_rule(params.removal,kf,initial_mass,
            momentum_dependent=dependent,force_positive=force,size=order*(edges.size-1),valid=valid)

    return jax.lax.cond(empty,atom,continuous),tie & ~empty


class MomentumContacts(NamedTuple):
    edges: object
    derivative_boundary: object


def initial_threshold_contacts(state, spec, energy, upper, *, initial_mass,
                               final_mass, lepton_mass, q2_min):
    """Initial momentum contacts at the parallel and antiparallel directions.

    For UseNuclearModel the supplied state's removal is held constant across
    the momentum law. Extra cuts are optional quadrature partitions and do not
    discard any momentum mass. Valencia uses its exact positive-remnant
    branch when that branch covers the declared endpoint.
    """
    mi,mf,ml = initial_mass,final_mass,lepton_mass
    threshold2 = (mf+ml)**2
    e = jnp.where(jnp.isfinite(energy)&(energy>0.),energy,1.)
    regular = jnp.isfinite(energy)&(energy>0.)&jnp.isfinite(upper)&(upper>0.)
    if spec.binding_mode=='OnShell':
        q = jnp.where(q2_min>0.,q2_min,1.)
        transfer = (q+mf*mf-mi*mi)/(2*mi)
        floor_energy = (q+ml*ml)/(2*q)*(transfer+jnp.hypot(transfer,jnp.sqrt(q)))
        target = jnp.array(((threshold2-mi*mi)/(2*e),mi*floor_energy/e))
        active = (target>0.) & jnp.array((True,q2_min>0.))
        roots = jnp.abs((target-mi)*(target+mi))/(2*jnp.where(active,target,1.))
        tie = jnp.any(active&((roots==0.)|(roots==upper)))
        return MomentumContacts(jnp.where(regular&active&(roots>0.)&(roots<upper),roots,0.),
                                regular&tie)

    ma = state.nucleus_mass
    beam_projection = jnp.array([-e,e])
    if spec.binding_mode=='ValenciaStyleQValue':
        avg = (free_weak.NEUTRON_MASS+free_weak.PROTON_MASS)/2
        effective_isobar = state.isobar_mass - (
            jnp.hypot(avg,state.kf_final)-jnp.hypot(avg,state.kf_initial))
        offset = ma-effective_isobar
        # Ef=C−Eon(p) decreases, so this endpoint test proves Ef>p
        # throughout the law. Other Valencia branches keep the unsplit rule.
        regular &= effective_isobar-jnp.hypot(mi,upper)>upper
        length,coef = mi,offset+e
        b = (threshold2-mi*mi-offset*(offset+2*e))/2
        difference = b-coef*length
    else:
        length = (state.remnant_mass if spec.binding_mode=='UseGroundStateRemnant'
                  else ma+state.removal-mi)
        coef = ma+e
        opening_mass = ma-length
        difference = (opening_mass*(opening_mass+2*e)-threshold2)/2
        b = coef*length+difference
        regular &= jnp.isfinite(length)&(length>0.)
    aa = (coef-e)*(coef+e)
    cc = -difference*(coef*length+b)

    def endpoint(signed_beam):
        bb = 2*b*signed_beam
        coefficients = jnp.array([aa,bb,cc])
        roots = angular._polynomial_roots(coefficients)
        proper = jnp.isfinite(roots)&(coef*(b-signed_beam*roots)>0.)
        inside = proper&(roots>0.)&(roots<upper)
        contact = proper&((roots==0.)|(roots==upper))
        double = (aa!=0.)&(bb*bb-4*aa*cc==0.)&jnp.any(inside)
        return jnp.where(regular&inside,roots,0.),regular&(double|jnp.any(contact))

    edges,ties = jax.vmap(endpoint)(beam_projection)
    return MomentumContacts(edges.ravel(),jnp.any(ties))


def spectral_response_contacts(state, spec, energy, upper, *, initial_mass,
                               final_mass, lepton_mass, q2_min):
    """Collect source response boundaries for the independent momentum marginal."""
    masses = dict(initial_mass=initial_mass,final_mass=final_mass,lepton_mass=lepton_mass)
    threshold = initial_threshold_contacts(state,spec,energy,upper,q2_min=q2_min,**masses)
    if spec.binding_mode=='OnShell':
        return threshold
    constant = SimpleNamespace(momentum_dependent=False,force_positive=False)
    forward_edge = forward.forward_recoil(state,spec,constant,energy,state.removal,upper,**masses)
    pauli_join = (com._positive_sqrt(
        final_mass*final_mass+state.pauli_kf*state.pauli_kf-initial_mass*initial_mass)
        if spec.do_pauli else jnp.asarray(0.))
    native = jnp.array([jnp.where(forward_edge.has_root,forward_edge.root,0.),pauli_join])
    return MomentumContacts(jnp.concatenate((threshold.edges,native)),
        threshold.derivative_boundary|(forward_edge.certified&forward_edge.degenerate))
