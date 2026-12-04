"""Deterministic LocalFGM state averaging of the native LS CC angular measure.

The first layer averages momentum magnitude and its isotropic direction at a
fixed radius. No event proposal or threshold-acceptance renormalization enters
this measure. Raw fixed rules have no numerical acceptance or error estimate.
"""
from dataclasses import replace
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from . import nuclear_general as n, nuclear_histogram_quadrature as h, nuclear_radial as radial
from . import nuclear_qel_com as q, nuclear_qel_angular_integral as angular
from . import nuclear_qel_bba07 as bba07, nuclear_qel_invariants as invariants
from . import nuclear_qel_forward as forward_geometry
from . import nuclear_local_mb as mb
from . import nuclear_measure as accepted_measure
from . import nuclear_qel_mb_geometry as mb_geometry
from .nuclear_qel_boundaries import Boundary, marker
from . import free_weak as w
from ..core.contracts import Prediction, Status, Measure
from ..numerics.moving_boundary import gauss_legendre

MEASURE=Measure((), 'GeV^-2', 'per_nucleus', kind='total',
                support_description='LocalFGM momentum/direction average at a fixed nuclear radius; no vertex average')


class Medium(NamedTuple):
    nucleus_mass: object
    remnant_mass: object
    isobar_mass: object
    local_hbarc: object
    pauli_hbarc: object


class OrientationRule(NamedTuple):
    cosine: object
    weights: object
    threshold_fraction: object
    valid: object
    degenerate: object
    edges: object


class PauliForwardBoundary(NamedTuple):
    momentum: object
    join: object
    valid: object
    residual: object
    slope: object
    bracket_residuals: object
    competing_roots_clear: object


def momentum_rule(local, parameters, medium, spec, radial_spec, radius, *, order=8,
                  initial_mass=None, final_mass=None):
    """Native conditional histogram, split at the q0/Pauli energy-limit join.

    The two pieces retain their original probability masses. They are never
    separately normalized to one. Their Gaussian nodes, weights and shared
    endpoint all remain live. An empty piece has zero weight, not an atom.
    """
    return _momentum_rule(local, parameters, medium, spec, radial_spec, radius,
                          order=order, initial_mass=initial_mass, final_mass=final_mass)


def _momentum_rule(local, parameters, medium, spec, radial_spec, radius, *, order,
                   initial_mass, final_mass, forward=None, cap=None, forward_after_join=False):
    mi=(w.NEUTRON_MASS if spec.target.neutron else w.PROTON_MASS) if initial_mass is None else initial_mass
    mf=(w.PROTON_MASS if spec.target.neutron else w.NEUTRON_MASS) if final_mass is None else final_mass
    if spec.binding_mode == 'OnShell' or (not spec.do_pauli and forward is None):
        return h.local_rule(local,parameters,spec.target,mi,radius,radial_spec,
                            order=order,hbarc=medium.local_hbarc),jnp.asarray(False)
    kf=n.local_fermi_momentum(radius,spec.target,hbarc=medium.local_hbarc)
    pauli=n.local_fermi_momentum(radius,spec.target,neutron=not spec.target.neutron,
        hbarc=medium.pauli_hbarc) if spec.do_pauli else 0.
    hist=n.local_histogram(local,kf,radial_spec.histogram)
    low,high,probability=hist.edges[:-1],hist.edges[1:],hist.masses
    acceptance=jnp.asarray(1.)
    if radial_spec.force_positive:
        low,high,probability,acceptance=n.positive_removal_histogram(
            hist,kf,mi,parameters.removal,momentum_dependent=radial_spec.momentum_dependent)
    low,high,probability=jax.lax.optimization_barrier((low,high,probability))
    argument=mf*mf+pauli*pauli-mi*mi if spec.do_pauli else -1.
    join=q._positive_sqrt(argument)
    intervals=((0.,join),(join,local.pmax))
    degenerate=argument==0
    if forward is not None:
        if forward_after_join is None:
            a, b = jnp.minimum(join, forward), jnp.maximum(join, forward)
            intervals = ((0., a), (a, b), (b, local.pmax))
            join_edge = jnp.any((hist.edges == join) & (join > 0))
        elif forward_after_join:
            intervals=((0.,join),(join,forward),(forward,local.pmax))
            join_edge=jnp.any((hist.edges==join)&(join>0))
        else:
            intervals=((0.,forward),(forward,join),(join,local.pmax))
            join_edge=jnp.any(hist.edges==join)
        degenerate=degenerate|jnp.any((hist.edges==forward)&(forward>0))
        degenerate=degenerate|join_edge|jnp.any(hist.edges==cap)
    pieces=[]
    fixed_support = forward is not None and forward_after_join is None
    for left,right in intervals:
        lo=jax.lax.optimization_barrier(jnp.maximum(low,left))
        hi=jax.lax.optimization_barrier(jnp.maximum(lo,jnp.minimum(high,right)))
        weights=probability*(hi-lo)/jnp.where(high>low,high-low,1.)
        def nonempty(_):
            if fixed_support:
                result = h.uniform_bins(lo, hi, weights, order=order, fixed_support=True)
                positive = (probability > 0) & (hi > lo)
                return result._replace(valid=result.valid & jnp.all(~positive | (weights > 0)))
            return h.uniform_bins(lo,hi,weights,order=order)
        def empty(_):return h.HistogramRule(jnp.zeros(order),jnp.zeros(order),jnp.asarray(0.),jnp.asarray(True))
        pieces.append(jax.lax.cond(jnp.sum(weights)>0,nonempty,empty,operand=None))
    momentum=jnp.concatenate([piece.nodes for piece in pieces]);weights=jnp.concatenate([piece.weights for piece in pieces])
    removal=n.local_removal_energy(momentum,kf,mi,parameters.removal,momentum_dependent=radial_spec.momentum_dependent)
    valid=hist.valid&pieces[0].valid&pieces[1].valid&jnp.isfinite(acceptance)&(acceptance>0)
    if forward is not None:
        valid=valid&pieces[2].valid
    valid=valid&jnp.isfinite(parameters.removal)&jnp.isfinite(radius)&(radius>=0)
    valid=valid&jnp.isfinite(mi)&(mi>0)&jnp.isfinite(mf)&(mf>0)
    valid=valid&jnp.isfinite(medium.local_hbarc)&(medium.local_hbarc>0)&jnp.isfinite(medium.pauli_hbarc)&(medium.pauli_hbarc>0)
    result=radial.ConditionalRule(jnp.where(valid,momentum,jnp.nan),jnp.where(valid,removal,jnp.nan),
                                 jnp.where(valid,weights,jnp.nan),jnp.where(valid,acceptance,jnp.nan),valid)
    return result,degenerate


def state(momentum, removal, cosine, radius, medium, spec):
    """Representative initial azimuth zero, using axial beam symmetry."""
    transverse=momentum*jnp.sqrt(jnp.maximum(0.,1-cosine*cosine))
    return q.State(jnp.array([transverse,0.,momentum*cosine]),removal,
                   medium.nucleus_mass,medium.remnant_mass,medium.isobar_mass,
                   n.local_fermi_momentum(radius,spec.target,hbarc=medium.local_hbarc),
                   n.local_fermi_momentum(radius,spec.target,neutron=not spec.target.neutron,hbarc=medium.local_hbarc),
                   n.local_fermi_momentum(radius,spec.target,neutron=not spec.target.neutron,hbarc=medium.pauli_hbarc))


def pauli_forward_boundary(radius, removal, medium, spec, energy, *,
                           initial_mass=None, final_mass=None, lepton_mass=None,
                           q2_min=w.NATIVE_Q2_MIN):
    """Live momentum where the below-join Pauli ceiling enters at c=+1.

    This candidate covers the regular C12 muon-neutrino branch. Its
    bracket and monotonicity tests certify a unique physical root.
    """
    if (spec.target!=n.Target(12,6,True) or spec.probe_pdg!=14 or
            spec.binding_mode!='UseNuclearModel' or not spec.do_pauli):
        raise NotImplementedError('Pauli-forward partition requires C12 nu_mu, nuclear-model binding and Pauli blocking')
    mi=w.NEUTRON_MASS if initial_mass is None else initial_mass
    mf=w.PROTON_MASS if final_mass is None else final_mass
    ml=w.LEPTON_MASSES[14] if lepton_mass is None else lepton_mass
    initial=state(jnp.asarray(0.),removal,jnp.asarray(0.),radius,medium,spec)
    pauli=initial.pauli_kf
    recoil_energy=jnp.sqrt(mf*mf+pauli*pauli)
    join=q._positive_sqrt(mf*mf+pauli*pauli-mi*mi)

    def bound(momentum):
        er=n.local_removal_energy(momentum,initial.kf_initial,mi,removal,momentum_dependent=True)
        return q.bind(initial._replace(momentum=jnp.stack((momentum,0.*momentum,0.*momentum)),removal=er),spec,mi)

    def residual(momentum):
        lepton_energy=jnp.sqrt(ml*ml+(energy+momentum-pauli)**2)
        return energy+bound(momentum).energy-recoil_energy-lepton_energy

    zero=jnp.zeros_like(join)
    on_join=jnp.sqrt(mi*mi+join*join)
    bound_zero,bound_join=bound(zero),bound(join)
    remnant_join=medium.nucleus_mass-mi+bound_join.removal
    forward_momentum=energy-pauli
    minimum_lepton_slope=forward_momentum/jnp.sqrt(ml*ml+forward_momentum**2)
    bracket=(join>0)&(pauli>0)&(forward_momentum>0)&(ml>0)&(mi>0)&(mf>0)
    bracket=bracket&jnp.isfinite(radius)&(radius>=0)&jnp.isfinite(removal)&(removal>=0)
    bracket=bracket&jnp.isfinite(energy)&jnp.isfinite(q2_min)&(q2_min>=0)
    bracket=bracket&jnp.isfinite(medium.local_hbarc)&(medium.local_hbarc>0)
    bracket=bracket&jnp.isfinite(medium.pauli_hbarc)&(medium.pauli_hbarc>0)
    bracket_residuals=jnp.stack((residual(zero),residual(join)))
    bracket=bracket&bound_zero.valid&bound_join.valid&(remnant_join>on_join)&(bound_zero.energy>join)
    bracket=bracket&(join/on_join<minimum_lepton_slope)&(bracket_residuals[0]>0)&(bracket_residuals[1]<0)

    def solve_root(_):
        def solve(function, guess):
            def bisect(_, edges):
                lo,hi=edges
                middle=(lo+hi)/2
                positive=function(middle)>0
                return jnp.where(positive,middle,lo),jnp.where(positive,hi,middle)
            lo,hi=jax.lax.fori_loop(0,52,bisect,(zero,join))
            return (lo+hi)/2

        def tangent_solve(linear, rhs):
            return rhs/linear(jnp.ones_like(rhs))

        return jax.lax.custom_root(residual,join/2,solve,tangent_solve)

    root=jax.lax.cond(bracket,solve_root,lambda _:zero,None)
    bound_root=bound(root)
    off_shell_mass2=bound_root.energy**2-root**2
    invariant=off_shell_mass2+2*energy*(bound_root.energy-root)
    lepton_momentum=energy+root-pauli
    lepton_energy=jnp.sqrt(ml*ml+lepton_momentum**2)
    remnant_root=medium.nucleus_mass-mi+bound_root.removal
    on_root=jnp.sqrt(mi*mi+root*root)
    bound_slope=root*(remnant_root/on_root-1.)/jnp.sqrt(remnant_root**2+root**2)
    slope=bound_slope-lepton_momentum/lepton_energy

    # Check that the other orientation roots are strictly outside the panel
    # at this event. These checks are local to the new momentum boundary.
    backward_ceiling_clear=(lepton_momentum-pauli)**2<(energy-root)**2
    floor_active=jnp.asarray(q2_min)>0
    floor=jnp.where(floor_active,q2_min,1.)
    off_shell_mass=q._positive_sqrt(off_shell_mass2)
    nu=(floor+mf*mf-off_shell_mass2)/(2*jnp.where(off_shell_mass>0,off_shell_mass,1.))
    rest_required=(floor+ml*ml)/(2*floor)*(nu+jnp.sqrt(nu*nu+floor))
    floor_clear=energy*(bound_root.energy+root)<off_shell_mass*rest_required
    lz=lepton_energy-(ml*ml+floor)/(2*energy)
    intersections_clear=lepton_momentum**2-lz**2<0
    competing_roots_clear=(invariant>(mf+ml)**2)&backward_ceiling_clear
    competing_roots_clear=competing_roots_clear&(~floor_active|(floor_clear&intersections_clear))
    valid=bracket&(root>0)&(root<join)&bound_root.valid&(slope<0)&competing_roots_clear
    return PauliForwardBoundary(jnp.where(valid,root,jnp.nan),join,valid,
                               residual(root),slope,bracket_residuals,competing_roots_clear)


def pauli_forward_momentum_rule(local, parameters, medium, spec, radial_spec, energy,
                                radius, *, order=8, initial_mass=None, final_mass=None,
                                lepton_mass=None,q2_min=w.NATIVE_Q2_MIN):
    """Three Gaussian pieces per radius, with one conditional histogram mass.

    The third result is the support flag for this candidate profile. Only
    consume the rule as a support-aligned rule when that flag is true.
    """
    if not radial_spec.force_positive or not radial_spec.momentum_dependent:
        raise NotImplementedError('Pauli-forward partition requires positive momentum-dependent removal')
    boundary=pauli_forward_boundary(radius,parameters.removal,medium,spec,energy,
                                    initial_mass=initial_mass,final_mass=final_mass,
                                    lepton_mass=lepton_mass,q2_min=q2_min)
    mi=w.NEUTRON_MASS if initial_mass is None else initial_mass
    kf=n.local_fermi_momentum(radius,spec.target,hbarc=medium.local_hbarc)
    cap=jnp.sqrt(jnp.maximum(0.,(jnp.sqrt(mi*mi+kf*kf)+parameters.removal)**2-mi*mi))
    supported=boundary.valid&(boundary.join<cap)&(cap<local.pmax)
    rule,degenerate=_momentum_rule(local,parameters,medium,spec,radial_spec,radius,order=order,
                                  initial_mass=initial_mass,final_mass=final_mass,
                                  forward=jnp.where(supported,boundary.momentum,0.),cap=cap)
    return rule,degenerate,supported


def q0_forward_boundary(radius, removal, medium, spec, energy, *, initial_mass=None,
                        final_mass=None, lepton_mass=None, q2_min=w.NATIVE_Q2_MIN):
    """Forward recoil-ceiling root on the q0-controlled side of the join."""
    if (spec.target!=n.Target(12,6,True) or spec.probe_pdg!=14 or
            spec.binding_mode!='UseNuclearModel' or not spec.do_pauli):
        raise NotImplementedError('Q0-forward partition requires C12 nu_mu, nuclear-model binding and Pauli blocking')
    mi=w.NEUTRON_MASS if initial_mass is None else initial_mass
    mf=w.PROTON_MASS if final_mass is None else final_mass
    ml=w.LEPTON_MASSES[14] if lepton_mass is None else lepton_mass
    initial=state(jnp.asarray(0.),removal,jnp.asarray(0.),radius,medium,spec)
    kf=initial.kf_initial
    pauli=initial.pauli_kf
    mass_gap=(mi-mf)*(mi+mf)
    join=q._positive_sqrt(mf*mf+pauli*pauli-mi*mi)
    cap=jnp.sqrt(jnp.maximum(0.,(jnp.sqrt(mi*mi+kf*kf)+removal)**2-mi*mi))

    def bound(momentum):
        er=n.local_removal_energy(momentum,kf,mi,removal,momentum_dependent=True)
        p3=jnp.stack((momentum,0.*momentum,0.*momentum))
        return q.bind(initial._replace(momentum=p3,removal=er),spec,mi)

    def residual(momentum):
        on=jnp.sqrt(mi*mi+momentum*momentum)
        recoil=q._positive_sqrt(momentum*momentum+mass_gap)
        lepton=jnp.sqrt(ml*ml+(energy+momentum-recoil)**2)
        return energy+bound(momentum).energy-on-lepton

    bound_join,bound_cap=bound(join),bound(cap)
    remnant_cap=medium.nucleus_mass-mi+bound_cap.removal
    bracket_residuals=jnp.stack((residual(join),residual(cap)))
    bracket=(mass_gap>0)&(energy>q._positive_sqrt(mass_gap))&(cap>join)&(ml>0)&(mf>0)
    bracket=bracket&bound_join.valid&bound_cap.valid&(bound_join.energy>cap)
    bracket=bracket&(remnant_cap>jnp.sqrt(mi*mi+cap*cap))
    bracket=bracket&jnp.isfinite(radius)&(radius>=0)&jnp.isfinite(removal)&(removal>=0)
    bracket=bracket&jnp.isfinite(energy)&jnp.isfinite(q2_min)&(q2_min>=0)
    bracket=bracket&jnp.isfinite(medium.local_hbarc)&(medium.local_hbarc>0)
    bracket=bracket&jnp.isfinite(medium.pauli_hbarc)&(medium.pauli_hbarc>0)
    bracket=bracket&(bracket_residuals[0]>0)&(bracket_residuals[1]<0)

    def solve_root(_):
        def solve(function, guess):
            def bisect(_, edges):
                lo,hi=edges
                midpoint=(lo+hi)/2
                positive=function(midpoint)>0
                return jnp.where(positive,midpoint,lo),jnp.where(positive,hi,midpoint)
            lo,hi=jax.lax.fori_loop(0,52,bisect,(join,cap))
            return (lo+hi)/2

        def tangent_solve(linear, rhs):
            return rhs/linear(jnp.ones_like(rhs))

        return jax.lax.custom_root(residual,(join+cap)/2,solve,tangent_solve)

    root=jax.lax.cond(bracket,solve_root,lambda _:join,None)
    bound_root=bound(root)
    on=jnp.sqrt(mi*mi+root*root)
    recoil=q._positive_sqrt(root*root+mass_gap)
    lepton_momentum=energy+root-recoil
    lepton_energy=jnp.sqrt(ml*ml+lepton_momentum**2)
    remnant=medium.nucleus_mass-mi+bound_root.removal
    remnant_energy=jnp.sqrt(remnant*remnant+root*root)
    slope=root*(remnant/on-1.)/remnant_energy-root/on
    slope=slope-(lepton_momentum/lepton_energy)*(1.-root/jnp.where(recoil>0,recoil,1.))

    off_shell_mass2=bound_root.energy**2-root**2
    invariant=off_shell_mass2+2*energy*(bound_root.energy-root)
    backward_ceiling_clear=(lepton_momentum-recoil)**2<(energy-root)**2
    floor_active=jnp.asarray(q2_min)>0
    floor=jnp.where(floor_active,q2_min,1.)
    off_shell_mass=q._positive_sqrt(off_shell_mass2)
    nu=(floor+mf*mf-off_shell_mass2)/(2*jnp.where(off_shell_mass>0,off_shell_mass,1.))
    rest_required=(floor+ml*ml)/(2*floor)*(nu+jnp.sqrt(nu*nu+floor))
    floor_clear=energy*(bound_root.energy+root)<off_shell_mass*rest_required
    lz=lepton_energy-(ml*ml+floor)/(2*energy)
    intersections_clear=lepton_momentum**2-lz**2<0
    competing_roots_clear=(invariant>(mf+ml)**2)&backward_ceiling_clear
    competing_roots_clear=competing_roots_clear&(~floor_active|(floor_clear&intersections_clear))
    valid=bracket&(root>join)&(root<cap)&bound_root.valid&(slope<0)&competing_roots_clear
    return PauliForwardBoundary(jnp.where(valid,root,jnp.nan),join,valid,
                               residual(root),slope,bracket_residuals,competing_roots_clear)


def q0_forward_momentum_rule(local, parameters, medium, spec, radial_spec, energy,
                             radius, *, order=8, initial_mass=None, final_mass=None,
                             lepton_mass=None, q2_min=w.NATIVE_Q2_MIN):
    """Split after the Pauli join, with one shared conditional normalization."""
    if not radial_spec.force_positive or not radial_spec.momentum_dependent:
        raise NotImplementedError('Q0-forward partition requires positive momentum-dependent removal')
    boundary=q0_forward_boundary(radius,parameters.removal,medium,spec,energy,
                                 initial_mass=initial_mass,final_mass=final_mass,
                                 lepton_mass=lepton_mass,q2_min=q2_min)
    mi=w.NEUTRON_MASS if initial_mass is None else initial_mass
    kf=n.local_fermi_momentum(radius,spec.target,hbarc=medium.local_hbarc)
    cap=jnp.sqrt(jnp.maximum(0.,(jnp.sqrt(mi*mi+kf*kf)+parameters.removal)**2-mi*mi))
    supported=boundary.valid&(cap<local.pmax)
    rule,degenerate=_momentum_rule(local,parameters,medium,spec,radial_spec,radius,order=order,
                                  initial_mass=initial_mass,final_mass=final_mass,
                                  forward=jnp.where(supported,boundary.momentum,boundary.join),
                                  cap=cap,forward_after_join=True)
    return rule,degenerate,supported


def support_momentum_rule(local, parameters, medium, spec, radial_spec, energy,
                          radius, *, order=8, initial_mass=None, final_mass=None,
                          lepton_mass=None, q2_min=w.NATIVE_Q2_MIN):
    """Use either certified forward root on the regular retained C12 profile."""
    if not radial_spec.force_positive or not radial_spec.momentum_dependent:
        raise NotImplementedError('Support split requires positive momentum-dependent removal')
    opts = dict(initial_mass=initial_mass, final_mass=final_mass,
                lepton_mass=lepton_mass, q2_min=q2_min)
    pauli = pauli_forward_boundary(radius, parameters.removal, medium, spec, energy, **opts)
    q0 = q0_forward_boundary(radius, parameters.removal, medium, spec, energy, **opts)
    mi = w.NEUTRON_MASS if initial_mass is None else initial_mass
    kf = n.local_fermi_momentum(radius, spec.target, hbarc=medium.local_hbarc)
    cap = q._positive_sqrt((jnp.sqrt(mi * mi + kf * kf) + parameters.removal)**2 - mi * mi)
    supported = (pauli.valid ^ q0.valid) & (pauli.join < cap) & (cap < local.pmax)
    forward = jnp.where(pauli.valid, pauli.momentum, jnp.where(q0.valid, q0.momentum, pauli.join))
    rule, degenerate = _momentum_rule(local, parameters, medium, spec, radial_spec, radius,
        order=order, initial_mass=initial_mass, final_mass=final_mass, forward=forward, cap=cap,
        forward_after_join=None)
    return rule, degenerate, supported


def kinematic_momentum_rule(local, parameters, medium, spec, radial_spec, energy,
                            radius, *, order=8, initial_mass=None, final_mass=None,
                            lepton_mass=None, q2_min=w.NATIVE_Q2_MIN):
    """Certified monotone forward-recoil split, including absent and tied roots."""
    initial = state(jnp.asarray(0.), parameters.removal, jnp.asarray(0.), radius, medium, spec)
    boundary = forward_geometry.forward_recoil(initial, spec, radial_spec, energy,
        parameters.removal, local.pmax, initial_mass=initial_mass, final_mass=final_mass,
        lepton_mass=lepton_mass)
    if radial_spec.force_positive and radial_spec.momentum_dependent:
        mi = initial_mass
        if mi is None:
            mi = w.NEUTRON_MASS if spec.target.neutron else w.PROTON_MASS
        positive_endpoint = n.positive_removal_cap(initial.kf_initial, mi, parameters.removal)
        cap = jnp.where(positive_endpoint <= local.pmax, boundary.cap, -1.)
    else:
        cap = jnp.asarray(-1.)
    rule, degenerate = _momentum_rule(local, parameters, medium, spec, radial_spec, radius,
        order=order, initial_mass=initial_mass, final_mass=final_mass,
        forward=boundary.root, cap=cap, forward_after_join=None)
    return rule, degenerate | boundary.degenerate, boundary.certified


def orientation_rule(momentum, removal, radius, medium, spec, energy, *, order=8,
                     initial_mass=None, final_mass=None, lepton_mass=None,q2_min=w.NATIVE_Q2_MIN):
    """LocalFGM state constructor for the common isotropic orientation rule."""
    initial=state(momentum,removal,jnp.asarray(0.),radius,medium,spec)
    result=orientation_rule_for_state(initial,momentum,spec,energy,order=order,
        initial_mass=initial_mass,final_mass=final_mass,lepton_mass=lepton_mass,q2_min=q2_min)
    valid=result.valid&jnp.isfinite(radius)&(radius>=0)
    valid=valid&jnp.isfinite(medium.local_hbarc)&(medium.local_hbarc>0)
    valid=valid&jnp.isfinite(medium.pauli_hbarc)&(medium.pauli_hbarc>0)
    return result._replace(cosine=jnp.where(valid,result.cosine,jnp.nan),
        weights=jnp.where(valid,result.weights,jnp.nan),
        threshold_fraction=jnp.where(valid,result.threshold_fraction,jnp.nan),
        valid=valid,edges=jnp.where(valid,result.edges,jnp.nan))


def orientation_rule_for_state(initial, momentum, spec, energy, *, order=8,
                               initial_mass=None, final_mass=None,
                               lepton_mass=None,q2_min=w.NATIVE_Q2_MIN):
    """Isotropic dc/2 measure with its live two-body threshold endpoint.

    The omitted angular interval contributes zero. Weights retain its loss and
    are not divided by the above-threshold fraction. Further native Q²/Pauli
    support is enforced by the angular integral, not this threshold rule.
    """
    if isinstance(order,bool) or not isinstance(order,int) or order<2:
        raise ValueError('Orientation order must be an integer >=2')
    mi=(w.NEUTRON_MASS if spec.target.neutron else w.PROTON_MASS) if initial_mass is None else initial_mass
    mf=(w.PROTON_MASS if spec.target.neutron else w.NEUTRON_MASS) if final_mass is None else final_mass
    ml=w.LEPTON_MASSES[abs(spec.probe_pdg)] if lepton_mass is None else lepton_mass
    bound=q.bind(initial,spec,mi)
    safe_energy=jnp.where(jnp.isfinite(energy)&(energy>0),energy,1.)
    safe_bound=jnp.where(bound.valid,bound.energy,mi)
    numerator=safe_bound**2-momentum**2+2*safe_energy*safe_bound-(mf+ml)**2
    edge=numerator/(2*safe_energy*jnp.where(momentum>0,momentum,1.))
    edge=jnp.where(momentum>0,edge,jnp.where(numerator>0,1.,-1.))
    high=jnp.clip(edge,-1.,1.)
    safe_p=jnp.where(momentum>0,momentum,1.)
    moff2=safe_bound**2-momentum**2
    safe_moff=jnp.sqrt(jnp.where(moff2>0,moff2,1.))
    # The native numerical Q² floor enters/leaves the physical transfer
    # interval at one target-rest beam energy. This is a live c boundary.
    floor_active=jnp.isfinite(q2_min)&(q2_min>0)
    floor=jnp.where(floor_active,q2_min,1.)
    nu=(floor+mf*mf-moff2)/(2*safe_moff)
    rest_required=(floor+ml*ml)/(2*floor)*(nu+jnp.sqrt(nu*nu+floor))
    floor_root=(safe_bound-safe_moff*rest_required/safe_energy)/safe_p
    floor_root=jnp.where(floor_active&(momentum>0),floor_root,-1.)
    roots=[jnp.array([floor_root])];degenerate=jnp.asarray(False)
    if spec.binding_mode!='OnShell':
        on_energy=jnp.sqrt(mi*mi+momentum*momentum)
        recoil_energy=jnp.maximum(on_energy,jnp.sqrt(mf*mf+initial.pauli_kf**2)) if spec.do_pauli else on_energy
        lepton_energy=safe_energy+safe_bound-recoil_energy
        physical=(lepton_energy>=ml)&(recoil_energy>=mf)&(momentum>0)
        lp=q._positive_sqrt(lepton_energy*lepton_energy-ml*ml)
        rp=q._positive_sqrt(recoil_energy*recoil_energy-mf*mf)
        total_momentum2=jnp.array([(lp-rp)**2,(lp+rp)**2])
        crossings=(total_momentum2-safe_energy**2-momentum**2)/(2*safe_energy*safe_p)
        roots.append(jnp.where(physical,crossings,-1.))
        # Intersections of the energy ceiling with the Q² floor. Fixing
        # lepton energy and Q² fixes its z component; the transverse scalar
        # product with the initial momentum reaches ± its maximum at a
        # quadratic pair of initial-direction roots.
        lz=lepton_energy-(ml*ml+floor)/(2*safe_energy)
        transverse2=lepton_energy*lepton_energy-ml*ml-lz*lz
        s0=moff2+2*safe_energy*safe_bound
        aa=(safe_energy+safe_bound)*lepton_energy-(s0+ml*ml-mf*mf)/2-safe_energy*lz
        bb=momentum*(safe_energy-lz);cc=momentum*momentum*transverse2
        coefficients=jnp.array([bb*bb+cc,2*aa*bb,aa*aa-cc])
        relevant=physical&floor_active&(transverse2>=0)
        coefficients=jnp.where(relevant,coefficients,jnp.array([0.,0.,1.]))
        values=angular._polynomial_roots(coefficients);roots.append(values)
        discriminant=coefficients[1]**2-4*coefficients[0]*coefficients[2]
        degenerate=(coefficients[0]!=0)&(discriminant==0)&jnp.any((values>-1)&(values<high))
        degenerate=degenerate|(physical&((lepton_energy==ml)|(recoil_energy==mf)))
    else:roots.extend((jnp.full(2,-1.),jnp.full(2,-1.)))
    boundaries=jnp.sort(jnp.concatenate((jnp.array([-1.,high]),jnp.clip(jnp.concatenate(roots),-1.,high))))
    lo,hi=boundaries[:-1,None],boundaries[1:,None];width=hi-lo
    x,weights=np.polynomial.legendre.leggauss(order);u=jnp.asarray((x+1)/2)
    # This change of variables regularizes the threshold square-root endpoint.
    t=jnp.sin(jnp.pi*u/2)**2;derivative=jnp.pi/2*jnp.sin(jnp.pi*u)
    cosine=lo+width*t;cosine=jnp.where(width>0,cosine,0.)
    weights=width/2*derivative*jnp.asarray(weights/2)
    valid=bound.valid&jnp.isfinite(momentum)&(momentum>=0)&jnp.isfinite(energy)&(energy>0)
    valid=valid&jnp.isfinite(mf)&(mf>0)&jnp.isfinite(ml)&(ml>=0)
    valid=valid&jnp.isfinite(q2_min)&(q2_min>=0)
    return OrientationRule(jnp.where(valid,cosine.reshape(-1),jnp.nan),jnp.where(valid,weights.reshape(-1),jnp.nan),
                           jnp.where(valid,(high+1)/2,jnp.nan),valid,degenerate|(momentum==0),
                           jnp.where(valid,boundaries,jnp.nan))


def _fixed_histogram_radius(parameters, local, radial_parameters, medium, spec, radial_spec,
                 energy, radius, *, momentum_order=8, orientation_order=8,
                 angular_order=16, phi_order=12, momentum_partition='join',
                 angular_method='beam', maxwell_boltzmann=None, mb_order=16,
                 _boundary_details=False, **options):
    """Raw normalized initial-state average at one radius, without vertex fold.

    The isotropic momentum azimuth integrates to one by rotational symmetry.
    Initial polar weights are dc/2, and the momentum weights are the native
    histogram measure, conditioned only on the configured removal-energy rule.
    The shifted-transfer method integrates azimuth exactly. The automatic
    support split covers the two certified forward roots of the retained
    profile. A native-bin rule is available for other support branches and
    requires independent convergence checks.
    """
    mi=options.get('initial_mass')
    if mi is None:mi=w.NEUTRON_MASS if spec.target.neutron else w.PROTON_MASS
    replacement = maxwell_boltzmann is not None and not radial_spec.force_positive
    activation_boundary = jnp.asarray(False)
    if replacement:
        geometry_state = state(jnp.asarray(0.), radial_parameters.removal, jnp.asarray(0.),
                               radius, medium, spec)
        response_boundaries = None
        join_degenerate = jnp.asarray(False)
        if radial_spec.momentum_dependent:
            forward = forward_geometry.forward_recoil(geometry_state, spec,
                replace(radial_spec, force_positive=True), energy, radial_parameters.removal,
                local.pmax, initial_mass=mi, final_mass=options.get('final_mass'),
                lepton_mass=options.get('lepton_mass'))
            response_boundaries = jnp.array([forward.join,
                                             jnp.where(forward.certified, forward.root, 0.)])
            join_degenerate = forward.certified & forward.degenerate
        momenta, activation_boundary, _ = mb.momentum_rule(local, radial_parameters,
            spec.target, mi, radius, radial_spec, nucleus_mass=medium.nucleus_mass,
            bound_replacement=spec.binding_mode == 'UseNuclearModel',
            order=momentum_order, hbarc=medium.local_hbarc,
            support_edges=response_boundaries, replacement_parameters=maxwell_boltzmann)
        initial_valid = momenta.valid
        initial_unsupported = jnp.asarray(False)
    elif momentum_partition=='join':
        momenta,join_degenerate=momentum_rule(local,radial_parameters,medium,spec,radial_spec,radius,
                            order=momentum_order,initial_mass=mi,final_mass=options.get('final_mass'))
        initial_valid=momenta.valid
        initial_unsupported=jnp.asarray(False)
    elif momentum_partition == 'native-bins':
        momenta = radial.conditional_rule(local, radial_parameters, spec.target, mi,
            radius, radial_spec, gauss_legendre(momentum_order), hbarc=medium.local_hbarc)
        join_degenerate = jnp.asarray(False)
        initial_valid = momenta.valid
        initial_unsupported = jnp.asarray(False)
    elif momentum_partition in ('pauli-forward','q0-forward','support','kinematic'):
        if set(parameters)!=set(w.cc_parameter_keys()):
            raise ValueError('Expected the complete BBA07/Dipole LS CC parameter tree')
        mf=options.get('final_mass')
        ml=options.get('lepton_mass')
        floor=options.get('q2_min',w.NATIVE_Q2_MIN)
        partition_rule = {
            'pauli-forward': pauli_forward_momentum_rule,
            'q0-forward': q0_forward_momentum_rule,
            'support': support_momentum_rule,
            'kinematic': kinematic_momentum_rule,
        }[momentum_partition]
        momenta,join_degenerate,supported=partition_rule(
            local,radial_parameters,medium,spec,radial_spec,energy,radius,order=momentum_order,
            initial_mass=mi,final_mass=mf,lepton_mass=ml,q2_min=floor)
        if mf is None:
            mf = w.PROTON_MASS if spec.target.neutron else w.NEUTRON_MASS
        ml=w.LEPTON_MASSES[abs(spec.probe_pdg)] if ml is None else ml
        inputs_valid=w._valid_inputs(parameters,energy,jnp.asarray(0.),mi,mf,ml,floor,
                                    options.get('gf',w.FERMI_CONSTANT))
        pion_mass=options.get('pion_mass',w.CHARGED_PION_MASS)
        inputs_valid=inputs_valid&jnp.isfinite(pion_mass)&(pion_mass>0)
        inputs_valid=inputs_valid&jnp.isfinite(medium.nucleus_mass)&(medium.nucleus_mass>0)
        inputs_valid=inputs_valid&(parameters['QEL-CC-XSecScale']>=0)&(parameters['AnomMagnMoment-P']!=0)
        initial_valid=momenta.valid&inputs_valid
        initial_unsupported=~supported
    else:
        raise ValueError('Unknown fixed-radius momentum partition')
    if angular_method == 'beam':
        def integrate(initial):
            return angular.integral(parameters, initial, spec, energy, order=angular_order,
                                    phi_order=phi_order, **options)
    elif angular_method == 'shifted-transfer':
        prepared = bba07.prepare(parameters)

        def integrate(initial):
            return invariants._integral(parameters, prepared, initial, spec, energy,
                                        order=angular_order, **options)
    else:
        raise ValueError('Unknown fixed-radius angular method')
    geometry={k:v for k,v in options.items() if k in ('initial_mass','final_mass','lepton_mass','q2_min')}
    def direction_average(momentum, removal):
        directions=orientation_rule(momentum,removal,radius,medium,spec,energy,
                                    order=orientation_order,**geometry)
        initial=state(momentum,removal,jnp.asarray(0.),radius,medium,spec)
        preflight=q.differential(parameters,initial,spec,energy,.23,.71,
            **{k:v for k,v in options.items() if k in ('initial_mass','final_mass','lepton_mass','q2_min','gf','pion_mass')})
        def direction_step(accumulator, direction):
            cosine,orientation_weight=direction
            initial=state(momentum,removal,cosine,radius,medium,spec)
            prediction=integrate(initial)
            value,status,gradient=prediction.values[0],prediction.value_status[0],prediction.gradient_status[0]
            accepted=(status==Status.OK)|(status==Status.PHYSICAL_ZERO)
            return (accumulator[0]+orientation_weight*jnp.where(accepted,value,0.),
                    accumulator[1]&(status!=Status.INVALID_INPUT),
                    accumulator[2]|((orientation_weight>0)&(gradient==Status.UNDEFINED_DERIVATIVE)),
                    accumulator[3]|(status==Status.UNSUPPORTED)),None
        def active_direction(accumulator,direction):
            return jax.lax.cond(direction[1]>0,lambda _:direction_step(accumulator,direction),lambda _:(accumulator,None),operand=None)
        angular_value,angular_valid,degenerate,unsupported=jax.lax.scan(
            jax.checkpoint(active_direction),(jnp.asarray(0.),preflight.value_status[0]!=Status.INVALID_INPUT,directions.degenerate,jnp.asarray(False)),
            (directions.cosine,directions.weights))[0]
        return angular_value, directions.valid & angular_valid, degenerate, unsupported

    def replacement_average(momentum, removal):
        def replace():
            limit = mb.upper_limit(medium.nucleus_mass, mi, momentum)
            splits = None
            if spec.binding_mode == 'UseNuclearModel':
                splits = mb_geometry.removal_breakpoints(momentum, medium, spec, energy,
                    geometry_state.pauli_kf, initial_mass=mi,
                    final_mass=options.get('final_mass'), lepton_mass=options.get('lepton_mass'))
            draw = mb.rule(maxwell_boltzmann, limit, order=mb_order, support_edges=splits)
            valid = draw.value_status == Status.OK
            if spec.binding_mode != 'UseNuclearModel':
                value, state_valid, degenerate, unsupported = direction_average(momentum, removal)
                return value, state_valid & valid, degenerate, unsupported

            def add(carry, entry):
                er, weight = entry

                def response():
                    value, accepted, degenerate, unsupported = direction_average(momentum, er)
                    return (carry[0] + weight * value, carry[1] & accepted,
                            carry[2] | degenerate, carry[3] | unsupported)

                return jax.lax.cond(valid & (weight > 0.), response, lambda: carry), None

            initial = (jnp.asarray(0.), valid, jnp.asarray(False), jnp.asarray(False))
            return jax.lax.scan(jax.checkpoint(add), initial, (draw.removal, draw.weights))[0]

        return jax.lax.cond(removal < 0., replace, lambda: direction_average(momentum, removal))

    def momentum_step(carry, entry):
        momentum, removal, weight = entry
        response = replacement_average if replacement else direction_average
        angular_value, angular_valid, degenerate, unsupported = response(momentum, removal)
        return (carry[0]+weight*angular_value,carry[1]&angular_valid,
                carry[2]|degenerate,carry[3]|unsupported),None
    def active_step(carry,entry):
        active=entry[2]>0
        if not replacement and momentum_partition not in ('join','native-bins'):
            active=active&supported&inputs_valid
        return jax.lax.cond(active,lambda _:momentum_step(carry,entry),lambda _:(carry,None),operand=None)
    value,valid,degenerate,unsupported=jax.lax.scan(jax.checkpoint(active_step),
        (jnp.asarray(0.),initial_valid,jnp.asarray(False),initial_unsupported),
        (momenta.momentum,momenta.removal,momenta.weights))[0]
    valid=valid&jnp.isfinite(value)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(unsupported,Status.UNSUPPORTED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    flags = (marker(join_degenerate, Boundary.MOMENTUM) | marker(degenerate, Boundary.ANGULAR) |
             marker(activation_boundary, Boundary.MB_ACTIVATION))
    gradient=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(unsupported,Status.UNSUPPORTED,
        jnp.where(flags != 0,Status.UNDEFINED_DERIVATIVE,Status.OK)))
    prediction = Prediction(jnp.atleast_1d(jnp.where(valid&~unsupported,value,jnp.nan)),
        jnp.atleast_1d(status),jnp.atleast_1d(gradient),jnp.full((1,),jnp.nan))
    return (prediction, flags) if _boundary_details else prediction


def fixed_radius(parameters,local,radial_parameters,medium,spec,radial_spec,
                 energy,radius,*,momentum_order=8,orientation_order=8,
                 angular_order=16,phi_order=12,momentum_partition='join',
                 angular_method='beam',maxwell_boltzmann=None,mb_order=16,
                 measure_profile='native_accepted_state',_boundary_details=False,**options):
    """Native accepted state average; the public histogram remains opt-in.

    A finite empty LocalFGM histogram yields the accepted zero-momentum atom.
    Its removal/rejection/replacement law is shared with the general nuclear
    owner. Nonempty rules retain the existing support partitions unchanged.
    """
    if measure_profile not in ('native_accepted_state','native_public_probability'):
        raise ValueError('Unknown LocalFGM measure profile')
    if momentum_partition not in ('join','native-bins','pauli-forward','q0-forward','support','kinematic'):
        raise ValueError('Unknown fixed-radius momentum partition')
    def histogram():
        return _fixed_histogram_radius(parameters,local,radial_parameters,medium,spec,radial_spec,
            energy,radius,momentum_order=momentum_order,orientation_order=orientation_order,
            angular_order=angular_order,phi_order=phi_order,momentum_partition=momentum_partition,
            angular_method=angular_method,maxwell_boltzmann=maxwell_boltzmann,mb_order=mb_order,
            _boundary_details=_boundary_details,**options)
    if measure_profile=='native_public_probability':return histogram()
    if angular_method not in ('beam','shifted-transfer'):
        raise ValueError('Unknown fixed-radius angular method')
    mi=options.get('initial_mass')
    if mi is None:mi=w.NEUTRON_MASS if spec.target.neutron else w.PROTON_MASS
    kf=n.local_fermi_momentum(radius,spec.target,hbarc=medium.local_hbarc)
    def atom():
        replacement=maxwell_boltzmann if not radial_spec.force_positive else None
        size=1 if replacement is None else 5*mb_order
        draw=accepted_measure.local_empty_rule(radial_parameters.removal,kf,mi,
            momentum_dependent=radial_spec.momentum_dependent,force_positive=radial_spec.force_positive,
            replacement_parameters=replacement,nucleus_mass=medium.nucleus_mass,
            replacement_order=mb_order,size=size,
            valid=jnp.isfinite(radius)&(radius>=0)&jnp.isfinite(mi)&(mi>0)&
                jnp.isfinite(medium.local_hbarc)&(medium.local_hbarc>0))
        def one(er):
            initial=state(jnp.asarray(0.),er,jnp.asarray(0.),radius,medium,spec)
            # The atom stays exactly p=0 under every scalar XML variation.
            # Its azimuth is therefore integrated exactly for either angular
            # option. The unrestricted transverse-state topology flag does
            # not apply; physical threshold/constraint ties remain flagged.
            return invariants.integral(parameters,initial,spec,energy,
                order=angular_order,fixed_collinear=True,**options)
        def step(carry,entry):
            er,weight=entry
            def active():
                result=one(er);status=result.value_status[0]
                good=(status==Status.OK)|(status==Status.PHYSICAL_ZERO)
                return (carry[0]+weight*jnp.where(good,result.values[0],0.),carry[1]&good,
                    carry[2]|(status==Status.UNSUPPORTED),
                    carry[3]|(result.gradient_status[0]==Status.UNDEFINED_DERIVATIVE))
            return jax.lax.cond(draw.valid&(weight>0),active,lambda:carry),None
        value,valid,unsupported,degenerate=jax.lax.scan(jax.checkpoint(step),
            (jnp.asarray(0.),draw.valid,jnp.asarray(False),jnp.asarray(False)),
            (draw.removal,draw.weights))[0]
        valid &= jnp.isfinite(value)
        removal=n.local_removal_energy(jnp.asarray(0.),kf,mi,radial_parameters.removal,
            momentum_dependent=radial_spec.momentum_dependent)
        activation=(removal==0) if replacement is not None else jnp.asarray(False)
        flags=marker(degenerate,Boundary.ANGULAR)|marker(activation,Boundary.MB_ACTIVATION)
        status=jnp.where(unsupported,Status.UNSUPPORTED,jnp.where(~valid,Status.INVALID_INPUT,
            jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
        gradient=jnp.where(status>Status.PHYSICAL_ZERO,status,
            jnp.where(flags!=0,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED))
        result=Prediction(jnp.atleast_1d(jnp.where(valid&~unsupported,value,jnp.nan)),
            jnp.atleast_1d(status),jnp.atleast_1d(gradient),jnp.full((1,),jnp.nan))
        return (result,flags) if _boundary_details else result
    return jax.lax.cond(n.local_empty_histogram(local,kf,radial_spec.histogram),atom,histogram)
