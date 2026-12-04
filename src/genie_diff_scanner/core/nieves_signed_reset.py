"""Stationary checked owner for the deterministic signed LocalFGM source."""
from dataclasses import replace

import jax
import jax.numpy as jnp

from ..models import nuclear_general as general
from ..models import nuclear_measure as measure
from ..models import nuclear_nieves_total as total
from ..models import nuclear_qel_mb_geometry as geometry
from .contracts import Status
from .nieves_scaled_operators import with_yield_scaled_derivatives
from .prediction_adapter import valid_status


def compile_retained_signed(adapter, *, declaration, resolved, apply_ff, template,
                            spec, config, controls, physics, hbarc, angular_rules):
    """Qualify the C12 no-MB stationary source on independently refined rules."""
    child=resolved.child
    if (child.selection.algorithm.name!='genie::LocalFGM' or not child.flags['momentum_dependent']
            or child.flags['force_positive'] or child.flags['use_mb'] or child.target.a!=12
            or child.target.z!=6 or not child.target.neutron or spec.probe_pdg!=14
            or spec.binding_mode!='UseNuclearModel' or not spec.do_pauli
            or config.do_rpa or config.do_coulomb or config.use_averaged_tensor
            or not (config.average_over_nucleons and config.lindhard_local and config.pauli_local)):
        raise ValueError('Expected the C12 deterministic signed LocalFGM reset profile')
    if not isinstance(declaration,dict) or set(declaration)!={'coarse','fine'}:
        raise ValueError('Declare paired signed source rules')
    rules=[]
    for name in ('coarse','fine'):
        settings=declaration[name]
        if not isinstance(settings,dict) or set(settings)!={'momentum','panels'}:
            raise ValueError('Declare signed momentum order and partition count')
        source_rule=settings['momentum'],settings['panels']
        if any(type(x) is not int or x<2 for x in source_rule):
            raise ValueError('Signed momentum order and partition count must be at least two')
        rules.append(source_rule)
    if any(a>=b for a,b in zip(*rules,strict=True)):
        raise ValueError('Refine both signed source axes')

    fields=('src_fraction','removal')
    names=[]
    for field in fields:
        matches=[x.coordinate for x in resolved.parameter_fields if x.field==field]
        if len(matches)!=1 or sum(x.coordinate==matches[0] for x in resolved.parameter_fields)!=1:
            raise ValueError('Independent SRC and removal coordinates are required')
        names.append(matches[0])
    cutoff,shift=controls['influence_cutoff'],controls['qvalue_shift']
    if cutoff is None or shift is None or set(names)&set(controls.values()):
        raise ValueError('Explicit independent cutoff and shift controls are required')
    if any(rule.uses_transfer_ring or not rule.cosine_scan for rule in angular_rules):
        raise ValueError('The signed stationary chart requires cosine bracketing')

    radius=jnp.asarray(0.)
    mi=physics['initial_mass']
    kf=general.local_fermi_momentum(radius,child.target,hbarc=hbarc)
    state=template._replace(pauli_kf=kf,momentum=jnp.zeros(3))
    response_parameters={**physics,'hbarc':hbarc}
    recoil_parameters={key:physics[key] for key in ('initial_mass','final_mass','lepton_mass','q2_min')}

    def available(p,points,selected):
        src=p[names[0]]
        return (set(selected)<=set(names)) & (points[:,0]>p[cutoff]) & (src>0.) & (src<1.)

    def boundary(p,points,selected):
        original=adapter.boundary_kernel(p,points,selected) if adapter.boundary_kernel else False
        src=p[names[0]]
        return original | ((names[0] in selected) & ((src==0.) | (src==1.)))

    def fold(p,row,angular,order,panels):
        energy=row[0]
        source=resolved.rebind(p)
        offset=source.parameters.removal
        top=jnp.hypot(mi,kf)+offset
        # The native owner generates at r=0 and then resets momentum before
        # UseNuclearModel binding. The remnant and struck rest energies must
        # remain positive over the entire retained signed removal interval.
        smallest_removal=top-jnp.hypot(mi,source.parameters.momentum.pmax)
        physical=(top-mi<mi) & (template.nucleus_mass+smallest_removal>mi)
        valid=(physical & jnp.isfinite(top) & jnp.isfinite(p[cutoff])
               & jnp.isfinite(energy) & (energy>0.))
        zero=total._status(jnp.asarray(0.),True)

        def on_stationary():
            removal_edges=geometry.stationary_removal_breakpoints(spec,energy,kf,**recoil_parameters)
            contact_energy=top-removal_edges
            interior=contact_energy>mi
            radicand=(contact_energy-mi)*(contact_energy+mi)
            contacts=jnp.where(interior,jnp.sqrt(jnp.where(interior,radicand,1.)),0.)
            edges=jnp.concatenate((jnp.linspace(0.,source.parameters.momentum.pmax,panels+1),contacts))
            law=measure.conditional_rule(source,radius,mass=mi,nucleus_mass=template.nucleus_mass,
                order=order,hbarc=hbarc,momentum_boundaries=edges)
            def response(item):
                w,weight=item
                return jax.lax.cond(weight>0.,lambda:total.angular_integral(apply_ff(p),
                    state._replace(removal=w),spec,energy,radius=radius,potential=0.,
                    relative_q_shift=p[shift],config=config,rule=angular,**response_parameters),lambda:zero)
            values=jax.lax.map(response,(law.removal,law.weights))
            result=total._collapse(law.weights,values)
            valid_result=law.valid & (jnp.abs(jnp.sum(law.weights)-1.)<5e-14)
            qualified=jnp.where((result.gradient_status==Status.UNQUALIFIED)&valid_status(result.value_status),
                                result.value_status,result.gradient_status)
            return jax.lax.cond(valid_result,lambda:result._replace(gradient_status=qualified),
                                lambda:total._status(jnp.asarray(jnp.nan),False))
        return jax.lax.cond(valid & (energy>p[cutoff]),on_stationary,
            lambda:total._status(jnp.asarray(jnp.nan),valid,Status.UNSUPPORTED))

    def batching(angular,source_rule):
        @jax.jit
        def call(p,x):
            result=jax.lax.map(lambda row:fold(p,row,angular,*source_rule),x)
            return jax.tree_util.tree_map(lambda item:item.T,result)
        return call

    coarse,fine=(batching(angular,source) for angular,source in zip(angular_rules,rules,strict=True))
    result=replace(adapter,kernel=lambda p,x:fine(p,x).total,coarse_kernel=lambda p,x:coarse(p,x).total,
        prediction_kernel=fine,coarse_prediction_kernel=coarse,availability_kernel=available,
        boundary_kernel=boundary)
    return with_yield_scaled_derivatives(result,transpose_from_jacobian=True)
