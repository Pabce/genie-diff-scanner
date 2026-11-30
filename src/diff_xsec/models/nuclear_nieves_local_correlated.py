"""Exact-mass panels for the deterministic correlated LocalFGM measure."""
import jax
import jax.numpy as jnp

from ..numerics.moving_boundary import gauss_legendre
from . import nuclear_general as nuclear
from . import nuclear_histogram_quadrature as histogram
from . import nuclear_measure as measure


def conditional_rule(child, radius, *, initial_mass, hbarc, panels, order,
                     momentum_contacts=()):
    """Keep the live ForcePositive cap in its literal partially clipped bin.

    Full-bin panels have fixed endpoints as removal changes inside a native
    topology cell. Their weights are the corresponding portions of the
    normalized accepted law. The sole partially accepted bin keeps its
    original uniform measure and contributes with its exact accepted mass.
    """
    if (child.selection.algorithm.name!='genie::LocalFGM'
            or not child.flags['momentum_dependent'] or not child.flags['force_positive']):
        raise ValueError('Expected the correlated LocalFGM ForcePositive route')
    if type(panels) is not int or panels<1:
        raise ValueError('A positive static count of full-bin panels is required')
    params = child.parameters
    kf = nuclear.local_fermi_momentum(radius, child.target, hbarc=hbarc)
    source = nuclear.local_histogram(params.momentum,kf,child.spec)
    numeric = (jnp.isfinite(radius) & (radius>=0.) & jnp.isfinite(initial_mass)
               & (initial_mass>0.) & jnp.isfinite(hbarc) & (hbarc>0.)
               & jnp.isfinite(params.removal))
    valid = numeric & nuclear.local_sampler_configuration_valid(
        params.momentum.src_fraction, params.src_removal_sigma)
    empty = nuclear.local_empty_histogram(params.momentum,kf,child.spec)
    gauss = gauss_legendre(order)
    zero = jnp.zeros(order)
    contacts = jnp.asarray(momentum_contacts)
    size = (panels+3+contacts.size)*order

    def moving():
        low,high,mass,acceptance = nuclear.positive_removal_histogram(
            source,kf,initial_mass,params.removal,momentum_dependent=True)
        clipped = (mass>0.) & (high<source.edges[1:])
        full_mass = jnp.where(clipped,0.,mass)
        full_end = jnp.max(jnp.where(full_mass>0.,high,0.))
        cuts = jnp.concatenate((jnp.linspace(0.,full_end,panels+1),
                                jnp.clip(contacts,0.,full_end)))
        full = histogram.partitioned_uniform_bins(low,high,full_mass,cuts,
            order=order,valid=source.valid & (acceptance>0.))
        index = jnp.argmax(clipped)

        def partial():
            width = high[index]-low[index]
            return low[index]+width*gauss.nodes,mass[index]*gauss.weights

        partial_nodes,partial_weights = jax.lax.cond(jnp.any(clipped),partial,lambda:(zero,zero))
        nodes = jnp.concatenate((full.nodes,partial_nodes))
        weights = jnp.concatenate((full.weights,partial_weights))
        removal = nuclear.local_removal_energy(nodes,kf,initial_mass,params.removal,
                                               momentum_dependent=True)
        normalized = jnp.abs(jnp.sum(weights)-1.)<5e-14
        success = valid & full.valid & normalized & jnp.isfinite(acceptance) & (acceptance>0.)
        return measure.StateRule(nodes,removal,weights,acceptance,success)

    def atom():
        return measure.local_empty_rule(params.removal,kf,initial_mass,momentum_dependent=True,
                                        force_positive=True,size=size,valid=valid)

    return jax.lax.cond(empty,atom,moving)


def response_contacts(child, initial, spec, radius, energy, *, initial_mass,
                      final_mass, lepton_mass, hbarc):
    """Known fixed-radius momentum joins, retaining the entire state law."""
    from . import nuclear_nieves_transfer as transfer
    from . import nuclear_qel_forward as forward
    from . import nuclear_radial as radial

    kf = nuclear.local_fermi_momentum(radius,child.target,hbarc=hbarc)
    state = initial._replace(kf_initial=kf,pauli_kf=kf)
    policy = radial.RadialSpec(child.spec,momentum_dependent=True,force_positive=True)
    joins = forward.forward_recoil(state,spec,policy,energy,child.parameters.removal,
        child.parameters.momentum.pmax,initial_mass=initial_mass,final_mass=final_mass,
        lepton_mass=lepton_mass)
    zero = transfer.zero_energy_recoil_contact(kf,initial_mass,final_mass)
    return jnp.array((joins.join,joins.root,zero))


def fixed_radius(parameters, template, spec, energy, child, radius, *, config,
                 state_panels, state_order, transfer_orders, atom_rule, binding_certificate,
                 relative_q_shift, initial_mass, final_mass, lepton_mass, gf, pion_mass,
                 q2_min, hbarc, split_contacts=True, _state_rule=None,
                 _split_fermi_witness=False, _literal_rule=False):
    """Evaluate the conditional response using the same narrow Local transfer chart."""
    from ..core.contracts import Status
    from . import nuclear_nieves_local_coulomb as chart
    from . import nuclear_nieves_transfer as transfer
    from . import nuclear_nieves_total as total

    if (config.do_coulomb or config.do_rpa or not
            (config.lindhard_local and config.pauli_local and spec.do_pauli)
            or spec.binding_mode!='UseNuclearModel' or spec.target!=child.target
            or spec.target.a!=2*spec.target.z):
        raise ValueError('Expected the symmetric LocalFGM response with independent medium vetoes')
    contacts = (response_contacts(child,template,spec,radius,energy,initial_mass=initial_mass,
                final_mass=final_mass,lepton_mass=lepton_mass,hbarc=hbarc) if split_contacts else ())
    if _literal_rule:
        from . import nuclear_nieves_correlated_literal as literal
        _state_rule = literal.state_rule(child,radius,initial_mass=initial_mass,hbarc=hbarc,
                                         order=state_order,contacts=contacts)
    law = (_state_rule if _state_rule is not None else
           conditional_rule(child,radius,initial_mass=initial_mass,hbarc=hbarc,
               panels=state_panels,order=state_order,momentum_contacts=contacts))
    kf = nuclear.local_fermi_momentum(radius,child.target,hbarc=hbarc)
    current = template._replace(momentum=jnp.zeros(3),pauli_kf=kf)
    options = dict(initial_mass=initial_mass,final_mass=final_mass,lepton_mass=lepton_mass,
                   gf=gf,pion_mass=pion_mass,q2_min=q2_min,hbarc=hbarc)
    zero = total._status(jnp.asarray(0.),True)

    def occupied(row):
        p,w,weight = row
        state = current._replace(removal=w)

        def moving():
            if config.use_averaged_tensor:
                return transfer.momentum_average(parameters,state,spec,energy,p,radius=radius,
                    orders=transfer_orders,lindhard_table=None,relative_q_shift=relative_q_shift,
                    local_fermi=True,averaged_tensor=True,**options)
            return chart.moving_response(parameters,state,spec,energy,radius,p,0.,
                    relative_q_shift,transfer_orders,split_fermi_witness=_split_fermi_witness,**options)

        def response():
            return jax.lax.cond(p>0.,moving,
                lambda:total.angular_integral(parameters,state,spec,energy,radius=radius,
                    potential=0.,relative_q_shift=relative_q_shift,config=config,rule=atom_rule,**options))

        return jax.lax.cond(weight>0.,response,lambda:zero)

    def fold():
        rows = jax.lax.map(occupied,(law.momentum,law.removal,law.weights))
        return total._collapse(law.weights,rows)

    supported = binding_certificate.valid & ~binding_certificate.has_invalid_support
    invalid = ~law.valid | binding_certificate.has_invalid_support
    return jax.lax.cond(law.valid & supported,fold,
        lambda:total._status(jnp.asarray(jnp.nan),~invalid,
                             jnp.where(invalid,Status.INVALID_INPUT,Status.UNSUPPORTED)))


def ordinary_integral(parameters, template, spec, energy, child, *, config, controls,
                      radial_order, central_order, state_panels, state_order, transfer_orders,
                      atom_rule, relative_q_shift, initial_mass, final_mass, lepton_mass,
                      gf, pion_mass, q2_min, hbarc, part=None, _vertex_rule=None, _literal_rule=False, _literal_refined_start=None):
    """Complete below-cutoff generated response, with optional normalized radial slices."""
    from ..core.contracts import Status
    from . import nuclear_binding_domain as binding
    from . import nuclear_nieves_local_shape as shape
    from . import nuclear_nieves_total as total

    if not config.average_over_nucleons:
        raise ValueError('Expected the generated LocalFGM owner')
    law = (_vertex_rule if _vertex_rule is not None else
           shape.refined_vertex_rule(child, controls, config, initial_mass,
               regular_order=radial_order, first_order=central_order))
    end = 3.*controls.vertex_r0*child.target.a**(1./3.)
    certificate = binding.local_correlated_remnant_domain(
        child,end,template.nucleus_mass,initial_mass,hbarc=hbarc)
    radius,weights = law.radius,law.weights
    refined = jnp.zeros(radius.shape,dtype=bool)
    if _literal_refined_start is not None:
        refined = jnp.arange(radius.size)>=_literal_refined_start
    if part is not None:
        radius,weights = shape._sliced(radius,*part),shape._sliced(weights,*part)
        refined = shape._sliced(refined,*part)
    zero = total._status(jnp.asarray(0.),True)

    def fold():
        def at(pair):
            r,weight,extra = pair

            def evaluate(order):
                return fixed_radius(parameters,template,spec,energy,child,r,config=config,
                    state_panels=state_panels,state_order=order,transfer_orders=transfer_orders,
                    atom_rule=atom_rule,binding_certificate=certificate,relative_q_shift=relative_q_shift,
                    initial_mass=initial_mass,final_mass=final_mass,lepton_mass=lepton_mass,
                    gf=gf,pion_mass=pion_mass,q2_min=q2_min,hbarc=hbarc,
                    _literal_rule=_literal_rule,_split_fermi_witness=_literal_rule)

            def active():
                if _literal_refined_start is not None and state_order==2:
                    return jax.lax.cond(extra,lambda:evaluate(3),lambda:evaluate(2))
                return evaluate(state_order)

            return jax.lax.cond(weight>0.,active,lambda:zero)

        rows = jax.lax.map(at,(radius,weights,refined))
        result = total._collapse(weights,rows)
        boundary = (law.derivative_boundary | certificate.touches_lightcone |
                    (energy==controls.influence_cutoff))
        gradient_status = jnp.where(boundary & (result.value_status<=Status.PHYSICAL_ZERO),
                                    Status.UNDEFINED_DERIVATIVE,result.gradient_status)
        return result._replace(gradient_status=gradient_status)

    energy_ok = jnp.isfinite(energy) & (energy>0.)
    cutoff_ok = jnp.isfinite(controls.influence_cutoff) & (controls.influence_cutoff>=0.)
    active = law.valid & certificate.valid & ~certificate.has_invalid_support
    radius_ok = jnp.isfinite(controls.vertex_r0)&(controls.vertex_r0>0.)
    source_ok = nuclear.local_sampler_configuration_valid(
        child.parameters.momentum.src_fraction,child.parameters.src_removal_sigma)
    p = child.parameters.momentum
    source_ok &= jnp.all(jnp.isfinite(jnp.asarray((*p,child.parameters.removal))))
    source_ok &= (p.src_fraction>=0.)&(p.src_fraction<=1.)&(p.cutoff<=p.pmax)&(p.pmax>0.)
    source_ok &= jnp.floor(1000*p.pmax)==child.spec.nbins
    constants = jnp.asarray((initial_mass,final_mass,lepton_mass,gf,pion_mass,hbarc))
    constants_ok = jnp.all(jnp.isfinite(constants)&(constants>0.))
    constants_ok &= jnp.isfinite(q2_min)&(q2_min>=0.)
    invalid = (~energy_ok | ~cutoff_ok | ~radius_ok | ~source_ok | ~constants_ok |
               certificate.has_invalid_support)
    return jax.lax.cond(active & ~invalid & (energy<=controls.influence_cutoff),fold,
        lambda:total._status(jnp.asarray(jnp.nan),~invalid,
                            jnp.where(invalid,Status.INVALID_INPUT,Status.UNSUPPORTED)))
