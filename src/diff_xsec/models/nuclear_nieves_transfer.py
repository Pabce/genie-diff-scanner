"""Nieves fixed-magnitude isotropic response in laboratory transfer coordinates."""
import jax
import jax.numpy as jnp

from ..core.contracts import Status
from ..numerics.moving_boundary import gauss_legendre
from . import free_weak as weak
from . import nuclear_nieves_fermi as fermi
from . import nuclear_nieves_lindhard_geometry as lindhard
from . import nuclear_nieves_provider as provider
from . import nuclear_nieves_tensor as tensor
from . import nuclear_qel_com as com
from . import nuclear_qel_transfer as phase
from .free_weak_com import _positive_sqrt


def zero_energy_recoil_contact(first_kf, initial_mass, final_mass):
    """Zero-shifted-energy Lindhard face meets the recoil triangle maximum."""
    mass = (initial_mass+final_mass)/2
    eps = 2*jnp.pi*provider.NATIVE_SMALL/(mass*mass)
    ef = jnp.hypot(mass,first_kf)
    d = (4*ef*eps + 2*jnp.hypot(first_kf,2*mass*eps))/(1-4*eps*eps)
    return (d*d-(initial_mass-final_mass)*(initial_mass+final_mass))/(2*d)


def momentum_average(parameters, state, spec, energy, momentum, *, orders, radius,
                     lindhard_table, initial_mass, final_mass, lepton_mass, hbarc,
                     gf=weak.FERMI_CONSTANT, pion_mass=weak.CHARGED_PION_MASS,
                     q2_min=weak.NATIVE_Q2_MIN, elastic_model='BBA07', axial_model='Dipole',
                     kmax=4, q4_limit=True, elastic_options=None, axial_options=None,
                     enhancement_parameters=None, enhancement_selection=None, form_factors=None,
                     vertex_limit=None, vertex_weight=None, relative_q_shift=0., averaged_tensor=False,
                     split_vertex_lower=False, local_fermi=False):
    """Average a moving isotropic bound state with no Coulomb or RPA.

    The calling owner resolves the supported chart/profile. This chart keeps
    the native imaginary-Lindhard veto and integrates the three exact tensor
    ring moments. Holds at p=0 use the existing collinear response.
    """
    from .nuclear_nieves_total import _collapse, _cosine_panels, _status

    mi,mf,ml = initial_mass,final_mass,lepton_mass
    p = momentum
    hit = com.bind(state._replace(momentum=jnp.array((0.,0.,p))),spec,mi)
    eo = jnp.hypot(mi,p)
    system = energy+hit.energy
    mass = (mi+mf)/2
    small = provider.NATIVE_SMALL
    weighted = vertex_weight is not None
    if type(split_vertex_lower) is not bool or (split_vertex_lower and not weighted):
        raise ValueError('The lower Fermi panel requires a static weighted vertex law')
    if type(local_fermi) is not bool or (local_fermi and (weighted or not averaged_tensor)):
        raise ValueError('Local Fermi moments require an explicit averaged-tensor radius')
    if averaged_tensor and weighted:
        raise ValueError('Averaged moments require the explicit Fermi medium at each vertex')
    if (vertex_limit is not None)!=weighted:
        raise ValueError('Vertex transfer requires both the Fermi interval and its mass law')
    if weighted:
        kf_min,kf_max=vertex_limit
        first,second=kf_max,kf_max
        medium_valid=jnp.isfinite(kf_min)&jnp.isfinite(kf_max)&(kf_min>=0.)&(kf_max>=kf_min)
    else:
        medium=fermi.resolve(spec.target,radius,local_branch=local_fermi,hbarc=hbarc,table=lindhard_table)
        medium_valid=medium.valid
        first,second=medium.kf_initial,medium.kf_final
        if spec.probe_pdg < 0:
            first,second=second,first

    def fermi_pair(recoil_momentum):
        if weighted:
            kf=jnp.minimum(first,recoil_momentum)
            return kf,kf
        return first,second
    eps = 2*jnp.pi*small/(mass*mass)
    el_min,el_max = ml,system-jnp.maximum(eo,mf)
    omega_center = system-eo
    if local_fermi and spec.do_pauli:
        medium_valid &= jnp.isfinite(state.pauli_kf) & (state.pauli_kf >= 0.)
        el_max = jnp.minimum(el_max,system-jnp.hypot(mf,state.pauli_kf))
    if weighted:
        el_max=jnp.minimum(el_max,system-jnp.hypot(mf,kf_min))

    provider._require_parameters(parameters,elastic_model,axial_model,kmax,elastic_options,
                                 axial_options,form_factors)
    valid = (hit.valid & medium_valid & jnp.isfinite(relative_q_shift) & (relative_q_shift>-1.) &
             weak._valid_inputs(parameters,energy,jnp.asarray(0.),mi,mf,ml,q2_min,gf)
             & jnp.isfinite(p) & (p>0.) & jnp.isfinite(pion_mass) & (pion_mass>0.)
             & (parameters['QEL-CC-XSecScale']>=0.))
    if form_factors is None and elastic_model=='BBA07':
        valid &= parameters['AnomMagnMoment-P']!=0.

    # A BBA03 switch moves in the effective Q² used by the tensor form
    # factors. Its two branches meet in value, while their derivatives differ.
    if hasattr(form_factors, 'transfer_boundaries'):
        transfer_cuts = form_factors.transfer_boundaries(parameters)
    elif form_factors is None and elastic_model == 'BBA03':
        transfer_cuts = (parameters['BBA03-Q2Max'],)
    else:
        transfer_cuts = ()
    if transfer_cuts and (elastic_model == 'BBA03' and form_factors is None
            or getattr(getattr(form_factors, 'provider', None), 'elastic_model', None) == 'BBA03'):
        # At the BBA03 switch both expressions equal Gep(Q2Max). The two
        # interface terms in the derivative of the integral cancel. Hold only
        # this numerical partition fixed; retain Q2Max in the amplitude on
        # the high side and all physical source and kinematic dependence.
        transfer_cuts = tuple(jax.lax.stop_gradient(cut) for cut in transfer_cuts)

    def cut_distance(cut, omega):
        return jnp.hypot(omega, _positive_sqrt(jnp.maximum(cut, 0.)))

    def bounds(el):
        base=phase.transfer_range(el,energy,system,p,ml,mf)
        omega=(1+relative_q_shift)*(omega_center-el)
        lower=jnp.maximum(base.lower,jnp.hypot(energy-el,_positive_sqrt(q2_min)))
        lower=jnp.maximum(lower,jnp.hypot(omega,jnp.sqrt(small)))
        return base._replace(lower=lower),omega

    def moment_faces(omega):
        # The Lindhard energy floor changes at the collinear transfers
        # between an occupied initial state and the final Fermi surface.
        final_energy=jnp.hypot(mass,second)
        # Below the opening both faces meet at the final Fermi momentum.
        # A discontinuous placeholder introduces a spurious moving surface
        # when the energy panels are differentiated.
        kinetic=jnp.maximum(final_energy-omega-mass,0.)
        initial_p=_positive_sqrt(kinetic*(kinetic+2*mass))
        return jnp.asarray((jnp.abs(second-initial_p),second+initial_p))

    def medium_surfaces(el):
        interval,omega = bounds(el)
        low,high = interval.lower,interval.upper
        d = jnp.array((low,high))
        k1,k2=fermi_pair(interval.recoil_momentum)
        fe1,fe2=jnp.hypot(mass,k1),jnp.hypot(mass,k2)
        space=(d-omega)*(d+omega)
        support = space>0.
        shell=d*_positive_sqrt(1+4*mass*mass/jnp.where(support,space,1.))
        shell -= omega+2*fe1+2*eps*d
        surfaces = [jnp.atleast_1d(high-low), fe2-omega-fe1-eps*d, jnp.where(support,shell,1.)]
        if averaged_tensor:
            faces=moment_faces(omega)
            surfaces.extend((faces-low,high-faces))
        for cut in transfer_cuts:
            face = cut_distance(cut, omega)
            # Include both kinematic limits and both native Fermi surfaces.
            # At a nonpositive switch the physical interval is wholly above it.
            at_cut = jnp.asarray((face-low, high-face, fe2-omega-fe1-eps*face,
                face*jnp.sqrt(1.+4.*mass**2/jnp.where(cut>0.,cut,1.))-omega-2.*fe1-2.*eps*face))
            surfaces.append(jnp.where(cut>0., at_cut, 1.))
        return jnp.concatenate(surfaces)

    zero = _status(jnp.asarray(0.),jnp.asarray(True))
    signs = 1 if spec.probe_pdg>0 else -1
    angular = jnp.arange(3)*2*jnp.pi/3
    el_order,d_order,scan = orders
    e_rule,d_rule = gauss_legendre(el_order),gauss_legendre(d_order)
    energy_nodes = jnp.sin(jnp.pi*e_rule.nodes/2)**2
    energy_weights = jnp.pi/2*jnp.sin(jnp.pi*e_rule.nodes)*e_rule.weights

    def energy_response(el):
        limits,omega = bounds(el)

        def permitted():
            k1,k2=fermi_pair(limits.recoil_momentum)
            domain=lindhard.interval(omega,k1,k2,mass,small,limits.lower,limits.upper)

            def integrate_transfer():
                def at(d):
                    q2=(d-omega)*(d+omega)
                    ff,ff_tie=provider._amplitude(parameters,q2,mi,energy,spec.target,pion_mass,
                        form_factors=form_factors,elastic_model=elastic_model,axial_model=axial_model,
                        kmax=kmax,q4_limit=q4_limit,elastic_options=elastic_options,
                        axial_options=axial_options,enhancement_parameters=enhancement_parameters,
                        enhancement_selection=enhancement_selection)

                    def ring(phi):
                        probe,lepton,initial=phase.vectors(
                            energy,el,d,p,eo,ml,limits.recoil_momentum,phi)
                        return tensor.contraction(probe,initial,lepton,omega,d,mass,ff,probe_sign=signs)

                    if averaged_tensor:
                        from . import nuclear_nieves_averaged as averaged
                        probe,lepton,_=phase.vectors(energy,el,d,p,eo,ml,limits.recoil_momentum,0.)
                        # The averaged tensor has no residual azimuthal dependence.
                        moments=tensor.imaginary_lindhard(omega,d,medium.kf_initial,medium.kf_final,mass,
                            is_neutrino=spec.probe_pdg>0)
                        row=averaged.contraction(probe,lepton,omega,d,mass,ff,moments.t0,moments.r00,probe_sign=signs)
                        value=row.value
                        valid=row.valid&moments.valid
                        status=jnp.where(value<0.,Status.UNQUALIFIED,Status.OK)
                    else:
                        rows=jax.vmap(ring)(angular)
                        value=jnp.mean(rows.value)
                        # Retain signed source contributions and propagate
                        # invalid or negative occupied point responses.
                        status=jnp.where(jnp.any(rows.value<0.),Status.UNQUALIFIED,Status.OK)
                        valid=jnp.all(rows.valid)
                    if weighted:
                        mass_weight=vertex_weight(omega,d,mass,limits.recoil_momentum)
                        value *= mass_weight.value
                        valid &= mass_weight.valid
                        ff_tie |= mass_weight.derivative_boundary
                    return _status(value,valid,status,ff_tie)

                def interval(left, right):
                    span = right - left
                    rows = jax.vmap(at)(left + span*d_rule.nodes)
                    return _collapse(span*d_rule.weights,rows)
                if transfer_cuts or averaged_tensor or split_vertex_lower:
                    joins = jnp.asarray([cut_distance(cut,omega) for cut in transfer_cuts])
                    if averaged_tensor:
                        joins=jnp.concatenate((joins,moment_faces(omega)))
                    if split_vertex_lower:
                        inner = lindhard.interval(omega,kf_min,kf_min,mass,small,domain.lower,domain.upper)
                        inner_edges = jnp.where(inner.open,jnp.array([inner.lower,inner.upper]),domain.lower)
                        joins = jnp.concatenate((joins,inner_edges))
                    edges = jnp.sort(jnp.concatenate((jnp.array((domain.lower,domain.upper)),
                                                      jnp.clip(joins,domain.lower,domain.upper))))
                    def open_panel(ends):
                        left,right = ends
                        return jax.lax.cond(right>left,lambda:interval(left,right),lambda:zero)
                    pieces = jax.lax.map(open_panel,(edges[:-1],edges[1:]))
                    response = _collapse(jnp.ones_like(edges[:-1]),pieces)
                else:
                    response = interval(domain.lower,domain.upper)
                return response._replace(gradient_status=jnp.where(
                    domain.tie & (response.value_status<=Status.PHYSICAL_ZERO),
                    Status.UNDEFINED_DERIVATIVE,response.gradient_status))

            return jax.lax.cond(domain.open,integrate_transfer,lambda:zero)

        occupied=(limits.upper>limits.lower)&(omega>0.)&(limits.lepton_momentum>0.)
        return jax.lax.cond(occupied,permitted,lambda:zero)

    def integrate():
        contacts=phase.lepton_energy_edges(energy,system,p,ml,mf,
            transfer_floors=((energy,q2_min),(omega_center,small)))
        if averaged_tensor:
            switch=omega_center-(jnp.hypot(mass,second)-mass)/(1+relative_q_shift)
            contacts=jnp.concatenate((contacts,jnp.atleast_1d(switch)))
        if weighted:
            contacts=jnp.concatenate((contacts,jnp.atleast_1d(system-jnp.hypot(mf,kf_max))))
        geometry=jnp.sort(jnp.concatenate((jnp.array((el_min,el_max)),
                                          jnp.clip(contacts,el_min,el_max))))

        def brackets(interval):
            left,right=interval
            # An open Lindhard interval can cross both faces inside one
            # global scan cell. Scan each exact geometric panel separately.
            return jax.lax.cond(right>left,
                lambda:_cosine_panels(medium_surfaces,left,right,scan),
                lambda:jnp.full(medium_surfaces(left).size*scan+2,left))

        medium=jax.lax.map(brackets,(geometry[:-1],geometry[1:]))
        edges=jnp.sort(medium.ravel())

        def panel(interval):
            left,right=interval
            width=right-left

            def active():
                rows=jax.lax.map(jax.checkpoint(energy_response),left+width*energy_nodes)
                return _collapse(width*energy_weights,rows)

            return jax.lax.cond(width>0.,active,lambda:zero)

        panels=jax.lax.map(jax.checkpoint(panel),(edges[:-1],edges[1:]))
        result=_collapse(jnp.ones_like(edges[:-1]),panels)
        factor=gf*gf*jnp.cos(parameters['CabibboAngle'])**2/(32*jnp.pi**2*eo*energy)
        factor *= phase.phase_weight(p,energy)*parameters['QEL-CC-XSecScale']*spec.target.count
        return _status(factor*result.values[0],result.value_status[0]!=Status.INVALID_INPUT,
            result.value_status[0],result.gradient_status[0]==Status.UNDEFINED_DERIVATIVE)

    return jax.lax.cond(valid,
        lambda:jax.lax.cond(el_max>el_min,integrate,lambda:zero),
        lambda:_status(jnp.asarray(jnp.nan),False))
