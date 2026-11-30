"""Pure live complete operands for the scoped no-Coulomb correlated R0 column.

No numerical result is read from disk. The optional qualification replay is
owned by CorrelatedVertexPrediction and binds complete source/runtime/parameter identities.
The witnessed endpoint is value-only: this callback is not a root-AD interface.
"""
import numpy as np
import jax
import jax.numpy as jnp
from ..models import nuclear_general as g,nuclear_nieves_local_shape as shape
from ..models import nuclear_binding_domain as binding,nuclear_vertex_policy as policy
from ..models import nuclear_nieves_local_correlated as correlated
from ..models import nuclear_nieves_total as total,nuclear_coulomb,free_weak
from ..models.nuclear_qel_radial_boundary import vertex_normalization
from types import SimpleNamespace


def build_operands(*,resolved,template,spec,physics,hbarc,mean_orders,endpoint_orders,state_panels,transfer_orders,atom_rule,piece_size,
                   radius_coordinate='NUCL-R0',shift_coordinate='QvalueShiftDefault',
                   influence_coordinate='IntegralNuclearInfluenceCutoffEnergy'):
    """Require the same resolved child/provider/profile as the qualified owner.

    The first-Fermi value-partition module is internal and source-versioned. All underlying model
    inputs, normalized measures, endpoints and complete masses stay live.
    """
    from ..models import nuclear_nieves_endpoint_witness as witness_module
    child=resolved.child
    if (child.selection.algorithm.name!='genie::LocalFGM' or
            not child.flags['momentum_dependent'] or not child.flags['force_positive'] or
            child.target.a!=12 or child.target.z!=6 or not child.target.neutron or
            spec.probe_pdg!=14 or spec.binding_mode!='UseNuclearModel' or not spec.do_pauli):
        raise ValueError('Only the reviewed ordinary positive correlated C12 source is eligible')
    config=total.NativeConfig(do_coulomb=False,do_rpa=False,average_over_nucleons=True,
                             lindhard_local=True,pauli_local=True)
    keys=tuple(free_weak.cc_parameter_keys())
    numerical=tuple((m[0],m[1],e[0],e[1]) for m,e in zip(mean_orders,endpoint_orders,strict=True))
    gl={order:tuple(jnp.asarray(a) for a in ((np.polynomial.legendre.leggauss(order)[0]+1)/2,
                                            np.polynomial.legendre.leggauss(order)[1]/2))
        for order in sorted(set(e[0] for e in endpoint_orders))}
    atom=total.Rule(**atom_rule)

    def controls(p):
        return total.Controls(p[radius_coordinate],p[influence_coordinate],nuclear_coulomb.Parameters(hbarc=hbarc))

    def ff(p): return {k:p[k] for k in keys if k in p}

    def coefficient_domain(p,points):
        child=resolved.rebind(p);momentum=child.parameters.momentum
        edge=3*p[radius_coordinate]*child.target.a**(1/3)
        envelope=policy.realistic_envelope(p[radius_coordinate],child.target)
        peak=jnp.minimum(jnp.asarray(policy._density_peak(child.target)),edge)
        onset=(peak*peak*g.density(peak,child.target)==envelope.height)
        kf=g.local_fermi_momentum(edge,child.target,hbarc=hbarc)
        fills=g._native_fill_grid(jnp.asarray(momentum.pmax),child.spec)
        source_face=jnp.any((kf==fills[1:])&(fills[1:]<momentum.pmax))
        minimum,_=binding._local_fermi_range(child.target,edge,hbarc=hbarc)
        certificate=binding.local_correlated_remnant_domain(child,edge,template.nucleus_mass,physics['initial_mass'],hbarc=hbarc)
        regular=(envelope.valid&~envelope.clipped&~envelope.derivative_boundary&~onset&~source_face
                 &certificate.valid&~certificate.has_invalid_support&~certificate.touches_lightcone
                 &g.local_histogram_arithmetic_valid(minimum)
                 &g.local_sampler_configuration_valid(momentum.src_fraction,child.parameters.src_removal_sigma)
                 &(momentum.pmax>0)&(jnp.floor(1000*momentum.pmax)==child.spec.nbins)
                 &(momentum.cutoff<=momentum.pmax)&(momentum.src_fraction>0)&(momentum.src_fraction<1)
                 &(child.parameters.removal>0)&(p[shift_coordinate]>0)
                 &(physics['initial_mass']>=physics['final_mass']))
        return regular&jnp.isfinite(points[:,0])&(points[:,0]>0)&(points[:,0]<p[influence_coordinate])

    def vertex(p,index):
        radial,central,_,_=numerical[index]
        return shape.refined_vertex_rule(resolved.rebind(p),controls(p),config,physics['initial_mass'],
                                         regular_order=radial,first_order=central)

    def mean_at(p,energy,index,start,count,law):
        radial,central,_,_=numerical[index]
        mass=jnp.sum(shape._sliced(law.weights,start,count))
        def occupied():
            value=correlated.ordinary_integral(ff(p),template,spec,energy,resolved.rebind(p),
                config=config,controls=controls(p),radial_order=radial,central_order=central,
                state_panels=state_panels,state_order=mean_orders[index][2],transfer_orders=transfer_orders,atom_rule=atom,
                relative_q_shift=p[shift_coordinate],hbarc=hbarc,part=(start,count),
                _vertex_rule=law,**physics)
            gradient=jnp.ravel(value.gradient_status)[0]
            flag=jnp.where((gradient>1)&(gradient!=7),gradient,jnp.ravel(value.value_status)[0])
            return jnp.ravel(value.values)[0],flag.astype(jnp.int32)
        value,status=jax.lax.cond(mass>0,occupied,lambda:(jnp.asarray(0.),jnp.asarray(1,dtype=jnp.int32)))
        return value,status,mass

    def endpoint_at(p,energy,index,first,stop):
        _,_,incoming,angular=numerical[index];child=resolved.rebind(p)
        edge=3*p[radius_coordinate]*child.target.a**(1/3)
        kf=g.local_fermi_momentum(edge,child.target,hbarc=hbarc)
        source=g.local_histogram(child.parameters.momentum,kf,child.spec)
        low,high,mass,accepted=g.positive_removal_histogram(source,kf,physics['initial_mass'],child.parameters.removal,
                                                          momentum_dependent=True)
        # Slice only after the complete native accepted normalization.
        low,high,mass=low[first:stop],high[first:stop],mass[first:stop]
        x,w=gl[incoming]
        momenta=(low[:,None]+(high-low)[:,None]*x).ravel()
        weights=(mass[:,None]*w).ravel()
        removals=g.local_removal_energy(momenta,kf,physics['initial_mass'],child.parameters.removal,momentum_dependent=True)
        state=template._replace(pauli_kf=kf)
        def at(row):
            momentum,removal,weight=row
            return jax.lax.cond(weight>0,lambda:witness_module.moving_response(ff(p),state._replace(removal=removal),spec,
                energy,edge,momentum,0.,p[shift_coordinate],(angular,angular,transfer_orders[2]),hbarc=hbarc,**physics),
                lambda:total._status(jnp.asarray(0.),True))
        reports=jax.lax.map(at,(momenta,removals,weights))
        endpoint=jnp.dot(weights,reports.values[:,0]);piece_mass=jnp.sum(weights)
        raw_gradient=reports.gradient_status[:,0]
        good_gradient=jnp.all((weights==0)|(raw_gradient<=1)|(raw_gradient==7))
        good=jnp.all(reports.value_status<=1)&good_gradient&source.valid&(accepted>0)&jnp.isfinite(endpoint)&(endpoint>=0)
        failure=jnp.maximum(jnp.max(reports.value_status),jnp.max(jnp.where((weights>0)&(raw_gradient>1)&(raw_gradient!=7),raw_gradient,0)))
        status=jnp.where(good,jnp.where(endpoint==0,1,0),jnp.where(failure>1,failure,2)).astype(jnp.int32)
        return endpoint,status,piece_mass

    def mean_piece(p,points,index,start,count):
        law=vertex(p,index)
        return jax.lax.map(lambda row:mean_at(p,row[0],index,start,count,law),points)

    def endpoint_piece(p,points,index,first,stop):
        return jax.lax.map(lambda row:endpoint_at(p,row[0],index,first,stop),points)

    def single(p,energy,index):
        child=resolved.rebind(p);law=vertex(p,index);size=law.radius.size
        starts=jnp.arange((size+piece_size-1)//piece_size)*piece_size
        values,flags,masses=jax.lax.map(lambda start:mean_at(p,energy,index,start,piece_size,law),starts)
        mean=jnp.sum(values)
        mean_good=law.valid&jnp.all(flags<=1)&jnp.isfinite(mean)&(mean>=0)&(jnp.abs(jnp.sum(masses)-1)<5e-14)
        endpoint,edge_status,edge_mass=endpoint_at(p,energy,index,0,child.spec.nbins)
        endpoint_good=(edge_status<=1)&(jnp.abs(edge_mass-1)<5e-14)
        edge=3*p[radius_coordinate]*child.target.a**(1/3)
        norm=vertex_normalization(child.target,SimpleNamespace(method='density'),edge)
        factor=edge*edge*g.density(edge,child.target)*3*child.target.a**(1/3)/norm
        mean_status=jnp.where(mean_good,jnp.where(mean==0,1,0),jnp.where(jnp.max(flags)>1,jnp.max(flags),2)).astype(jnp.int32)
        return mean,endpoint,factor,mean_status,jnp.where(endpoint_good,edge_status,jnp.where(edge_status>1,edge_status,2)).astype(jnp.int32)

    def kernel(p,points):
        low=jax.lax.map(lambda row:single(p,row[0],0),points)
        high=jax.lax.map(lambda row:single(p,row[0],1),points)
        flags=jnp.stack((low[3],high[3],low[4],high[4]),axis=1)
        return low[0],high[0],low[1],high[1],high[2],flags,coefficient_domain(p,points)
    kernel.mean_orders=mean_orders
    kernel.endpoint_orders=endpoint_orders
    kernel.piece_size=piece_size
    kernel.mean_piece=mean_piece
    kernel.endpoint_piece=endpoint_piece
    kernel.vertex=vertex
    kernel.coefficient_domain=coefficient_domain
    return kernel
