"""Live optional MECScaleVsW finite integrals for massless incoming neutrinos.

The q0 inner panels follow every event-W and map-order cut. Outer q3 panels
follow tensor/spline knots and roots of the moving lower-endpoint order changes.
Remaining continuous outer kinks are controlled by explicit rule refinement;
raw errors remain unassessed. This module does not implement a native MC sampler.
"""
from dataclasses import replace
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.numerics.cubic import not_a_knot
from . import mec_nieves as m
from .mec_controls import cubic_spline,scale_parameters_valid
from .mec_map_roots import real_roots

MASS=(.938272081+.939565413)/2


def lower_coefficients(parameters):
    x=jnp.asarray(parameters['MECScaleVsW-LowerLimitQ3']);y=jnp.asarray(parameters['MECScaleVsW-LowerLimitQ0'])
    if x.size>=4:return not_a_knot(x,y).coefficients
    slope=(y[1]-y[0])/(x[1]-x[0])
    if x.size==2:return jnp.array([[y[0],slope,0.,0.]])
    second=((y[2]-y[1])/(x[2]-x[1])-slope)/(x[2]-x[0])
    return jnp.stack((y[:-1],slope+(2*(x[:-1]-x[0])-(x[1]-x[0]))*second,jnp.full_like(x[:-1],second),jnp.zeros_like(x[:-1])),axis=1)


def map_outer_edges(bundle,profile,parameters,lower,upper,qlo,qhi,*,root_capacity=256):
    x=jnp.asarray(parameters['MECScaleVsW-LowerLimitQ3']);coefficients=lower_coefficients(parameters)
    knots=jnp.asarray(parameters.get('MECScaleVsW-WValues',()))
    levels=jnp.concatenate((jnp.maximum(knots,0.),jnp.array([0.])))
    shift=m.energy_shift(profile,parameters)
    constants=jnp.concatenate((jnp.array([qlo,qhi]),shift+bundle.all.q0,shift+bundle.pn.q0,
        jnp.where(knots>=0,(knots*knots-MASS*MASS)/(2*MASS),qlo-1.)))
    active_constants=(constants>=qlo)&(constants<=qhi)
    roots=[];topology=[];regular=jnp.asarray(True)
    for i in range(x.size-1):
        lo=jnp.maximum(lower,x[i]) if i else lower
        hi=jnp.minimum(upper,x[i+1]) if i<x.size-2 else upper
        active=hi>lo;a=lo-x[i];b=jnp.where(active,hi-x[i],a+1.)
        c=coefficients[i];plus_mass=c.at[0].add(MASS)
        square=jnp.convolve(plus_mass,plus_mass)-jnp.array([x[i]**2,2*x[i],1.,0.,0.,0.,0.])
        # Lower endpoint crossing a configured W, lower(q3) crossing any
        # inner-panel constant, and high/low-map tie crossing those constants.
        level_poly=jnp.broadcast_to(square,(levels.size,7)).at[:,0].add(-levels**2)
        lower_poly=jnp.broadcast_to(jnp.pad(c,(0,3)),(constants.size,7)).at[:,0].add(-constants)
        negative_lower_poly=jnp.broadcast_to(jnp.pad(c,(0,3)),(constants.size,7)).at[:,0].add(2*MASS+constants)
        tie_poly=jnp.broadcast_to(square,(constants.size,7)).at[:,0].add(-MASS*MASS-2*MASS*constants)
        # lower==+/-q3 is where its event-W and high/low-map tie exchange order.
        pair_poly=jnp.stack((jnp.pad(c,(0,3)).at[0].add(-x[i]).at[1].add(-1.),
                             jnp.pad(c,(0,3)).at[0].add(2*MASS+x[i]).at[1].add(1.)))
        polys=jnp.concatenate((level_poly,lower_poly,negative_lower_poly,tie_poly,pair_poly))
        enabled=jnp.concatenate((jnp.ones(levels.size,dtype=bool),active_constants,active_constants,active_constants,jnp.ones(2,dtype=bool)))
        states=jax.vmap(lambda poly:real_roots(poly,a,b))(polys)
        present=active&enabled[:,None]&(states.roots>a)&(states.roots<b)
        roots.append(jnp.where(present,x[i]+states.roots,jnp.inf).ravel());topology.append(jnp.sum(present,axis=1))
        regular &= jnp.all(~(active&enabled)|states.regular)
    # Event W_i curves intersect constant inner q0 boundaries analytically.
    radicand=(MASS+constants[:,None])**2-knots[None,:]**2
    event=jnp.sqrt(jnp.where(radicand>0,radicand,1.))
    enabled=active_constants[:,None]&(knots[None,:]>=0)&(radicand>0)&(event>lower)&(event<upper)
    roots.append(jnp.where(enabled,event,jnp.inf).ravel());topology.append(enabled.ravel().astype(jnp.int32))
    # W=0 and W=high curves are q0=q3-M and q0=q3 respectively.
    simple=jnp.concatenate((constants,MASS+constants));enabled=jnp.tile(active_constants,2)&(simple>lower)&(simple<upper)
    roots.append(jnp.where(enabled,simple,jnp.inf));topology.append(enabled.astype(jnp.int32))
    unsorted=jnp.concatenate(roots)
    order=jnp.argsort(unsorted,stable=True);candidates=unsorted[order]
    # A fixed numerical capacity bounds tracing; overflowing it is explicit and
    # cannot silently freeze or discard an active moving boundary.
    count=jnp.sum(jnp.isfinite(candidates));capacity_ok=count<=root_capacity
    packed=jnp.where(jnp.isfinite(candidates[:root_capacity]),candidates[:root_capacity],lower)
    edges=jnp.concatenate((jnp.array([lower,upper]),jnp.clip(x,lower,upper),
        jnp.clip(bundle.guard.q3,lower,upper),jnp.clip(bundle.all.q3,lower,upper),jnp.clip(bundle.pn.q3,lower,upper),packed))
    # Ordered boundary groups distinguish crossings of a fixed tensor/spline
    # row from unchanged root counts. Algebraically coincident roots may differ
    # by roundoff, so group only within 128 ulps of the integration scale.
    labels=jnp.concatenate((jnp.arange(edges.size-packed.size),
        jnp.where(jnp.isfinite(candidates[:root_capacity]),edges.size+order[:root_capacity],-1)))
    edge_order=jnp.argsort(edges,stable=True);ordered=edges[edge_order]
    tolerance=128*jnp.finfo(edges.dtype).eps*jnp.maximum(1.,jnp.maximum(jnp.abs(lower),jnp.abs(upper)))
    groups=jnp.cumsum(jnp.concatenate((jnp.array([True]),jnp.diff(ordered)>tolerance)))
    sorted_labels=labels[edge_order];label_order=jnp.argsort(sorted_labels,stable=True)
    ordered_topology=jnp.stack((sorted_labels[label_order],groups[label_order]),axis=1).ravel()
    topology.extend((active_constants.astype(jnp.int32),(knots>=0).astype(jnp.int32),ordered_topology))
    return ordered,regular,capacity_ok,jnp.concatenate(topology)


def integral_q0_q3(bundle,profile,parameters,energy,bounds,outer_rule,inner_rule,*,
                    cosine_lower=-1.,cosine_upper=1.,final_mass=None,fermi_constant=1.16639e-5,root_capacity=256):
    """Optional-map integral; all continuous XML coordinates stay live.

    This first map-integration profile requires zero incident neutrino mass.
    Multiple lower-map roots and map roots meeting a spline/panel endpoint
    conservatively reject the full XML derivative claim. Forward convergence
    must still be qualified with independent rule refinement and native values.
    """
    if isinstance(root_capacity,bool) or not isinstance(root_capacity,int) or root_capacity<1:raise ValueError('Positive integer root capacity required')
    if not profile.scale_vs_w:raise ValueError('Use the ordinary integral for profiles without MECScaleVsW')
    if profile.tensor_target_pdg is None:return m._prediction(jnp.nan,Status.UNSUPPORTED,Status.UNSUPPORTED)
    if bundle is None or any(t is None for t in bundle):return m._prediction(jnp.nan,Status.MISSING_ASSET,Status.MISSING_ASSET)
    if set(parameters)!=m.parameter_keys(profile,parameters):raise ValueError('Exact active XML parameter closure required')
    e=jnp.asarray(energy);mf=profile.final_mass if final_mass is None else final_mass;b0,b1,r0,r1=map(jnp.asarray,bounds)
    valid=jnp.all(jnp.isfinite(jnp.array([e,mf,b0,b1,r0,r1,cosine_lower,cosine_upper,fermi_constant])))
    valid &= (e>0)&(mf>=0)&(b0>=0)&(b1>b0)&(r0>=0)&(r1>r0)&(cosine_lower>=-1)&(cosine_upper<=1)&(cosine_upper>cosine_lower)&(fermi_constant>0)
    valid &= scale_parameters_valid(parameters)&(parameters[profile.scale_key]>=0)
    qlo=jnp.maximum(b0,bundle.guard.q0[0]);qhi=jnp.minimum(b1,jnp.minimum(bundle.guard.q0[-1],e-mf))
    rlo=jnp.maximum(r0,bundle.guard.q3[0]);rhi=jnp.minimum(r1,bundle.guard.q3[-1])
    shift=m.energy_shift(profile,parameters);wknots=jnp.asarray(parameters.get('MECScaleVsW-WValues',()))
    safe_root=lambda x:jnp.where(x>0,jnp.sqrt(jnp.where(x>0,x,1.)),0.)
    def calculate():
        outer,regular,capacity_ok,_=map_outer_edges(bundle,profile,parameters,rlo,rhi,qlo,qhi,root_capacity=root_capacity)
        indices=jnp.arange(wknots.size)
        regular &= ~jnp.any((wknots[:,None]==wknots[None,:])&(indices[:,None]<indices[None,:]))
        def at_q3(q3):
            low=cubic_spline(parameters['MECScaleVsW-LowerLimitQ3'],parameters['MECScaleVsW-LowerLimitQ0'],q3)
            low2=(MASS+low)**2-q3*q3
            w_event=jnp.where(wknots>=0,safe_root(q3*q3+wknots*wknots)-MASS,qlo)
            w_high=jnp.where(wknots>=0,(wknots*wknots-MASS*MASS)/(2*MASS),qlo)
            angles=jnp.array([cosine_lower,cosine_upper]);disc=q3*q3-e*e*(1-angles*angles)
            kf=e*angles[:,None]+safe_root(disc)[:,None]*jnp.array([-1.,1.])
            roots=e-jnp.sqrt(kf*kf+mf*mf)
            angle_roots=jnp.where((disc[:,None]>=0)&(kf>=0),roots,qlo).ravel()
            cuts=jnp.concatenate((jnp.array([qlo,qhi,jnp.abs(MASS+low)-MASS,low+(low*low-q3*q3)/(2*MASS),q3-MASS,q3]),
                shift+bundle.all.q0,shift+bundle.pn.q0,w_event,w_high,angle_roots))
            inner=jnp.sort(jnp.clip(cuts,qlo,qhi))
            def panel(pair):
                a,b=pair;mid=(a+b)/2;ep=e-mid;momentum=safe_root(ep*ep-mf*mf)
                cosine=(e*e+momentum*momentum-q3*q3)/jnp.where(momentum>0,2*e*momentum,1.)
                supported=(b>a)&(momentum>0)&(cosine>=cosine_lower)&(cosine<=cosine_upper)
                def density(q0):
                    kinetic=e-q0-mf;k=safe_root(kinetic*kinetic+2*mf*kinetic)
                    c=jnp.clip((e*e+k*k-q3*q3)/(2*e*k),cosine_lower,cosine_upper)
                    result=m.differential(bundle,profile,parameters,e,kinetic,c,final_mass=mf,fermi_constant=fermi_constant)
                    return result.total*q3/(e*k)
                return jax.lax.cond(supported,lambda:(b-a)*jnp.dot(inner_rule.weights,jax.vmap(density)(a+(b-a)*inner_rule.nodes)),lambda:jnp.asarray(0.))
            value=jnp.sum(jax.lax.map(panel,(inner[:-1],inner[1:])))
            return jnp.where(low2>=0,value,jnp.nan)
        def panel(pair):
            a,b=pair
            return jax.lax.cond(b>a,lambda:(b-a)*jnp.dot(outer_rule.weights,jax.vmap(at_q3)(a+(b-a)*outer_rule.nodes)),lambda:jnp.asarray(0.))
        value=jnp.sum(jax.lax.map(panel,(outer[:-1],outer[1:])))
        return jnp.where(capacity_ok,value,jnp.nan),regular
    value,regular=jax.lax.cond(valid&(qhi>qlo)&(rhi>rlo),calculate,lambda:(jnp.where(valid,0.,jnp.nan),jnp.asarray(True)))
    admissible=jnp.isfinite(value)&((value>=0)|profile.signed_response)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~admissible,Status.UNQUALIFIED,jnp.where((value==0)&(not profile.signed_response),Status.PHYSICAL_ZERO,Status.OK)))
    gradient=jnp.where((status==Status.OK)|(status==Status.PHYSICAL_ZERO),jnp.where(regular,Status.OK,Status.UNDEFINED_DERIVATIVE),status)
    return m._prediction(jnp.where(valid&admissible,value,jnp.nan),status,gradient)
