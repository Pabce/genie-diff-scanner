"""Value-only negative first-Fermi witness for the scoped correlated endpoint.

Its numerical roots are not a qualified derivative interface.
"""
from dataclasses import replace
from types import SimpleNamespace
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..core.contracts import Status
from ..numerics.moving_boundary import gauss_legendre
from . import free_weak as weak
from . import nuclear_binding_domain as binding_domain
from . import nuclear_coulomb as coulomb
from . import nuclear_general
from . import nuclear_measure as measure
from . import nuclear_nieves_lindhard_geometry as lindhard
from . import nuclear_nieves_provider as provider
from . import nuclear_nieves_rpa as rpa
from . import nuclear_nieves_tensor as tensor
from . import nuclear_nieves_total as total
from . import nuclear_nieves_transfer as transfer
from . import nuclear_qel_com as com
from . import nuclear_qel_transfer as phase
from . import nuclear_radial as radial
from . import nuclear_vertex_policy as vertex_policy
from .free_weak_com import _positive_sqrt

def _rpa_distance_integral(response, domain, energy, kf, mass, hbarc, gauss, scan, zero):
    low, high = domain.lower, domain.upper
    imaginary = lindhard.interval(energy,kf,kf,mass,0.,low,high)
    logarithms = _positive_sqrt(total._rpa_momentum_cuts(energy,mass,kf,hbarc))
    cuts = jnp.concatenate((jnp.array([low,high]),logarithms,
                            jnp.array([imaginary.lower,imaginary.upper])))
    analytic = jnp.sort(jnp.clip(cuts,low,high))

    def interfaces(distance):
        return rpa.integration_interfaces(energy,distance,kf,hbarc)

    def split(interval):
        a,b = interval
        return jax.lax.cond(b>a,lambda:total._cosine_panels(interfaces,a,b,scan),
                            lambda:jnp.full(4*scan+2,a))

    edges = jnp.sort(jax.lax.map(split,(analytic[:-1],analytic[1:])).ravel())
    nodes = jnp.sin(jnp.pi*gauss.nodes/2)**2
    weights = jnp.pi/2*jnp.sin(jnp.pi*gauss.nodes)*gauss.weights

    def panel(interval):
        a,b = interval
        return jax.lax.cond(b>a,lambda:total._collapse(
            (b-a)*weights,jax.vmap(response)(a+(b-a)*nodes)),lambda:zero)

    values = jax.lax.map(panel,(edges[:-1],edges[1:]))
    return total._collapse(jnp.ones_like(edges[:-1]),values)

def moving_response(parameters, state, spec, energy, radius, momentum, potential, shift,
                    orders, *, initial_mass, final_mass, lepton_mass, gf, pion_mass, q2_min, hbarc,
                    do_rpa=False, rpa_scan=16, split_rpa_outer=False):
    """Fixed-radius, fixed-magnitude transfer ring in the local Coulomb chart."""
    if do_rpa:
        raise ValueError('The reviewed endpoint witness is value-only and excludes RPA')
    if (type(do_rpa) is not bool or type(rpa_scan) is not int or rpa_scan<2
            or type(split_rpa_outer) is not bool or (split_rpa_outer and not do_rpa)):
        raise ValueError('Explicit static RPA selector and contact scan required')
    if do_rpa and spec.target.a!=2*spec.target.z:
        raise ValueError('The local RPA transfer ring uses equal species populations')
    mi,mf,ml = initial_mass,final_mass,lepton_mass
    p = momentum
    hit = com.bind(state._replace(momentum=jnp.array((0.,0.,p))),spec,mi)
    Eo = jnp.hypot(mi,p)
    Et = energy+hit.energy
    m = (mi+mf)/2
    first = nuclear_general.local_fermi_momentum(radius,spec.target,hbarc=hbarc)
    if do_rpa:
        rho = spec.target.a*nuclear_general.density(radius,spec.target)
        central = spec.target.a*nuclear_general.density(0.,spec.target)
    # The initial state profile has equal proton and neutron counts.
    low = ml+jnp.abs(potential)
    high = Et-jnp.maximum(Eo,jnp.hypot(mf,first))
    small = provider.NATIVE_SMALL
    eps = 2*jnp.pi*small/(m*m)
    ef = jnp.hypot(m,first)
    sign = 1 if spec.probe_pdg>0 else -1
    zero = total._status(jnp.asarray(0.),True)
    valid = (hit.valid & jnp.isfinite(potential) & jnp.isfinite(shift) & (shift>-1.)
             & jnp.isfinite(first) & (first>=0.) & jnp.isfinite(p) & (p>0.)
             & weak._valid_inputs(parameters,energy,jnp.asarray(0.),mi,mf,ml,q2_min,gf)
             & jnp.isfinite(pion_mass) & (pion_mass>0.)
             & (parameters['QEL-CC-XSecScale']>=0.) & (parameters['AnomMagnMoment-P']!=0.))

    def kinematics(el):
        span = phase.transfer_range(el,energy,Et,p,ml,mf)
        omega = (1+shift)*(Et-Eo-el)
        rawn = jnp.maximum(span.lower,jnp.hypot(energy-el,_positive_sqrt(q2_min)))
        effective = el-sign*potential
        local = _positive_sqrt((effective-ml)*(effective+ml))
        ratio = local/jnp.where(span.lepton_momentum>0.,span.lepton_momentum,1.)
        # d_eff² = ratio*d_lab² + offset. Here local lepton momentum
        # differs only in magnitude, and d_lab retains the two triangles.
        offset = (1-ratio)*(energy*energy-ratio*span.lepton_momentum**2)
        dl = jnp.maximum(_positive_sqrt(ratio*rawn**2+offset),jnp.hypot(omega,jnp.sqrt(small)))
        dh = _positive_sqrt(ratio*span.upper**2+offset)
        return dl,dh,omega,span.recoil_momentum,ratio,offset,local,effective

    def surface(el):
        dl,dh,w,*_ = kinematics(el)
        d = jnp.array([dl,dh])
        q2 = (d-w)*(d+w)
        f = d*_positive_sqrt(1+4*m*m/jnp.where(q2>0.,q2,1.))-w-2*ef-2*eps*d
        return jnp.concatenate((jnp.atleast_1d(dh-dl),jnp.where(q2>0.,f,1.)))

    def rpa_surface(el):
        dl,dh,w,*_ = kinematics(el)
        active = (dh>dl)&(w>0.)
        span = lindhard.interval(w,first,first,m,small,dl,dh)
        roots = total._rpa_momentum_cuts(w,m,first,hbarc)
        faces = jnp.concatenate((roots-span.lower**2,roots-span.upper**2))
        return jnp.where(active,faces,-1.)

    def rotate(vec, sine, cosine):
        e,x,y,z = vec
        return jnp.array((e,cosine*x-sine*z,y,sine*x+cosine*z))

    el_order,d_order,scan = orders
    er,dr = gauss_legendre(el_order),gauss_legendre(d_order)
    angles = jnp.arange(3)*2*jnp.pi/3

    def at_energy(el):
        dl,dh,w,recoil,ratio,offset,local,effective = kinematics(el)
        glob = _positive_sqrt((el-ml)*(el+ml))
        factor = local*effective/jnp.where(glob>0.,glob*el,1.)

        def accepted():
            domain = lindhard.interval(w,first,first,m,small,dl,dh)

            def occupied():
                def at_transfer(de):
                    d = _positive_sqrt((de*de-offset)/ratio)
                    jacobian = de/(ratio*d)
                    q2 = (de-w)*(de+w)
                    ff,tie = provider._amplitude(parameters,q2,mi,energy,spec.target,pion_mass,
                        form_factors=None,elastic_model='BBA07',axial_model='Dipole',kmax=4,
                        q4_limit=True,elastic_options=None,axial_options=None,
                        enhancement_parameters=None,enhancement_selection=None)
                    if do_rpa:
                        polarization = rpa.polarization(w,de,rho,central,first,first,m,
                            hbarc=hbarc,pion_mass=pion_mass,is_neutrino=(sign==1))
                        medium = {'polarization':polarization.coefficients}
                        tie |= polarization.tie & (polarization.imaginary<0.)
                    else:
                        medium = {}

                    def evaluate(phi):
                        beam,lepton,initial = phase.vectors(energy,el,d,p,Eo,ml,recoil,phi)
                        q = beam[1:]-ratio*lepton[1:]
                        co,si = q[2]/de,q[0]/de
                        return tensor.contraction(rotate(beam,si,co),rotate(initial,si,co),
                            rotate(lepton,si,co),w,de,m,ff,probe_sign=sign,**medium)
                    rows = jax.vmap(evaluate)(angles)
                    failed = jnp.where(jnp.any(rows.value<0.),Status.UNQUALIFIED,Status.OK)
                    if do_rpa:
                        accepted = polarization.imaginary<=small
                        value = jnp.where(accepted,factor*jacobian*jnp.mean(rows.value),0.)
                        return total._status(value,polarization.valid&jnp.all(rows.valid),failed,tie)
                    return total._status(factor*jacobian*jnp.mean(rows.value),jnp.all(rows.valid),failed,tie)
                if do_rpa:
                    response = _rpa_distance_integral(at_transfer,domain,w,first,m,hbarc,dr,rpa_scan,zero)
                else:
                    width = domain.upper-domain.lower
                    rows = jax.vmap(at_transfer)(domain.lower+width*dr.nodes)
                    response = total._collapse(width*dr.weights,rows)
                return response._replace(gradient_status=jnp.where(
                    domain.tie & (response.value_status<=Status.PHYSICAL_ZERO),
                    Status.UNDEFINED_DERIVATIVE,response.gradient_status))
            return jax.lax.cond(domain.open,occupied,lambda:zero)
        return jax.lax.cond((dh>dl)&(w>0.)&(ratio>0.),accepted,lambda:zero)

    def bridge():
        geometric = phase.lepton_energy_edges(energy,Et,p,ml,mf,
                                               transfer_floors=((energy,q2_min),))
        # Source-versioned value-only first-Fermi witness. For omega>0,
        # d0=sqrt(omega*(omega+2*m)) has shell(d0)=2m-2Ef-2eps*d0<0.
        # These recoil-face contacts are numerical partitions, not vetoes.
        a = 1+shift
        aa = a*a
        ee = Eo*Eo
        ff = mf*mf
        coefficients = jnp.array((aa*m*m*(ee-ff),
            2*a*m*((aa-1)*ee-aa*ff+a*m*Eo),
            aa*((aa-1)*ee-aa*ff+m*m)+4*a*m*Eo*(aa-1),
            2*(aa-1)*(aa*Eo+a*m),aa*(aa-1)))
        profile = (potential==0.) & (shift>0.) & (mi>=mf) & jnp.all(coefficients>0.)

        def witness(side):
            def equation(el):
                er = Et-el
                omega = (1+shift)*(er-Eo)
                recoil = _positive_sqrt((er-mf)*(er+mf))
                center = _positive_sqrt(omega*(omega+2*m))
                return center-recoil-side*p
            active = profile & (equation(low)>0.) & (equation(high)<0.)
            def locate():
                def step(_,ends):
                    left,right = ends
                    mid = (left+right)/2
                    positive = equation(mid)>0.
                    return jnp.where(positive,mid,left),jnp.where(positive,right,mid)
                left,right = jax.lax.fori_loop(0,60,step,(low,high))
                at = (left+right)/2
                values = surface(at)
                shell = jnp.where(side<0.,values[1],values[2])
                valid_witness = (values[0]>0.) & (kinematics(at)[2]>0.) & (shell<0.)
                return jnp.where(valid_witness,at,low)
            return jax.lax.cond(active,locate,lambda:low)
        witnesses = jax.lax.map(witness,jnp.asarray([-1.,1.]))
        edges = jnp.sort(jnp.concatenate((jnp.asarray([low,high]),
                                         jnp.clip(geometric,low,high),witnesses)))

        def edges_on_panel(panel):
            a,b = panel
            if not split_rpa_outer:
                return jax.lax.cond(b>a,lambda:total._cosine_panels(surface,a,b,scan),
                                   lambda:jnp.full(3*scan+2,a))

            def split():
                base = total._cosine_panels(surface,a,b,scan)
                extra = total._cosine_panels(rpa_surface,a,b,scan)
                # The complete inner integral is continuous at these entry
                # and exit faces. The two outer Leibniz endpoint terms then
                # cancel. Keep the physical outer and inner boundaries live.
                constant = jax.lax.stop_gradient(extra)
                coincident = jnp.any(extra[:,None]==base[None,:],axis=1)
                interior = (extra>a)&(extra<b)&~coincident
                return jnp.concatenate((base,jnp.where(interior,constant,a)))

            count = (3+rpa_surface(a).size)*scan+4
            return jax.lax.cond(b>a,split,lambda:jnp.full(count,a))
        edges = jnp.sort(jax.lax.map(edges_on_panel,(edges[:-1],edges[1:])).ravel())
        u = jnp.sin(jnp.pi*er.nodes/2)**2
        weights = jnp.pi/2*jnp.sin(jnp.pi*er.nodes)*er.weights

        def integrate(interval):
            a,b = interval
            def nonempty():
                rows = jax.lax.map(at_energy,a+(b-a)*u)
                return total._collapse((b-a)*weights,rows)
            return jax.lax.cond(b>a,nonempty,lambda:zero)
        rows = jax.lax.map(integrate,(edges[:-1],edges[1:]))
        result = total._collapse(jnp.ones_like(edges[:-1]),rows)
        prefactor = gf*gf*jnp.cos(parameters['CabibboAngle'])**2/(32*jnp.pi**2*Eo*energy)
        prefactor *= phase.phase_weight(p,energy)*parameters['QEL-CC-XSecScale']*spec.target.count
        return total._status(prefactor*result.total,result.value_status[0]!=Status.INVALID_INPUT,
                             result.value_status[0],result.gradient_status[0]==Status.UNDEFINED_DERIVATIVE)

    return jax.lax.cond(valid,lambda:jax.lax.cond(high>low,bridge,lambda:zero),
                        lambda:total._status(jnp.asarray(jnp.nan),False))
