"""Stock LocalFGM Coulomb response in laboratory transfer coordinates."""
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


def _rpa_transfer_faces(energy, kf, mass, hbarc):
    """Analytic Fermi and Delta faces in effective transfer distance."""
    ef = jnp.hypot(mass,kf)
    delta = energy*(energy+2*ef*jnp.array([-1.,1.]))
    discriminant = kf*kf+delta
    root = _positive_sqrt(discriminant)
    far = root+kf
    near = jnp.abs(delta/jnp.where(far>0.,far,1.))
    fermi = jnp.where(discriminant[:,None]>0.,jnp.stack((near,far),axis=1),0.)
    delta_faces = _positive_sqrt(total._rpa_momentum_cuts(energy,mass,kf,hbarc)[8:])
    return jnp.concatenate((fermi.ravel(),delta_faces))


_RPA_RETRY_ORDER = 12


def _delta_face_rounding(energy,distances,kf,hbarc):
    # Direct margins for the native Delta-hole branch arguments. The XLA
    # arithmetic can round an open quadrature node onto a resolved face.
    nuc,delta,pion,_ = rpa.DeltaConstants()
    p = distances[:,None]/hbarc
    k = kf/hbarc
    q = energy*jnp.array([1.,-1.])[None,:]/hbarc
    ef = jnp.sqrt(nuc*nuc+.6*k*k)
    threshold = (nuc+pion)**2
    invariant = nuc*nuc+q*q-p*p+2*q*ef
    eps = 32*jnp.finfo(distances.dtype).eps
    width_scale = nuc*nuc+q*q+p*p+abs(2*q*ef)+threshold
    width = abs(invariant-threshold)<=eps*width_scale

    kinetic = p*p/(2*delta)
    gap = delta-nuc
    log_arg = q-kinetic-gap
    endpoint = p*k/delta
    log_scale = abs(q)+kinetic+gap+endpoint
    log = (invariant<=threshold)&((abs(log_arg-endpoint)<=eps*log_scale)|
                                    (abs(log_arg+endpoint)<=eps*log_scale))

    margins = jax.vmap(lambda d:rpa.integration_interfaces(energy,d,kf,hbarc))(distances)
    log_magnitude_scale = jnp.flip(log_scale**2/endpoint**2,axis=1)
    magnitude_scale = jnp.concatenate((log_magnitude_scale+50.**2,log_magnitude_scale+1e-4),axis=1)
    magnitude = abs(margins)<=eps*magnitude_scale
    return jnp.any(width|log,axis=1)|jnp.any(magnitude,axis=1)


def _rpa_distance_integral(response, domain, energy, kf, mass, hbarc, gauss, scan, zero, *, signed_density=False):
    low, high = domain.lower, domain.upper
    # For equal species and q0>0 the two zero-imaginary boundaries are
    # sqrt((E_F+q0)**2-m**2) +/- kF. They are already in the analytic
    # Fermi-log cuts. A second independently rounded root needlessly makes
    # a positive-width panel at the same physical face.
    logarithms = _rpa_transfer_faces(energy,kf,mass,hbarc)
    cuts = jnp.concatenate((jnp.array([low,high]),logarithms))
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
        def nonempty():
            width = b-a
            # Test representability of the real Lindhard log arguments
            # themselves. A distance-only ulp test misses the coalescing
            # opposite-energy roots at w=E_F-m, where their slopes vanish.
            clustered = a+width*nodes
            q2 = ((energy-clustered)*(energy+clustered))[:,None,None]
            energy_term = 2*jnp.hypot(mass,kf)*energy*jnp.array([1.,-1.])[None,:,None]
            distance_term = 2*kf*clustered[:,None,None]*jnp.array([1.,-1.])[None,None,:]
            arguments = q2+energy_term+distance_term
            scale = jnp.abs(q2)+jnp.abs(energy_term)+jnp.abs(distance_term)
            rounding = 32*jnp.finfo(a.dtype).eps*scale
            ordinary = jnp.any(jnp.abs(arguments)<=rounding)
            if gauss.nodes.shape[0] <= 32:
                # A sine-clustered node can round onto an analytic
                # width threshold within the physical transfer domain.
                # The linear chart keeps such a node strictly inside.
                width_faces = logarithms[4:]
                internal_face = (width_faces > low) & (width_faces < high) & (
                    (width_faces == a) | (width_faces == b))
                # A neighboring representable transfer can evaluate to the
                # same width threshold in the invariant-mass calculation.
                faces = jax.lax.stop_gradient(width_faces)
                first_lower = jnp.nextafter(faces, -jnp.inf)
                first_upper = jnp.nextafter(faces, jnp.inf)
                rounded_node = jnp.any((clustered[:, None] >= first_lower) &
                                       (clustered[:, None] <= first_upper) & internal_face[None, :])
                ordinary |= rounded_node
                u = jnp.where(ordinary,gauss.nodes,nodes)
                w = jnp.where(ordinary,gauss.weights,weights)
                points = a+width*u
                rows = jax.vmap(response)(points)
                value = total._collapse(width*w,rows, signed_density=signed_density)

                def reconsider():
                    # The two opposite-energy Fermi log roots also resolve
                    # the interior max(EF-w, L) switch in the imaginary part.
                    # A clustered node can round this energy gap to zero
                    # while still being many distance ulps from the face.
                    ef = jnp.sqrt(mass*mass+kf*kf)
                    floor = ef-energy
                    space = (points-energy)*(points+energy)
                    lower = (points*jnp.sqrt(1+4*mass*mass/space)-energy)/2
                    eps = 32*jnp.finfo(a.dtype).eps
                    on_face = (jnp.abs(lower-floor)<=eps*(floor+lower)) & (floor>mass)
                    cuts = logarithms[:2]
                    internal = jnp.any((cuts>low)&(cuts<high)&((cuts==a)|(cuts==b)))
                    inside = (points>low)&(points<high)
                    flags = rows.gradient_status[:,0]==Status.UNDEFINED_DERIVATIVE
                    # L never falls below m in the open spacelike chart. The
                    # squared gap (space-2mw)^2 gives an interior tangency
                    # without a local branch switch when EF-w is below m.
                    tangent = jnp.sqrt(energy*(energy+2*mass))
                    tangent_inside = (tangent>a)&(tangent<b)
                    on_tangent = (floor<mass)&tangent_inside&(jnp.abs(lower-mass)<=eps*(lower+mass))

                    # The two opposite-energy Delta faces can nearly coincide
                    # when w is small. At closed width the observed z=-50 face
                    # has an independent quadratic preimage in transfer distance.
                    nucleon,delta,pion,_ = rpa.DeltaConstants()
                    q = energy*jnp.array([-1.,1.])[None,:]/hbarc
                    p = points[:,None]/hbarc
                    k = kf/hbarc
                    coefficient = 2*delta*(delta-nucleon-q)
                    discriminant = (50*k)**2-coefficient
                    denominator = 50*k+_positive_sqrt(discriminant)
                    root = hbarc*coefficient/jnp.where(denominator>0.,denominator,1.)
                    invariant = nucleon**2+q*q-p*p+2*q*jnp.sqrt(nucleon**2+.6*k*k)
                    width_closed = invariant<(nucleon+pion)**2
                    z = delta*(q-p*p/(2*delta)-(delta-nucleon))/jnp.where(p*k>0.,p*k,1.)
                    panel_face = (jnp.abs(root-a)<=2*eps*jnp.maximum(root,a)) | (
                        jnp.abs(root-b)<=2*eps*jnp.maximum(root,b))
                    above_floor = (root>low)&(root<high)
                    delta_face = (jnp.abs(z+50.)<=eps*50.) & width_closed & panel_face & above_floor
                    delta_face = jnp.any(delta_face&(discriminant>0.)&(coefficient>0.)&(k>0.),axis=1)
                    certified = jnp.all(~flags | (inside&((internal&on_face)|on_tangent|delta_face)))

                    def retry():
                        short = gauss_legendre(_RPA_RETRY_ORDER)
                        alternate = jax.vmap(response)(a+width*short.nodes)
                        return total._collapse(width*short.weights,alternate, signed_density=signed_density)

                    return jax.lax.cond(certified,retry,lambda:value)

                unresolved = ((value.value_status[0]<=Status.PHYSICAL_ZERO)
                              &(value.gradient_status[0]==Status.UNDEFINED_DERIVATIVE))
                return jax.lax.cond(unresolved,reconsider,lambda:value)
            # A high-order linear rule still puts its first nodes too near
            # a coalescing log on a very short panel. Its full interval is
            # integrated using a short open rule whose order is verified
            # independently from the ordinary transfer order.
            ordinary |= jnp.any(_delta_face_rounding(energy,clustered,kf,hbarc))
            short = gauss_legendre(16)
            def evaluate(u,w):
                points = a+width*u
                rows = jax.vmap(response)(points)
                value = total._collapse(width*w,rows, signed_density=signed_density)

                def reconsider():
                    # Only a valid raw panel containing a diagnosed internal
                    # Fermi/Delta contact may be re-integrated. A node at
                    # either physical domain boundary keeps its status.
                    q2 = ((energy-points)*(energy+points))[:,None,None]
                    dterm = 2*kf*points[:,None,None]*jnp.array([1.,-1.])[None,None,:]
                    args = q2+energy_term+dterm
                    scales = jnp.abs(q2)+jnp.abs(energy_term)+jnp.abs(dterm)
                    fermi = jnp.any(jnp.abs(args)<=32*jnp.finfo(a.dtype).eps*scales,axis=(1,2))
                    delta = _delta_face_rounding(energy,points,kf,hbarc)
                    inner = (points>low)&(points<high)
                    flags = rows.gradient_status[:,0]==Status.UNDEFINED_DERIVATIVE
                    # For positive transfer, the on-shell lower energy
                    # exceeds m except at the tangent d²-w²=2mw. There is
                    # no physical branch switch when the remaining Fermi
                    # bound lies strictly below m.
                    space = (points-energy)*(points+energy)
                    rest = points*jnp.sqrt(1+4*mass*mass/space)
                    lower = (rest-energy)/2
                    eps = 32*jnp.finfo(a.dtype).eps
                    touch = ((jnp.hypot(mass,kf)-energy<mass)
                            &(jnp.abs(lower-mass)<=eps*(mass+(rest+energy)/2)))
                    certified = jnp.all(~flags | (inner&(fermi|delta|touch)))

                    def retry():
                        rule = gauss_legendre(_RPA_RETRY_ORDER)
                        alternate = jax.vmap(response)(a+width*rule.nodes)
                        return total._collapse(width*rule.weights,alternate, signed_density=signed_density)

                    return jax.lax.cond(certified,retry,lambda:value)

                unresolved = ((value.value_status[0]<=Status.PHYSICAL_ZERO)
                              &(value.gradient_status[0]==Status.UNDEFINED_DERIVATIVE))
                return jax.lax.cond(unresolved,reconsider,lambda:value)
            return jax.lax.cond(ordinary,lambda:evaluate(short.nodes,short.weights),
                                lambda:evaluate(nodes,weights))
        return jax.lax.cond(b>a,nonempty,lambda:zero)

    values = jax.lax.map(panel,(edges[:-1],edges[1:]))
    return total._collapse(jnp.ones_like(edges[:-1]),values, signed_density=signed_density)


def moving_response(parameters, state, spec, energy, radius, momentum, potential, shift,
                    orders, *, initial_mass, final_mass, lepton_mass, gf, pion_mass, q2_min, hbarc,
                    do_rpa=False, rpa_scan=16, split_rpa_outer=False, split_fermi_witness=False, signed_density=False):
    """Fixed-radius, fixed-magnitude transfer ring in the local Coulomb chart."""
    if (type(do_rpa) is not bool or type(rpa_scan) is not int or rpa_scan<2
            or type(split_rpa_outer) is not bool or (split_rpa_outer and not do_rpa)):
        raise ValueError('Explicit static RPA selector and contact scan required')
    if do_rpa and spec.target.a!=2*spec.target.z:
        raise ValueError('The local RPA transfer ring uses equal species populations')
    if type(signed_density) is not bool or (signed_density and (not do_rpa or spec.probe_pdg >= 0)):
        raise ValueError('Signed differential density requires the antineutrino RPA chart')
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
        # The interior RPA faces have a finite limit at q0=0. Evaluating
        # their margins there avoids bracketing the support sentinel as
        # an RPA root one ulp inside the live physical endpoint.
        active = (dh>dl)&(w>=0.)
        span = lindhard.interval(w,first,first,m,small,dl,dh)
        roots = _rpa_transfer_faces(w,first,m,hbarc)**2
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
                    # Native NewQEL integrates finite signed RPA density for this chart.
                    failed = jnp.where(jnp.any(rows.value<0.) & (not signed_density),
                                       Status.UNQUALIFIED,Status.OK)
                    if do_rpa:
                        accepted = polarization.imaginary<=small
                        value = jnp.where(accepted,factor*jacobian*jnp.mean(rows.value),0.)
                        return total._status(value,polarization.valid&jnp.all(rows.valid),failed,tie,
                                             signed_density=signed_density)
                    return total._status(factor*jacobian*jnp.mean(rows.value),jnp.all(rows.valid),failed,tie)
                if do_rpa:
                    response = _rpa_distance_integral(at_transfer,domain,w,first,m,hbarc,dr,rpa_scan,zero, signed_density=signed_density)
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
        pieces = (jnp.asarray([low,high]),jnp.clip(geometric,low,high))
        if split_fermi_witness:
            # First-Fermi witness with live root tangents. For omega>0,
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
                    def solve(function,initial):
                        def step(_,ends):
                            left,right = ends
                            mid = (left+right)/2
                            positive = function(mid)>0.
                            return jnp.where(positive,mid,left),jnp.where(positive,right,mid)
                        left,right = jax.lax.fori_loop(0,60,step,(low,high))
                        return (left+right)/2
                    at = jax.lax.custom_root(equation,(low+high)/2,solve,
                        lambda linear,value:value/linear(jnp.ones_like(value)))
                    values = surface(at)
                    shell = jnp.where(side<0.,values[1],values[2])
                    valid_witness = (values[0]>0.) & (kinematics(at)[2]>0.) & (shell<0.)
                    return jnp.where(valid_witness,at,low)
                return jax.lax.cond(active,locate,lambda:low)
            witnesses = jax.lax.map(witness,jnp.asarray([-1.,1.]))
            pieces = (*pieces, witnesses)
        edges = jnp.sort(jnp.concatenate(pieces))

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
                return total._collapse((b-a)*weights,rows, signed_density=signed_density)
            return jax.lax.cond(b>a,nonempty,lambda:zero)
        rows = jax.lax.map(integrate,(edges[:-1],edges[1:]))
        result = total._collapse(jnp.ones_like(edges[:-1]),rows, signed_density=signed_density)
        prefactor = gf*gf*jnp.cos(parameters['CabibboAngle'])**2/(32*jnp.pi**2*Eo*energy)
        prefactor *= phase.phase_weight(p,energy)*parameters['QEL-CC-XSecScale']*spec.target.count
        return total._status(prefactor*result.total,result.value_status[0]!=Status.INVALID_INPUT,
                             result.value_status[0],result.gradient_status[0]==Status.UNDEFINED_DERIVATIVE)

    return jax.lax.cond(valid,lambda:jax.lax.cond(high>low,bridge,lambda:zero),
                        lambda:total._status(jnp.asarray(jnp.nan),False))


class SignedCorrection(NamedTuple):
    """Signed difference and status of two responses to the same measure."""

    value: object
    status: object
    derivative_boundary: object


def fixed_radius_correction(parameters, template, spec, energy, child, radius,
                            *, config, controls, atom_rule, momentum_order,
                            transfer_orders, potential_order, relative_q_shift,
                            initial_mass, final_mass, lepton_mass, gf, pion_mass,
                            q2_min, hbarc, contact_scan=8, scale_only=False):
    """Return E[F(V)-F(0) | radius] using the stock accepted histogram.

    The two responses use the identical Coulomb transfer chart. A signed
    correction is allowed only when both parent responses are valid.
    Normalization belongs to the native conditional measure.
    The scale-only status keeps the radius and the potential clamp fixed.
    """
    if type(scale_only) is not bool:
        raise TypeError('The selected CoulombScale-only status policy must be static')
    if (child.selection.algorithm.name!='genie::LocalFGM' or spec.target!=child.target
            or child.flags['momentum_dependent']
            or (child.flags['use_mb'] and not child.flags['force_positive'])
            or spec.binding_mode!='UseNuclearModel' or spec.target.a!=2*spec.target.z
            or spec.probe_pdg!=14 or not spec.do_pauli
            or not config.average_over_nucleons or config.do_rpa
            or not config.do_coulomb or config.use_averaged_tensor
            or not config.lindhard_local or not config.pauli_local):
        raise ValueError('Coulomb correction requires the stock symmetric LocalFGM transfer profile')
    mi,mf,ml = initial_mass,final_mass,lepton_mass
    m = (mi+mf)/2
    shift = relative_q_shift
    potential = coulomb.potential(controls.coulomb_parameters,child.target,radius,
                                  gauss_legendre(potential_order),mode=config.coulomb_rmax_mode)
    potential_status = potential.value_status[0]
    voltage = potential.total
    kf = nuclear_general.local_fermi_momentum(radius,child.target,hbarc=hbarc)
    current = template._replace(removal=child.parameters.removal,pauli_kf=kf)
    inputs = dict(initial_mass=mi,final_mass=mf,lepton_mass=ml,gf=gf,pion_mass=pion_mass,
                  q2_min=q2_min,hbarc=hbarc)
    params = child.parameters.momentum
    source = nuclear_general.local_histogram(params,kf,child.spec)
    empty = nuclear_general.local_empty_histogram(params,kf,child.spec)
    support = binding_domain.local_constant_fixed_support(child,radius,hbarc=hbarc)
    bound = binding_domain.independent_binding(support,current,spec,mi)
    zero = SignedCorrection(jnp.asarray(0.),Status.PHYSICAL_ZERO,jnp.asarray(False))

    def one_response(momentum, vc):
        return jax.lax.cond(momentum==0.,
            lambda:total.angular_integral(parameters,current,spec,energy,radius=radius,potential=vc,
                relative_q_shift=shift,config=config,rule=atom_rule,**inputs),
            lambda:moving_response(parameters,current,spec,energy,radius,momentum,vc,shift,
                                   transfer_orders,**inputs))

    def difference(momentum):
        corrected, baseline = one_response(momentum,voltage),one_response(momentum,0.)
        a,b = corrected.value_status[0],baseline.value_status[0]
        success = (a<=Status.PHYSICAL_ZERO)&(b<=Status.PHYSICAL_ZERO)
        tie = ((corrected.gradient_status[0]==Status.UNDEFINED_DERIVATIVE) |
               (baseline.gradient_status[0]==Status.UNDEFINED_DERIVATIVE))
        value = corrected.total-baseline.total
        status = jnp.where((a==Status.INVALID_INPUT)|(b==Status.INVALID_INPUT),
                           Status.INVALID_INPUT,jnp.maximum(a,b))
        status = jnp.where(success,jnp.where(value==0.,Status.PHYSICAL_ZERO,Status.OK),status)
        return SignedCorrection(jnp.where(success,value,jnp.nan),status,tie)

    def ordinary():
        contacts = total.local_state_rule.spectral_response_contacts(
            current,spec,energy,support.upper,initial_mass=mi,final_mass=mf,
            lepton_mass=ml,q2_min=q2_min)
        eps = 2*jnp.pi*provider.NATIVE_SMALL/(m*m)
        fermi_energy = jnp.hypot(m,kf)
        d_fermi = (4*fermi_energy*eps+2*jnp.hypot(kf,2*m*eps))/(1-4*eps**2)
        original_contact = transfer.zero_energy_recoil_contact(kf,mi,mf)

        def corrected_contact(momentum):
            hit = com.bind(current._replace(momentum=jnp.array((0.,0.,momentum))),spec,mi)
            el = energy+hit.energy-jnp.hypot(mi,momentum)
            lepton = _positive_sqrt((el-ml)*(el+ml))
            local = _positive_sqrt((el-voltage-ml)*(el-voltage+ml))
            ratio = local/jnp.where(lepton>0.,lepton,1.)
            recoil = _positive_sqrt(momentum**2+(mi-mf)*(mi+mf))
            largest_transfer = jnp.minimum(energy+lepton,momentum+recoil)
            effective = _positive_sqrt(ratio*largest_transfer**2+
                (1-ratio)*(energy**2-ratio*lepton**2))
            return jnp.atleast_1d(effective-d_fermi)

        extra = total._cosine_panels(corrected_contact,0.,support.upper,contact_scan)
        edges = jnp.concatenate((contacts.edges,jnp.atleast_1d(original_contact),extra))
        states = measure.partitioned_histogram_rule(source,boundaries=edges,order=momentum_order)

        def sample(row):
            momentum,weight = row
            return jax.lax.cond(weight>0.,lambda:difference(momentum),lambda:zero)

        rows = jax.lax.map(jax.checkpoint(sample),(states.nodes,states.weights))
        failure = jnp.max(rows.status)
        value = jnp.dot(rows.value,states.weights)
        valid = states.valid & (failure<=Status.PHYSICAL_ZERO)
        status = jnp.where(valid,jnp.where(value==0.,Status.PHYSICAL_ZERO,Status.OK),failure)
        invalid = ~states.valid | jnp.any(rows.status==Status.INVALID_INPUT)
        return SignedCorrection(jnp.where(valid,value,jnp.nan),
            jnp.where(invalid,Status.INVALID_INPUT,status),
            contacts.derivative_boundary | jnp.any(rows.derivative_boundary))

    def evaluate():
        result = jax.lax.cond(empty,lambda:difference(jnp.asarray(0.)),ordinary)
        clamp = (not scale_only)&(potential.gradient_status[0]==Status.UNDEFINED_DERIVATIVE)
        return result._replace(derivative_boundary=result.derivative_boundary |
                               bound.touches_lightcone | clamp)

    invalid = bound.has_invalid_support | ~jnp.isfinite(shift) | (shift<=-1.)
    supported = bound.valid & (params.src_fraction==0.)
    valid = (potential_status<=Status.PHYSICAL_ZERO)&~invalid&supported
    failure = jnp.where(invalid,Status.INVALID_INPUT,
        jnp.where(potential_status>Status.PHYSICAL_ZERO,potential_status,Status.UNSUPPORTED))
    return jax.lax.cond(valid,evaluate,
                         lambda:SignedCorrection(jnp.asarray(jnp.nan),failure,jnp.asarray(False)))


def correction_vertex_rule(child, controls, config, mass, *, front_shells, order, front_order):
    """One normalized density law, with a refined prefix of occupied shells."""
    if config.vertex_method!='density':
        raise ValueError('The LocalFGM Coulomb correction uses the native density vertex law')
    if type(front_shells) is not int or front_shells<0:
        raise ValueError('The refined occupied shell count must be a static nonnegative integer')
    if type(order) is not int or order<1 or type(front_order) is not int or front_order<2:
        raise ValueError('Expected static radial orders >= 1 (>= 2 on the prefix)')
    if order==front_order or not front_shells and order>=2:
        return total.generated_vertex_rule(child,controls,config,SimpleNamespace(radius=order),mass)
    target = child.target
    r0 = controls.vertex_r0
    end = r0*target.a**(1/3)*3
    medium = radial.RadialSpec(child.spec,config.vertex_method,
                               child.flags['momentum_dependent'],child.flags['force_positive'])
    parameters = radial.RadialParameters(r0,child.parameters.removal)
    shells = radial.radial_partition(child.parameters.momentum,parameters,target,mass,medium,
        hbarc=controls.coulomb_parameters.hbarc,split_removal_zero=child.flags['use_mb'])
    cap = coulomb.maximum_radius(controls.coulomb_parameters,target,mode=config.coulomb_rmax_mode)
    edges = jnp.sort(jnp.concatenate((jnp.array([0.,end]),jnp.clip(shells,0.,end),
                                     jnp.atleast_1d(jnp.clip(cap,0.,end)))))
    envelope = vertex_policy.realistic_envelope(r0,target)
    midpoint = SimpleNamespace(nodes=jnp.array([.5]),weights=jnp.array([1.]))
    coarse = midpoint if order==1 else gauss_legendre(order)
    low,low_weights,low_mass = vertex_policy.clipped_rule(edges,target,coarse,envelope)
    high,high_weights,high_mass = vertex_policy.clipped_rule(
        edges,target,gauss_legendre(front_order),envelope)
    occupied = jnp.any(high_weights.reshape((-1,front_order))>0.,axis=1)
    front = occupied & (jnp.cumsum(occupied)<=front_shells)
    raw = jnp.concatenate((jnp.where(jnp.repeat(~front,order),low_weights*low_mass,0.),
                           jnp.where(jnp.repeat(front,front_order),high_weights*high_mass,0.)))
    mass = jnp.sum(raw)
    valid = envelope.valid & jnp.isfinite(mass) & (mass>0.)
    return measure.VertexRule(jnp.concatenate((low,high)),
        jnp.where(valid,raw/jnp.where(valid,mass,1.),jnp.nan),jnp.where(valid,mass,jnp.nan),
        valid,envelope.derivative_boundary)


def radial_correction(parameters, template, spec, energy, child, *, config, controls,
                      atom_rule, momentum_order, transfer_orders, potential_order,
                      radial_orders, front_shells, relative_q_shift, _radius_slice=None,
                      _radius_part=None, scale_only=False, **options):
    """Normalized ordinary-branch correction, optionally over a checkpoint slice.

    Checkpoint weights use the complete vertex normalization. Slices are
    disjoint positions in the static full rule, including zero-weight padding.
    The bounded executor can use a dynamic start with a static piece width.
    """
    options = dict(options,hbarc=controls.coulomb_parameters.hbarc)
    vertex = correction_vertex_rule(child,controls,config,options['initial_mass'],
                                    front_shells=front_shells,order=radial_orders[0],
                                    front_order=radial_orders[1])
    index = slice(None) if _radius_slice is None else _radius_slice
    radii,weights = vertex.radius[index],vertex.weights[index]
    if _radius_part is not None:
        if _radius_slice is not None:
            raise ValueError('Choose one radial checkpoint convention')
        start,width = _radius_part
        if type(width) is not int or width<=0:
            raise ValueError('The radial checkpoint width must be a positive static integer')
        padding = (-radii.size)%width
        radii = jax.lax.dynamic_slice_in_dim(jnp.pad(radii,(0,padding)),start,width)
        weights = jax.lax.dynamic_slice_in_dim(jnp.pad(weights,(0,padding)),start,width)
    if radii.ndim!=1 or radii.size==0:
        raise ValueError('The radial checkpoint slice must be a nonempty vector')
    zero = SignedCorrection(jnp.asarray(0.),Status.PHYSICAL_ZERO,jnp.asarray(False))

    def evaluate(node):
        radius,weight = node
        return jax.lax.cond(weight>0.,lambda:fixed_radius_correction(
            parameters,template,spec,energy,child,radius,config=config,controls=controls,
            atom_rule=atom_rule,momentum_order=momentum_order,transfer_orders=transfer_orders,
            potential_order=potential_order,relative_q_shift=relative_q_shift,
            scale_only=scale_only,**options),lambda:zero)

    rows = jax.lax.map(jax.checkpoint(evaluate),(radii,weights))
    value = jnp.dot(rows.value,weights)
    failure = jnp.max(rows.status)
    valid = vertex.valid & (failure<=Status.PHYSICAL_ZERO)
    status = jnp.where(valid,jnp.where(value==0.,Status.PHYSICAL_ZERO,Status.OK),failure)
    status = jnp.where(~vertex.valid | jnp.any(rows.status==Status.INVALID_INPUT),Status.INVALID_INPUT,status)
    boundary = vertex.derivative_boundary | jnp.any(rows.derivative_boundary)
    return SignedCorrection(jnp.where(valid,value,jnp.nan),status,boundary)


def integral(parameters, template, spec, energy, child, *, config, controls,
             baseline_rule, atom_rule, momentum_order, transfer_orders, potential_order,
             radial_orders, front_shells, qvalue_parameters=None, **options):
    """Raw owning E[F(0)] + E[F(V)-F(0)] for the supported LocalFGM profile.

    Each term uses the full physical vertex law. Baseline and correction have
    independent quadrature orders. The result has no refinement certificate.
    """
    if not baseline_rule.uses_transfer_ring:
        raise ValueError('Use the no-Coulomb transfer chart for the baseline')
    shift = total._selected_shift(qvalue_parameters,spec.target)
    baseline = total.integral(parameters,template,spec,energy,child=child,
        config=replace(config,do_coulomb=False),controls=controls,rule=baseline_rule,
        qvalue_parameters=qvalue_parameters,**options)

    def ordinary():
        return radial_correction(parameters,template,spec,energy,child,config=config,
            controls=controls,atom_rule=atom_rule,momentum_order=momentum_order,
            transfer_orders=transfer_orders,potential_order=potential_order,radial_orders=radial_orders,
            front_shells=front_shells,relative_q_shift=shift,**options)

    def stationary():
        # Above the cutoff the exact existing owner performs the single
        # center draw and resets the generated momentum before the response.
        full = total.integral(parameters,template,spec,energy,child=child,config=config,
            controls=controls,rule=atom_rule,qvalue_parameters=qvalue_parameters,**options)
        a,b = full.value_status[0],baseline.value_status[0]
        valid = (a<=Status.PHYSICAL_ZERO)&(b<=Status.PHYSICAL_ZERO)
        boundary = full.gradient_status[0]==Status.UNDEFINED_DERIVATIVE
        return SignedCorrection(jnp.where(valid,full.total-baseline.total,jnp.nan),jnp.maximum(a,b),boundary)

    correction = jax.lax.cond(energy>controls.influence_cutoff,stationary,ordinary)
    a,b = baseline.value_status[0],correction.status
    valid = (a<=Status.PHYSICAL_ZERO)&(b<=Status.PHYSICAL_ZERO)
    status = jnp.where(valid,Status.OK,jnp.maximum(a,b))
    invalid = (a==Status.INVALID_INPUT)|(b==Status.INVALID_INPUT)
    boundary = (baseline.gradient_status[0]==Status.UNDEFINED_DERIVATIVE) | correction.derivative_boundary
    return total._status(baseline.total+correction.value,~invalid,status,boundary)
