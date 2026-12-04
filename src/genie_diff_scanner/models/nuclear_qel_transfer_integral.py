"""Opt-in LS isotropic laboratory-transfer quadrature.

The three-angle ring average is exact because the LS contraction is at most
quadratic in the on-shell hit vector. All scalar form factors depend on fixed
q-tilde squared, so the cosine moments below are 0 and 1/2. Source kinematic
cuts remain explicit. Raw quadrature does not certify a whole nuclear owner.
"""
import jax
import jax.numpy as jnp
from . import nuclear_qel_com as com, free_weak as weak
from .qel_form_factors import Evaluation
from ..core.contracts import Prediction, Status
from ..numerics.moving_boundary import gauss_legendre
from . import nuclear_qel_transfer as geo


def contraction(parameters,energy,el,d,p,eo,mi,mf,ml,pr,omega,probe_sign,physics,form_factors=None,target_a=1):
    q2=(d-omega)*(d+omega)
    factors=(weak.ls_cc_form_factors(parameters,q2,mi,pion_mass=physics['pion_mass'])
        if form_factors is None else form_factors(parameters,q2,lab_energy=energy,hit_mass=mi,target_a=target_a))
    f1,f2,fa,fp=factors.values if isinstance(factors,Evaluation) else factors
    mass=(mi+mf)/2;tau=q2/(4*mass*mass)
    h1=fa*fa*(1+tau)+tau*(f1+f2)**2
    h2=fa*fa+f1*f1+tau*f2*f2;h3=2*fa*(f1+f2)
    h4=.25*f2*f2*(1-tau)+.5*f1*f2+fa*fp-tau*fp*fp
    bz=(d*d+(energy-el)*(energy+el)+ml*ml)/(2*d)
    bx2=jnp.maximum((energy-bz)*(energy+bz),0.)
    pz=((pr-p)*(pr+p)-d*d)/(2*d)
    pt2=jnp.maximum((p-pz)*(p+pz),0.)
    kl=energy*el-bx2-bz*(bz-d)
    kn=energy*eo-bz*pz;nl=el*eo-(bz-d)*pz
    kq=energy*omega-bz*d;lq=el*omega-(bz-d)*d
    l1=2*kl*mass*mass
    l2=2*(kn*nl+bx2*pt2/2)-kl*mass*mass
    l3=-probe_sign*(kn*lq-kq*nl)
    l4=-kl*q2-2*kq*lq
    l5=kn*lq+nl*kq-kl*(eo*omega-pz*d)
    return 2*(l1*h1+l2*h2+l3*h3+l4*h4+l5*h2)


def integral(parameters,state,spec,energy,*,order=32,transfer_order=32,
             initial_mass=None,final_mass=None,lepton_mass=None,
             gf=weak.FERMI_CONSTANT,pion_mass=weak.CHARGED_PION_MASS,
             q2_min=weak.NATIVE_Q2_MIN,form_factors=None,azimuth_measure=None):
    """Average all initial orientations at one positive momentum magnitude.

    The caller supplies an isotropic state law. A Pauli CDF is permitted only
    after its caller proves that the state and response are radius independent.
    This chart currently has a checked public route for smooth BBA07/Dipole.
    """
    mi=(weak.NEUTRON_MASS if spec.target.neutron else weak.PROTON_MASS) if initial_mass is None else initial_mass
    mf=(weak.PROTON_MASS if spec.target.neutron else weak.NEUTRON_MASS) if final_mass is None else final_mass
    ml=weak.LEPTON_MASSES[abs(spec.probe_pdg)] if lepton_mass is None else lepton_mass
    physics=dict(gf=gf,pion_mass=pion_mass,q2_min=q2_min)
    p=jnp.linalg.norm(state.momentum)
    pauli=azimuth_measure
    eo=jnp.hypot(mi,p)
    bound=com.bind(state._replace(momentum=jnp.array((0.,0.,p))),spec,mi)
    et=energy+bound.energy
    lo=ml;hi=et-(mf if spec.binding_mode=='OnShell' else jnp.maximum(eo,mf))
    if pauli is None and spec.do_pauli and spec.binding_mode!='OnShell':
        hi=jnp.minimum(hi,et-jnp.hypot(mf,state.pauli_kf))
    def integrate():
        floors=((energy,physics['q2_min']),(et-eo,0.))
        edges=geo.lepton_energy_edges(energy,et,p,ml,mf,transfer_floors=floors)
        if pauli is not None:
            edges=jnp.concatenate((edges,jnp.stack([et-jnp.hypot(mf,k) for k in pauli.recoil_boundaries()])))
        edges=jnp.sort(jnp.concatenate((jnp.array((lo,hi)),jnp.clip(edges,lo,hi))))
        rule=gauss_legendre(order)
        transfer_rule=gauss_legendre(transfer_order)
        ex=jnp.sin(jnp.pi*rule.nodes/2)**2
        ew=rule.weights*jnp.pi/2*jnp.sin(jnp.pi*rule.nodes)
        def at_energy(el):
            r=geo.transfer_range(el,energy,et,p,ml,mf);omega=et-el-eo
            low=jnp.maximum(r.lower,jnp.hypot(energy-el,jnp.sqrt(physics['q2_min'])))
            low=jnp.maximum(low,jnp.abs(omega));high=r.upper
            def occupied():
                def at_transfer(d):
                    return contraction(parameters,energy,el,d,p,eo,mi,mf,ml,r.recoil_momentum,omega,
                        1 if spec.probe_pdg>0 else -1,physics,form_factors,spec.target.a)
                value=(high-low)*jnp.dot(transfer_rule.weights,jax.vmap(at_transfer)(low+(high-low)*transfer_rule.nodes))
                return value*(pauli(r.recoil_momentum) if pauli is not None else 1.)
            return jax.lax.cond(high>low,occupied,lambda:jnp.asarray(0.))
        def panel(ab):
            a,b=ab
            return jax.lax.cond(b>a,lambda:(b-a)*jnp.dot(ew,jax.vmap(at_energy)(a+(b-a)*ex)),lambda:jnp.asarray(0.))
        value=jnp.sum(jax.lax.map(panel,(edges[:-1],edges[1:])))
        prefactor=physics['gf']**2*jnp.cos(parameters['CabibboAngle'])**2/(8*jnp.pi**2*eo*energy)
        prefactor*=geo.phase_weight(p,energy)*parameters['QEL-CC-XSecScale']*spec.target.count
        return prefactor*value
    value=jax.lax.cond(hi>lo,integrate,lambda:jnp.asarray(0.))
    valid=bound.valid&(p>0)&jnp.isfinite(p)&jnp.isfinite(value)
    valid &= weak._valid_inputs(parameters,energy,jnp.asarray(0.),mi,mf,ml,q2_min,gf)
    valid &= jnp.isfinite(pion_mass)&(pion_mass>0)&(parameters['QEL-CC-XSecScale']>=0)
    if form_factors is None:valid &= parameters['AnomMagnMoment-P']!=0
    if spec.do_pauli and spec.binding_mode!='OnShell':
        valid &= jnp.isfinite(state.pauli_kf)&(state.pauli_kf>=0)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK))
    boundary=hi==lo
    gradient=jnp.where(~valid,Status.INVALID_INPUT,
        jnp.where(boundary,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED))
    return Prediction(jnp.atleast_1d(jnp.where(valid,value,jnp.nan)),jnp.atleast_1d(status),
        jnp.atleast_1d(gradient),jnp.full((1,),jnp.nan))
