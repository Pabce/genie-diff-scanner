"""Live-boundary finite-bin and native-domain integrals of direct Nieves MEC.

Deterministic quadrature targets the native measure, separately from GENIE's
stochastic MECXSec numerical procedure. Raw rule errors are unassessed (NaN).
"""
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status,Measure
from . import mec_nieves as m

PROJECTION_MEASURE=Measure((),'GeV^-2','per_nucleus',kind='integral')
TOTAL_MEASURE=Measure((),'GeV^-2','per_nucleus',kind='total',support_description='Native MECXSec integration domain; numerical MC algorithm is separate')


def integral_q0_q3(bundle,profile,parameters,energy,bounds,rule,*,cosine_lower=-1.,cosine_upper=1.,incident_mass=0.,final_mass=None,fermi_constant=1.16639e-5):
    """Finite guard(q0,q3) rectangle intersected with explicit angular bounds.

    All tensor knots/clamp boundaries and physical angle intersections move
    inside AD. Optional MECScaleVsW integrals remain explicitly unsupported
    until the additional spline/map root topology is qualified.
    """
    if profile.tensor_target_pdg is None:return m._prediction(jnp.nan,Status.UNSUPPORTED,Status.UNSUPPORTED)
    if bundle is None or any(t is None for t in bundle):return m._prediction(jnp.nan,Status.MISSING_ASSET,Status.MISSING_ASSET)
    if profile.scale_vs_w:raise NotImplementedError('MECScaleVsW integral needs moving spline/map boundary qualification')
    if set(parameters)!=m.parameter_keys(profile,parameters):raise ValueError('Exactly the consumed XML parameters required')
    b0,b1,r0,r1=map(jnp.asarray,bounds);energy=jnp.asarray(energy);mf=profile.final_mass if final_mass is None else final_mass
    valid=jnp.all(jnp.isfinite(jnp.array([energy,b0,b1,r0,r1,cosine_lower,cosine_upper,incident_mass,mf,fermi_constant])))
    valid &= (energy>incident_mass)&(incident_mass>=0)&(mf>=0)&(fermi_constant>0)&(b0>=0)&(b1>b0)&(r0>=0)&(r1>r0)
    valid &= (cosine_lower>=-1)&(cosine_upper<=1)&(cosine_upper>cosine_lower)&(parameters[profile.scale_key]>=0)
    for value in parameters.values():valid &= jnp.all(jnp.isfinite(jnp.asarray(value)))
    shift=m.energy_shift(profile,parameters);guard=bundle.guard
    safe_root=lambda v:jnp.where(v>0,jnp.sqrt(jnp.where(v>0,v,1.)),0.)
    def calculate():
        ki=jnp.sqrt(energy*energy-incident_mass*incident_mass)
        lower=jnp.maximum(b0,jnp.maximum(0.,guard.q0[0]));upper=jnp.maximum(lower,jnp.minimum(b1,jnp.minimum(energy-mf,guard.q0[-1])))
        tensor_q0=jnp.concatenate((bundle.all.q0,bundle.pn.q0));tensor_q3=jnp.concatenate((bundle.all.q3,bundle.pn.q3))
        cosines=jnp.array([cosine_lower,cosine_upper])
        def crossings(momentum,radii):
            disc=radii[:,None]**2-momentum*momentum*(1-cosines*cosines)
            kf=momentum*cosines[None,:,None]+safe_root(disc)[:,:,None]*jnp.array([-1.,1.])
            roots=energy-jnp.sqrt(kf*kf+mf*mf)
            return jnp.where((disc[:,:,None]>0)&(kf>=0),roots,lower).ravel()
        outer=jnp.sort(jnp.concatenate((jnp.array([lower,upper]),jnp.clip(shift+tensor_q0,lower,upper),
             jnp.clip(crossings(energy,jnp.array([r0,r1,guard.q3[0],guard.q3[-1]])),lower,upper),
             jnp.clip(crossings(ki,tensor_q3),lower,upper))))
        def at_q0(q0):
            kinetic=energy-q0-mf;kf=jnp.sqrt(kinetic*kinetic+2*mf*kinetic)
            low_angle=safe_root(energy*energy+kf*kf-2*energy*kf*cosine_upper)
            high_angle=safe_root(energy*energy+kf*kf-2*energy*kf*cosine_lower)
            lo=jnp.maximum(jnp.maximum(r0,guard.q3[0]),low_angle)
            hi=jnp.minimum(jnp.minimum(r1,guard.q3[-1]),high_angle)
            def integrate_inner():
                transformed=energy/ki*tensor_q3**2+energy*energy+kf*kf-energy/ki*(ki*ki+kf*kf)
                knots=jnp.where(transformed>0,safe_root(transformed),lo)
                inner=jnp.sort(jnp.concatenate((jnp.array([lo,hi]),jnp.clip(knots,lo,hi))))
                width=jnp.diff(inner);q3=inner[:-1,None]+width[:,None]*rule.nodes
                q3=jnp.where(width[:,None]>0,q3,(lo+hi)/2)
                def point(q):
                    # These nodes were constructed inside the angular interval.
                    # Coincident root panels can round a boundary cosine one
                    # ulp outside it; restore that known coordinate constraint.
                    cosine=jnp.clip((energy*energy+kf*kf-q*q)/(2*energy*kf),cosine_lower,cosine_upper)
                    value=m.differential(bundle,profile,parameters,energy,kinetic,cosine,incident_mass=incident_mass,final_mass=mf,fermi_constant=fermi_constant).total
                    return value*q/(energy*kf)
                values=jax.vmap(point)(q3.ravel()).reshape(q3.shape)
                return jnp.einsum('i,j,ij->',width,rule.weights,values)
            return jax.lax.cond(hi>lo,integrate_inner,lambda:jnp.asarray(0.))
        def panel(pair):
            a,b=pair
            return jax.lax.cond(b>a,lambda:(b-a)*jnp.dot(rule.weights,jax.vmap(at_q0)(a+(b-a)*rule.nodes)),lambda:jnp.asarray(0.))
        return jnp.sum(jax.lax.map(panel,(outer[:-1],outer[1:])))
    value=jax.lax.cond(valid,calculate,lambda:jnp.asarray(jnp.nan))
    admissible=jnp.isfinite(value)&((value>=0)|profile.signed_response)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~admissible,Status.UNQUALIFIED,
        jnp.where((value==0)&(not profile.signed_response),Status.PHYSICAL_ZERO,Status.OK)))
    return m._prediction(jnp.where(valid&admissible,value,jnp.nan),status,status)


def native_total(bundle,profile,parameters,energy,rule,*,threshold_energy=None,incident_mass=0.,final_mass=None,fermi_constant=1.16639e-5):
    """Exact native MECXSec domain with live NSV-Q3Max, not a sharp q3 cut.

    A hit-pair profile requires its explicit native KPhaseSpace threshold; the
    inclusive/no-hit profile threshold is its final primary-lepton mass.
    The stochastic VEGAS/MISER integrator settings are numerical controls, not
    differentiable physics parameters. Native ``split-integral`` is unused.
    """
    if profile.tensor_target_pdg is None:return m._prediction(jnp.nan,Status.UNSUPPORTED,Status.UNSUPPORTED)
    if bundle is None or any(t is None for t in bundle):return m._prediction(jnp.nan,Status.MISSING_ASSET,Status.MISSING_ASSET)
    if 'NSV-Q3Max' not in parameters:raise ValueError('Native total requires its live NSV-Q3Max coordinate')
    p={k:v for k,v in parameters.items() if k!='NSV-Q3Max'};qmax=parameters['NSV-Q3Max'];mf=profile.final_mass if final_mass is None else final_mass
    if profile.channel in ('pn','delta_pn') and threshold_energy is None:raise ValueError('Hit-pair native total needs an explicit native phase-space threshold')
    threshold=mf if threshold_energy is None else threshold_energy
    energy=jnp.asarray(energy);valid=jnp.isfinite(energy)&(energy>incident_mass)&jnp.isfinite(qmax)&(qmax>0)&jnp.isfinite(threshold)&(threshold>=0)
    valid &= jnp.isfinite(incident_mass)&(incident_mass>=0)&jnp.isfinite(mf)&(mf>=0)&jnp.isfinite(fermi_constant)&(fermi_constant>0)
    inside=(energy>=qmax)
    kinetic_min=jnp.where(inside,jnp.sqrt(mf*mf+(energy-qmax)**2)-mf,0.)
    radicand=1-(qmax/energy)**2
    cosine_min=jnp.where(inside,jnp.sqrt(jnp.where(radicand>0,radicand,1.)), -1.)
    cosine_min=jnp.where(inside&(radicand==0),0.,cosine_min)
    upper=energy-mf-kinetic_min
    def calculate():return integral_q0_q3(bundle,profile,p,energy,(0.,upper,bundle.guard.q3[0],bundle.guard.q3[-1]),rule,cosine_lower=cosine_min,incident_mass=incident_mass,final_mass=mf,fermi_constant=fermi_constant)
    # Validate parameters even below threshold; absent phase space is not a way
    # to turn malformed XML into an accepted zero.
    if set(p)!=m.parameter_keys(profile,p):raise ValueError('Native total parameter closure mismatch')
    for v in p.values():valid &= jnp.all(jnp.isfinite(jnp.asarray(v)))
    valid &= p[profile.scale_key]>=0
    supported=valid&(energy>threshold)&(upper>0)
    result=jax.lax.cond(supported,calculate,lambda:m._prediction(jnp.where(valid,0.,jnp.nan),jnp.where(valid,Status.PHYSICAL_ZERO,Status.INVALID_INPUT),jnp.where(valid,Status.OK,Status.INVALID_INPUT)))
    boundary=jnp.abs(energy-qmax)<=16*jnp.finfo(jnp.float64).eps*jnp.maximum(1.,jnp.maximum(energy,qmax))
    boundary |= jnp.abs(energy-threshold)<=16*jnp.finfo(jnp.float64).eps*jnp.maximum(1.,jnp.maximum(energy,threshold))
    return result._replace(gradient_status=jnp.where(valid&boundary,Status.UNDEFINED_DERIVATIVE,result.gradient_status))
