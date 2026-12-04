"""Developing literal COHDNuXSec default numerical profile.

The owning integrator skips the density's process/kinematic checks after its
initial process and PDG-threshold test. Model, integrator and PDG masses are
separate consumers here. Its omitted absolute tolerance is DBL_MAX in native
10^-38 cm² units; matching that numerical algorithm is not a convergence claim.
The currently bounded QAG implementation accepts at most the first two panels.
"""
import jax.numpy as jnp
from . import dark_neutrino as density,bounded_qag31
from ..core.contracts import Prediction,Status,Target


def unchecked_density(parameters,energy,outgoing_energy,*,target,target_mass,
                      probe_pdg,force_unitarity,alpha_em,fm_unit):
    """Literal skip-kinematics expression; caller supplies its defined domain."""
    p=parameters;e=jnp.asarray(energy);eo=jnp.asarray(outgoing_energy);m=jnp.asarray(target_mass)
    mixing=density.mixing_product(p,probe_pdg,force_unitarity=force_unitarity)
    target_energy=e+m-eo;recoil=target_energy-m;q2=2*m*recoil
    ff=density.engel_form_factor(q2,mass_number=target.A,fm_unit=fm_unit)
    difference=recoil-m
    first=p['Dark-NeutrinoMass']**2*(difference-2*e)
    second=2*m*(2*e*e-2*recoil*e+recoil*difference)
    return 2*jnp.pi*alpha_em*(p['Dark-KineticMixing']**2*mixing*p['Dark-Alpha'])*(ff*ff*target.Z**2)*(first+second)/(e*e)*(p['Dark-MediatorMass']**2+2*recoil*m)**-2


def native_default_total(parameters,energy,*,target,target_mass,pdg_dark_mass,
                         integrator_mass,probe_pdg,force_unitarity,alpha_em,
                         fm_unit,native_xsec_unit,relative_tolerance=1e-5):
    """Default native one/two-panel integral in GeV^-2, with explicit statuses.

    The absolute tolerance remains the source default; other numerical
    algorithms or further subdivisions need a separately validated provider.
    PDG threshold surfaces and adaptive decision surfaces have no certificate.
    """
    if not isinstance(target,Target):raise TypeError('Explicit target required')
    product=density.mixing_product(parameters,probe_pdg,force_unitarity=force_unitarity)
    p=parameters;e,m,pm,im,unit=map(jnp.asarray,(energy,target_mass,pdg_dark_mass,integrator_mass,native_xsec_unit))
    controls=jnp.asarray([p[k] for k in ('Dark-KineticMixing','Dark-Alpha','Dark-NeutrinoMass','Dark-MediatorMass')])
    mix=jnp.asarray(p['Dark-Mixings2']);valid=jnp.all(jnp.isfinite(controls))&jnp.all(jnp.isfinite(mix))&jnp.all(mix>=0)
    valid &= jnp.all(jnp.isfinite(jnp.asarray((e,m,pm,im,unit,alpha_em,fm_unit,relative_tolerance))))
    valid &= (e>0)&(m>0)&(pm>=0)&(im>=0)&(unit>0)&(alpha_em>0)&(fm_unit>0)&(relative_tolerance>=0)&(p['Dark-NeutrinoMass']>=0)&(p['Dark-MediatorMass']>=0)
    above=e>pm+.5*pm*pm/m;process=target.kind=='nucleus';active=valid&above&jnp.asarray(process)
    integral_domain=e>im+.5*im*im/m
    regular=active&integral_domain&(1.44*target.A**(2./3.)>5)
    se=jnp.where(regular,e,2.);sm=jnp.where(regular,m,12.);si=jnp.where(regular,im,.42)
    lo,hi=density.outgoing_energy_bounds(se,target_mass=sm,integrator_mass=si)
    regular &= jnp.isfinite(lo)&jnp.isfinite(hi)&(hi>lo)&(2*sm*(se-hi)>=0)
    lo=jnp.where(regular,lo,1.9);hi=jnp.where(regular,hi,1.99)
    safe_target=target if 1.44*target.A**(2./3.)>5 else Target(1000060120,12,6)
    # Inactive arithmetic is neutralized before quadrature and reverse AD.
    safe={k:jnp.where(regular,v,jnp.ones_like(jnp.asarray(v))*.1) for k,v in p.items()}
    se=jnp.where(regular,e,2.);sm=jnp.where(regular,m,12.);su=jnp.where(regular,unit,1.)
    def fn(eo):return unchecked_density(safe,se,eo,target=safe_target,target_mass=sm,probe_pdg=probe_pdg,
        force_unitarity=force_unitarity,alpha_em=jnp.where(regular,alpha_em,.0073),fm_unit=jnp.where(regular,fm_unit,5.07))/su
    rule=bounded_qag31.two_panel(fn,lo,hi,absolute_tolerance=jnp.finfo(jnp.float64).max,relative_tolerance=jnp.where(valid,relative_tolerance,1e-5))
    # A saturated GSL resasc estimator is an open two-panel decision cell,
    # despite the literal error==resasc equality. This empirical arithmetic
    # margin certifies local branch constancy only, never integral convergence.
    whole=bounded_qag31.embedded(fn,lo,hi);eps=jnp.finfo(jnp.float64).eps
    finite_whole=jnp.all(jnp.isfinite(jnp.asarray(tuple(whole))))
    margin=128*eps*(whole.absolute_integral+whole.mean_deviation+200*whole.raw_difference)
    saturated=(200*whole.raw_difference>whole.mean_deviation+margin)
    saturated &= whole.mean_deviation>2*(50*eps*whole.absolute_integral)
    saturated &= finite_whole&jnp.isfinite(relative_tolerance*jnp.abs(whole.value))
    stable_second=rule.defined&(rule.panels==2)&saturated
    derivative_branch=rule.derivative_branch_defined|stable_second
    value=rule.value*unit;error=rule.estimated_error*unit
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~active,Status.PHYSICAL_ZERO,
        jnp.where(~regular,Status.UNSUPPORTED,jnp.where(~rule.defined,Status.NONCONVERGED,
        jnp.where(~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK))))))
    value=jnp.where(~active&valid,0.,jnp.where(regular,value,jnp.nan));error=jnp.where(~active&valid,0.,error)
    gradient=jnp.where((status<=Status.PHYSICAL_ZERO)&~derivative_branch,Status.UNDEFINED_DERIVATIVE,jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status))
    return Prediction(value[None],status[None],gradient[None],error[None])
