"""Raw native boosted-dark-matter electron density and finite-y projection.

The native differential model imposes no kinematic veto. Its y is the outgoing
dark-particle energy fraction; do not substitute the ordinary neutrino recoil
coordinate. The total provider separately uses KPhaseSpace::YLim and its epsilon.
The mediator and dark-particle masses are explicit PDG inputs, not XML controls.
"""
import jax
import jax.numpy as jnp
import numpy as np
from ..core.contracts import Prediction,Status,Target

KEYS=('ZpCoupling','DarkLeftCharge','DarkRightCharge','DarkScalarCharge',
      'ElectronLeftCharge','ElectronRightCharge')


def raw_dy(parameters,energy,y,*,dark_mass,mediator_mass,electron_mass,
           probe_pdg=2000010000,velocity_mode=0):
    """Signed native free-electron dσ/dy, GeV^-2; no invented support cut."""
    if set(parameters)!=set(KEYS):raise ValueError('All six XML charge/coupling controls required')
    if probe_pdg not in (2000010000,-2000010000):raise ValueError('Explicit dark particle or antiparticle required')
    if type(velocity_mode) is not int or velocity_mode not in (0,2):
        raise NotImplementedError('Only native fermion/scalar velocity modes 0 and 2 are implemented')
    p=parameters;e=jnp.asarray(energy);y=jnp.asarray(y);m=dark_mass;me=electron_mass;mz2=mediator_mass**2
    prefactor=p['ZpCoupling']**4*e**3*me/(4*jnp.pi*(e*e-m*m)*(mz2+2*e*me*(1-y))**2)
    ev2=(.5*(p['ElectronLeftCharge']+p['ElectronRightCharge']))**2
    ea2=(.5*(-p['ElectronLeftCharge']+p['ElectronRightCharge']))**2
    eva=.25*(p['ElectronRightCharge']**2-p['ElectronLeftCharge']**2)
    if velocity_mode==0:
        dv2=(.5*(p['DarkLeftCharge']+p['DarkRightCharge']))**2
        da2=(.5*(-p['DarkLeftCharge']+p['DarkRightCharge']))**2
        dva=.25*(p['DarkRightCharge']**2-p['DarkLeftCharge']**2)
        t1=1+y*y;t2=(1-y)*me/e;t3=(1-y)*m*m/e/me;t4=2*m*m/(e*e)
        longitudinal=2*(2*(1-y)*me*m/mz2+m/e)**2
        value=(t1-t2-t3)*dv2*ev2+(t1-t2+t3-t4)*da2*ev2
        value+=(t1+t2-t3-t4)*dv2*ea2+(t1+t2+t3+t4+longitudinal)*da2*ea2
        value+=(1 if probe_pdg>0 else -1)*4*(1-y*y)*dva*eva
    else:
        ds2=p['DarkScalarCharge']**2;t1=2*y;t2=(1-y)*me*me/e/me
        t3=(1-y)*m*m/e/me;t4=2*m*m/(e*e)
        value=(t1-t3)*ev2*ds2+(t1-t2-t3-t4)*ea2*ds2
    return prefactor*value


def prediction(parameters,energy,y,*,dark_mass,mediator_mass,electron_mass,
               target,probe_pdg=2000010000,velocity_mode=0,assume_free_electron=False):
    """Raw signed native density, with explicit invalid/negative diagnostics.

    Negative native values are retained but are not accepted physical totals.
    The differentiated domain is E>m, positive masses and finite XML inputs.
    """
    if not isinstance(target,Target):raise TypeError('Explicit target required')
    if type(assume_free_electron) is not bool:raise ValueError('Free-electron bit is discrete')
    finite=jnp.all(jnp.isfinite(jnp.asarray(tuple(parameters.values())+(dark_mass,mediator_mass,electron_mass))))
    valid=finite&(dark_mass>0)&(mediator_mass>0)&(electron_mass>0)&jnp.isfinite(energy)&(energy>dark_mass)&jnp.isfinite(y)
    safe=lambda x,fallback:jnp.where(valid,x,fallback)
    value=raw_dy({k:safe(v,1.) for k,v in parameters.items()},safe(energy,2.),safe(y,.5),
          dark_mass=safe(dark_mass,1.),mediator_mass=safe(mediator_mass,1.),electron_mass=safe(electron_mass,.001),
          probe_pdg=probe_pdg,velocity_mode=velocity_mode)*(1 if assume_free_electron else target.Z)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,
                       jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    return Prediction(jnp.where(valid,value,jnp.nan)[None],status[None],
          jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status)[None],jnp.full_like(value[None],jnp.nan))


def native_y_bounds(energy,*,dark_mass,electron_mass,epsilon):
    """Exact native massive-probe YLim, with live masses/energy/epsilon."""
    e=energy;m2=dark_mass**2;me=electron_mass
    return ((e*me*me+m2*(e+2*me))/(e*(2*e*me+me*me+m2))+epsilon,1-epsilon)


def y_integral(parameters,energy,lower,upper,*,order=32,**options):
    """Raw finite-y density projection; no implicit total-provider bounds."""
    if type(order) is not int or order<2:raise ValueError('Static order>=2 required')
    z,w=np.polynomial.legendre.leggauss(order);z=jnp.asarray((z+1)/2);w=jnp.asarray(w/2)
    width=jnp.maximum(upper-lower,0.);nodes=lower+width*z
    result=prediction(parameters,energy,nodes,**options)
    status=jnp.max(result.value_status)
    status=jnp.where(jnp.any(result.value_status==Status.INVALID_INPUT),Status.INVALID_INPUT,status)
    value=width*jnp.sum(w*result.values[0])
    valid=jnp.isfinite(lower)&jnp.isfinite(upper)&(upper>=lower)
    status=jnp.where(~valid,Status.INVALID_INPUT,status)
    status=jnp.where((status<=Status.PHYSICAL_ZERO)&~jnp.isfinite(value),Status.UNQUALIFIED,status)
    empty=valid&(width==0)&jnp.all(jnp.isfinite(result.values))&jnp.all(result.value_status!=Status.INVALID_INPUT)
    status=jnp.where(empty,Status.PHYSICAL_ZERO,status)
    status=jnp.where(status<=Status.PHYSICAL_ZERO,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK),status)
    return Prediction(jnp.where(status<=Status.PHYSICAL_ZERO,value,jnp.nan)[None],status[None],
           jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status)[None],jnp.asarray([jnp.nan]))
