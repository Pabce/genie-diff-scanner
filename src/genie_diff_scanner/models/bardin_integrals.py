"""Developing deterministic integrals of the Bardin native-y density.

The differential provider already integrates radiative degrees of freedom. Its
native-y spectrum does not define a delta distribution in outgoing muon angle.
These functions expose only its energy spectrum and integrals. Numerical rule
and derivative refinement are required; native adaptive-total parity is separate.
"""
import jax
import jax.numpy as jnp
import numpy as np
from . import bardin_imd


# Representative installed-QK31 error-test crossing, independently observed.
# Microscopic IEEE decision topology is not uniquely certified. The conservative
# conditioning guard corresponds to <2.7e-13 in native y for 0<r<1.
NATIVE_LI2_SWITCH=-1250.910981889254


def nodes(energy,lower,upper,*,order=64,constants=bardin_imd.Constants(),
          final_mass=bardin_imd.leptonic.MUON_MASS,
          epsilon=bardin_imd.leptonic.NATIVE_Y_EPSILON,li2_profile='converged'):
    """Live physical support, with a cubic endpoint map on a fixed Gaussian rule."""
    if type(order) is not int or order<2:raise ValueError('Static Gaussian order >=2 required')
    lo,hi,above=bardin_imd.support(energy,constants=constants,final_mass=final_mass,epsilon=epsilon)
    a=jnp.maximum(lower,lo);b=jnp.minimum(upper,hi)
    nonempty=above&(b>a);width=jnp.where(nonempty,b-a,0.)
    x,w=np.polynomial.legendre.leggauss(order);u=jnp.asarray((x+1)/2)
    mapped=u*u*(3-2*u);derivative=6*u*(1-u)
    if li2_profile=='native_qk31':
        # z=(r-y_B)/(1-y_B) and y_native=1-y_B. The numerical helper
        # has a small jump where its adaptive mesh changes. Keep its physical
        # image live so AD includes the boundary contribution in the integral.
        safe_e=jnp.where(energy>0,energy,20.)
        r=constants.muon_mass**2/(2*constants.electron_mass*safe_e)
        cut=(1-r)/(1-NATIVE_LI2_SWITCH)
        cut=jnp.where(nonempty&(cut>a)&(cut<b),cut,a)
        starts=jnp.asarray([a,cut]);ends=jnp.asarray([cut,b])
        widths=jnp.where(nonempty,ends-starts,0.)
        y=jnp.where(nonempty,starts[:,None]+widths[:,None]*mapped[None,:],.1)
        weights=(jnp.asarray(w/2)*derivative)[None,:]*widths[:,None]
        return y.reshape(-1),weights.reshape(-1)
    if li2_profile!='converged':raise ValueError('Explicit converged or native_qk31 Li2 profile required')
    y=jnp.where(nonempty,a+width*mapped,.1)
    return y,jnp.asarray(w/2)*width*derivative


def integral(parameters,energy,lower,upper,*,order=64,li2_order=64,probe=14,
             electrons=1,constants=bardin_imd.Constants(),
             final_mass=bardin_imd.leptonic.MUON_MASS,
             epsilon=bardin_imd.leptonic.NATIVE_Y_EPSILON,li2_profile='converged'):
    """dσ/dy_native integrated over finite ordered limits, in GeV^-2.

    Support and user bounds stay in the differentiation graph. Coincident
    physical/user bounds need a branch-aware derivative interpretation.
    """
    e,lower,upper=map(jnp.asarray,(energy,lower,upper))
    y,w=nodes(e,lower,upper,order=order,constants=constants,final_mass=final_mass,epsilon=epsilon,li2_profile=li2_profile)
    values=jax.vmap(lambda yy:bardin_imd.density(parameters,e,yy,probe=probe,
        electrons=electrons,constants=constants,final_mass=final_mass,
        epsilon=epsilon,li2_order=li2_order,li2_profile=li2_profile))(y)
    value=jnp.sum(w*values)
    valid=jnp.isfinite(lower)&jnp.isfinite(upper)&(lower<=upper)
    # Empty support must not mask invalid physics inputs.
    return jnp.where(valid,value,jnp.nan)


def full_support_total(parameters,energy,**options):
    """Deterministic integral of the complete physical native-y density."""
    return integral(parameters,energy,0.,1.,**options)


def energy_density(parameters,energy,outgoing_muon_energy,**options):
    """dσ/dE_mu in GeV^-3; E_mu includes the muon rest energy."""
    return bardin_imd.density(parameters,energy,1-outgoing_muon_energy/energy,**options)/energy


def energy_bin(parameters,energy,lower,upper,**options):
    """Finite outgoing-muon-energy bin, with exact moving y conversion."""
    valid=jnp.isfinite(lower)&jnp.isfinite(upper)&(lower>=0)&(lower<=upper)
    value=integral(parameters,energy,1-upper/energy,1-lower/energy,**options)
    return jnp.where(valid,value,jnp.nan)


def native_cut_total(parameters,energy,*,constants=bardin_imd.Constants(),
                     final_mass=bardin_imd.leptonic.MUON_MASS,
                     epsilon=bardin_imd.leptonic.NATIVE_Y_EPSILON,**options):
    """Deterministic native-cut projection with explicitly supplied count.

    Reversed bounds above the threshold are invalid. Native owning adaptive
    totals can still return a scalar there; it is retained only by the oracle.
    """
    e=jnp.asarray(energy)
    lower,upper=bardin_imd.leptonic.native_leptonic_y_bounds(
        e,final_mass,electron_mass=constants.electron_mass,epsilon=epsilon)
    threshold=(constants.muon_mass**2-constants.electron_mass**2)/(2*constants.electron_mass)
    result=integral(parameters,e,lower,upper,constants=constants,final_mass=final_mass,
                    epsilon=epsilon,**options)
    return jnp.where(jnp.isfinite(e)&(e>0),jnp.where(e>threshold,result,0.),jnp.nan)
