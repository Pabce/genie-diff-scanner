"""Fresh DMElectronXSec total-provider contract over native YLim.

The native provider copies its Interaction and loses the incoming free-electron
bit. Its integral therefore retains target Z even when that input bit is set.
The density and ordinary finite-bin functions keep their separate bit behavior.
"""
import jax.numpy as jnp
from . import dark_electron as density
from ..core.contracts import Prediction,Status


def prediction(parameters,energy,*,target,probe_pdg,velocity_mode,dark_mass,
               mediator_mass,electron_mass,epsilon,assume_free_electron=False,order=32):
    if type(assume_free_electron) is not bool:
        raise TypeError('Incoming free-electron bit is a discrete selector')
    valid=jnp.isfinite(epsilon)&(epsilon>0)&(epsilon<.5)
    safe=jnp.where(valid,epsilon,1e-9)
    lower,upper=density.native_y_bounds(energy,dark_mass=dark_mass,
                                       electron_mass=electron_mass,epsilon=safe)
    result=density.y_integral(parameters,energy,lower,upper,order=order,target=target,
        probe_pdg=probe_pdg,velocity_mode=velocity_mode,dark_mass=dark_mass,
        mediator_mass=mediator_mass,electron_mass=electron_mass,
        assume_free_electron=False)
    return Prediction(jnp.where(valid,result.values,jnp.nan),
        jnp.where(valid,result.value_status,Status.INVALID_INPUT),
        jnp.where(valid,result.gradient_status,Status.INVALID_INPUT),result.errors)
