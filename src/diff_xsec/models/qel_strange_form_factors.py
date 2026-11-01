"""LwlynSmithFFDeltaS provider with explicit elastic/axial/SU3 consumers.

The provider's own Weinberg angle and magnetic-moment reads do not enter this
branch. Moments in the selected elastic child remain live separate inputs.
"""
import jax.numpy as jnp
from .elastic_form_factors import elastic_form_factors,elastic_parameter_keys,axial_form_factor,axial_parameter_keys,NATIVE_PROTON_MASS,NATIVE_NEUTRON_MASS
from . import transverse_enhancement as te

CHANNELS=(3112,3122,3212)


def form_factors(parameters,q2,hit_mass,*,hyperon_pdg,elastic_model='BBA07',axial_model='Dipole',
                 proton_mass=NATIVE_PROTON_MASS,neutron_mass=NATIVE_NEUTRON_MASS,pion_mass=.13957018,
                 enhancement_parameters=None,enhancement_selection=None,
                 energy=None,target_a=None,elastic_isoscalar=False,
                 elastic_kmax=4,axial_kmax=4,elastic_q4_limit=True,axial_q4_limit=True):
    """Return native [F1V,xiF2V,FA,Fp] for Sigma−,Lambda0,Sigma0."""
    if axial_model=='MArun' and (energy is None or target_a is None):raise ValueError('MArun requires explicit hit-rest energy and target A')
    if energy is None:energy=1.
    if target_a is None:target_a=1
    if type(target_a) is not int or target_a<0:raise ValueError('Target A is a nonnegative discrete integer')
    if hyperon_pdg not in CHANNELS:raise NotImplementedError('Explicit supported hyperon required')
    if set(parameters)!={'elastic','axial','strange'}:raise ValueError('Separate elastic/axial/strange consumers required')
    if set(parameters['elastic'])!=set(elastic_parameter_keys(elastic_model,elastic_kmax)) or set(parameters['axial'])!=set(axial_parameter_keys(axial_model,axial_kmax)) or set(parameters['strange'])!={'SU3-D','SU3-F'}:raise ValueError('Exact active provider XML controls required')
    if (enhancement_parameters is None)!=(enhancement_selection is None):raise ValueError('TE values and selection must be supplied together')
    q=jnp.asarray(q2);m=jnp.asarray(hit_mass);p=parameters
    ff=elastic_form_factors(elastic_model,p['elastic'],q,m,proton_mass=proton_mass,neutron_mass=neutron_mass,isoscalar=elastic_isoscalar,kmax=elastic_kmax,q4_limit=elastic_q4_limit)
    if enhancement_parameters is not None:ff=te.apply(enhancement_parameters,enhancement_selection,ff,q).values
    gep,gmp,gen,gmn=(ff[...,i] for i in range(4));tau=q/(4*m*m)
    f1p=(gep+tau*gmp)/(1+tau);f1n=(gen+tau*gmn)/(1+tau)
    f2p=(gmp-gep)/(1+tau);f2n=(gmn-gen)/(1+tau)
    d=jnp.asarray(p['strange']['SU3-D']);f=jnp.asarray(p['strange']['SU3-F']);ratio=f/(d+f)
    if hyperon_pdg==3112:f1=-(f1p+2*f1n);f2=-(f2p+2*f2n);axial=1-2*ratio
    elif hyperon_pdg==3122:f1=-jnp.sqrt(3.)/jnp.sqrt(2.)*f1p;f2=-jnp.sqrt(3.)/jnp.sqrt(2.)*f2p;axial=-1/jnp.sqrt(6.)*(1+2*ratio)
    else:f1=-jnp.sqrt(2.)/2*(f1p+2*f1n);f2=-jnp.sqrt(2.)/2*(f2p+2*f2n);axial=jnp.sqrt(2.)/2*(1-2*ratio)
    fa=axial*axial_form_factor(axial_model,p['axial'],q,energy=energy,target_a=target_a,kmax=axial_kmax,q4_limit=axial_q4_limit);fp=2*m*m*fa/(pion_mass*pion_mass+q)
    value=jnp.stack((f1,f2,fa,fp),axis=-1)
    valid=jnp.isfinite(q)&(q>=0)&jnp.isfinite(m)&(m>0)&jnp.isfinite(pion_mass)&(pion_mass>0)&jnp.isfinite(d+f)&((d+f)!=0)&jnp.all(jnp.isfinite(value),axis=-1)
    for group in p.values():
        for x in group.values():valid &= jnp.isfinite(x)
    return jnp.where(valid[...,None],value,jnp.nan)
