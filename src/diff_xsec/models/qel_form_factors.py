"""Native LS CC/NC and MK CC/EM form-factor providers, in spacelike Q².

Source: GENIE b230cbdd LwlynSmithFF{,CC,NC}, MKFF{CC,EM}; authors Costas
Andreopoulos and Igor Kakorin. These are dimensionless provider outputs, not a
cross-section model. NC's native proton terms and MK's mean-mass tau are retained.
"""
import jax.numpy as jnp
from .elastic_form_factors import (elastic_form_factors, elastic_parameter_keys,
    axial_form_factor, axial_parameter_keys, NATIVE_PROTON_MASS, NATIVE_NEUTRON_MASS)
from . import transverse_enhancement as te

PROVIDERS=('LwlynSmithCC','LwlynSmithNC','MKCC','MKEM')


def parameter_keys(provider):
    if provider not in PROVIDERS:raise ValueError('Unsupported QEL FF provider')
    keys=elastic_parameter_keys('Galster' if provider.startswith('MK') else 'BBA07')
    if provider!='MKEM':keys+=axial_parameter_keys('Dipole')
    if provider=='LwlynSmithNC':keys+=('WeinbergAngle',)
    return keys


def form_factors(provider, parameters, q2, hit_mass, *,
                 proton_mass=NATIVE_PROTON_MASS, neutron_mass=NATIVE_NEUTRON_MASS,
                 pion_mass=.13957018, enhancement_parameters=None,
                 enhancement_selection=None):
    """Return [F1V,xiF2V,FA,Fp] for four explicitly named native configurations.

    LS CC is `LwlynSmithFFCC/Dipole`, LS NC is `LwlynSmithFFNC/Default`, both
    with BBA07/Default and DipoleAxial/Default. MK defaults use Galster/MK and
    (CC only) DipoleAxial/MK. Pass resolved provider values, including their
    different Ma/FA0 defaults. A provided TE map wraps LS/MKCC's Sachs factors;
    MKEM has no such native hook. TE derivative status is returned by te.apply.
    """
    keys=parameter_keys(provider);p=parameters
    if set(p)!=set(keys):raise ValueError('QEL provider parameters do not match exact active XML keys')
    if (enhancement_parameters is None)!=(enhancement_selection is None):
        raise ValueError('TE values and static selection must be supplied together')
    if provider=='MKEM' and enhancement_parameters is not None:
        raise ValueError('Native MKFFEM has no transverse-enhancement hook')
    q2=jnp.asarray(q2);mk=provider.startswith('MK');mass=(proton_mass+neutron_mass)/2 if mk else hit_mass
    ff=elastic_form_factors('Galster' if mk else 'BBA07',p,q2,hit_mass,
                           isoscalar=mk,proton_mass=proton_mass,neutron_mass=neutron_mass)
    if enhancement_parameters is not None:ff=te.apply(enhancement_parameters,enhancement_selection,ff,q2).values
    gep,gmp,gen,gmn=(ff[...,i] for i in range(4));tau=q2/(4*mass**2)
    ge,gm=(gep+gen,gmp+gmn) if provider=='MKEM' else (gep-gen,gmp-gmn)
    f1=(ge+tau*gm)/(1+tau);f2=(gm-ge)/(1+tau)
    fa=jnp.zeros_like(q2) if provider=='MKEM' else axial_form_factor('Dipole',p,q2)
    if provider=='LwlynSmithNC':
        sw2=jnp.sin(p['WeinbergAngle'])**2
        f1=.5*f1-2*sw2*(gep+tau*gmp)
        f2=.5*f2-2*sw2*(p['AnomMagnMoment-P']-1)*(gmp-gep)/p['AnomMagnMoment-P']
        fa=.5*fa
    fp=jnp.zeros_like(q2) if provider=='MKEM' else 2*hit_mass**2*fa/(pion_mass**2+q2)
    values=jnp.stack((f1,f2,fa,fp),axis=-1)
    valid=jnp.isfinite(q2)&(q2>=0)
    for value in (*p.values(),hit_mass,proton_mass,neutron_mass,pion_mass):valid &= jnp.isfinite(value)
    valid &= (hit_mass>0)&(proton_mass>0)&(neutron_mass>0)&(pion_mass>0)
    if mk:valid &= p['EL-Mv']>0
    if provider!='MKEM':valid &= p['QEL-Ma']>0
    return jnp.where(valid[...,None],values,jnp.nan)
