"""Native LS CC/NC and MK CC/EM form-factor providers, in spacelike Q².

Source: GENIE b230cbdd LwlynSmithFF{,CC,NC}, MKFF{CC,EM}; authors Costas
Andreopoulos and Igor Kakorin. These are dimensionless provider outputs, not a
cross-section model. NC's native proton terms and MK's mean-mass tau are retained.
"""
import jax.numpy as jnp
from dataclasses import dataclass
from types import MappingProxyType
from typing import NamedTuple
from .elastic_form_factors import (elastic_form_factors, elastic_parameter_keys,
    axial_form_factor, axial_parameter_keys, NATIVE_PROTON_MASS, NATIVE_NEUTRON_MASS)
from . import transverse_enhancement as te

PROVIDERS=('LwlynSmithCC','LwlynSmithNC','MKCC','MKEM')


class Evaluation(NamedTuple):
    values: object
    nonsmooth: object


@dataclass(frozen=True)
class Provider:
    """Resolved static selectors for separate native provider consumers."""

    current_model: str
    elastic_model: str
    axial_model: str | None
    elastic_kmax: int = 4
    axial_kmax: int = 4
    elastic_q4_limit: bool = True
    axial_q4_limit: bool = True
    galster_isoscalar: bool = False

    def __post_init__(self):
        if any(type(order) is not int or order < 1 for order in (self.elastic_kmax, self.axial_kmax)):
            raise ValueError('Explicit positive integer FF expansion orders required')
        flags = self.elastic_q4_limit, self.axial_q4_limit, self.galster_isoscalar
        if any(type(value) is not bool for value in flags):
            raise TypeError('Form-factor selectors must be explicit booleans')

    def parameter_keys(self):
        if self.current_model not in PROVIDERS:
            raise ValueError('Unknown quasielastic form-factor provider')
        groups = {'elastic': elastic_parameter_keys(self.elastic_model, self.elastic_kmax)}
        if self.current_model == 'MKEM':
            if self.axial_model is not None:
                raise ValueError('MKFFEM has no axial provider')
        else:
            groups['axial'] = axial_parameter_keys(self.axial_model, self.axial_kmax)
        if self.current_model == 'LwlynSmithNC':
            groups['current'] = ('WeinbergAngle', 'AnomMagnMoment-P')
        return groups


def evaluate(provider, parameters, q2, hit_mass, *, lab_energy, target_a,
             pdg_proton_mass=NATIVE_PROTON_MASS, pdg_neutron_mass=NATIVE_NEUTRON_MASS,
             pion_mass=.13957018, enhancement_parameters=None, enhancement_selection=None,
             include_status=False):
    """Evaluate a resolved provider with distinct elastic, axial and parent keys.

    In particular, the LSNC parent moment and a moment in the Sachs child may
    differ. So may the axial and elastic expansion coordinates. The two Galster
    branches use the actual PDG masses; BBA07 uses its constants.h masses.
    """
    groups = provider.parameter_keys()
    if set(parameters) != set(groups) or any(set(parameters[k]) != set(keys) for k, keys in groups.items()):
        raise ValueError('Supply the exact resolved parameter leaves for each consumer')
    if (enhancement_parameters is None) != (enhancement_selection is None):
        raise ValueError('TE values and selection must be supplied together')
    model = provider.current_model
    if model == 'MKEM' and enhancement_selection is not None:
        raise ValueError('Native MKFFEM has no transverse-enhancement hook')
    if type(target_a) is not int or target_a < 0:
        raise ValueError('Explicit nonnegative discrete native target mass number required')

    q2 = jnp.asarray(q2)
    elastic = {'kmax': provider.elastic_kmax, 'q4_limit': provider.elastic_q4_limit}
    if provider.elastic_model == 'Galster':
        elastic.update(isoscalar=provider.galster_isoscalar, proton_mass=pdg_proton_mass,
                       neutron_mass=pdg_neutron_mass)
    ff = elastic_form_factors(provider.elastic_model, parameters['elastic'], q2, hit_mass, **elastic)
    nonsmooth = jnp.zeros_like(q2, dtype=bool)
    if provider.elastic_model == 'BBA03':
        nonsmooth |= q2 == parameters['elastic']['BBA03-Q2Max']
    if enhancement_selection is not None:
        effect = te.apply(enhancement_parameters, enhancement_selection, ff, q2)
        ff = effect.values
        nonsmooth |= effect.nonsmooth
    gep, gmp, gen, gmn = (ff[..., i] for i in range(4))
    mass = (pdg_proton_mass + pdg_neutron_mass)/2 if model.startswith('MK') else hit_mass
    tau = q2/(4*mass**2)
    ge, gm = (gep+gen, gmp+gmn) if model == 'MKEM' else (gep-gen, gmp-gmn)
    f1, f2 = (ge+tau*gm)/(1+tau), (gm-ge)/(1+tau)
    if model == 'MKEM':
        fa = fp = jnp.zeros_like(q2)
    else:
        fa = axial_form_factor(provider.axial_model, parameters['axial'], q2, energy=lab_energy,
                               target_a=target_a, kmax=provider.axial_kmax, q4_limit=provider.axial_q4_limit)
        if model == 'LwlynSmithNC':
            weak = parameters['current']
            sw2 = jnp.sin(weak['WeinbergAngle'])**2
            mu_p = jnp.asarray(weak['AnomMagnMoment-P'])
            f1 = .5*f1 - 2*sw2*(gep+tau*gmp)
            f2 = .5*f2 - 2*sw2*(mu_p-1)*(gmp-gep)/mu_p
            fa = .5*fa
        fp = 2*hit_mass**2*fa/(pion_mass**2+q2)
    values = jnp.stack((f1, f2, fa, fp), axis=-1)
    valid = jnp.all(jnp.isfinite(values), axis=-1) & jnp.isfinite(pion_mass) & (pion_mass > 0)
    for name_values in parameters.values():
        for value in name_values.values():
            valid &= jnp.isfinite(value)
    values = jnp.where(valid[..., None], values, jnp.nan)
    return Evaluation(values, nonsmooth) if include_status else values


@dataclass(frozen=True, eq=False)
class NuclearCCProvider:
    """Static native FF routing for the nuclear LS callback protocol.

    The caller retains parent rate leaves plus grouped ``form_factors`` and,
    when selected, ``transverse_enhancement`` continuous leaves in its tree.
    """
    provider: Provider
    enhancement_selection: object
    constants: dict

    def __post_init__(self):
        if self.provider.current_model not in ('LwlynSmithCC', 'MKCC'):
            raise ValueError('Native charged-current form-factor provider required')
        self.provider.parameter_keys()
        object.__setattr__(self, 'constants', MappingProxyType(dict(self.constants)))

    def __call__(self, parameters, q2, *, lab_energy, hit_mass, target_a):
        return evaluate(self.provider, parameters['form_factors'], q2, hit_mass, lab_energy=lab_energy,
                        target_a=target_a, enhancement_selection=self.enhancement_selection,
                        enhancement_parameters=parameters.get('transverse_enhancement'),
                        include_status=True, **self.constants)

    def transfer_boundaries(self, parameters):
        if self.provider.elastic_model == 'BBA03':
            return (parameters['form_factors']['elastic']['BBA03-Q2Max'],)
        return ()


def nuclear_cc_provider(provider, *, enhancement_selection=None, **constants):
    return NuclearCCProvider(provider, enhancement_selection, constants)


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
