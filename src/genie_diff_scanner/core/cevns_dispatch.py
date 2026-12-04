"""Resolve the CEvNS component of the validated GVLE native generator lists."""
from .cevns import compile_cevns
from .cevns_extended import TARGET_CATALOGUE, make_cevns_manifest
from .contracts import Interaction

TUNE = 'GVLE18_01a_00_000'
LISTS = ('CEvNS','Default')


def compile_cevns_dispatch(*, tune, generator_list, interaction, observable,
                           numerical_profile='native_default', catalogue_path=TARGET_CATALOGUE,
                           upper_multiplier=10., flux=None, numerics=None, free_parameters=None):
    """Bind the actual Patton route as a CEvNS component, independent of GENIE."""
    if tune!=TUNE or generator_list not in LISTS:
        raise NotImplementedError('CEvNS route requires the verified GVLE CEvNS or Default list')
    if not isinstance(interaction,Interaction):
        raise TypeError('Typed Interaction required')
    if interaction.target.kind!='nucleus' or interaction.target.A<2:
        raise ValueError('The native CEvNS list contributes no channel on a nonnuclear target')
    spec=make_cevns_manifest(interaction.target.pdg,catalogue_path=catalogue_path,
                             numerical_profile=numerical_profile,upper_multiplier=upper_multiplier,
                             flux=flux)
    spec['reference_profile']=f'{tune}/{generator_list}/CEvNS/{numerical_profile}'
    return compile_cevns(spec,interaction=interaction,observable=observable,
                         numerics=numerics,free_parameters=free_parameters)
