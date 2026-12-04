"""Installed CCQE owner configurations for the measured LocalFGM tune routes."""
import json
from importlib.resources import files

from .compiled import Numerics, compile_model
from .contracts import Current, Interaction


def nieves_route_manifest(tune, interaction):
    """Return a fresh configuration for the native tune, isotope and probe."""
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed CCQE Interaction required')
    if (interaction.current != Current.CC or interaction.process != 'QEL'
            or interaction.hit_pdg != (2112 if interaction.probe_pdg > 0 else 2212)):
        raise ValueError('Expected a charged-current quasielastic interaction with its physical hit')
    routes = json.loads(files('genie_diff_scanner.assets').joinpath('nieves_ccqe_routes.json').read_bytes())
    try:
        return routes[tune][str(interaction.target.pdg)][str(interaction.probe_pdg)]
    except KeyError as error:
        raise NotImplementedError(
            f'No installed Nieves route for {tune}, target {interaction.target.pdg}, '
            f'probe {interaction.probe_pdg}') from error


def compile_nieves_dispatch(*, tune, interaction, observable='nieves_owning_total',
                            numerics=None, free_parameters=None, direct_transfer=False):
    """Compile the configured owner with the packaged nuclear assets.

    The opt-in direct transfer rule at 1 GeV covers G18 muon neutrinos on
    carbon-12, argon-40 and iron-56, and muon antineutrinos on argon-40 and iron-56.
    AR23 and both G24 LocalFGM tunes cover carbon-12 muon antineutrinos.
    """
    manifest = nieves_route_manifest(tune, interaction)
    assets = files('genie_diff_scanner.assets')
    if direct_transfer:
        qualified_routes = {(1000060120, 14), (1000180400, 14), (1000180400, -14), (1000260560, -14), (1000260560, 14)}
        if tune in ('AR23_20i_00_000', 'G24_20i_00_000', 'G24_20i_06_22c'):
            qualified_routes = {(1000060120, -14)}
        elif tune != 'G18_10a_02_11b':
            qualified_routes = set()
        if observable != 'nieves_owning_total' or (interaction.target.pdg, interaction.probe_pdg) not in qualified_routes:
            raise NotImplementedError('No qualified direct-transfer rule for this route')
        from .nieves_ar40_transfer import SCALE, _compile_g18_neutrino_transfer
        if free_parameters is None:
            free_parameters = (SCALE,)
        if numerics is None:
            numerics = Numerics(relative_tolerance=3e-6)
    owner = compile_model(manifest, interaction=interaction, observable=observable,
                          numerics=numerics, free_parameters=free_parameters, asset_root=assets)
    return _compile_g18_neutrino_transfer(owner, manifest, assets) if direct_transfer else owner
