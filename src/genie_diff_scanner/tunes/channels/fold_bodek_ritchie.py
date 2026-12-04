"""The nuclear state of a generator's event chain on GENIE's Bodek-Ritchie Fermi gas.

genie::FGMBodekRitchie has no radial dependence: a nucleon momentum is drawn
from one histogram per struck species, a Fermi sphere up to the tabulated
Fermi momentum with weight 1 - 6 (kF a / pi)^2 and a tail (kF / p)^4 up to
RFG-MomentumCutOff, filled at the momenta i * MomentumMax / (bins - 1) on a
1 MeV grid and sampled uniformly inside a bin. FermiMover then gives the
nucleon the energy that leaves the remnant nucleus on its mass shell,
E_N = M_A - sqrt(p^2 + M_rem^2); the model's removal energy is not used for
resonance production or deep inelastic scattering. This is the same kind of
state as the plain local Fermi gas after its radial average, so it is the same
``models.inelastic_fold.Species``.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from ...models import inelastic_fold, nuclear_general, nuclear_map
from ..api import Unsupported
from . import qe
from .qe_ahrens_fermi_gas import fermi_momentum

BODEK_RITCHIE = "genie::FGMBodekRitchie"


def histogram(tune, target, neutron):
    """(probability of each 1 MeV momentum bin from 0, Fermi momentum, cutoff) of one species of the nucleus."""
    a, z = qe._ion(target)
    model = tune.nuclear_model(target)
    name = "/".join(model)
    if model[0] != BODEK_RITCHIE:
        raise Unsupported(f"The tune's nuclear model for {target} is {name}, not {BODEK_RITCHIE}")
    registry = tune.algorithm(*model)
    if registry["RFG-UseParametrization"]:
        raise Unsupported(f"{name} with RFG-UseParametrization is not built")
    child = nuclear_map.resolve_child(
        nuclear_map.Selection(nuclear_map.Algorithm(*model), "NuclearModel"), registry,
        nuclear_general.Target(a, z, neutron), global_fermi_table=registry["FermiMomentumTable"])
    _, fermi, _ = fermi_momentum(tune, child.fermi_table, a, z, neutron)
    built = nuclear_general.br_histogram(child.parameters.momentum, fermi, child.spec)
    if not bool(built.valid):
        raise Unsupported(f"{name} has no valid momentum histogram for {target} (kF = {fermi})")
    return np.asarray(built.masses), float(fermi), float(child.parameters.momentum.cutoff)


def species(tune, generator, target, mover_name, mover):
    """{False: protons, True: neutrons} as inelastic_fold.Species, and notes."""
    a, z = qe._ion(target)
    name = "/".join(tune.nuclear_model(target))
    if mover["KeepHitNuclOnMassShell"] or mover["MomentumDependentErmv"]:
        raise Unsupported(f"{mover_name}: only the default binding E_N = M_A - sqrt(p^2 + M_rem^2) is built for {name}")
    bins = inelastic_fold.NBINS
    target_mass = qe._ion_mass(target)
    built, cutoff = {}, 0.0
    for neutron, count, remnant in ((False, z, target - 10010), (True, a - z, target - 10)):
        if not count:
            continue
        masses, _, cutoff = histogram(tune, target, neutron)
        if cutoff >= inelastic_fold.PMAX or masses[bins - 1:].any():
            raise Unsupported(f"{name} has momenta up to {cutoff} GeV; the fold's histogram ends at {inelastic_fold.PMAX} GeV")
        built[neutron] = inelastic_fold.Species(
            jnp.asarray(float(count)), jnp.asarray(target_mass, jnp.float64), jnp.asarray(qe._ion_mass(remnant), jnp.float64),
            jnp.asarray(masses[1:bins - 1]), jnp.asarray(0.0), jnp.asarray(cutoff + 0.002))
    notes = (
        f"Spectrum: the free-nucleon density folded over the nuclear state of GENIE's event chain ({mover_name}, {name}): "
        f"nucleon momentum from the Bodek-Ritchie histogram (Fermi sphere and tail up to {cutoff:g} GeV), energy "
        "M_A - sqrt(p^2 + M_rem^2), and the event's W and Q2 limits applied in the nucleon's rest frame. It is the raw "
        "average over nuclear states, not renormalised: its integral over the lepton plane is not the spline total "
        "(which is Z sigma_p + N sigma_n for nucleons at rest).",
    )
    return built, notes
