"""The nuclear state of a generator's event chain, for folded lepton spectra.

Resonance production and deep inelastic scattering place the vertex
(genie::VertexGenerator) and move the struck nucleon (genie::FermiMover with
the tune's nuclear model) before sampling W and Q2. This module reads that
chain from the tune and returns the struck species for
``models.inelastic_fold``. The Bodek-Ritchie gas is in fold_bodek_ritchie; two
chains are built here, both with the density vertex method and the local Fermi gas:

- the uncorrelated gas with the default binding E_N = M_A - sqrt(p^2 + M_rem^2)
  (``Species``: the momentum histogram averaged over the vertex radius);
- the correlated gas of G24_20i and AR23_20i
  (LocalFGM/SpectralFunctionLikeWithCorrelation). There the removal energy
  depends on the momentum and on the radius, E_removal = T_Fermi(r) +
  RFG-NucRemovalE - T(p), a nucleon with a negative one is thrown again
  (LFG-ForcePositiveErmv), which cuts the SRC tail a little above the local
  Fermi momentum, and FermiMover takes E_N = M - E_removal - p^2 / (2 (M_A - M)).
  The state is then a sum over vertex radii (``Shells``).

The scanner's nuclear fold does not follow the correlated chain: it keeps the
whole tail, without the rejection, and binds the nucleon with its own rule.
``scanner`` selects that variant, for comparisons with the scanner only.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ...models import inelastic_fold, nuclear_general, nuclear_map
from ..api import Unsupported
from ..resolve import split_algorithm
from . import qe

LOCAL_FGM = "genie::LocalFGM"
# Read with GetParamDef when the XML omits them (LocalFGM.cxx, FermiMover.cxx).
DEFAULTS = {"LFG-MomentumMax": 1.0, "SRC-Fraction": 0.0, "KeepHitNuclOnMassShell": False,
            "MomentumDependentErmv": None, "LFG-UseMBDistForNegativeErmv": False}
SCANNER_BINDINGS = ("shell", "removal")


def _module(tune, generator, name):
    """Configuration of the event-generation module `name` in the generator's chain."""
    chain = tune.algorithm("genie::EventGenerator", generator)
    found = [value for key, value in chain.items() if key.startswith("Module-") and split_algorithm(value)[0] == name]
    if len(found) != 1:
        raise Unsupported(f"{generator} has {len(found)} {name} modules in its event chain")
    return found[0], tune.algorithm(found[0])


def radial_rule(target, rmax, order):
    """Vertex radii (fm) and their probabilities under r^2 rho(r) up to rmax.

    Two Gauss-Legendre panels in the cumulated probability u, [0, 1/2] as
    u = s^3 / 2 and [1/2, 1] as u = 1 - v^3 / 2: near the centre the radius goes
    as u^(1/3) and in the far tail the local Fermi momentum as (1 - u)^(1/3),
    so a spectrum that is smooth in either is smooth in s and in v.
    """
    kind, (size, shape) = nuclear_general.density_parameters(target)
    mass = ((lambda r: inelastic_fold._woods_saxon_mass(r, size, shape)) if kind == "woods_saxon" else
            (lambda r: inelastic_fold._mho_mass(r, size, shape)))
    x, w = np.polynomial.legendre.leggauss(order)
    x, w = (x + 1) / 2, w / 2
    u = np.concatenate([x**3 / 2, 1 - x[::-1] ** 3 / 2])
    probability = np.concatenate([1.5 * x * x * w, 1.5 * x[::-1] ** 2 * w[::-1]])
    wanted = jnp.asarray(u) * mass(jnp.asarray(float(rmax)))
    low, high = jnp.zeros(u.shape), jnp.full(u.shape, float(rmax))
    for _ in range(60):
        middle = (low + high) / 2
        below = mass(middle) < wanted
        low, high = jnp.where(below, middle, low), jnp.where(below, high, middle)
    return (low + high) / 2, jnp.asarray(probability)


def _shells(a, z, neutron, target_mass, remnant_mass, nucleon_mass, child, r0, order, *, reject, dependent, by_removal,
            offset):
    """inelastic_fold.Shells of one nucleon kind for a LocalFGM child of models.nuclear_map."""
    target = nuclear_general.Target(a, z, neutron)
    radius, probability = radial_rule(target, 3 * r0 * a ** (1 / 3), order)
    momentum, spec = child.parameters.momentum, child.spec
    edges = jnp.arange(spec.nbins) / spec.nbins

    step = momentum.pmax / (spec.nbins - 1)           # GENIE fills the histogram at the momenta i * step

    def at(r):
        kf = nuclear_general.local_fermi_momentum(r, target, hbarc=inelastic_fold.HBARC)
        # ForcePositiveErmv: momenta above the cap have a negative removal energy and are thrown again
        # (a constant removal energy that is not negative rejects nothing).
        cap = (nuclear_general.positive_removal_cap(kf, nucleon_mass, offset) if reject and dependent else
               jnp.asarray(float(momentum.pmax)))

        def accepted(fermi):
            histogram = nuclear_general.local_histogram(momentum, jnp.maximum(fermi, 1e-9), spec)
            filled = histogram.valid & (histogram.normalization > 0) & (fermi > 0)
            masses = jnp.where(filled, histogram.masses, 0.0)
            kept = jnp.sum(masses * jnp.clip((cap - edges) * spec.nbins, 0.0, 1.0))
            filled = filled & (kept > 0)
            return jnp.where(filled, masses / jnp.where(filled, kept, 1.0), 0.0), jnp.where(filled, 0.0, 1.0)

        # The histogram gains a bin each time the local Fermi momentum passes a fill momentum, so it is a
        # staircase in the radius, about 250 steps across a nucleus, which a few radial nodes would sample
        # at arbitrary places of a step. Each node takes the average over one step around its Fermi
        # momentum instead: the two histograms on either side of the fill momentum inside that window,
        # mixed by their shares of it. That is smooth in the radius and has the same integral.
        share = (kf + step / 2) / step - jnp.floor((kf + step / 2) / step)
        below, empty_below = accepted(kf - step / 2)
        above, empty_above = accepted(kf + step / 2)
        weights = (1 - share) * below + share * above
        atom = (1 - share) * empty_below + share * empty_above
        last = jnp.max(jnp.where(weights > 0, edges, 0.0)) + 1 / spec.nbins
        filled = atom < 1
        return inelastic_fold.LocalSpecies(
            count=jnp.asarray(float(target.count)), target_mass=jnp.asarray(target_mass, jnp.float64),
            remnant_mass=jnp.asarray(remnant_mass, jnp.float64), nucleon_mass=jnp.asarray(nucleon_mass, jnp.float64),
            weights=weights, cap=jnp.where(filled, cap, 0.0), atom=atom, top=jnp.where(filled, jnp.minimum(cap, last), 0.002),
            offset=jnp.asarray(offset, jnp.float64), fermi_energy=jnp.sqrt(nucleon_mass**2 + kf * kf),
            dependent=jnp.asarray(1.0 if dependent else 0.0), by_removal=jnp.asarray(1.0 if by_removal else 0.0))

    return inelastic_fold.Shells(probability, jax.vmap(at)(radius))


def species(tune, generator, target, *, order=8, scanner=None):
    """{False: protons, True: neutrons} of the nucleus as the generator's chain moves them.

    Returns (species, notes). Masses are GENIE's ion masses; the density, the
    local Fermi momentum and the momentum histogram are GENIE's. ``order`` is
    the number of radial nodes per panel of a correlated gas (two panels).
    ``scanner``: None for GENIE's chain; for a correlated gas "shell" or
    "removal" give the scanner's fold instead, the whole tail with the remnant
    on its mass shell or with the constant removal energy of CommonParam.
    """
    a, z = qe._ion(target)
    if a < 4:
        raise Unsupported(f"Folded spectra are built for nuclei from A = 4, not {target}")
    model = "/".join(tune.nuclear_model(target))
    if split_algorithm(model)[0] == "genie::FGMBodekRitchie":
        from . import fold_bodek_ritchie          # no radial dependence: the same kind of state, another histogram
        mover_name, mover = _module(tune, generator, "genie::FermiMover")
        return fold_bodek_ritchie.species(tune, generator, target, mover_name, {**DEFAULTS, **mover})
    if split_algorithm(model)[0] != LOCAL_FGM:
        raise Unsupported(f"Folded spectra need a Fermi gas; the tune's nuclear model for {target} is {model}")
    registry = tune.algorithm(model)
    gas = {**DEFAULTS, **registry}
    if gas["LFG-MomentumMax"] != inelastic_fold.PMAX:
        raise Unsupported(f"{model} has LFG-MomentumMax = {gas['LFG-MomentumMax']}; the histogram is built for {inelastic_fold.PMAX} GeV")
    mover_name, mover = _module(tune, generator, "genie::FermiMover")
    mover = {**DEFAULTS, **mover}
    if mover["KeepHitNuclOnMassShell"]:
        raise Unsupported(f"{mover_name} keeps the struck nucleon on its mass shell; that binding is not built")
    # FermiMover's MomentumDependentErmv defaults to the nuclear model's LFG-MomentumDependentErmv, which
    # GENIE finds by searching the sub-algorithms of the mover.
    dependent = bool(gas["LFG-MomentumDependentErmv"])
    by_removal = dependent if mover["MomentumDependentErmv"] is None else bool(mover["MomentumDependentErmv"])
    reject = bool(gas["LFG-ForcePositiveErmv"])
    vertex_name, vertex = _module(tune, generator, "genie::VertexGenerator")
    if vertex["VtxGenerationMethod"] != 1:
        raise Unsupported(f"{vertex_name} has VtxGenerationMethod = {vertex['VtxGenerationMethod']}; only the density method is built")
    r0 = float(vertex["NUCL-R0"])
    target_mass = qe._ion_mass(target)
    kinds = [(neutron, count, remnant) for neutron, count, remnant in ((False, z, target - 10010), (True, a - z, target - 10))
             if count]
    plain = gas["SRC-Fraction"] == 0.0 and not dependent and not by_removal and not reject
    if plain:
        built = {neutron: inelastic_fold.local_fgm_species(a, z, neutron, target_mass, qe._ion_mass(remnant), r0=r0)
                 for neutron, _, remnant in kinds}
        notes = (
            f"Spectrum: the free-nucleon density folded over the nuclear state of GENIE's event chain ({vertex_name}, "
            f"{mover_name}, {model}): vertex radius from the density up to 3 x {r0:g} A^(1/3) fm, nucleon momentum from "
            "the local Fermi gas histogram, energy M_A - sqrt(p^2 + M_rem^2), and the event's W and Q2 limits applied in "
            "the nucleon's rest frame. It is the raw average over nuclear states, not renormalised: its integral over "
            "the lepton plane is not the spline total (which is Z sigma_p + N sigma_n for nucleons at rest).",
        )
        return built, notes

    if gas["LFG-UseMBDistForNegativeErmv"] and not reject:
        raise Unsupported(f"{model} draws negative removal energies again from a Maxwell-Boltzmann law; that state is not built")
    if scanner is not None and scanner not in SCANNER_BINDINGS:
        raise ValueError(f"scanner must be one of {SCANNER_BINDINGS}")
    built = {}
    for neutron, _, remnant in kinds:
        child = nuclear_map.resolve_child(
            nuclear_map.Selection(nuclear_map.Algorithm(*tune.nuclear_model(target)), "NuclearModel"), registry,
            nuclear_general.Target(a, z, neutron), global_fermi_table=registry.get("FermiMomentumTable", "Default"))
        nucleon_mass = qe.NUCLEON_MASS[2112 if neutron else 2212]
        if scanner is None:
            choices = dict(reject=reject, dependent=dependent, by_removal=by_removal, offset=float(child.parameters.removal))
        else:
            common = tune.common("FermiGas").get(f"RFG-NucRemovalE@Pdg={target}")
            if scanner == "removal" and common is None:
                raise Unsupported(f"CommonParam has no RFG-NucRemovalE for {target}")
            choices = dict(reject=False, dependent=False, by_removal=scanner == "removal",
                           offset=float(common) if scanner == "removal" else 0.0)
        built[neutron] = _shells(a, z, neutron, target_mass, qe._ion_mass(remnant), nucleon_mass, child, r0, order, **choices)
    offset = float(child.parameters.removal)
    if scanner is None:
        notes = (
            f"Spectrum: the free-nucleon density folded over the nuclear state of GENIE's event chain ({vertex_name}, "
            f"{mover_name}, {model}): {2 * order} vertex radii under the density up to 3 x {r0:g} A^(1/3) fm; at each the "
            f"local Fermi gas histogram with its SRC tail (SRC-Fraction = {gas['SRC-Fraction']:g}), "
            + (f"a removal energy T_Fermi(r) + {offset:g} GeV - T(p), " if dependent else f"the removal energy {offset:g} GeV, ")
            + ("momenta of negative removal energy thrown again (the tail ends where T(p) = T_Fermi + "
               f"{offset:g} GeV), " if reject else "")
            + ("and E_N = M - E_removal - p^2 / (2 (M_A - M)). " if by_removal else "and E_N = M_A - sqrt(p^2 + M_rem^2). ")
            + "The event's W and Q2 limits are applied in the nucleon's rest frame. It is the raw average over nuclear "
            "states, not renormalised to the spline total.",
            "Spectrum: SRC-Fraction, LFG-MomentumCutOff, the removal-energy offset and NUCL-R0 are constants of the "
            "nuclear state here, not parameters of the channel.",
            "Spectrum: the scanner's nuclear fold is not this chain. It keeps the whole SRC tail up to "
            "LFG-MomentumCutOff, without the rejection, and binds the nucleon by its own rule; the build_scanner_fold "
            "of the channel module gives that variant for comparisons with the scanner.",
        )
    else:
        notes = (
            "Spectrum in the scanner's convention, for validation only: the whole SRC tail of the local Fermi gas "
            "without the rejection of negative removal energies, and "
            + ("E_N = M - E - p^2 / (2 (M_A - M)) with the constant RFG-NucRemovalE of CommonParam."
               if scanner == "removal" else "the remnant nucleus on its mass shell."),)
    return built, notes
