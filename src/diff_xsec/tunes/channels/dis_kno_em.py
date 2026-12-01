"""DIS-EM: deep inelastic electron scattering with genie::KNOTunedQPMDISPXSec (GEM21_11a).

The model is the one of DIS-CC and DIS-NC with the photon as the exchanged
boson: QPMDISPXSec with Bodek-Yang structure functions on GRV98 LO, reduced
below Wcut by the AGKY low-W multiplicity factors. For electrons GENIE
multiplies the bare density by DIS-EM-XSecScale and the reduction factor below
Wcut by NRB-EM-XSecScale, and Q2 starts at the tune's EM-Q2-min. The total is
a sum over struck nucleons of the integral for a nucleon at rest; a nucleus is
Z*sigma_p + N*sigma_n.

The density is the existing electron kernel ``models.dis_em.raw`` (summed over
struck quarks). With the photon pole most of the cross section sits at
Q2 < 1 GeV^2, where the PDFs are frozen and the integrand follows the kinks of
the PDF grid in x: the fixed panels of tunes.channels.dis are 2% off at
0.3 GeV there. So the W integral runs on the panels of
``observables.inelastic_w.boundaries``, which end where the Bodek-Yang scaling
variable crosses a PDF knot. This module resolves the tune's XML key by key
onto the kernel's inputs, integrates in (log Q2, W) and sums.

The lepton spectrum (docs/SPECTRA.md) is the density of the event chain,
``models.inelastic_bound.dis_raw``, folded over the nuclear state by
``models.inelastic_fold``. In an event GENIE evaluates the model on the nucleus:
the structure functions carry its nuclear modification (the same iron-to-
deuterium ratio for every A > 2) and the low-W factor comes from GENIE's cached
300-knot spline in W, which rings by several per cent near the step at Wcut.
Both are in the spectrum and neither is in the total, as in GENIE.
"""
from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp

from ..api import Channel, Unsupported
from ..resolve import split_algorithm
from ...assets.grv98 import load as load_pdf
from ...models import dis_em, dis_join, inelastic_bound, inelastic_fold, inelastic_parameters
from ...models.inelastic_common import mass, supported
from ...models.tensor_em import GEV2_TO_NB
from ...numerics.moving_boundary import gauss_legendre
from ...observables import inelastic_c12, inelastic_w
from . import dis, fold_local_fgm

ELECTRON = 11
PDF_FILE = "GRV98lo_patched.LHgrid"
FLOOR = "EM-Q2-min"
Q2_BATCH = 8      # Q2 nodes evaluated together; each carries a few hundred W nodes of PDF interpolation
# GENIE's nuclear modification of the structure functions (utils::nuclear::DISNuclFactor): the
# iron-to-deuterium fit for every A > 2, and no change for a free nucleon.
IN_NUCLEUS = inelastic_bound.NuclearDIS()
FREE_NUCLEON = inelastic_bound.NuclearDIS(deuterium_scale=1.0, deuterium_polynomial=(1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                                          a0=1.0, a1=0.0, exponential_scale=0.0, power_scale=0.0)


def _orders(accuracy):
    """Gauss-Legendre nodes per W panel, nodes per log-Q2 panel and number of uniform log-Q2 panels.

    The W panels are short (one per PDF knot crossed), so 4 nodes are within
    1e-5 of 8; in log Q2, 12 panels of 16 nodes are within 1e-5 of 24 panels.
    """
    return (4, 16, 12) if accuracy >= 1e-3 else (8, 16, 24)


@lru_cache(maxsize=None)
def _grid(path):
    return load_pdf(path)


@lru_cache(maxsize=None)
def _total(path, orders, neutron):
    """Compiled (kernel inputs, energy) -> cross section of one free nucleon, GeV^-2."""
    grid = _grid(path)
    w_rule, q_rule, panels = gauss_legendre(orders[0]), gauss_legendre(orders[1]), orders[2]

    def one(p, energy):
        c = p.common
        m, ml = mass(c, neutron), c.electron_mass
        s = m * m + 2 * m * energy + ml * ml
        # GENIE's W range for electrons, and Q2 up to the elastic limit; the
        # density's own support check does the rest.
        lower = c.neutron_mass + 2e-6
        upper = jnp.sqrt(s) - ml - 1e-6
        q2_max = (s - m * m) ** 2 / s
        is_open = (upper > lower) & (q2_max > c.q2_min)
        upper = jnp.where(is_open, upper, lower + 1.0)
        a, b = jnp.log(c.q2_min), jnp.log(jnp.where(is_open, q2_max, 2 * c.q2_min))
        # Log-Q2 panels also end where the model changes form in Q2: GENIE's R
        # parametrization at 0.35 GeV^2 and the two floors of the structure functions.
        breaks = jnp.log(jnp.stack([jnp.asarray(0.35), jnp.asarray(p.dis.pdf_q2_min), jnp.asarray(p.dis.f1f2_q2_min)]))
        edges = jnp.sort(jnp.concatenate((jnp.linspace(a, b, panels + 1), jnp.clip(breaks, a, b))))
        widths = jnp.diff(edges)
        q2 = jnp.exp(edges[:-1, None] + widths[:, None] * q_rule.nodes).ravel()
        weights = (widths[:, None] * q_rule.weights).ravel() * q2

        def at_q2(q):
            w_edges = inelastic_w.boundaries(grid, p, energy, q, neutron, lower, upper)
            w_widths = jnp.diff(w_edges)
            w = w_edges[:-1, None] + w_widths[:, None] * w_rule.nodes

            def density(w_value):
                return jax.lax.cond(supported(c, energy, w_value, q, neutron),
                                    lambda: dis_em.raw(grid, p.dis, c, energy, w_value, q, neutron),
                                    lambda: jnp.zeros(()))

            values = jax.vmap(jax.vmap(density))(w)
            return jnp.sum(values * w_widths[:, None] * w_rule.weights[None, :])

        inner = jax.lax.map(at_q2, q2, batch_size=Q2_BATCH)
        return jnp.where(is_open, jnp.dot(weights, inner), 0.0) / GEV2_TO_NB

    return jax.jit(one)


def fold_kernel(grid, p, neutron, modification, cached):
    """The electron DIS model as models.inelastic_fold takes it: the event-chain density in
    GeV^-3, GENIE's electromagnetic W, Q2 limits (with the pion floor of DIS) inverted for
    the rest-frame energy, and the W values where the density has a kink: Wcut, the knots
    of the low-W spline and the crossings of the PDF grid."""
    c = p.common
    join = dis_join.build(p.dis, c, neutron) if cached else None
    # observables.inelastic_c12 holds the boundary list; nothing of carbon enters it.
    shell = inelastic_c12.Parameters(common=c, res=p.res, dis=p.dis, nuclear_dis=modification)
    return inelastic_fold.Kernel(
        densities=(lambda er, m, w, q2: inelastic_bound.dis_raw(grid, p.dis, c, modification, er, m, w, q2, neutron, join) / GEV2_TO_NB,),
        minimum_energy=lambda m, w, q2: inelastic_bound.minimum_energy(c, m, w, q2, neutron, True)[None],
        boundaries=lambda q2: inelastic_c12._boundary_coefficients(grid, shell, q2, neutron, join, "dis" if cached else None),
        w_floor=c.neutron_mass + 2e-6, q2_floor=c.q2_min)


def _spectrum(path, species, counts, modification, cached, orders):
    """Compiled (kernel inputs, energy, E' array, cos array) -> d2sigma/dE' dcos, GeV^-3.

    ``species`` maps neutron flags to nuclear species for a nucleus, or is None
    for free nucleons at rest (``counts`` then gives how many of each)."""
    grid, rule = _grid(path), inelastic_fold.rules(*orders)

    def one(p, energy, eprime, cosine):
        c = p.common
        inside = (eprime > c.electron_mass) & (eprime < energy) & (jnp.abs(cosine) < 1)
        lab = inelastic_fold.Lab(energy, jnp.where(inside, eprime, 0.5 * energy), jnp.where(inside, cosine, 0.0),
                                 c.electron_mass, c.electron_mass)
        total = jnp.zeros(())
        for neutron, count in counts:
            kernel = fold_kernel(grid, p, neutron, modification, cached)
            if species is None:
                total = total + inelastic_fold.at_rest(count, mass(c, neutron), lab, kernel)[0]
            else:
                total = total + inelastic_fold.spectrum(species[neutron], lab, kernel, rule)[0]
        return jnp.where(inside, total, 0.0)

    return jax.jit(lambda p, energy, eprime, cosine: jax.lax.map(lambda x: one(p, energy, x[0], x[1]), (eprime, cosine)))


def build(tune, generator, probe, target, *, accuracy=1e-3):
    if generator != "DIS-EM":
        raise Unsupported(f"{generator} is not built by tunes.channels.dis_kno_em")
    nucleons = dis._nucleons(target)
    # The electromagnetic list is for charged leptons on a nucleon or nucleus.
    if abs(probe) in dis.LEPTON_MASS or nucleons is None:
        return None
    if probe != ELECTRON:
        raise Unsupported(f"DIS-EM for probe {probe}: only electrons are built")
    algorithm, config = tune.model(generator)
    owner = f"{algorithm}/{config}"
    if algorithm != dis.KNO or config != "Default":
        raise Unsupported(f"{generator} uses {owner}; only {dis.KNO}/Default is implemented")
    selections = tune.algorithm(algorithm, config)
    bare = selections.get("DISModel", "")
    if split_algorithm(bare)[0] != dis.QPM:
        raise Unsupported(f"{dis.KNO} wraps {bare}, not {dis.QPM}")
    if split_algorithm(selections.get("Hadronizer", ""))[0] != "genie::AGKYLowW2019":
        raise Unsupported(f"{owner} takes its low-W multiplicities from {selections.get('Hadronizer')}, not AGKYLowW2019")
    structure = tune.algorithm(bare).get("SFAlg", "")
    pdf = tune.algorithm(structure).get("PDF-Set", "") if structure.startswith("genie::BYStrucFunc") else ""
    base = tune.algorithm(pdf).get("Uncorr-PDF-Set", "") if pdf.startswith("genie::BYPDF") else ""
    if not base.startswith("genie::GRV98LO"):
        raise Unsupported(f"{bare} uses {structure or 'no structure functions'} / {pdf or '?'} / {base or '?'}; "
                          "only Bodek-Yang on GRV98 LO is built for electrons")
    flat = dis._chain(tune, owner)
    if not flat.get("UseDRJoinScheme", False):
        raise Unsupported("KNO-tuned DIS without the DIS/RES joining scheme is not implemented")
    if flat.get("IncludeR") is not True or flat.get("Use2016Corrections") is not False:
        raise Unsupported(f"{structure} with IncludeR = {flat.get('IncludeR')} and Use2016Corrections = "
                          f"{flat.get('Use2016Corrections')}: the kernel has R and no 2016 corrections")
    path = dis._pdf_root() / PDF_FILE
    if not path.is_file():
        raise Unsupported(f"PDF grid {path} not found")

    # Every XML key the kernel takes, from the algorithm of the chain that reads it. The low-W
    # multiplicity inputs of an electron are those GENIE files under the neutrino tags vp and vn.
    z, n = nucleons
    species = tuple(tag for tag, count in (("vp", z), ("vn", n)) if count)
    keys = [key for key, where in inelastic_parameters.BINDINGS.items()
            if where[0] == "dis" and (not key.startswith(("KNO-", "DIS-HMultWgt-")) or any(f"-{tag}" in key for tag in species))]
    keys.append("Wcut")
    missing = [key for key in keys if key not in flat]
    if missing:
        raise Unsupported(f"{owner}: no value for {missing[0]} in the tune's XML")
    parameters = {key: float(flat[key]) for key in keys}
    # KPhaseSpace::GetQ2MinEM: the floor comes from the Kinematics list of CommonParam.xml.
    parameters[FLOOR] = float(tune.common("Kinematics")[FLOOR])

    orders = _orders(accuracy)
    pieces = tuple((count, _total(str(path), orders, neutron)) for neutron, count in ((False, z), (True, n)) if count)
    template = inelastic_w.Parameters()      # masses and constants; every XML input is replaced below

    def inputs(values):
        p = template
        for key in keys:
            p = inelastic_parameters.replace(p, key, jnp.asarray(values[key], jnp.float64))
        return p._replace(common=p.common._replace(q2_min=jnp.asarray(values[FLOOR], jnp.float64)))

    def sigma(values, energies):
        p = inputs(values)
        energies = jnp.atleast_1d(jnp.asarray(energies, jnp.float64))
        if energies.shape[0] == 0:
            return jnp.zeros((0,))
        return jnp.stack([sum(count * piece(p, energy) for count, piece in pieces) for energy in energies])

    notes = (
        "Nuclei are Z*sigma_p + N*sigma_n, as in GENIE's spline.",
        "GENIE multiplies the electron's density by DIS-EM-XSecScale and, below Wcut, by NRB-EM-XSecScale; "
        "DIS-CC-XSecScale and DIS-NC-XSecScale are read but unused, as are the CKM elements and Charm-Mass.",
        "The low-W reduction factor is evaluated directly; GENIE interpolates a cached spline of it in W, and a "
        "cache of free-nucleon totals in energy. Its spline knots are within 2e-3 of this integral from 0.3 GeV up.",
        "W panels end where the Bodek-Yang scaling variable crosses a knot of the PDF grid, and move with the "
        "parameters that set it.",
        "GENIE's electron coupling is alpha^2 pi^2 / (2 sin^4(WeinbergAngle) Q^4) with charge-squared structure "
        "functions, so the total scales as 1/sin^4 of the angle; reproduced as it is.",
        "PDF-Q2min is a live input without a gradient: its value, 0.8 GeV^2, is the first Q2 knot of the GRV98 "
        "grid, where the slopes to the left and to the right differ.",
    )
    differentiable = tuple(key for key in parameters if key != "PDF-Q2min")

    # Lepton spectrum: folded over the nuclear state on a nucleus, the density itself on a free nucleon.
    spectrum = None
    cached = bool(selections.get("UseCache", True))          # GetParamDef default in KNOTunedQPMDISPXSec
    try:
        nuclear, fold_notes = fold_local_fgm.species(tune, generator, target) if z + n > 1 else (None, (
            "Spectrum on a free nucleon: the density times the Jacobian 2 M p p' / W from (W, Q2) to (E', cos).",))
    except Unsupported as error:
        notes += (f"No spectrum: {error}",)
    else:
        modification = IN_NUCLEUS if z + n > 1 and flat.get("IncludeNuclMod") else FREE_NUCLEON
        notes += tuple(fold_notes) + (
            "Spectrum: the structure functions carry GENIE's nuclear modification on a nucleus, and the low-W "
            "factor is " + ("GENIE's cached 300-knot spline in W (it differs from the direct factor of the total "
                            "by several per cent near Wcut)." if cached else "evaluated directly (UseCache is false)."),)
        counts = tuple((neutron, count) for neutron, count in ((False, z), (True, n)) if count)
        points = _spectrum(str(path), nuclear, counts, modification, cached, (2, 6, 6) if accuracy >= 1e-3 else (4, 10, 8))

        def spectrum(values, energy, eprime, cosine):
            eprime, cosine = jnp.broadcast_arrays(jnp.asarray(eprime, jnp.float64), jnp.asarray(cosine, jnp.float64))
            return points(inputs(values), jnp.asarray(energy, jnp.float64), eprime.ravel(), cosine.ravel()).reshape(eprime.shape)

    return Channel(generator, probe, target, owner, parameters, sigma, differentiable, notes, spectrum=spectrum)
