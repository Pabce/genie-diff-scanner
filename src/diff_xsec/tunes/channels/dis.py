"""Deep inelastic scattering: DIS-CC, DIS-NC and DIS-CC-CHARM.

DIS-CC and DIS-NC use genie::KNOTunedQPMDISPXSec, which is QPMDISPXSec
(Bodek-Yang structure functions) reduced below Wcut by the AGKY low-W
multiplicity factors so that resonance production and DIS join. GENIE's total
is a sum over struck nucleon and struck quark of the integral of the density
for a nucleon at rest; a nucleus is Z*sigma_p + N*sigma_n (the official spline
for carbon and argon equals that sum to 1e-5).

The point density is the existing kernel behind
``compile_model(..., observable='dSigma_dxdy')``. This module resolves the
tune's XML, integrates in (W, log Q2) on fixed Gauss-Legendre panels and sums.

DIS-CC-CHARM uses genie::AivazisCharmPXSecLO through the existing integral in
``core.dis_integrals``; its lepton spectrum is the point density
``models.charm_dis.aivazis_dxy`` folded over the nuclear state
(``dis_fold.charm_spectrum``).
"""
from __future__ import annotations

import copy
import json
import os
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ..api import Channel, Unsupported
from ..resolve import split_algorithm
from ...core import Current, Interaction, Target, compile_model
from ...core.dis_integrals import DISIntegralNumerics, compile_dis_integral
from ...models import dis_structure, inelastic_phase_space as phase

REPO = Path(__file__).resolve().parents[4]
KNO_TEMPLATE = REPO / "config/heading04-kno-cached-bin.json"
CHARM_TEMPLATE = REPO / "config/dis-integral-charm-bin.json"
KNO, QPM, CHARM = "genie::KNOTunedQPMDISPXSec", "genie::QPMDISPXSec", "genie::AivazisCharmPXSecLO"
MP, MN, MPI = 0.938272081, 0.939565413, 0.13957018
LEPTON_MASS = {12: 0.00051099895, 14: 0.1056583745, 16: 1.77686}
HIGH_W_ANCHOR = 2.5   # GeV; above every Wcut in the GENIE tunes (1.7 to 2.0), below the charm region
# (quark PDG, is sea quark) channels of GENIE's DIS interaction list
CC_QUARKS = {+1: ((1, False), (1, True), (3, True), (-2, True)),
             -1: ((2, False), (2, True), (-1, True), (-3, True))}
NC_QUARKS = ((2, False), (2, True), (-2, True), (1, False), (1, True), (-1, True), (3, True), (-3, True))


def _pdf_root():
    return Path(os.environ.get("DIFF_XSEC_GENIE_DATA", "/Users/pbarham/opt/genie-dev/data")) / "evgen/pdfs"


def _nucleons(target):
    if target // 100000000 != 10 or (target // 10000000) % 10:
        return None
    z, a = (target // 10000) % 1000, (target // 10) % 1000
    return (z, a - z) if a >= 1 and 0 <= z <= a else None


def _chain(tune, algorithm):
    """Every key seen along an algorithm's chain of sub-algorithms, outermost first."""
    seen, flat, queue = set(), {}, [algorithm]
    while queue:
        current = queue.pop(0)
        if current in seen:
            continue
        seen.add(current)
        name, config = split_algorithm(current)
        try:
            values = tune.algorithm(name, config)
        except (FileNotFoundError, KeyError):
            continue
        for key, value in values.items():
            if isinstance(value, str) and value.startswith("genie::"):
                queue.append(value)
            elif key not in flat:
                flat[key] = value
            elif isinstance(value, float) and flat[key] != value:
                raise Unsupported(f"{key} resolves to {flat[key]} and {value} within {algorithm}")
    return flat


def _orders(accuracy):
    """Gauss-Legendre nodes (per low-W panel, per high-W panel, per log-Q2 panel).

    12/24/40 is within 1e-3 of the official spline for both currents and
    probes on free nucleons from 2 to 30 GeV (3e-3 at 1 GeV, where DIS is tiny).
    """
    for limit, orders in ((1e-3, (12, 24, 40)), (1e-4, (16, 32, 48))):
        if accuracy >= limit:
            return orders
    return (24, 48, 64)


STRUCTURE = dis_structure.Constants()
CHARM_BRACKETS = 16   # log-Q2 sub-intervals scanned per W node for the charm support edge


def _charm_edge(q2, w, by_a, by_b, mass, delta):
    """Zero on the curve where the slow-rescaled charm term of the Bodek-Yang
    structure functions switches on: xi_w(x, Q2) = Q2 / (Q2 + delta), with
    delta = max((M + m_charm_hadron)^2 - M^2, Charm-Mass^2) (as in
    models.dis_native_total_integrals). The CC density jumps across it."""
    x = q2 / (w * w - mass * mass + q2)
    mp = STRUCTURE.proton_mass
    xi = 2 * x * (q2 + by_b) / (q2 * (1 + jnp.sqrt(1 + (2 * mp * x) ** 2 / q2)) + 2 * by_a * x)
    return xi - q2 / (q2 + delta)


@jax.custom_jvp
def _charm_root(lo, hi, args):
    """Root of _charm_edge in [lo, hi] by bisection; derivative by the implicit
    function theorem, so it follows the curve rather than the bisection."""
    f = lambda q: _charm_edge(q, *args)
    flo, fhi = f(lo), f(hi)
    sign = flo >= 0

    def step(_, interval):
        left, right = interval
        mid = (left + right) / 2
        same = (f(mid) >= 0) == sign
        return jnp.where(same, mid, left), jnp.where(same, right, mid)

    left, right = jax.lax.fori_loop(0, 60, step, (lo, hi))
    return jnp.where(flo == 0, lo, jnp.where(fhi == 0, hi, (left + right) / 2))


@_charm_root.defjvp
def _charm_root_jvp(primals, tangents):
    lo, hi, args = primals
    _, _, dargs = tangents
    root = _charm_root(lo, hi, args)
    slope = jax.grad(lambda q: _charm_edge(q, *args))(root)
    _, moved = jax.jvp(lambda *a: _charm_edge(root, *a), args, dargs)
    return root, -moved / jnp.where(slope != 0, slope, jnp.nan)


def _charm_edges(w, q_low, q_high, by_a, by_b, mass, delta):
    """The two largest crossings of the charm support curve in [q_low, q_high]
    at one W (q_low where there are fewer)."""
    bracket = jnp.geomspace(q_low, q_high, CHARM_BRACKETS + 1)
    args = (w, by_a, by_b, mass, delta)
    f = jax.vmap(lambda q: _charm_edge(q, *args))(bracket)
    crossing = (f[:-1] * f[1:] <= 0) & ~((f[:-1] == 0) & (f[1:] == 0))
    roots = jax.vmap(lambda a, b: _charm_root(a, b, args))(bracket[:-1], bracket[1:])
    return jnp.sort(jnp.where(crossing, roots, q_low))[-2:]


def _panels(edges, order):
    x, w = np.polynomial.legendre.leggauss(order)
    width = edges[1:] - edges[:-1]
    return ((edges[:-1, None] + width[:, None] * jnp.asarray((x + 1) / 2)).ravel(),
            (width[:, None] * jnp.asarray(w / 2)).ravel())


def _nodes(energy, mass, lepton_mass, current, wcut, orders, high_panels=5, charm=None):
    """Points (E, x, y) and weights for the integral over the DIS phase space.

    W panels break at Wcut and at the multi-pion thresholds, where the low-W
    multiplicity factors change; log Q2 panels break at 0.8 and 4 GeV^2, the
    PDF floor and the charm region. Wcut is a moving edge and stays traced.

    Only the two panels that touch Wcut move with it. Above HIGH_W_ANCHOR the
    panels are fixed: the integrand has small jumps there (charm production
    opening along a curve in W and Q2), and nodes sliding across them made the
    total a staircase in Wcut whose local slope was 10 to 40% off its true
    derivative.

    For CC, ``charm = (BY-A, BY-B, delta)`` also cuts each log-Q2 row where the
    slow-rescaled charm term switches on. That edge moves with BY-A and BY-B;
    without it their derivatives were 1 to 4% off (the density jumps there).
    """
    nw, nwh, nq = orders
    w_low, w_high, _, _, _ = phase.dis_limits(energy, mass, lepton_mass, mass, current=current, charm=False)
    top = jnp.minimum(wcut, w_high)
    thresholds = MN + jnp.arange(1, 18) * MPI
    low = jnp.sort(jnp.clip(jnp.concatenate((jnp.stack((w_low, top, (MP + MN) / 2 + MPI)), thresholds)), w_low, top))
    anchor = jnp.clip(jnp.maximum(HIGH_W_ANCHOR, top), top, w_high)
    high = jnp.sort(jnp.clip(jnp.concatenate((jnp.stack((top, anchor)), jnp.geomspace(anchor, w_high, high_panels + 1),
                                              jnp.asarray([mass + 1.87, MN + 1.87]))), top, w_high))
    w1, ww1 = _panels(low, nw)
    w2, ww2 = _panels(high, nwh)
    w, weight_w = jnp.concatenate((w1, w2)), jnp.concatenate((ww1, ww2))
    _, _, q_low, q_high, _ = phase.dis_limits(energy, mass, lepton_mass, w, current=current, charm=False)
    open_ = (q_high > q_low) & (q_low > 0)
    q_low, q_high = jnp.where(open_, q_low, 1.0), jnp.where(open_, q_high, 2.0)

    def row(a, b, extra):
        edges = jnp.log(jnp.sort(jnp.clip(jnp.concatenate((jnp.stack((a, jnp.asarray(0.8), jnp.asarray(4.0), b)), extra)),
                                          a, b)))
        return _panels(edges, nq)

    if charm is None:
        extra = jnp.broadcast_to(q_low[:, None], (q_low.shape[0], 0))
    else:
        by_a, by_b, delta = charm
        extra = jax.vmap(lambda wv, a, b: _charm_edges(wv, a, b, by_a, by_b, mass, delta))(w, q_low, q_high)
    log_q2, weight_q = jax.vmap(row)(q_low, q_high, extra)
    q2 = jnp.exp(log_q2)
    d = w[:, None] ** 2 - mass * mass + q2
    x, y = q2 / d, d / (2 * mass * energy)
    weight = jnp.where(open_[:, None], weight_w[:, None] * weight_q * q2 * w[:, None] / (mass * energy * d), 0.0)
    live = weight != 0
    points = jnp.stack((jnp.full(x.shape, energy), jnp.where(live, x, 0.2), jnp.where(live, y, 0.4)), axis=-1)
    return points.reshape(-1, 3), weight.ravel()


def _fill(template_keys, flat, where):
    values = {}
    for key in template_keys:
        xml = key.rsplit(":", 1)[-1]
        if xml not in flat:
            raise Unsupported(f"{where}: no value for {xml} in the tune's XML")
        values[key] = float(flat[xml])
    return values


@lru_cache(maxsize=None)
def _kno_templates():
    return json.loads(KNO_TEMPLATE.read_text())


def _kno_spec(flat, hit, lepton_mass, quark):
    spec = copy.deepcopy(_kno_templates())
    child = spec["dis_manifest"]
    child["parameters"] = _fill(child["parameters"], flat, QPM)
    mass = MP if hit == 2212 else MN
    child["stationary_kinematics"] = dict(hit_mass=mass, pdg_nucleon_mass=mass,
                                          lepton_mass=lepton_mass, incident_mass=0.0)
    child["selectors"]["hit_quark"] = list(quark)
    child["selectors"]["no_nuclear_correction"] = True
    # The wrapper sees the bare model's parameters under "dis:", the low-W
    # multiplicity inputs under "hadronizer:" and the joining inputs under
    # "join:". With share_Wcut the hadronizer takes Wcut from the join.
    outer = [key for key in spec["parameters"] if key.startswith(("hadronizer:", "join:")) and key != "hadronizer:Wcut"]
    spec["parameters"] = {**{"dis:" + key: value for key, value in child["parameters"].items()},
                          **_fill(outer, flat, KNO)}
    spec["selectors"]["UseCache"] = False     # exact low-W factor instead of GENIE's cached spline of it
    spec["share_Wcut"] = True
    return spec


def _build_kno(tune, generator, probe, target, accuracy, charm_threshold=True, scanner=None):
    algorithm, config = tune.model(generator)
    if algorithm != KNO or config != "Default":
        raise Unsupported(f"{generator} uses {algorithm}/{config}; only {KNO}/Default is implemented")
    flat = _chain(tune, f"{algorithm}/{config}")
    selections = tune.algorithm(algorithm, config)
    if split_algorithm(selections.get("DISModel", ""))[0] != QPM:
        raise Unsupported(f"{KNO} wraps {selections.get('DISModel')}, not {QPM}")
    if not flat.get("UseDRJoinScheme", False):
        raise Unsupported("KNO-tuned DIS without the DIS/RES joining scheme is not implemented")
    nucleons = _nucleons(target)
    if nucleons is None or abs(probe) not in LEPTON_MASS:
        return None
    cc = generator == "DIS-CC"
    current = Current.CC if cc else Current.NC
    lepton_mass = LEPTON_MASS[abs(probe)] if cc else 0.0
    quarks = CC_QUARKS[1 if probe > 0 else -1] if cc else NC_QUARKS
    orders = _orders(accuracy)

    internal = None
    pieces = []      # (multiplicity, jitted function of (internal parameters, wcut, energy))
    quark_pieces = []   # the same integral struck quark by struck quark: the splines GENIE selects with
    for hit, count in ((2212, nucleons[0]), (2112, nucleons[1])):
        if count == 0:
            continue
        mass = MP if hit == 2212 else MN
        free = Target(hit, 1, 1 if hit == 2212 else 0, "nucleon")
        kernels = []
        for quark in quarks:
            spec = _kno_spec(flat, hit, lepton_mass, quark)
            model = compile_model(spec, interaction=Interaction(probe, current, free, "DIS", hit),
                                  observable="dSigma_dxdy", asset_root=_pdf_root())
            kernels.append(model.kernel)
            internal = spec["parameters"]

        def one(p, wcut, energy, kernels=tuple(kernels), mass=mass):
            charm = None
            if cc:
                delta = jnp.maximum((mass + STRUCTURE.lightest_charm_hadron_mass) ** 2 - mass * mass,
                                    p["dis:structure:Charm-Mass"] ** 2)
                charm = (p["dis:structure:BY-A"], p["dis:structure:BY-B"], delta)
            points, weights = _nodes(energy, mass, lepton_mass, current, wcut, orders, charm=charm)
            density = sum(kernel(p, points) for kernel in kernels)
            return jnp.sum(jnp.where(weights != 0, density * weights, 0.0))

        def each(p, wcut, energy, kernels=tuple(kernels), mass=mass):
            charm = None
            if cc:
                delta = jnp.maximum((mass + STRUCTURE.lightest_charm_hadron_mass) ** 2 - mass * mass,
                                    p["dis:structure:Charm-Mass"] ** 2)
                charm = (p["dis:structure:BY-A"], p["dis:structure:BY-B"], delta)
            points, weights = _nodes(energy, mass, lepton_mass, current, wcut, orders, charm=charm)
            return jnp.stack([jnp.sum(jnp.where(weights != 0, kernel(p, points) * weights, 0.0)) for kernel in kernels])

        pieces.append((count, jax.jit(one)))
        quark_pieces.append((count, jax.jit(each)))

    # public XML key -> every internal key that carries it
    carriers = {}
    for key in internal:
        carriers.setdefault(key.rsplit(":", 1)[-1], []).append(key)
    scale = "DIS-CC-XSecScale" if cc else "DIS-EM-XSecScale"
    unused = {"DIS-CC-XSecScale", "DIS-NC-XSecScale", "DIS-EM-XSecScale", "NRB-EM-XSecScale"} - {scale}
    tag = ("vb" if probe < 0 else "v")
    parameters = {xml: internal[keys[0]] for xml, keys in carriers.items()
                  if xml not in unused and not (xml.startswith("DIS-HMultWgt-") and
                                                (f"-{'CC' if cc else 'NC'}-" not in xml or
                                                 not xml.startswith(f"DIS-HMultWgt-{tag}p") and
                                                 not xml.startswith(f"DIS-HMultWgt-{tag}n")))}
    fixed = {key: value for key, value in internal.items() if key.rsplit(":", 1)[-1] not in parameters}

    def sigma(values, energies):
        p = {key: jnp.asarray(value, jnp.float64) for key, value in fixed.items()}
        for xml in parameters:
            for key in carriers[xml]:
                p[key] = jnp.asarray(values[xml], jnp.float64)
        wcut = p["join:Wcut"]
        energies = jnp.asarray(energies, jnp.float64)
        out = []
        for energy in energies:
            out.append(sum(count * piece(p, wcut, energy) for count, piece in pieces))
        return jnp.stack(out)

    smooth = tuple(k for k in parameters if k == scale or k == "Wcut" or k.startswith(("BY-", "CKM-", "DIS-HMultWgt-"))
                   or k == "WeinbergAngle")
    notes = (
        "Nuclei are Z*sigma_p + N*sigma_n, as in GENIE's spline.",
        "GENIE applies DIS-EM-XSecScale to NC as well (QPMDISPXSec.cxx); DIS-NC-XSecScale is read but unused.",
        "Fixed-node quadrature, values converged to 1e-3. For CC each log-Q2 row is also cut where the "
        "slow-rescaled charm term switches on, an edge that moves with BY-A and BY-B. Kinks of the PDF grid "
        "are not followed: shape-parameter derivatives are within about 1e-3 of the converged slope.",
        "PDF-Q2min, Charm-Mass and the KNO shape parameters are parameters but have no checked derivative yet.",
    )
    # Lepton spectrum (docs/SPECTRA.md): the event-chain density folded over the nuclear state.
    from . import dis_fold

    def inputs(values):
        p = {key: jnp.asarray(value, jnp.float64) for key, value in fixed.items()}
        for xml in parameters:
            for key in carriers[xml]:
                p[key] = jnp.asarray(values[xml], jnp.float64)
        return p

    def quark_totals(values, energy):
        """For each struck species, the total of each struck quark (the species' nucleons counted)."""
        p = inputs(values)
        return [count * piece(p, p["join:Wcut"], energy) for count, piece in quark_pieces]

    spectrum_raw, spectrum_event, spectrum_notes = dis_fold.spectrum(
        tune, generator, probe, target, current=current, lepton_mass=lepton_mass, quarks=quarks, nucleons=nucleons,
        flat=flat, selections=selections, inputs=inputs, pdf_root=_pdf_root(), accuracy=accuracy,
        charm_threshold=charm_threshold, scanner=scanner,
        totals=quark_totals if scanner is None and charm_threshold else None)      # a scanner fold is the state average only
    return Channel(generator, probe, target, f"{algorithm}/{config}", parameters, sigma, smooth, notes + tuple(spectrum_notes),
                   spectrum=spectrum_raw if spectrum_event is None else spectrum_event,
                   spectrum_raw=None if spectrum_event is None else spectrum_raw)


def _build_charm(tune, generator, probe, target, accuracy, scanner=None):
    algorithm, config = tune.model(generator)
    if algorithm != CHARM or config != "CC-Default":
        raise Unsupported(f"{generator} uses {algorithm}/{config}; only {CHARM}/CC-Default is implemented")
    nucleons = _nucleons(target)
    if nucleons is None or abs(probe) not in LEPTON_MASS:
        return None
    flat = _chain(tune, f"{algorithm}/{config}")
    template = json.loads(CHARM_TEMPLATE.read_text())
    internal = _fill(template["parameters"], flat, CHARM)
    rule = DISIntegralNumerics((2, 2, 1), (4, 4, 2)) if accuracy >= 1e-4 else DISIntegralNumerics((4, 4, 2), (8, 8, 4))
    pieces = []
    for hit, count in ((2212, nucleons[0]), (2112, nucleons[1])):
        if count == 0:
            continue
        mass = MP if hit == 2212 else MN
        spec = copy.deepcopy(template)
        spec["parameters"] = dict(internal)
        spec["stationary_kinematics"] = dict(hit_mass=mass, pdg_nucleon_mass=mass,
                                             lepton_mass=LEPTON_MASS[abs(probe)], incident_mass=0.0)
        spec["selectors"]["hit_quark"] = None
        free = Target(hit, 1, 1 if hit == 2212 else 0, "nucleon")
        model = compile_dis_integral(spec, interaction=Interaction(probe, Current.CC, free, "DIS", hit, "charm"),
                                     observable="dis_xy_bin", numerics=rule, asset_root=_pdf_root())
        pieces.append((count, model))
    parameters = {key.rsplit(":", 1)[-1]: value for key, value in internal.items()}

    def sigma(values, energies):
        p = {key: values[key.rsplit(":", 1)[-1]] for key in internal}
        rows = [[float(e), 0.0, 1e6, 0.0, 1.0] for e in np.asarray(energies)]   # full x and Q2 range
        total = 0.0
        for count, model in pieces:
            total = total + count * model.raw_prediction(p, rows).values[0]
        return jnp.nan_to_num(total, nan=0.0)

    notes = ("Nuclei are Z*sigma_p + N*sigma_n.",
             "Derivatives with respect to the CKM elements and the charm mass are not exposed yet.")
    # Lepton spectrum (docs/SPECTRA.md): the event-chain density folded over the nuclear state.
    from . import dis_fold
    def species_totals(values, energy):
        """The total of each struck species (its nucleons counted) at one beam energy."""
        p = {key: values[key.rsplit(":", 1)[-1]] for key in internal}
        rows = [[float(energy), 0.0, 1e6, 0.0, 1.0]]
        return jnp.stack([jnp.nan_to_num(count * model.raw_prediction(p, rows).values[0][0], nan=0.0) for count, model in pieces])

    spectrum_raw, spectrum_event, spectrum_notes = dis_fold.charm_spectrum(
        tune, generator, probe, target, lepton_mass=LEPTON_MASS[abs(probe)], nucleons=nucleons,
        inputs=lambda values: {key: jnp.asarray(values[key], jnp.float64) for key in parameters},
        pdf_root=_pdf_root(), accuracy=accuracy, scanner=scanner, totals=species_totals if scanner is None else None)
    return Channel(generator, probe, target, f"{algorithm}/{config}", parameters, sigma, (), notes + tuple(spectrum_notes),
                   spectrum=spectrum_raw if spectrum_event is None else spectrum_event,
                   spectrum_raw=None if spectrum_event is None else spectrum_raw)


def build(tune, generator, probe, target, *, accuracy=1e-3):
    if generator in ("DIS-CC", "DIS-NC"):
        return _build_kno(tune, generator, probe, target, accuracy)
    if generator == "DIS-CC-CHARM":
        from . import spectra_unbuilt
        return spectra_unbuilt.mark(_build_charm(tune, generator, probe, target, accuracy))     # marks only if the fold is unavailable
    if generator == "DIS-EM":
        from . import dis_kno_em
        return dis_kno_em.build(tune, generator, probe, target, accuracy=accuracy)
    raise Unsupported(f"{generator} is not a DIS generator of this module")


def build_scanner_fold(tune, generator, probe, target, *, accuracy=1e-3, binding="shell"):
    """DIS-CC or DIS-NC with the spectrum of the scanner's nuclear fold, for comparisons with the scanner only.

    The scanner evaluates the model for a nuclear state with the kinematic
    check switched off, which removes the hadronic threshold from the charm
    cross section that QPMDISPXSec subtracts from CC DIS. GENIE's DIS
    kinematics generator keeps the check, and so does ``build``. On a correlated
    local Fermi gas the scanner also keeps the whole SRC tail and binds the
    nucleon with ``binding`` (fold_local_fgm.species). The total and the
    free-nucleon spectrum are the same in both.
    """
    if generator == "DIS-CC-CHARM":
        # the charm-hadron threshold is an event limit, which the scanner tests itself: only the nuclear state differs
        return _build_charm(tune, generator, probe, target, accuracy, scanner=binding)
    if generator not in ("DIS-CC", "DIS-NC"):
        raise Unsupported(f"{generator} has no scanner-fold variant")
    return _build_kno(tune, generator, probe, target, accuracy, charm_threshold=False, scanner=binding)
