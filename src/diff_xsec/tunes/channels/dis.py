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
``core.dis_integrals``.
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
from ...models import inelastic_phase_space as phase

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


def _panels(edges, order):
    x, w = np.polynomial.legendre.leggauss(order)
    width = edges[1:] - edges[:-1]
    return ((edges[:-1, None] + width[:, None] * jnp.asarray((x + 1) / 2)).ravel(),
            (width[:, None] * jnp.asarray(w / 2)).ravel())


def _nodes(energy, mass, lepton_mass, current, wcut, orders, high_panels=5):
    """Points (E, x, y) and weights for the integral over the DIS phase space.

    W panels break at Wcut and at the multi-pion thresholds, where the low-W
    multiplicity factors change; log Q2 panels break at 0.8 and 4 GeV^2, the
    PDF floor and the charm region. Wcut is a moving edge and stays traced.

    Only the two panels that touch Wcut move with it. Above HIGH_W_ANCHOR the
    panels are fixed: the integrand has small jumps there (charm production
    opening along a curve in W and Q2), and nodes sliding across them made the
    total a staircase in Wcut whose local slope was 10 to 40% off its true
    derivative.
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

    def row(a, b):
        edges = jnp.log(jnp.sort(jnp.clip(jnp.stack((a, jnp.asarray(0.8), jnp.asarray(4.0), b)), a, b)))
        return _panels(edges, nq)

    log_q2, weight_q = jax.vmap(row)(q_low, q_high)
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


def _build_kno(tune, generator, probe, target, accuracy):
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
            points, weights = _nodes(energy, mass, lepton_mass, current, wcut, orders)
            density = sum(kernel(p, points) for kernel in kernels)
            return jnp.sum(jnp.where(weights != 0, density * weights, 0.0))

        pieces.append((count, jax.jit(one)))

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
        "Fixed-node quadrature: values are converged to 1e-3. Derivatives are exact for this rule, but for "
        "Bodek-Yang shape parameters and Wcut they can differ by 1-4% from a rule whose panels follow the PDF grid.",
        "PDF-Q2min, Charm-Mass and the KNO shape parameters are parameters but have no checked derivative yet.",
    )
    return Channel(generator, probe, target, f"{algorithm}/{config}", parameters, sigma, smooth, notes)


def _build_charm(tune, generator, probe, target, accuracy):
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
    return Channel(generator, probe, target, f"{algorithm}/{config}", parameters, sigma, (), notes)


def build(tune, generator, probe, target, *, accuracy=1e-3):
    if generator in ("DIS-CC", "DIS-NC"):
        return _build_kno(tune, generator, probe, target, accuracy)
    if generator == "DIS-CC-CHARM":
        return _build_charm(tune, generator, probe, target, accuracy)
    if generator == "DIS-EM":
        from . import dis_kno_em
        return dis_kno_em.build(tune, generator, probe, target, accuracy=accuracy)
    raise Unsupported(f"{generator} is not a DIS generator of this module")
