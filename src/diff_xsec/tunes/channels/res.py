"""Resonance production (RES-CC, RES-NC) with genie::BergerSehgalRESPXSec2014
or genie::ReinSehgalRESPXSec, the massless-lepton model it extends.

GENIE's total is a sum over the tune's resonance list and over struck protons
and neutrons of the integral of d2sigma/dW dQ2 for a nucleon at rest
(ReinSehgalRESXSecFast). A nucleus is Z*sigma_p + N*sigma_n; the nuclear model
is not folded in. The WithPauliBlock configurations multiply the density by the
analytic Pauli factor at the nucleus' Fermi momentum before integrating.

The density, its W and Q2 limits and the quadrature are the existing kernels
``models.res_bskln.integral`` and ``models.res_nuclear_integrals.integral``.
This module resolves the tune's XML, sums the pieces and compiles them.
"""
from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp

from ..api import Channel, Unsupported
from ..resolve import split_algorithm
from ...models import nuclear_general, res_bskln as bs, res_em, res_nuclear, res_nuclear_integrals
from ...models import res_weak as rs

ALGORITHM = "genie::BergerSehgalRESPXSec2014"
REIN_SEHGAL = "genie::ReinSehgalRESPXSec"
GENIE_DATA = Path(os.environ.get("DIFF_XSEC_GENIE_DATA", "/Users/pbarham/opt/genie-dev/data"))
INTEGRATORS = ("genie::ReinSehgalRESXSecFast", "genie::ReinSehgalRESXSec")
LIST_GENERATOR = "genie::RESInteractionListGenerator"
PROTON, NEUTRON = 2212, 2112
CHUNK = 8  # energies per compiled call, so one compilation serves any number of energies

# Values GENIE uses when the XML omits the key (GetParamDef in
# BSKLNBaseRESPXSec2014::LoadConfig).
SOURCE_DEFAULTS = {"MaxNWidthForN0Res": 6.0, "MaxNWidthForGNRes": 4.0, "MaxNWidthForN2Res": 2.0,
                   "GAcII": 0.0, "RES-Mb": 1.0, "BreitWignerWeight": True, "BreitWignerNorm": True}
# Rein-Sehgal has dipole form factors only and reads none of the Berger-Sehgal switches.
REIN_SEHGAL_DEFAULTS = {"minibooneGV": False, "GVSaritaSchwinger": False, "minibooneGA": False,
                        "GASaritaSchwinger": False, "UseNuTauScalingFactors": True}
NO_JOIN_WCUT = 999999.0  # GENIE's Wcut when UseDRJoinScheme is false


def _orders(accuracy):
    """Gauss-Legendre nodes (per W panel, in log Q2) for a relative accuracy.

    Measured for G18_10a_02_11a against the official spline. In log Q2, 12
    nodes are within 2e-4 up to 15 GeV but 0.4% low at 60 GeV, and 20 nodes are
    within 2e-5 from 5 to 100 GeV. In W, 16 nodes per panel keep
    d sigma/d Wcut right where Wcut equals a resonance mass (G18_01a); 12 are
    0.2% low there.
    """
    for limit, orders in ((1e-3, (16, 20)), (1e-4, (24, 32)), (1e-5, (32, 48))):
        if accuracy >= limit:
            return orders
    return (48, 64)


def _nucleons(target):
    """(Z, N) of an ion code 10LZZZAAAI, or None for anything else."""
    if target // 100000000 != 10 or (target // 10000000) % 10:
        return None
    z, a = (target // 10000) % 1000, (target // 10) % 1000
    return (z, a - z) if a >= 1 and 0 <= z <= a else None


def _resonances(tune, generator, current):
    """GENIE resonance ids of the generator's interaction list, in list order."""
    lister = tune.sets("EventGenerator.xml")[generator]["ILstGen"]
    if split_algorithm(lister)[0] != LIST_GENERATOR:
        raise Unsupported(f"{generator} builds its interaction list with {lister}")
    listing = tune.algorithm(lister)
    if not listing.get(f"is-{current}", False):
        raise Unsupported(f"{lister} is not a {current} resonance list")
    names = [name.strip() for name in listing["ResonanceNameList"].split(",") if name.strip()]
    unknown = [name for name in names if name not in res_em.NAMES]
    if unknown:
        raise Unsupported(f"Resonances without Rein-Sehgal amplitudes in this library: {unknown}")
    return tuple(dict.fromkeys(res_em.NAMES.index(name) for name in names))


def _contributes(current, probe, hit, resonance):
    """Charge conservation: CC on nu+p or nubar+n reaches only Delta resonances."""
    doubly_charged = (probe > 0 and hit == PROTON) or (probe < 0 and hit == NEUTRON)
    return current == "NC" or rs.DELTA[resonance] or not doubly_charged


def _fermi_table(tune, name):
    """One table of FermiMomentumTables.xml as {ion code: (kF proton, kF neutron)} in GeV."""
    root = ET.parse(tune.file("FermiMomentumTables.xml")).getroot()
    for table in root.iter("kf_table"):
        if table.get("name") == name:
            return {int(row.get("nucleus_pdgc")): (float(row.find("p").text), float(row.find("n").text))
                    for row in table.iter("kf")}
    raise Unsupported(f"Fermi momentum table {name!r} not found")


def _concrete(value):
    """float(value) if it is known now, else None.

    A forward-mode tracer (jax.jvp, jax.jacfwd) carries the point of
    differentiation as ``primal``; a jit tracer has no value.
    """
    while hasattr(value, "primal"):
        value = value.primal
    try:
        return float(value)
    except TypeError:
        return None


@lru_cache(maxsize=None)
def _tau_reduction(probe):
    """NEUGEN's reduction factor for Rein-Sehgal CC nu_tau as (energies, factors)."""
    name = "nutau" if probe > 0 else "nutaubar"
    rows = (GENIE_DATA / f"evgen/rein_sehgal/res/{name}_xsec_scaling_factors.dat").read_text().split()
    return tuple(float(x) for x in rows[0::2]), tuple(float(x) for x in rows[1::2])


@lru_cache(maxsize=None)
def _free_total(current, probe, hit, resonances, profile, counts, constants, orders):
    """Compiled (parameters, energies[CHUNK]) -> cross section of one free nucleon."""
    def one(p, energy):
        total = jnp.zeros(())
        for resonance in resonances:
            total = total + bs.integral(p, energy, current=current, probe=probe, hit=hit, resonance=resonance,
                                        counts=counts, constants=constants, profile=profile,
                                        w_order=orders[0], q_order=orders[1])
        return total
    return jax.jit(jax.vmap(one, in_axes=(None, 0)))


@lru_cache(maxsize=None)
def _blocked_total(current, probe, hit, a, z, ion, parametrized, resonances, profile, counts, constants, orders,
                   family="BSKLN", blocked=True, tau=None):
    """Compiled (parameters, (kF_p, kF_n), energies[CHUNK]) -> Pauli-blocked cross section
    of all nucleons of one species in the nucleus (not blocked if `blocked` is false)."""
    spec = res_nuclear.NuclearSpec(family, a, z, hit, "WQ2", use_pauli=blocked, use_parametrization=parametrized)

    def one(p, fermi, energy):
        table = None if ion is None else {ion: fermi}
        total = jnp.zeros(())
        for resonance in resonances:
            total = total + res_nuclear_integrals.integral(
                p, energy, spec=spec, current=current, probe=probe, hit=hit, resonance=resonance, counts=counts,
                constants=constants, profile=profile, table=table, tau_table=tau,
                w_order=orders[0], q_order=orders[1]).value
        return total
    return jax.jit(jax.vmap(one, in_axes=(None, None, 0)))


def build(tune, generator, probe, target, *, accuracy=1e-3, _scanner=None):
    if generator == "RES-EM":
        from . import res_berger_sehgal_em
        return res_berger_sehgal_em.build(tune, generator, probe, target, accuracy=accuracy)
    if generator not in ("RES-CC", "RES-NC"):
        raise Unsupported(f"{generator} is not a resonance generator of this module")
    current = generator[-2:]
    algorithm, config = tune.model(generator)
    rein_sehgal = algorithm == REIN_SEHGAL
    if algorithm != ALGORITHM and not rein_sehgal:
        raise Unsupported(f"{generator} uses {algorithm}/{config}; only {ALGORITHM} and {REIN_SEHGAL} are implemented")
    owner = f"{algorithm}/{config}"
    try:
        xml = tune.algorithm(algorithm, config)
    except KeyError as error:
        raise Unsupported(str(error)) from None
    xml = {**SOURCE_DEFAULTS, **(REIN_SEHGAL_DEFAULTS if rein_sehgal else {}), **xml}

    # Neutrinos of any flavour on a nucleon or nucleus; GENIE has nothing else here.
    nucleons = _nucleons(target)
    if abs(probe) not in (12, 14, 16) or nucleons is None:
        return None
    z, n = nucleons
    a = z + n

    # Switches. GENIE tests the MiniBooNE flag first, then Sarita-Schwinger, else dipole.
    vector = "MiniBooNE" if xml["minibooneGV"] else "SaritaSchwinger" if xml["GVSaritaSchwinger"] else "Dipole"
    axial = "MiniBooNE" if xml["minibooneGA"] else "SaritaSchwinger" if xml["GASaritaSchwinger"] else "Dipole"
    profile = bs.Profile("BRS", vector, axial)
    if not (xml["BreitWignerWeight"] and xml["BreitWignerNorm"]):
        raise Unsupported(f"{owner}: the kernel always applies the normalised Breit-Wigner weight")
    integrator = xml.get("XSec-Integrator")
    if integrator is None or split_algorithm(integrator)[0] not in INTEGRATORS:
        raise Unsupported(f"{owner}: integrator {integrator} is not the W,Q2 resonance integral")
    # The cross-section algorithm reads this switch through its integrator's configuration.
    pauli = bool(xml.get("UsePauliBlockingForRES", tune.algorithm(integrator)["UsePauliBlockingForRES"])) and a > 1

    resonances = _resonances(tune, generator, current)
    species = []
    for hit, count in ((PROTON, z), (NEUTRON, n)):
        active = tuple(r for r in resonances if _contributes(current, probe, hit, r))
        if count and active:
            species.append((hit, count, active))
    if not species:
        return None

    # Nominal values, each from the algorithm that reads it in GENIE. A key keeps its XML
    # name unless this configuration overrides the value the algorithm's Default set sees.
    reference = {**SOURCE_DEFAULTS, **tune.algorithm(algorithm, "Default")}
    values = {key: xml[key] for key in bs.parameter_keys(current, profile) if key not in ("Wcut", "WeinbergAngle")}
    fixed = {}
    if xml["UseDRJoinScheme"]:
        values["Wcut"] = xml["Wcut"]
    else:
        fixed["Wcut"] = NO_JOIN_WCUT
    names = {key: key if value == reference.get(key) else f"{owner}:{key}" for key, value in values.items()}
    if current == "NC":
        # The mixing angle belongs to the helicity-amplitude models, which GENIE always
        # takes in their Default configuration.
        angles = {tune.algorithm(f"genie::RSHelicityAmplModelNC{s}", "Default")["WeinbergAngle"] for s in "pn"}
        if len(angles) != 1:
            raise Unsupported("Proton and neutron NC helicity models resolve different WeinbergAngle values")
        values["WeinbergAngle"] = angles.pop()
        names["WeinbergAngle"] = ("WeinbergAngle" if values["WeinbergAngle"] == xml.get("WeinbergAngle")
                                  else "genie::RSHelicityAmplModelNCp/Default:WeinbergAngle")

    fermi_names, ion, parametrized = {}, None, False
    if pauli:
        parametrized = bool(xml["RFG-UseParametrization"]) and a >= 6
        if not parametrized:
            table_name = xml["FermiMomentumTable"]
            table = _fermi_table(tune, table_name)
            _, ion = nuclear_general.table_fermi_momentum(table, nuclear_general.Target(a, z))
            for index, (hit, label) in enumerate(((PROTON, "p"), (NEUTRON, "n"))):
                if any(hit == used for used, _, _ in species):
                    fermi_names[index] = f"FermiMomentumTable/{table_name}:{label}@Pdg={ion}"
                    values[fermi_names[index]] = table[ion][index]
                    names[fermi_names[index]] = fermi_names[index]
            fermi_fixed = table[ion]

    # Rein-Sehgal uses GENIE's compiled Fermi constant, Berger-Sehgal the XML one.
    constants = rs.Constants() if rein_sehgal else rs.Constants(fermi_constant=float(xml["FermiConstant"]))
    nuclear = {}
    if rein_sehgal:
        tau = None
        if current == "CC" and abs(probe) == 16:
            if not xml["UseNuTauScalingFactors"]:
                raise Unsupported(f"{owner}: nu_tau without the NEUGEN reduction factors is not implemented")
            tau = _tau_reduction(probe)
        nuclear = dict(family="RS", blocked=pauli, tau=tau)
    kernel_keys = tuple(key for key in values if key not in fermi_names.values())
    nominal = {names[key]: float(value) for key, value in values.items()}
    nominal_counts = rs.normalization_counts({**{k: values[k] for k in rs.WIDTH_KEYS}}, constants)
    orders = _orders(accuracy)

    def sigma(parameters, energies):
        energies = jnp.atleast_1d(jnp.asarray(energies, dtype=jnp.float64))
        size = energies.shape[0]
        if size == 0:
            return jnp.zeros((0,))
        p = {key: jnp.asarray(parameters[names[key]], dtype=jnp.float64) for key in kernel_keys}
        p.update({key: jnp.asarray(value) for key, value in fixed.items()})
        # GENIE normalises each Breit-Wigner with a Simpson rule whose node count is a step
        # function of MaxNWidth*. The count is static in the compiled kernel: follow the
        # values while they are known, otherwise keep the nominal count.
        widths = {key: _concrete(p[key]) for key in rs.WIDTH_KEYS}
        counts = (nominal_counts if None in widths.values() or min(widths.values()) <= 0
                  else rs.normalization_counts(widths, constants))
        fermi = None
        if pauli and not parametrized:
            fermi = tuple(jnp.asarray(parameters[fermi_names[i]], dtype=jnp.float64) if i in fermi_names
                          else fermi_fixed[i] for i in (0, 1))
        padded = jnp.concatenate([energies, jnp.broadcast_to(energies[-1], ((-size) % CHUNK,))])
        chunks = []
        for start in range(0, padded.shape[0], CHUNK):
            chunk = padded[start:start + CHUNK]
            total = jnp.zeros(CHUNK)
            for hit, count, active in species:
                if pauli or rein_sehgal:
                    total = total + _blocked_total(current, probe, hit, a, z, ion, parametrized, active, profile,
                                                   counts, constants, orders, **nuclear)(
                                                       p, None if parametrized else fermi, chunk)
                else:
                    total = total + count * _free_total(current, probe, hit, active, profile, counts, constants,
                                                        orders)(p, chunk)
            chunks.append(total)
        return jnp.concatenate(chunks)[:size]

    notes = [
        "Sum over the tune's resonance list and struck nucleons of the W,Q2 integral for a nucleon at rest; "
        "a nucleus is Z*sigma_p + N*sigma_n as in GENIE, with no nuclear-model fold.",
        "Below about 0.45 GeV the official G18_10a_02_11a spline lies about 2% above this direct integral "
        "(more at its first knots), probably from GENIE's internal energy-cache spline, which is not emulated.",
        "MaxNWidth* set GENIE's Simpson node count for the Breit-Wigner normalisation: derivatives are taken "
        "inside the current count cell, and under jax.jit values outside the nominal cell return NaN.",
        "Derivatives with respect to Wcut and MaxNWidth* are undefined where two upper W limits coincide.",
    ]
    if rein_sehgal:
        notes[1] = ("Every target, free nucleons included (A=1), goes through models.res_nuclear_integrals: the "
                    "free-nucleon kernel models.res_weak.integral loses half of the Wcut boundary term of a resonance "
                    "whose mass equals Wcut (D13(1700) and D33(1700) at Wcut = 1.7 GeV), a 6% error in d sigma/d Wcut. "
                    "Below about 0.4 GeV GENIE's splines differ from this direct integral through its energy cache.")
        if abs(probe) == 16 and current == "CC":
            notes.append("CC nu_tau is multiplied by NEUGEN's energy-dependent reduction factor, read from GENIE's "
                         "data directory; it is zero below 4 GeV and has no parameters.")
    if pauli:
        notes.append("Pauli blocking uses the analytic factor at the " +
                     ("parametrized Fermi momentum (fixed)." if parametrized else "tabulated Fermi momentum.") +
                     " This configuration has not been compared with a GENIE spline.")
    if not xml["UseDRJoinScheme"]:
        notes.append("UseDRJoinScheme is false: no Wcut, as in GENIE.")

    # Lepton spectrum (docs/SPECTRA.md): the density folded over the nuclear state.
    from . import res_fold

    def inputs(parameters):
        p = {key: jnp.asarray(parameters[names[key]], dtype=jnp.float64) for key in kernel_keys}
        p.update({key: jnp.asarray(value) for key, value in fixed.items()})
        widths = {key: _concrete(p[key]) for key in rs.WIDTH_KEYS}
        counts = (nominal_counts if None in widths.values() or min(widths.values()) <= 0
                  else rs.normalization_counts(widths, constants))
        fermi = None
        if pauli and parametrized:
            fermi = tuple(nuclear_general.parameterized_fermi_momentum(nuclear_general.Target(a, z), neutron=flag)
                          for flag in (False, True))
        elif pauli:
            fermi = tuple(jnp.asarray(parameters[fermi_names[i]], dtype=jnp.float64) if i in fermi_names
                          else fermi_fixed[i] for i in (0, 1))
        return p, counts, fermi

    def species_totals(parameters, energy):
        """The total of each struck species (its nucleons counted) at one beam energy: what GENIE's splines add up to."""
        p, counts, fermi = inputs(parameters)
        chunk = jnp.full((CHUNK,), energy)
        out = []
        for hit, count, active in species:
            if pauli or rein_sehgal:
                out.append(_blocked_total(current, probe, hit, a, z, ion, parametrized, active, profile, counts, constants,
                                          orders, **nuclear)(p, None if parametrized else fermi, chunk)[0])
            else:
                out.append(count * _free_total(current, probe, hit, active, profile, counts, constants, orders)(p, chunk)[0])
        return jnp.stack(out)

    spectrum_raw, spectrum_event, spectrum_notes = res_fold.spectrum(
        tune, generator, probe, target, current=current, species=species, profile=profile, constants=constants,
        inputs=inputs, accuracy=accuracy, scanner=_scanner, family="RS" if rein_sehgal else "BSKLN",
        tau=nuclear.get("tau"), totals=species_totals if _scanner is None else None)    # a scanner fold is the state average only
    spectrum = spectrum_raw if spectrum_event is None else spectrum_event
    notes.extend(spectrum_notes)
    if pauli and spectrum is not None:
        notes.append("Spectrum: the Pauli factor multiplies the density of each nuclear state, as GENIE's XSec applies "
                     "it on a moved nucleon. No mainstream tune uses it; switched on in an XML overlay it follows the "
                     "scanner (validation/g18_01a/spectra_summary.json).")
    return Channel(name=generator, probe=probe, target=target, algorithm=owner, parameters=nominal,
                   sigma=sigma, differentiable=tuple(nominal), notes=tuple(notes), spectrum=spectrum,
                   spectrum_raw=None if spectrum_event is None else spectrum_raw)


def build_scanner_fold(tune, generator, probe, target, *, accuracy=1e-3, binding="shell"):
    """RES-CC or RES-NC with the spectrum of the scanner's nuclear fold, for comparisons with the scanner only.

    It differs from ``build`` on a correlated local Fermi gas, where the scanner
    keeps the whole SRC tail and binds the nucleon with ``binding``
    (fold_local_fgm.species); elsewhere it is the same channel.
    """
    if generator not in ("RES-CC", "RES-NC"):
        raise Unsupported(f"{generator} has no scanner-fold variant")
    return build(tune, generator, probe, target, accuracy=accuracy, _scanner=binding)
