"""QEL-NC in a nucleus for tunes whose nuclear model is not the local Fermi gas.

genie::AhrensNCELPXSec is integrated over Q2 for a nucleon at rest
(genie::QELXSec), times the number of struck nucleons and the Fermi-gas
suppression factor R(Q2; kF). GENIE asks the tune's default nuclear model for
its type: for genie::LocalFGM the Fermi momentum is the local one (built in
tunes.channels.qe); for every other model (Bodek-Ritchie, the spectral
functions) it is the entry of the nucleus in the Fermi momentum table named
"Default", with the tail cut at 0.5 GeV. Both the table name and the cut are
literals in AhrensNCELPXSec::XSec, not XML settings.

The table entries are parameters of the channel. They are named
``FermiMomentumTable/<table>:kf-p@Pdg=<ion>`` and ``...:kf-n@Pdg=<ion>``, where
<ion> is the table row GENIE picks (the nucleus itself, or the row closest in Z).
"""
from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp

from ...models import free_weak, nuclear_elastic, nuclear_general
from ...numerics.moving_boundary import gauss_legendre
from ..api import Channel, Unsupported
from . import qe, qe_lines

AHRENS = "genie::AhrensNCELPXSec"
SUPPRESSION_TABLE = "Default"          # literal in AhrensNCELPXSec::XSec


@lru_cache(maxsize=None)
def _table(path, name):
    with open(path, "rb") as stream:
        return nuclear_general.load_fermi_table_bytes(stream.read(), name)


def fermi_table(tune, name):
    """{ion code: (kF proton, kF neutron)} of one table of FermiMomentumTables.xml, GeV."""
    return _table(str(tune.file("FermiMomentumTables.xml")), name)


def fermi_momentum(tune, table_name, a, z, neutron):
    """(parameter name, value, table row) of the entry FermiMomentumTable::FindClosestKF returns."""
    table = fermi_table(tune, table_name)
    value, row = nuclear_general.table_fermi_momentum(table, nuclear_general.Target(a, z, neutron))
    return f"FermiMomentumTable/{table_name}:kf-{'n' if neutron else 'p'}@Pdg={row}", float(value), row


def uses_table(tune):
    """True when GENIE's QE suppression reads the Fermi momentum table: the
    tune's default nuclear model (the one queried with an empty target) is not LocalFGM."""
    return tune.nuclear_model(None)[0] != "genie::LocalFGM"


def hit_totals(tune, probe, target, accuracy=1e-3):
    """The proton and neutron parts of the nuclear NC elastic total, separately.

    Returns (owner, nominal parameters, kernel, notes) where
    ``kernel(values, energy)`` gives {2212: sigma_p, 2112: sigma_n} in GeV^-2 per
    nucleus, each already times the number of that nucleon in the target.
    """
    a, z = qe._ion(target)
    algorithm, config = tune.model("QEL-NC")
    owner = f"{algorithm}/{config}"
    if algorithm != AHRENS:
        raise Unsupported(f"QEL-NC model {owner} is not implemented (Ahrens only)")
    settings = tune.algorithm(algorithm, config)
    if settings["XSec-Integrator"].split("/")[0] != "genie::QELXSec":
        raise Unsupported(f"{owner} with integrator {settings['XSec-Integrator']} is not implemented")
    if a <= 2 or not uses_table(tune):
        raise Unsupported(f"{owner} with the tabulated Fermi momentum needs A > 2 and a default nuclear "
                          f"model other than genie::LocalFGM")
    nominal, names = qe._collect(tune, owner, settings, free_weak.AHRENS_KEYS)
    # Panels are split at the joins of the suppression factor and at the dipole
    # scales: 8 nodes per panel are within 1e-6 of 16.
    rule = gauss_legendre(8 if accuracy >= 1e-3 else 16)
    hits = []
    for hit, count, neutron in ((2212, z, False), (2112, a - z, True)):
        if count > 0:
            name, value, _ = fermi_momentum(tune, SUPPRESSION_TABLE, a, z, neutron)
            nominal[name] = value
            mass = qe.NUCLEON_MASS[hit]
            profile = nuclear_elastic.Profile(nuclear_general.Target(a, z, neutron), probe, "table", mass, 0.,
                                              free_weak.NATIVE_Q2_MIN, free_weak.FERMI_CONSTANT)
            hits.append((hit, name, mass, profile))

    def kernel(values, energy, window=None):
        """{hit: GeV^-2 per nucleus}. ``window(mass)`` -> (lower, upper) restricts the Q2 integral of each hit."""
        p = {key: values[names[key]] for key in free_weak.AHRENS_KEYS}
        out = {2212: jnp.zeros(()), 2112: jnp.zeros(())}
        for hit, name, mass, profile in hits:
            # gmkspl leaves the struck nucleon on shell and at rest.
            state = nuclear_elastic.from_lab(energy, jnp.array([0., 0., 0., mass]), 0., lepton_mass=0.)
            bounds = {} if window is None else dict(zip(("lower", "upper"), window(mass)))
            out[hit] = nuclear_elastic.integral(p, state, profile, rule, hbarc=qe.HBARC,
                                                fermi_momentum=values[name], **bounds).value
        return out

    notes = (f"Q2 integral for a nucleon at rest, Gauss-Legendre order {len(rule.nodes)} per panel, times the "
             f"Fermi-gas suppression at the Fermi momentum of table '{SUPPRESSION_TABLE}' (tail cut at 0.5 GeV); "
             "table name and cut are literals in GENIE's Ahrens model.",)
    return owner, nominal, kernel, notes


def build(tune, generator, probe, target, *, accuracy=1e-3):
    if generator != "QEL-NC":
        raise Unsupported(f"{generator} is not built by tunes.channels.qe_ahrens_fermi_gas")
    if abs(probe) not in qe.NEUTRINOS:
        return None
    a, _ = qe._ion(target)
    if a <= 2 or not uses_table(tune):
        return qe._build_nc(tune, probe, target, accuracy)      # free nucleon, deuterium, local Fermi gas
    owner, nominal, kernel, notes = hit_totals(tune, probe, target, accuracy)
    run = qe._energy_loop(jax.jit(lambda values, energy: sum(kernel(values, energy).values())))

    def sigma(parameters, energies):
        return run({name: jnp.asarray(parameters[name], dtype=jnp.float64) for name in nominal}, energies)

    # Lepton spectrum (docs/SPECTRA.md): the outgoing neutrino of a nucleon at rest lies on a line
    # E'(cos); a bin holds the part of the Q2 integral inside both its E' and its cos range.
    def one_bin(values, energy, edges):
        def window(mass):
            lower, upper = qe_lines.massless_window(energy, mass, edges[:2], edges[2:])
            is_open = upper[0, 0] > lower[0, 0]
            return jnp.where(is_open, lower[0, 0], 0.1), jnp.where(is_open, upper[0, 0], 0.1)
        return sum(kernel(values, energy, window).values())

    @jax.jit
    def line(values, energy, e_edges, c_edges):
        low_e, low_c = jnp.meshgrid(e_edges[:-1], c_edges[:-1], indexing="ij")
        high_e, high_c = jnp.meshgrid(e_edges[1:], c_edges[1:], indexing="ij")
        edges = jnp.stack([low_e.ravel(), high_e.ravel(), low_c.ravel(), high_c.ravel()], axis=1)
        return jax.lax.map(lambda one: one_bin(values, energy, one), edges, batch_size=16).reshape(low_e.shape)

    def spectrum_bins(parameters, energy, eprime_edges, cosine_edges):
        values = {name: jnp.asarray(parameters[name], dtype=jnp.float64) for name in nominal}
        return line(values, jnp.asarray(energy, jnp.float64), jnp.asarray(eprime_edges, jnp.float64),
                    jnp.asarray(cosine_edges, jnp.float64))

    notes = tuple(notes) + ("Spectrum: bin integrals only (spectrum_bins). The outgoing neutrino of a nucleon at rest, "
                            "the state of the total, lies on the elastic line E'(cos).",)
    return Channel(name="QEL-NC", probe=probe, target=target, algorithm=owner, parameters=nominal,
                   sigma=sigma, differentiable=tuple(nominal), notes=notes, spectrum_bins=spectrum_bins)
