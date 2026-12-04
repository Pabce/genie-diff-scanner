"""genie::EmpiricalMECPXSec2015: MEC as a fixed fraction of the quasi-elastic total.

GENIE's spline for this model does not integrate a MEC cross section. For each
nucleon cluster it takes the total of the tune's own quasi-elastic model on the
same nucleus at the same energy and scales it:

MEC-CC  EmpiricalMEC-FracCCQE x (N/6)^(APower-1) x sigma(QEL-CC), shared between
        the pn cluster (FracPN_CC) and nn (neutrinos) or pp (antineutrinos).
        The N/6 factor applies for A >= 12, to antineutrinos as well.
MEC-NC  EmpiricalMEC-FracNCQE x (A/12)^(APower-1) x (Z sigma_p + N sigma_n)/A,
        with sigma_p, sigma_n the proton and neutron parts of QEL-NC in the
        nucleus (each already times its nucleon count), shared between pn
        (FracPN_NC) and nn, pp.

The quasi-elastic totals come from the QEL-CC and QEL-NC builders of whatever
model the tune selects, so every parameter of those channels is a parameter
here under the same name. MEC-NC with the local Fermi gas stays in tunes.channels.mec.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from ...core.contracts import Target
from ...models import mec_empirical
from ..api import Channel, Unsupported
from . import mec, mec_empirical_fold, qe, qe_ahrens_fermi_gas

EMPIRICAL = mec.EMPIRICAL
CLUSTERS = ("nn", "pn", "pp")


def _settings(tune, generator, config, current):
    """{parameter name: value} and {XML key: name} of the empirical rate and shape keys."""
    settings = tune.algorithm(EMPIRICAL, config)
    owner = f"{EMPIRICAL}/{config}"
    if settings.get("IntegrateForReweighting", False):
        raise Unsupported(f"{owner} integrates its W,Q2 shape directly (IntegrateForReweighting)")
    # Without the cluster code in the interaction GENIE's empirical model finds
    # no cluster fraction and returns zero.
    lister = tune.algorithm(tune.algorithm("genie::EventGenerator", generator)["ILstGen"])
    if not lister["SetDiNucleonCode"]:
        raise Unsupported(f"{owner} needs MECInteractionListGenerator SetDiNucleonCode=true")
    rate_keys = tuple(sorted(mec_empirical.rate_keys(current)))
    names, nominal = {}, {}
    for key in rate_keys + tuple(sorted(mec_empirical.SHAPE_KEYS)):
        names[key] = mec._public_key(tune, owner, key, settings[key])
        nominal[names[key]] = settings[key]
    return owner, nominal, names, rate_keys


def build(tune, generator, probe, target, *, accuracy=1e-3):
    if generator not in ("MEC-CC", "MEC-NC"):
        raise Unsupported(f"{generator} is not a MEC generator")
    a, z = (target // 10) % 1000, (target // 10000) % 1000
    # MECInteractionListGenerator makes nothing below A = 4, and only neutrinos
    # have weak MEC interactions.
    if abs(probe) not in (12, 14, 16) or target < 1000000000 or a < 4:
        return None
    algorithm, config = tune.model(generator)
    if algorithm != EMPIRICAL:
        raise Unsupported(f"{generator} model {algorithm}/{config} is not the empirical MEC model")
    if generator == "MEC-CC":
        return _charged_current(tune, config, probe, target, a, z, accuracy)
    if not qe_ahrens_fermi_gas.uses_table(tune):
        return mec._empirical_nc(tune, config, probe, target, a, z, accuracy)
    return _neutral_current(tune, config, probe, target, a, z, accuracy)


def _charged_current(tune, config, probe, target, a, z, accuracy):
    owner, nominal, names, rate_keys = _settings(tune, "MEC-CC", config, "CC")
    child = qe.build(tune, "QEL-CC", probe, target, accuracy=accuracy)
    if child is None:
        return None
    clash = set(nominal) & set(child.parameters)
    if clash:
        raise Unsupported(f"{owner} and {child.algorithm} both define {sorted(clash)}")
    nucleus = Target(target, a, z)

    def sigma(parameters, energies):
        rates = {key: jnp.asarray(parameters[names[key]], dtype=jnp.float64) for key in rate_keys}
        # Clusters GENIE does not make for this probe (pp for neutrinos, nn for antineutrinos) get zero.
        factor = sum(mec_empirical.rate_factor(rates, target=nucleus, probe=probe, current="CC",
                                               cluster=cluster).value for cluster in CLUSTERS)
        return factor * child.sigma({key: parameters[key] for key in child.parameters}, energies)

    notes = (
        f"Normalised to the tune's QEL-CC total ({child.algorithm}) on the same nucleus: EmpiricalMEC-FracCCQE "
        "times (N/6)^(APower-1) for A >= 12. Parameters without a derivative in QEL-CC have none here.",
        "EmpiricalMEC-FracPN_CC splits the rate between clusters and cancels in their sum; EmpiricalMEC-Mq2d, "
        "-Mass and -Width shape only the W,Q2 distribution. The total does not depend on these four, so their "
        "derivative is exactly zero.",
    ) + tuple(child.notes)
    channel = Channel("MEC-CC", probe, target, owner, {**child.parameters, **nominal}, sigma,
                      differentiable=tuple(child.differentiable) + tuple(nominal), notes=notes)
    return mec_empirical_fold.attach(channel, tune, "MEC-CC", probe, target, names=names, rate_keys=rate_keys,
                                     accuracy=accuracy)


def _neutral_current(tune, config, probe, target, a, z, accuracy):
    owner, nominal, names, rate_keys = _settings(tune, "MEC-NC", config, "NC")
    elastic_owner, elastic, kernel, elastic_notes = qe_ahrens_fermi_gas.hit_totals(tune, probe, target, accuracy)
    nucleus = Target(target, a, z)

    @jax.jit
    def total(values, rates, energy):
        # GENIE builds a fresh elastic interaction for each nucleon species
        # and weights the two totals by Z/A and N/A.
        parts = kernel(values, energy)
        return sum(mec_empirical.combine_selected_qe(rates, target=nucleus, probe=probe, current="NC",
                                                     cluster=cluster, proton_total=parts[2212],
                                                     neutron_total=parts[2112]).value for cluster in CLUSTERS)

    def sigma(parameters, energies):
        values = {name: jnp.asarray(parameters[name], dtype=jnp.float64) for name in elastic}
        rates = {key: jnp.asarray(parameters[names[key]], dtype=jnp.float64) for key in rate_keys}
        energies = jnp.atleast_1d(jnp.asarray(energies, dtype=jnp.float64))
        return jnp.stack([total(values, rates, energy) for energy in energies]) if energies.size else energies

    notes = (
        f"Normalised to {elastic_owner}: (Z sigma_p + N sigma_n)/A times EmpiricalMEC-FracNCQE times "
        "(A/12)^(APower-1) for A >= 12.",
        "EmpiricalMEC-FracPN_NC splits the rate between clusters and cancels in their sum; EmpiricalMEC-Mq2d, "
        "-Mass and -Width shape only the W,Q2 distribution. The total does not depend on these four, so their "
        "derivative is exactly zero.",
    ) + tuple(elastic_notes)
    channel = Channel("MEC-NC", probe, target, owner, {**elastic, **nominal}, sigma,
                      differentiable=tuple(elastic) + tuple(nominal), notes=notes)
    return mec_empirical_fold.attach(channel, tune, "MEC-NC", probe, target, names=names, rate_keys=rate_keys,
                                     accuracy=accuracy)
