"""QEL-CC with genie::LwlynSmithQELCCPXSec integrated by genie::NewQELXSec.

The differential cross section in the lepton-nucleon centre of mass is
integrated over the outgoing angles and averaged over the struck nucleon drawn
from the nuclear model, here genie::FGMBodekRitchie: a Fermi sphere up to the
tabulated Fermi momentum with the Bodek-Ritchie tail up to RFG-MomentumCutOff,
a constant removal energy, and Pauli blocking of recoils below the tabulated
Fermi momentum of the final nucleon species. GENIE takes the nucleon average
with 500 thrown nucleons per spline knot, which leaves about 0.7% of noise on
each knot; here it is a fixed quadrature.

Above IntegralNuclearInfluenceCutoffEnergy GENIE keeps a single nucleon at rest
(still bound, still Pauli blocked), which makes a step in the cross section at
that energy; the step is reproduced. A free nucleon is on shell and at rest.

The lepton spectrum is given as bin integrals (``spectrum_bins``): the same
nucleon average with the bin in lab lepton energy and cosine as limits of the
outgoing angles (models.nuclear_qel_lepton_bins), an elastic line for a
nucleon at rest.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from ...models import free_weak, free_weak_com, nuclear_general, nuclear_map
from ...models import nuclear_qel_com as com
from ...models import nuclear_qel_general as general
from ...models import nuclear_qel_local as local
from ...models import qel_form_factors
from ..api import Channel, Unsupported
from . import qe, qe_lines
from .qe_ahrens_fermi_gas import fermi_momentum, fermi_table

ALGORITHM = "genie::LwlynSmithQELCCPXSec"
BODEK_RITCHIE = "genie::FGMBodekRitchie"
RATE_KEYS = ("CabibboAngle", "QEL-CC-XSecScale")


def _rule(accuracy):
    """Quadrature orders: nucleon momentum (per panel between the Fermi surface,
    the Pauli edge and the tail cut), nucleon direction, outgoing cosine in the
    centre of mass. 8/8/16 is within 1e-4 of 16/16/32 from 0.3 to 20 GeV."""
    momentum, orientation, angular = (8, 8, 16) if accuracy >= 1e-3 else (16, 16, 32)
    return general.Rule(radius=2, momentum=momentum, orientation=orientation, angular=angular,
                        replacement=2, azimuth=orientation)


def build(tune, generator, probe, target, *, accuracy=1e-3):
    if generator != "QEL-CC":
        raise Unsupported(f"{generator} is not built by tunes.channels.qe_llewellyn_smith")
    a, z = qe._ion(target)
    neutrino = probe > 0
    # CC QE needs a neutrino on a neutron or an antineutrino on a proton.
    if abs(probe) not in qe.NEUTRINOS or (a - z if neutrino else z) == 0:
        return None
    algorithm, config = tune.model("QEL-CC")
    owner = f"{algorithm}/{config}"
    if algorithm != ALGORITHM:
        raise Unsupported(f"QEL-CC model {owner} is not Llewellyn-Smith")
    settings = tune.algorithm(algorithm, config)
    if settings["XSec-Integrator"] != "genie::NewQELXSec/Default":
        raise Unsupported(f"{owner} with integrator {settings['XSec-Integrator']} is not implemented")
    integrator = tune.algorithm(settings["XSec-Integrator"])
    if not integrator.get("AverageOverNucleons", True):
        raise Unsupported(f"{owner} with NewQELXSec AverageOverNucleons=false is not implemented")

    # Form factors: BBA07 vector, dipole axial, read through the LwlynSmithFFCC chain.
    nominal, names, ff_options = qe._form_factors(tune, settings)
    if ff_options["axial_model"] != "Dipole":
        raise Unsupported(f"{owner} with a {ff_options['axial_model']} axial form factor is not implemented")
    definition = qel_form_factors.Provider("LwlynSmithCC", "BBA07", "Dipole")
    groups = definition.parameter_keys()
    form_factors = qel_form_factors.nuclear_cc_provider(
        definition, pion_mass=free_weak.CHARGED_PION_MASS,
        pdg_proton_mass=free_weak.PROTON_MASS, pdg_neutron_mass=free_weak.NEUTRON_MASS)
    own, own_names = qe._collect(tune, owner, settings, RATE_KEYS)
    nominal.update(own)
    names.update(own_names)
    differentiable = list(nominal)

    def tree(values):
        out = {key: values[names[key]] for key in RATE_KEYS}
        out["form_factors"] = {group: {key: values[names[key]] for key in keys} for group, keys in groups.items()}
        return out

    hit, recoil = (2112, 2212) if neutrino else (2212, 2112)
    physics = dict(initial_mass=qe.NUCLEON_MASS[hit], final_mass=qe.NUCLEON_MASS[recoil],
                   lepton_mass=free_weak.LEPTON_MASSES[abs(probe)], gf=free_weak.FERMI_CONSTANT,
                   pion_mass=free_weak.CHARGED_PION_MASS, q2_min=free_weak.NATIVE_Q2_MIN,
                   form_factors=form_factors)

    if a == 1:
        order = 16 if accuracy >= 1e-3 else 32       # 16 is within 5e-5 of 64
        notes = [f"Free nucleon on shell and at rest; Q2 integral of the centre-of-mass cross section, "
                 f"Gauss-Legendre order {order} per panel."]

        def point(values, energy, **window):
            return free_weak_com.com_total(tree(values), energy, probe_pdg=probe, hit_pdg=hit, order=order,
                                           coordinate="log_q2", **window, **physics)

        # Lepton spectrum (docs/SPECTRA.md): an elastic line E'(cos); a bin holds the part of the Q2
        # integral inside both its E' and its cos range.
        @jax.jit
        def line(values, energy, e_edges, c_edges):
            lower, upper, defined = qe_lines.massive_window(energy, physics["initial_mass"], physics["final_mass"],
                                                            physics["lepton_mass"], e_edges, c_edges)
            is_open = upper > lower
            flat = jax.lax.map(lambda x: point(values, energy, q2_lower=x[0], q2_upper=x[1]),
                               (jnp.where(is_open, lower, 0.1).ravel(), jnp.where(is_open, upper, 0.2).ravel()), batch_size=16)
            return jnp.where(defined, jnp.where(is_open, flat.reshape(lower.shape), 0.0), jnp.nan)

        def spectrum_bins(parameters, energy, eprime_edges, cosine_edges):
            values = {name: jnp.asarray(parameters[name], dtype=jnp.float64) for name in nominal}
            return line(values, jnp.asarray(energy, jnp.float64), jnp.asarray(eprime_edges, jnp.float64),
                        jnp.asarray(cosine_edges, jnp.float64))

        notes.append("Spectrum: bin integrals only (spectrum_bins): the lepton of a nucleon at rest lies on the line "
                     "E'(cos). Within about 1 MeV of threshold the lab angle is not monotonic along the line and the "
                     "bins are undefined (NaN).")
        if neutrino:
            notes.append("Spectrum on a free neutron: the lepton takes up to M_n - M_p (1.3 MeV) more than the beam "
                         "energy; bins that stop at E' = E leave out the most forward part.")
    else:
        if a == 2:
            # Checked against gmkspl: helium-3 and heavier agree, deuterium comes out
            # 0.7% below GENIE at all energies. GENIE's deuterium total lacks both the
            # Pauli blocking and the q0 > 0 cut of heavier nuclei; why is not understood.
            raise Unsupported(f"{owner} on deuterium is not implemented (0.7% from GENIE)")
        binding = settings.get("IntegralNucleonBindingMode", "UseNuclearModel")
        if binding != "UseNuclearModel":
            raise Unsupported(f"{owner} with IntegralNucleonBindingMode={binding} is not implemented")
        model = tune.nuclear_model(target)
        nuclear_owner = f"{model[0]}/{model[1]}"
        if model[0] != BODEK_RITCHIE or tune.nuclear_model(None)[0] != BODEK_RITCHIE:
            raise Unsupported(f"{owner} is implemented for {BODEK_RITCHIE} only; the tune selects {nuclear_owner} "
                              f"(default {tune.nuclear_model(None)[0]})")
        registry = tune.algorithm(*model)
        if registry["RFG-UseParametrization"]:
            raise Unsupported(f"{nuclear_owner} with RFG-UseParametrization is not implemented")
        species = nuclear_general.Target(a, z, neutrino)
        child = nuclear_map.resolve_child(
            nuclear_map.Selection(nuclear_map.Algorithm(*model), "NuclearModel"), registry, species,
            global_fermi_table=registry["FermiMomentumTable"])

        # Removal energy: an XML entry for the listed nuclei, otherwise GENIE's
        # binding-energy formula, which has no XML key.
        nuclear_keys = ["RFG-MomentumCutOff"]
        if child.keys["removal"] in registry:
            nuclear_keys.append(child.keys["removal"])
        one, one_names = qe._collect(tune, nuclear_owner, registry, nuclear_keys)
        nominal.update(one)
        names.update(one_names)
        removal_keys = tuple(nuclear_keys[1:])
        differentiable += [names[key] for key in removal_keys]

        # Fermi momenta: the struck species shapes the momentum distribution,
        # the recoil species sets the Pauli edge (PauliBlocker reads its own table name).
        do_pauli = bool(settings.get("DoPauliBlocking", True))
        pauli_table_name = tune.algorithm(settings["PauliBlockerAlg"])["FermiMomentumTable"]
        hit_kf, hit_value, hit_row = fermi_momentum(tune, child.fermi_table, a, z, neutrino)
        pauli_kf, pauli_value, pauli_row = fermi_momentum(tune, pauli_table_name, a, z, not neutrino)
        nominal[hit_kf] = hit_value
        if do_pauli:
            nominal[pauli_kf] = pauli_value
            differentiable.append(pauli_kf)
        tables = fermi_table(tune, child.fermi_table), fermi_table(tune, pauli_table_name)

        vertex = tune.algorithm("genie::VertexGenerator", "Default")
        one, one_names = qe._collect(tune, owner, settings, ("IntegralNuclearInfluenceCutoffEnergy",))
        nominal.update(one)
        names.update(one_names)
        cutoff_name = names["IntegralNuclearInfluenceCutoffEnergy"]

        # With UseNuclearModel binding only the target mass and the removal
        # energy enter; the remnant and isobar masses of the other binding
        # modes are not used.
        mass = qe._ion_mass(target)
        medium = local.Medium(mass, mass, mass, qe.HBARC, qe.HBARC)
        spec = com.Spec(species, probe, binding, do_pauli)
        flags = general.NativeConfig(
            average_over_nucleons=True, pauli_local=False, momentum_partition="response",
            vertex_method="density" if vertex.get("VtxGenerationMethod", 1) == 1 else "uniform_volume")
        rule = _rule(accuracy)
        r0 = float(vertex["NUCL-R0"])      # the vertex is drawn but nothing here depends on it

        def point(values, energy, **lepton_bin):
            live = nuclear_map.with_xml(child, {key: values[names[key]] for key in nuclear_keys})
            hit_table, pauli_table = (dict(table) for table in tables)
            row = list(hit_table[hit_row])
            row[int(neutrino)] = values[hit_kf]
            hit_table[hit_row] = tuple(row)
            if do_pauli:
                row = list(pauli_table[pauli_row])
                row[int(not neutrino)] = values[pauli_kf]
                pauli_table[pauli_row] = tuple(row)
            controls = general.Controls(r0, values[cutoff_name])
            return general.integral(tree(values), live, medium, spec, energy, controls=controls, config=flags,
                                    rule=rule, table=hit_table, pauli_table=pauli_table, **lepton_bin, **physics).values[0]

        # Lepton spectrum (docs/SPECTRA.md): GENIE averages the struck nucleon, so only integrals over
        # lab-lepton regions are defined: the nucleon average of the total with the bin as limits.
        in_bin = jax.jit(lambda values, energy, bounds: point(values, energy, lepton_bin=bounds))

        def spectrum_bins(parameters, energy, eprime_edges, cosine_edges):
            values = {name: jnp.asarray(parameters[name], dtype=jnp.float64) for name in nominal}
            energy = jnp.asarray(energy, dtype=jnp.float64)
            e_edges, c_edges = jnp.asarray(eprime_edges, jnp.float64), jnp.asarray(cosine_edges, jnp.float64)
            return jnp.stack([jnp.stack([in_bin(values, energy, jnp.stack([e_edges[i], e_edges[i + 1], c_edges[j], c_edges[j + 1]]))
                                         for j in range(c_edges.shape[0] - 1)]) for i in range(e_edges.shape[0] - 1)])

        notes = [
            f"Fixed quadrature replaces GENIE's Monte Carlo nucleon average ({rule.momentum} momenta per panel, "
            f"{rule.orientation} directions, {rule.angular} cosines); a GENIE spline knot below {cutoff_name} "
            "carries about 0.7% of noise.",
            f"Step at {cutoff_name}={nominal[cutoff_name]:g} GeV: at or below it the nucleon is averaged over the "
            "nuclear model, above it GENIE uses one bound nucleon at rest. The cutoff has no derivative.",
            f"{hit_kf} and {names['RFG-MomentumCutOff']} have no derivative: GENIE tabulates the momentum "
            "distribution on a fixed 1 MeV grid and compares each grid point with them, so the cross section "
            "is a staircase in both.",
            "MomentumMax (default 4 GeV, not in the XML) only sets the range of that grid.",
            "Spectrum: bin integrals only (spectrum_bins). The nucleon average of the total with the bin in lepton "
            "energy and cosine as limits of the outgoing angles (models.nuclear_qel_lepton_bins); the bins of a "
            "partition of the lepton plane add up to the total.",
        ]

    run = qe._energy_loop(jax.jit(point))

    def sigma(parameters, energies):
        return run({name: jnp.asarray(parameters[name], dtype=jnp.float64) for name in nominal}, energies)

    return Channel(name="QEL-CC", probe=probe, target=target, algorithm=owner, parameters=nominal,
                   sigma=sigma, differentiable=tuple(differentiable), notes=tuple(notes), spectrum_bins=spectrum_bins)
