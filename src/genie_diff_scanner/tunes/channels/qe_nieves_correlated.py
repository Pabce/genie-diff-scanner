"""QEL-CC: genie::NievesQELCCPXSec on the correlated local Fermi gas.

This is the nuclear model of G24_20i and AR23_20i,
genie::LocalFGM/SpectralFunctionLikeWithCorrelation: a local Fermi gas whose
removal energy depends on the nucleon momentum (LFG-MomentumDependentErmv),

    E_removal = T_Fermi(r) + RFG-NucRemovalE - T(p),

with a fraction SRC-Fraction of the nucleons moved to a 1/p^2 tail between the
local Fermi momentum and LFG-MomentumCutOff, and nucleons of negative removal
energy thrown again (LFG-ForcePositiveErmv). The rejection keeps only the part
of the tail just above the Fermi surface, where T(p) - T_Fermi is below the
removal offset.

The cross section is integrated as in tunes.channels.qe (genie::NewQELXSec with
a fixed quadrature in place of GENIE's Monte Carlo nucleon average), with one
difference. At each radius the accepted nucleons are a Fermi-sphere part and a
tail part, mixed with a weight that is a known rational function of
SRC-Fraction and LFG-MomentumCutOff. The two parts are integrated separately,
each with its own momentum nodes, and mixed afterwards. A single Gauss rule
for the mixture moves its nodes with SRC-Fraction across kinks of the
response; its error (up to 1e-3 of the total) then changes with SRC-Fraction
about as fast as the 4e-3 effect of the tail itself, and its slope was 20%
off, with autodiff another 15% from that.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from ...models import elastic_form_factors, free_weak, nuclear_coulomb, nuclear_general, nuclear_map
from ...models import nuclear_measure
from ...models import nuclear_nieves_total as nieves
from ...models import nuclear_qel_com as com
from ..api import Channel, Unsupported
from . import qe

CORRELATED_FLAGS = ("LFG-MomentumDependentErmv", "LFG-ForcePositiveErmv", "LFG-UseMBDistForNegativeErmv")


def selected(tune, target):
    """Whether the tune's nuclear model for this target is a LocalFGM with a
    correlated tail or a momentum-dependent removal energy."""
    model = tune.nuclear_model(target)
    if model[0] != "genie::LocalFGM":
        return False
    registry = tune.algorithm(*model)
    return bool(any(registry.get(flag, False) for flag in CORRELATED_FLAGS) or registry.get("SRC-Fraction", 0.) != 0.)


def _rule(accuracy):
    """(radial panels, orders for the nuclear average, orders at the centre).

    Orders as in tunes.channels.qe._nieves_rule; the momentum order applies to
    the sphere and to the tail separately. Measured on argon against the finer
    rule: three nucleon directions leave 2e-3 at 2 GeV, four leave 5e-4; twelve
    cosines leave 3e-3 for the nucleon at rest above the cutoff, sixteen leave
    nothing, and there a finer rule costs nothing.
    """
    if accuracy >= 1e-3:
        average = dict(radius=4, momentum=3, orientation=4, cosine=12, azimuth=12,
                       cosine_scan=6, rpa_scan=6, literal_coulomb=True,
                       forward_q2_cuts=qe.FORWARD_Q2_CUTS)
        return 4, average, dict(average, momentum=4, cosine=16, azimuth=16, cosine_scan=8, rpa_scan=8)
    average = dict(radius=8, momentum=4, orientation=4, cosine=16, azimuth=16,
                   cosine_scan=8, rpa_scan=8, literal_coulomb=True,
                   forward_q2_cuts=qe.FORWARD_Q2_CUTS)
    return 4, average, dict(average, momentum=6, cosine=24, azimuth=24, cosine_scan=12, rpa_scan=12)


def _solved_z_expansion(ff, options):
    """Z-expansion coefficients with the Q^-4 sum rules already solved.

    GENIE solves the four sum rules once, when it is configured. The form-factor
    kernel solves them (a 5x5 linear system) at every point of the integrand,
    which is five times the cost of the rest. Solving them here and passing the
    full coefficient list with the sum rules switched off gives the same form
    factor, still as a live function of QEL-Z_A1.., QEL-FA0, QEL-T0, QEL-Tcut.
    """
    if options["axial_model"] != "ZExp" or not options["q4_limit"]:
        return ff, options
    kmax = options["kmax"]
    full = elastic_form_factors.z_coefficients(
        jnp.stack([ff[f"QEL-Z_A{k}"] for k in range(1, kmax + 1)]),
        ff["QEL-FA0"], ff["QEL-T0"], ff["QEL-Tcut"], q4_limit=True)
    solved = {f"QEL-Z_A{kmax + j}": full[kmax + j] for j in range(1, 5)}
    return {**ff, **solved}, dict(options, kmax=kmax + 4, q4_limit=False)


def _tail_share(child, radius, mass, hbarc, fraction):
    """Share of the accepted nucleons at one radius that belong to the tail.

    GENIE fills a histogram with (1 - f) * sphere + f * tail and keeps the part
    with a non-negative removal energy. With S and T the kept raw contents of
    the sphere and of the tail for f = 0 and f = 1, the share is
    f T / ((1 - f) S + f T). T carries LFG-MomentumCutOff through the tail's
    normalisation 1 / (1/kF - 1/cutoff), smoothly as long as the kept part ends
    below the cutoff.
    """
    momentum, removal = child.parameters.momentum, child.parameters.removal
    kf = nuclear_general.local_fermi_momentum(radius, child.target, hbarc=hbarc)

    def kept(part):
        histogram = nuclear_general.local_histogram(momentum._replace(src_fraction=jnp.asarray(part)), kf, child.spec)
        accepted = nuclear_general.positive_removal_histogram(histogram, kf, mass, removal, momentum_dependent=True)[3]
        content = histogram.normalization * accepted
        return jnp.where(histogram.valid & jnp.isfinite(content), content, 0.)

    sphere, tail = (1. - fraction) * kept(0.), fraction * kept(1.)
    total = sphere + tail
    return jnp.where(total > 0., tail / jnp.where(total > 0., total, 1.), 0.)


def build(tune, generator, probe, target, *, accuracy=1e-3):
    if generator != "QEL-CC":
        raise Unsupported(f"{generator} is not built by tunes.channels.qe_nieves_correlated")
    a, z = qe._ion(target)
    neutrino = probe > 0
    if abs(probe) not in qe.NEUTRINOS or (a - z if neutrino else z) == 0:
        return None
    if a == 1:
        return qe._build_cc(tune, probe, target, accuracy)       # free nucleon: no nuclear model
    algorithm, config = tune.model("QEL-CC")
    owner = f"{algorithm}/{config}"
    if algorithm != "genie::NievesQELCCPXSec":
        raise Unsupported(f"QEL-CC model {owner} is not built by tunes.channels.qe_nieves_correlated")
    settings = tune.algorithm(algorithm, config)
    if settings["XSec-Integrator"] != "genie::NewQELXSec/Default":
        raise Unsupported(f"{owner} with integrator {settings['XSec-Integrator']} is not implemented")
    if "QvalueShifterAlg" in settings:
        raise Unsupported(f"{owner} with a Q-value shifter is not implemented")
    if settings.get("PrintDebugData", False):
        raise Unsupported(f"{owner} with PrintDebugData (averaged-tensor debug branch) is not implemented")
    binding = settings.get("IntegralNucleonBindingMode", "UseNuclearModel")
    if binding != "UseNuclearModel":
        raise Unsupported(f"{owner} with IntegralNucleonBindingMode={binding} is not implemented")

    model = qe._local_fermi_gas(tune, target, owner)
    nuclear_owner = f"{model[0]}/{model[1]}"
    registry = tune.algorithm(*model)
    fraction = float(registry.get("SRC-Fraction", 0.))
    if not (registry.get("LFG-MomentumDependentErmv", False) and registry.get("LFG-ForcePositiveErmv", False)
            and 0. < fraction < 1.):
        raise Unsupported(f"{owner} with {nuclear_owner}: of the correlated LocalFGM configurations only "
                          "LFG-MomentumDependentErmv and LFG-ForcePositiveErmv both true with 0 < SRC-Fraction < 1 "
                          "is implemented")

    nominal, names, ff_options = qe._form_factors(tune, settings)
    ff_keys = tuple(names)
    own, own_names = qe._collect(tune, owner, settings, ("CabibboAngle", "QEL-CC-XSecScale"))
    nominal.update(own)
    names.update(own_names)
    ff_keys += ("CabibboAngle", "QEL-CC-XSecScale")
    differentiable = [names[k] for k in ff_keys]

    species = nuclear_general.Target(a, z, neutrino)
    child = nuclear_map.resolve_child(
        nuclear_map.Selection(nuclear_map.Algorithm(*model), "NuclearModel"), registry, species,
        global_fermi_table=registry.get("FermiMomentumTable", "Default"))
    removal_key = child.keys["removal"]
    nuclear_keys = ["SRC-Fraction", "LFG-MomentumCutOff"]
    if removal_key in registry:              # otherwise GENIE's binding-energy formula, no XML key
        nuclear_keys.append(removal_key)
    one, name = qe._collect(tune, nuclear_owner, registry, nuclear_keys)
    nominal.update(one)
    names.update(name)
    control_keys = ["NUCL-R0", "IntegralNuclearInfluenceCutoffEnergy"]
    if "CoulombScale" in settings:
        control_keys.append("CoulombScale")
    one, name = qe._collect(tune, owner, settings, control_keys)
    nominal.update(one)
    names.update(name)
    cutoff_name = names["IntegralNuclearInfluenceCutoffEnergy"]
    differentiable += [names[k] for k in ("SRC-Fraction", "LFG-MomentumCutOff")]

    hit, recoil = (2112, 2212) if neutrino else (2212, 2112)
    hit_mass = qe.NUCLEON_MASS[hit]
    physics = dict(gf=free_weak.FERMI_CONSTANT, pion_mass=free_weak.CHARGED_PION_MASS,
                   q2_min=free_weak.NATIVE_Q2_MIN, initial_mass=hit_mass,
                   final_mass=qe.NUCLEON_MASS[recoil], lepton_mass=free_weak.LEPTON_MASSES[abs(probe)])
    panels, orders, centre = _rule(accuracy)
    orders, centre = nieves.Rule(**orders), nieves.Rule(**centre)
    spec = com.Spec(species, probe, binding, bool(settings.get("DoPauliBlocking", True)))
    nucleus_mass = qe._ion_mass(target)
    switches = dict(do_rpa=bool(settings.get("RPA", True)), do_coulomb=bool(settings.get("Coulomb", True)),
                    coulomb_rmax_mode=settings.get("RmaxMode", "VertexGenerator"))
    averaged = nieves.NativeConfig(**switches)
    one_state = nieves.NativeConfig(average_over_nucleons=False, **switches)
    parts = jnp.asarray([0., 1.])            # SRC-Fraction of the sphere alone and of the tail alone

    def point(values, energy, **bins):
        ff, options = _solved_z_expansion({key: values[names[key]] for key in ff_keys}, ff_options)
        r0 = values[names["NUCL-R0"]]
        scale = values[names["CoulombScale"]] if "CoulombScale" in names else 1.
        cutoff_energy = values[cutoff_name]
        controls = nieves.Controls(r0, cutoff_energy, nuclear_coulomb.Parameters(r0, scale, qe.ALPHA, qe.HBARC))
        live = nuclear_map.with_xml(child, {key: values[names[key]] for key in nuclear_keys if key != "SRC-Fraction"})
        fraction = values[names["SRC-Fraction"]]
        removal = live.parameters.removal

        def part_of(which):
            return nuclear_map.with_xml(live, {"SRC-Fraction": which})

        def mix(share, sphere, tail):
            # A part with no weight may be undefined (an empty histogram); keep it out.
            return jnp.where(share < 1., (1. - share) * sphere, 0.) + jnp.where(share > 0., share * tail, 0.)

        def over_the_nucleus(_):
            state = com.State(jnp.zeros(3), removal, nucleus_mass, 0., 0., 0., 0., 0.)
            vertex = nieves.generated_vertex_rule(live, controls, averaged, orders, hit_mass, radial_panels=panels)
            count = vertex.radius.shape[0]

            def piece(item):                 # one radius of one part, already times its vertex weight
                index, which = item
                return nieves.integral(ff, state, spec, energy, config=averaged, controls=controls, rule=orders,
                                       child=part_of(which), radial_panels=panels, _radial_part=(index, 1),
                                       **bins, **options, **physics).values[0]

            index = jnp.tile(jnp.arange(count), 2)
            values_ = jax.lax.map(piece, (index, jnp.repeat(parts, count)))
            share = jax.vmap(lambda radius: _tail_share(live, radius, hit_mass, qe.HBARC, fraction))(vertex.radius)
            active = vertex.weights > 0.
            return jnp.sum(jnp.where(active, mix(share, values_[:count], values_[count:]), 0.))

        def at_the_centre(_):
            # Above the cutoff GENIE keeps a nucleon at rest at the centre with the removal
            # energy of one thrown momentum; this is the mean over that momentum.
            def part(which):
                rule = nuclear_measure.conditional_rule(part_of(which), jnp.asarray(0.), mass=hit_mass,
                                                        nucleus_mass=nucleus_mass, order=centre.momentum, hbarc=qe.HBARC)

                def node(item):
                    state = com.State(jnp.zeros(3), item[0], nucleus_mass, 0., 0., 0., 0., 0.)
                    value = nieves.integral(ff, state, spec, energy, config=one_state, controls=controls, rule=centre,
                                            child=live, fixed_radius=0., **bins, **options, **physics).values[0]
                    return jnp.where(item[1] > 0., item[1] * value, 0.)

                return jnp.sum(jax.lax.map(node, (rule.removal, rule.weights)))

            share = _tail_share(live, jnp.asarray(0.), hit_mass, qe.HBARC, fraction)
            return mix(share, part(parts[0]), part(parts[1]))

        return jax.lax.cond(energy > cutoff_energy, at_the_centre, over_the_nucleus, None)

    kernel = jax.jit(point)
    run = qe._energy_loop(kernel)

    def sigma(parameters, energies):
        return run({name: jnp.asarray(parameters[name], dtype=jnp.float64) for name in nominal}, energies)

    # Lepton spectrum (docs/SPECTRA.md): GENIE averages the struck nucleon (NewQELXSec), so only
    # integrals over lab-lepton regions are defined; the same integral with the bin as limits.
    in_bin = jax.jit(lambda values, energy, bounds: point(values, energy, energy_bin=(bounds[0], bounds[1]),
                                                           cosine_bin=(bounds[2], bounds[3])))

    def spectrum_bins(parameters, energy, eprime_edges, cosine_edges):
        values = {name: jnp.asarray(parameters[name], dtype=jnp.float64) for name in nominal}
        energy = jnp.asarray(energy, dtype=jnp.float64)
        e_edges, c_edges = jnp.asarray(eprime_edges, jnp.float64), jnp.asarray(cosine_edges, jnp.float64)
        return jnp.stack([jnp.stack([in_bin(values, energy, jnp.stack([e_edges[i], e_edges[i + 1], c_edges[j], c_edges[j + 1]]))
                                     for j in range(c_edges.shape[0] - 1)]) for i in range(e_edges.shape[0] - 1)])

    notes = (
        f"Fixed quadrature replaces GENIE's Monte Carlo nucleon average ({panels}x{orders.radius} radii, "
        f"{orders.momentum} momenta each for the Fermi sphere and for the tail, {orders.orientation} directions, "
        f"{orders.cosine}x{orders.azimuth} angles per panel).",
        "Sphere and tail are integrated separately and mixed with the accepted share of the tail at each radius, "
        "so SRC-Fraction and LFG-MomentumCutOff enter through that share only (LFG-MomentumCutOff also where "
        "it would cut into the accepted tail).",
        f"Step at {cutoff_name}={nominal[cutoff_name]:g} GeV: at or below it the nucleon is averaged over the "
        "nucleus; above it GENIE keeps one nucleon at rest at the centre, with the removal energy of a single "
        "thrown momentum, and this channel takes the mean over that momentum. The cutoff has no derivative.",
        f"{names['NUCL-R0']} sets both the vertex range and the Coulomb radius; its derivative is not "
        "exposed because the vertex law is clipped by GENIE's rejection envelope.",
        "The removal-energy offset RFG-NucRemovalE of the nuclear model is a parameter without a declared "
        "gradient. The total is smooth in it (finite differences agree over steps from 1e-7 to 1e-3 GeV) but "
        "autodiff is 0.05 to 0.7% away, depending on the energy, already for the Fermi sphere alone: at "
        "isolated nucleon states (one of 240 on carbon at 0.8 GeV) the derivative of the angular integral "
        "with respect to the removal energy is wrong by tens of percent, flipping between two values as the "
        "removal energy changes, while its value stays smooth. Finer bracket scans move this to other states.",
        "No FermiMomentumTable entry enters: with LocalFGM, Pauli blocking and RPA use the local Fermi momentum "
        "of the density. LFG-MomentumMax only sets the histogram range, and the SRC-Ermv keys are read only "
        "without LFG-ForcePositiveErmv.",
        "GENIE's own spline is not available at nominal settings for this nuclear model: its adaptive angular "
        "integral does not converge within gsl-max-eval for the thrown nucleons.",
        "Spectrum: bin integrals only (spectrum_bins). The nucleon average of the total, sphere and tail, with the "
        "bin in lepton energy and cosine as integration limits.",
    )
    return Channel(name="QEL-CC", probe=probe, target=target, algorithm=owner, parameters=nominal,
                   sigma=sigma, differentiable=tuple(differentiable), notes=notes, spectrum_bins=spectrum_bins)
