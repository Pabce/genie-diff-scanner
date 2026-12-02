"""MEC-CC with genie::SuSAv2MECPXSec (G21_11a, G24_20i, AR23_20i).

GENIE holds one inclusive two-particle-two-hole hadron tensor, for carbon,
tabulated in energy transfer q0 and momentum transfer q3. Contracted with the
lepton tensor it gives d2sigma/dT dcos of the outgoing lepton, and the total
is that integrated over the lepton rectangle of genie::MECXSec:

    every T and cos                                           for E <  NSV-Q3Max
    p_lepton >= E - Q3Max  and  cos >= sqrt(1 - (Q3Max/E)^2)  for E >= NSV-Q3Max

The rectangle contains every q3 <= Q3Max and some more, so NSV-Q3Max is not a
cut on q3. The tensor itself ends at q0 = q3 = 2 GeV, and GENIE drops
Q2 < 1e-4 GeV^2.

Other nuclei reuse the carbon tensor. The cross section is scaled by
(A/12) (kF/kF_carbon)^2, with proton Fermi momenta from the tune's table (the
row closest in Z when the nucleus has none), and the energy transfer is
shifted by twice the difference of removal energies between the nucleus (by
mass-number class) and carbon.

MEC-EM (GEM21_11a) is the same model for electrons with the electromagnetic
carbon tensor MEC_EM: no CKM element, the Q2 floor is the tune's EM-Q2-min,
and the energy transfer is lowered by a further twice carbon's removal energy,
so that energy matters on carbon too.
"""
from __future__ import annotations

import os
import re
import sys
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp

from ...assets.tensors import read_tensor_bytes
from ...models import mec_general, mec_tensor_totals, nuclear_general
from ...numerics.moving_boundary import gauss_legendre
from ..api import Channel, Unsupported
from ..resolve import split_algorithm
from .qe_ahrens_fermi_gas import fermi_momentum, fermi_table

SUSAV2_MEC = "genie::SuSAv2MECPXSec"
CARBON = 1000060120
REMOVAL = "RFG-NucRemovalE@Pdg="
# The removal energies SuSAv2MECPXSec and SuSAv2QELPXSec read when they are
# configured; GENIE aborts if one is missing, whatever the target.
REMOVAL_IONS = (1000020040, 1000030060, 1000060120, 1000080160, 1000120240, 1000180400,
                1000200400, 1000260560, 1000280580, 1000501190, 1000791970, 1000822080)
# Two panel edges that coincide up to rounding leave a panel this narrow or
# narrower. It holds nothing, and its nodes cannot be told from its edges.
NARROW = 1e-12

_UNDERFLOW = re.compile(rb"(?<![\w.+-])[-+]?(?:\d+\.?\d*|\.\d+)[eE]-\d{3,}(?![\w.])")


def genie_data():
    return Path(os.environ.get("DIFF_XSEC_GENIE_DATA", "/Users/pbarham/opt/genie-dev/data"))


@lru_cache(maxsize=None)
def tensor_table(path, policy="strict"):
    """(tensor, A, Z, kind, number of entries read as zero) of a GENIE hadron-tensor file.

    ``policy`` is that of assets.tensors.read_tensor_bytes; the electromagnetic
    quasi-elastic tables need "g21_verified_zero_tail" (see qe_susav2).

    SuSAv2_1000060120_MEC_FullAll.dat has one entry too small for a normal
    double: 1.3e-312, at q0 = q3 = 0. GENIE reads the file with formatted
    stream extraction. On macOS that fails at the subnormal number and leaves
    the rest of the table unread, so the local build gives a MEC spline that is
    zero everywhere; a reader that accepts it gets a number that is zero to
    within 1e-300. Such entries are read as zero here. The file is not changed.
    """
    title, _, body = Path(path).read_bytes().partition(b"\n")
    zeroed = 0

    def as_zero(match):
        nonlocal zeroed
        if abs(float(match.group())) >= sys.float_info.min:
            return match.group()
        zeroed += 1
        return b"0.0"

    asset = read_tensor_bytes(title + b"\n" + _UNDERFLOW.sub(as_zero, body), policy=policy, source_name=str(path))
    return asset.tensor, asset.a, asset.z, asset.kind, zeroed


def tensor_path(tune, tables_algorithm, kind):
    """File of the carbon tensor of one kind, from the hadron-tensor model's XML."""
    tables = tune.algorithm(tables_algorithm)
    key = f"{kind}@Pdg={CARBON}"
    if key not in tables:
        raise Unsupported(f"{tables_algorithm} lists no {key} table")
    folder = Path(tables["DataPath"])
    if tables.get("DataPathType", "relative") != "absolute":       # relative to $GENIE
        folder = genie_data().joinpath(*folder.parts[1:]) if folder.parts[0] == "data" else genie_data().parent / folder
    return folder / tables[key]


def public_key(tune, owner, key, value):
    """The XML key, prefixed by its owner if CommonParam.xml holds another value for it."""
    sets = tune.sets("CommonParam.xml")
    holders = [sets.get("Tunable", {})] + list(sets.values())
    common = next((values[key] for values in holders if key in values), value)
    return key if common == value else f"{owner}:{key}"


def carbon_scaling(tune, owner, settings, a, z, removal_key, kf_key):
    """Parameters that carry the carbon tensor to another nucleus.

    Returns (nominal, internal, fixed, row): ``nominal`` maps public parameter
    names to values, ``internal`` maps the model's own keys to those names,
    ``fixed`` holds model keys the channel does not depend on (carbon's removal
    energy for a nucleus of carbon's class cancels), and ``row`` is the Fermi
    table row GENIE picks for the nucleus. ``removal_key(a)`` and
    ``kf_key(table, row)`` are the model's key functions.
    """
    missing = [REMOVAL + str(ion) for ion in REMOVAL_IONS if REMOVAL + str(ion) not in settings]
    if missing:
        raise Unsupported(f"{owner} does not define {missing[0]}; GENIE aborts when it configures this model")
    table_name = settings["FermiMomentumTable"]
    try:
        fermi_table(tune, table_name)
    except ValueError as error:
        raise Unsupported(f"{owner} names the Fermi momentum table {table_name}: {error}") from error
    nominal, internal, fixed = {}, {}, {}
    carbon_removal, target_removal = REMOVAL + str(CARBON), removal_key(a)
    if target_removal == carbon_removal:
        fixed[carbon_removal] = float(settings[carbon_removal])
    else:
        for key in (carbon_removal, target_removal):
            internal[key] = public_key(tune, owner, key, settings[key])
            nominal[internal[key]] = float(settings[key])
    reference_name, reference_value, reference_row = fermi_momentum(tune, table_name, 12, 6, False)
    target_name, target_value, row = fermi_momentum(tune, table_name, a, z, False)
    if (a, z) != (12, 6):
        # GENIE rescales every nucleus but carbon-12 itself, even one that shares carbon's row.
        internal[kf_key(table_name, reference_row)] = reference_name
        internal[kf_key(table_name, row)] = target_name
        nominal[reference_name], nominal[target_name] = reference_value, target_value
    return nominal, internal, fixed, row


def _rule(accuracy):
    """Gauss-Legendre nodes per panel in q0 (panels between tensor rows) and in
    q3 (panels between tensor columns). The tensor is bilinear inside a cell,
    so few nodes are enough: 4 and 2 are within 1e-4 of 8 and 4."""
    return (gauss_legendre(4), gauss_legendre(2)) if accuracy >= 1e-3 else (gauss_legendre(8), gauss_legendre(4))


def lepton_rectangle_total(tensor, profile, values, q3max, energy, lepton_mass, outer, inner):
    """Integral of the SuSAv2 MEC d2sigma/dT dcos over genie::MECXSec's rectangle.

    Integrated in (q0, q3): dT dcos = q3 dq0 dq3 / (E p_lepton). ``values``
    holds the model's own parameter keys. GeV^-2 per nucleus.
    """
    domain = mec_tensor_totals.domain(energy, lepton_mass, q3max)

    def integrate(_):
        shift = mec_general.energy_shift(profile, values)
        lower = jnp.maximum(0.0, shift + tensor.q0[0])
        upper = jnp.maximum(lower, jnp.minimum(domain.q0_upper, shift + tensor.q0[-1]))
        edges = jnp.sort(jnp.concatenate((jnp.stack([lower, upper]), jnp.clip(shift + tensor.q0, lower, upper))))

        def at_q0(q0):
            kinetic = energy - q0 - lepton_mass
            momentum = jnp.sqrt(kinetic * (kinetic + 2 * lepton_mass))
            # q3 runs from the forward limit (or GENIE's Q2 floor) to the edge
            # of the rectangle in cos, inside the tensor's own range.
            low = jnp.maximum(jnp.maximum(jnp.abs(energy - momentum), jnp.sqrt(q0 * q0 + 1e-4)), tensor.q3[0])
            high = jnp.sqrt(energy**2 + momentum**2 - 2 * energy * momentum * domain.cosine_lower)
            high = jnp.maximum(low, jnp.minimum(high, tensor.q3[-1]))
            columns = jnp.sort(jnp.concatenate((jnp.stack([low, high]), jnp.clip(tensor.q3, low, high))))
            widths = jnp.diff(columns)
            live = widths > NARROW
            q3 = jnp.where(live[:, None], columns[:-1, None] + widths[:, None] * inner.nodes, 0.5 * (low + high))

            def density(q):
                # Rounding can leave the cosine an ulp outside the rectangle at its ends.
                cosine = jnp.clip((energy**2 + momentum**2 - q * q) / (2 * energy * momentum), domain.cosine_lower, 1.0)
                value = mec_general.differential(tensor, profile, values, energy, kinetic, cosine,
                                                 incident_mass=0.0, final_mass=lepton_mass).values[0]
                return value * q / (energy * momentum)

            samples = jax.vmap(density)(q3.ravel()).reshape(q3.shape)
            return jnp.einsum("i,j,ij->", jnp.where(live, widths, 0.0), inner.weights, samples)

        def panel(pair):
            a, b = pair
            return jax.lax.cond(b - a > NARROW,
                                lambda: (b - a) * jnp.dot(outer.weights, jax.lax.map(at_q0, a + (b - a) * outer.nodes)),
                                lambda: jnp.zeros(()))

        return jnp.sum(jax.lax.map(panel, (edges[:-1], edges[1:])))

    return jax.lax.cond(domain.supported, integrate, lambda _: jnp.zeros(()), None)


def build(tune, generator, probe, target, *, accuracy=1e-3):
    if generator == "MEC-EM":
        return _build_em(tune, probe, target, accuracy)
    if generator != "MEC-CC":
        raise Unsupported(f"{generator} is not built by tunes.channels.mec_susav2")
    a, z = (target // 10) % 1000, (target // 10000) % 1000
    # MECInteractionListGenerator makes nothing below A = 4, and only neutrinos
    # have weak MEC interactions.
    if abs(probe) not in (12, 14, 16) or target < 1000000000 or a < 4:
        return None
    algorithm, config = tune.model(generator)
    owner = f"{algorithm}/{config}"
    if algorithm != SUSAV2_MEC:
        raise Unsupported(f"MEC-CC model {owner} is not SuSAv2")
    settings = tune.algorithm(algorithm, config)
    for key in ("MECScaleAlg", "QvalueShifterAlg"):
        if key in settings:
            raise Unsupported(f"{owner} sets {key} = {settings[key]}; only the unscaled, unshifted total is built")
    integrator, integrator_config = split_algorithm(settings["NumericalIntegrationAlg"])
    tables_algorithm = settings["HadronTensorAlg"]
    if integrator != "genie::MECXSec" or split_algorithm(tables_algorithm)[0] != "genie::SuSAv2MECHadronTensorModel":
        raise Unsupported(f"{owner} uses {integrator} and {tables_algorithm}")
    lister = tune.algorithm(tune.algorithm("genie::EventGenerator", "MEC-CC")["ILstGen"])
    if lister["SetDiNucleonCode"]:
        # SuSAv2MECPXSec returns the inclusive cross section for every cluster
        # it is asked about, so a list with cluster codes would count it more than once.
        raise Unsupported("MECInteractionListGenerator sets dinucleon codes; the SuSAv2 total is built for the "
                          "inclusive interaction only")

    # The cross section always comes from the carbon table (GENIE's oxygen
    # table is not used by this model).
    path = tensor_path(tune, tables_algorithm, "MEC_FullAll")
    tensor, tensor_a, tensor_z, kind, zeroed = tensor_table(str(path))
    if (tensor_a, tensor_z, kind) != (12, 6, "MEC_FullAll"):
        raise Unsupported(f"{path.name} is not the inclusive carbon MEC tensor")

    nominal, internal, fixed, row = carbon_scaling(tune, owner, settings, a, z,
                                                   mec_general.removal_key, mec_general.kf_key)
    table_name = settings["FermiMomentumTable"]
    reference_row = fermi_momentum(tune, table_name, 12, 6, False)[2]
    profile = mec_general.Profile(nuclear_general.Target(a, z), probe, table_name, row, reference_row)
    lepton_mass = profile.final_mass

    scale = float(settings[profile.scale_key])
    internal[profile.scale_key] = public_key(tune, owner, profile.scale_key, scale)
    nominal[internal[profile.scale_key]] = scale
    # The tensor contraction reads Vud from the global CKM list, not from this algorithm.
    internal["CKM-Vud"] = "CKM-Vud"
    nominal["CKM-Vud"] = float(tune.common("CKM")["CKM-Vud"])
    integrator_owner = f"{integrator}/{integrator_config}"
    q3max = float(tune.algorithm(integrator, integrator_config)["NSV-Q3Max"])
    q3max_name = public_key(tune, integrator_owner, "NSV-Q3Max", q3max)
    nominal[q3max_name] = q3max

    outer, inner = _rule(accuracy)

    @jax.jit
    def total(values, q3max, energy):
        return lepton_rectangle_total(tensor, profile, values, q3max, energy, lepton_mass, outer, inner)

    def sigma(parameters, energies):
        values = {key: jnp.asarray(parameters[name], dtype=jnp.float64) for key, name in internal.items()}
        values.update({key: jnp.asarray(value, dtype=jnp.float64) for key, value in fixed.items()})
        limit = jnp.asarray(parameters[q3max_name], dtype=jnp.float64)
        energies = jnp.atleast_1d(jnp.asarray(energies, dtype=jnp.float64))
        return jnp.stack([total(values, limit, energy) for energy in energies]) if energies.size else energies

    # Lepton spectrum (docs/SPECTRA.md): the point density the total integrates, inside its rectangle.
    @jax.jit
    def points(values, q3max, energy, eprime, cosine):
        box = mec_tensor_totals.domain(energy, lepton_mass, q3max)

        def one(x):
            inside = ((x[0] > lepton_mass) & (x[0] < energy) & (jnp.abs(x[1]) <= 1) & box.supported
                      & (energy - x[0] <= box.q0_upper) & (x[1] >= box.cosine_lower))
            kinetic = jnp.where(inside, x[0] - lepton_mass, 0.5 * (energy - lepton_mass))
            value = mec_general.differential(tensor, profile, values, energy, kinetic, jnp.where(inside, x[1], 1.0),
                                             incident_mass=0.0, final_mass=lepton_mass).values[0]
            return jnp.where(inside, value, 0.0)

        return jax.lax.map(one, (eprime, cosine), batch_size=8)

    def spectrum(parameters, energy, eprime, cosine):
        values = {key: jnp.asarray(parameters[name], dtype=jnp.float64) for key, name in internal.items()}
        values.update({key: jnp.asarray(value, dtype=jnp.float64) for key, value in fixed.items()})
        limit = jnp.asarray(parameters[q3max_name], dtype=jnp.float64)
        eprime, cosine = jnp.broadcast_arrays(jnp.asarray(eprime, jnp.float64), jnp.asarray(cosine, jnp.float64))
        return points(values, limit, jnp.asarray(energy, jnp.float64), eprime.ravel(), cosine.ravel()).reshape(eprime.shape)

    edge = float(tensor.q3[-1])
    notes = [
        f"Carbon tensor {path.name}" + ("" if target == CARBON else
                                        f", scaled to {target} by (A/12)(kF/kF_carbon)^2 with the {table_name} table "
                                        f"(row {row}) and shifted in q0 by twice the removal-energy difference") + ".",
        "GENIE integrates this with VEGAS at relative tolerance 5e-4; here a fixed Gauss-Legendre rule on the "
        "panels between tensor knots.",
        "Spectrum: the tensor contraction itself, d2sigma/dT dcos at T = E' - m, zero outside the lepton rectangle; "
        "GENIE samples the lepton from it before anything else.",
    ]
    if zeroed:
        notes.append(f"{zeroed} entry of {path.name} is too small for a normal double (1.3e-312 at q0 = q3 = 0) and is "
                     "read as zero. GENIE's own reader fails on it on macOS and returns a zero cross section there; "
                     "the references for this channel were made with that one entry zeroed in a copy of the file.")
    differentiable = [name for name in nominal if name != q3max_name]
    if abs(q3max - edge) < 1e-9:
        notes.append(
            f"{q3max_name} is a live input without a gradient at its tune value. The tensor ends at q3 = {edge:g} GeV: "
            f"a rectangle with Q3Max at or above {edge:g} contains all of it and the total does not depend on Q3Max; "
            "just below, the loss starts with zero slope, so a central finite difference at the tune value is not "
            "zero at any step and the three-step test fails there (autodiff gives zero). Away from that value "
            "autodiff and finite differences agree (checked at 1.5 and 1.0).")
    else:
        differentiable.append(q3max_name)
        notes.append(
            f"At E = {q3max_name} GENIE's rectangle jumps from every angle to the forward hemisphere, so the total "
            "has a step at that energy and no derivative with respect to Q3Max there.")
    return Channel("MEC-CC", probe, target, owner, nominal, sigma, differentiable=tuple(differentiable), spectrum=spectrum,
                   notes=tuple(notes))


def _build_em(tune, probe, target, accuracy):
    """MEC-EM: electrons on the electromagnetic carbon tensor."""
    a, z = (target // 10) % 1000, (target // 10000) % 1000
    # The electromagnetic list is for charged leptons and, like the weak one, makes nothing below A = 4.
    if abs(probe) in (12, 14, 16) or target < 1000000000 or a < 4:
        return None
    if probe != 11:
        raise Unsupported(f"MEC-EM for probe {probe}: only electrons are built (models.mec_general takes the "
                          "electron mass for the outgoing lepton)")
    algorithm, config = tune.model("MEC-EM")
    owner = f"{algorithm}/{config}"
    if algorithm != SUSAV2_MEC:
        raise Unsupported(f"MEC-EM model {owner} is not SuSAv2")
    settings = tune.algorithm(algorithm, config)
    for key in ("MECScaleAlg", "QvalueShifterAlg"):
        if key in settings:
            raise Unsupported(f"{owner} sets {key} = {settings[key]}; only the unscaled, unshifted total is built")
    integrator, integrator_config = split_algorithm(settings["NumericalIntegrationAlg"])
    tables_algorithm = settings["HadronTensorAlg"]
    if integrator != "genie::MECXSec" or split_algorithm(tables_algorithm)[0] != "genie::SuSAv2MECHadronTensorModel":
        raise Unsupported(f"{owner} uses {integrator} and {tables_algorithm}")
    lister = tune.algorithm(tune.algorithm("genie::EventGenerator", "MEC-EM")["ILstGen"])
    if lister.get("SetDiNucleonCodeEM", False):
        raise Unsupported("MECInteractionListGenerator sets dinucleon codes for EM; the SuSAv2 total is built for "
                          "the inclusive interaction only")

    path = tensor_path(tune, tables_algorithm, "MEC_EM")
    tensor, tensor_a, tensor_z, kind, zeroed = tensor_table(str(path))
    if (tensor_a, tensor_z, kind) != (12, 6, "MEC_EM"):
        raise Unsupported(f"{path.name} is not the inclusive electromagnetic carbon MEC tensor")

    nominal, internal, fixed, row = carbon_scaling(tune, owner, settings, a, z,
                                                   mec_general.removal_key, mec_general.kf_key)
    # For electrons the shift is 2 (E_nucleus - E_carbon) - 2 E_carbon, so carbon's
    # removal energy does not cancel for a nucleus of carbon's class.
    carbon_removal = REMOVAL + str(CARBON)
    if carbon_removal in fixed:
        value = fixed.pop(carbon_removal)
        internal[carbon_removal] = public_key(tune, owner, carbon_removal, value)
        nominal[internal[carbon_removal]] = value
    table_name = settings["FermiMomentumTable"]
    reference_row = fermi_momentum(tune, table_name, 12, 6, False)[2]
    profile = mec_general.Profile(nuclear_general.Target(a, z), probe, table_name, row, reference_row)
    lepton_mass = profile.final_mass

    scale = float(settings[profile.scale_key])
    internal[profile.scale_key] = public_key(tune, owner, profile.scale_key, scale)
    nominal[internal[profile.scale_key]] = scale
    # KPhaseSpace::GetQ2MinEM: the floor comes from the Kinematics list of CommonParam.xml.
    internal["EM-Q2-min"] = "EM-Q2-min"
    nominal["EM-Q2-min"] = float(tune.common("Kinematics")["EM-Q2-min"])
    integrator_owner = f"{integrator}/{integrator_config}"
    q3max = float(tune.algorithm(integrator, integrator_config)["NSV-Q3Max"])
    q3max_name = public_key(tune, integrator_owner, "NSV-Q3Max", q3max)
    internal["NSV-Q3Max"] = q3max_name
    nominal[q3max_name] = q3max

    # Panels end at every tensor knot and at every crossing of a knot by the
    # kinematic limits or the Q2 floor; the tensor is bilinear in between.
    rule = gauss_legendre(2 if accuracy >= 1e-3 else 4)

    @jax.jit
    def total(values, energy):
        return mec_tensor_totals.integral(tensor, profile, values, energy, rule,
                                          incident_mass=lepton_mass, final_mass=lepton_mass).values[0]

    def sigma(parameters, energies):
        values = {key: jnp.asarray(parameters[name], dtype=jnp.float64) for key, name in internal.items()}
        values.update({key: jnp.asarray(value, dtype=jnp.float64) for key, value in fixed.items()})
        energies = jnp.atleast_1d(jnp.asarray(energies, dtype=jnp.float64))
        return jnp.stack([total(values, energy) for energy in energies]) if energies.size else energies

    @jax.jit
    def points(values, energy, eprime, cosine):
        point_values = {key: value for key, value in values.items() if key != "NSV-Q3Max"}
        # GENIE's events lie in the lepton rectangle the total is integrated over.
        box = mec_tensor_totals.domain(energy, lepton_mass, values["NSV-Q3Max"])

        def one(x):
            inside = ((x[0] > lepton_mass) & (x[0] < energy) & (jnp.abs(x[1]) <= 1) & box.supported
                      & (energy - x[0] <= box.q0_upper) & (x[1] >= box.cosine_lower))
            kinetic = jnp.where(inside, x[0] - lepton_mass, 0.5 * (energy - lepton_mass))
            value = mec_general.differential(tensor, profile, point_values, energy, kinetic, jnp.where(inside, x[1], 1.0),
                                             incident_mass=lepton_mass, final_mass=lepton_mass).values[0]
            return jnp.where(inside, value, 0.0)

        return jax.lax.map(one, (eprime, cosine), batch_size=8)

    def spectrum(parameters, energy, eprime, cosine):
        values = {key: jnp.asarray(parameters[name], dtype=jnp.float64) for key, name in internal.items()}
        values.update({key: jnp.asarray(value, dtype=jnp.float64) for key, value in fixed.items()})
        eprime, cosine = jnp.broadcast_arrays(jnp.asarray(eprime, jnp.float64), jnp.asarray(cosine, jnp.float64))
        return points(values, jnp.asarray(energy, jnp.float64), eprime.ravel(), cosine.ravel()).reshape(eprime.shape)

    edge = float(tensor.q3[-1])
    notes = [
        f"Carbon tensor {path.name}" + ("" if target == CARBON else
                                        f", scaled to {target} by (A/12)(kF/kF_carbon)^2 with the {table_name} table "
                                        f"(row {row}) and shifted in q0 by twice the removal-energy difference") + ".",
        "For electrons the energy transfer is also lowered by twice carbon's removal energy.",
        "Spectrum: the tensor contraction itself, d2sigma/dT dcos at T = E' - m, zero outside the lepton rectangle; "
        "GENIE samples the lepton from it before anything else.",
        "GENIE integrates this with VEGAS at relative tolerance 5e-4; here models.mec_tensor_totals.integral, a "
        "fixed Gauss-Legendre rule on the panels between tensor knots.",
        f"{q3max_name} is a live input without a gradient. The tensor ends at q3 = {edge:g} GeV: a rectangle with "
        f"Q3Max at or above {edge:g} contains all of it and the total does not depend on Q3Max; just below, the loss "
        "starts with zero slope, so a central finite difference at that value is not zero at any step.",
    ]
    if zeroed:
        notes.append(f"{zeroed} entry of {path.name} is too small for a normal double and is read as zero.")
    differentiable = tuple(name for name in nominal if name != q3max_name)
    return Channel("MEC-EM", probe, target, owner, nominal, sigma, differentiable=differentiable, notes=tuple(notes),
                   spectrum=spectrum, scales=(internal[profile.scale_key],))
