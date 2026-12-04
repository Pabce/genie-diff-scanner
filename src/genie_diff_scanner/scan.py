"""Cross-section scans from the command line, with the options and CSV output of genie-xsec-scan.

    genie-diff-scan --tune GEM21_11a_00_000 --probe 11 --target 1000060120 \\
        --observable d2 --diff Eprime,costheta_l --fixed E=0.56 --fixed costheta_l=0.5 \\
        --scan Eprime:0.105:0.555:96 --xsec-unit nb --components --output out/c12.csv

A command written for ``xsec_scan --mode tune`` runs unchanged when it uses only the options both tools share;
the CSV has the same metadata lines and columns. What is different (docs/SCAN.md):

- components are the tune's generators (``QEL-EM``, ``RES-EM``, ...), not GENIE interactions;
- ``--param KEY=VALUE`` sets any continuous parameter of the tune (GENIE's XML key), and ``--jacobian KEY,...``
  adds a column ``d/dKEY`` with the derivative of every row;
- ``--convention event|raw`` replaces the scanner's folding options: the nuclear fold is always done, and the
  convention says whether the spectrum is that of GENIE's events (default) or the plain average over nuclear
  states (what ``xsec_scan --fold auto`` computes for RES and DIS);
- ``--list-parameters`` prints the tune's parameters, their nominal values and whether they are differentiable.

Point densities only: ``--observable d2`` in a pair of lepton variables, or ``--observable total``.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import numpy as np

# Variable names and the aliases the scanner accepts.
ALIASES = {
    "E": "E", "Eprime": "Eprime", "Ep": "Eprime", "E'": "Eprime", "Q2": "Q2", "W": "W",
    "omega": "omega", "q0": "omega", "q3": "q3", "absq": "q3", "|q|": "q3", "xB": "xB", "x": "xB", "y": "y",
    "costheta_l": "costheta_l", "costhl": "costheta_l", "ctl": "costheta_l", "theta_l_deg": "theta_l_deg", "Tl": "Tl",
}
OUTPUT_VARIABLES = ("E", "Eprime", "Q2", "W", "omega", "q3", "xB", "y", "costheta_l", "theta_l_deg", "Tl")
UNITS = {"E": "GeV", "Eprime": "GeV", "W": "GeV", "omega": "GeV", "q3": "GeV", "Tl": "GeV", "Q2": "GeV2",
         "theta_l_deg": "deg", "xB": "1", "y": "1", "costheta_l": "1"}
# 1 nb in each output unit
XSEC_UNITS = {"cm2": 1e-33, "nb": 1.0, "nanobarn": 1.0, "ub": 1e-3, "microbarn": 1e-3, "pb": 1e3, "picobarn": 1e3}
PROTON_MASS = 0.93827208816        # GeV; W and xB use it, as the scanner's total rows do
LEPTON_MASS = {11: 0.00051099895, 13: 0.1056583755, 15: 1.77686}
COLUMNS = ("row_id", "component", "observable", "value", "unit", "status", "message") + OUTPUT_VARIABLES

# Options of xsec_scan with no counterpart here, and why.
SCANNER_ONLY = {
    "--fold": "the nuclear fold is always done; --convention event|raw chooses GENIE's event spectrum or the state average",
    "--fold-normalization": "use --convention event|raw",
    "--fold-norm-rel-tol": "use --accuracy",
    "--initial-state-fold": "the nuclear fold is always done", "--initial-state-fold-samples": "use --accuracy",
    "--initial-state-fold-nr": "use --accuracy", "--initial-state-fold-np": "use --accuracy",
    "--initial-state-fold-event-phase-space": "GENIE's event phase space is always applied",
    "--initial-state-fold-debug": "not available",
    "--qel-bin-fold": "the QE fold is always done", "--qel-fold-density": "the QE fold is always done",
    "--qel-fold-method": "use --accuracy", "--qel-rel-tol": "use --accuracy", "--qel-abs-tol": "use --accuracy",
    "--qel-max-eval": "use --accuracy", "--shape-norm": "every channel is normalised to its total already",
    "--empirical-mec-shape-norm": "every channel is normalised to its total already",
    "--no-qel-fold-scan-cache": "not needed",
    "--jobs": "one process evaluates all points; run batch sections as separate jobs to parallelise",
    "--native-phase-space": "densities are evaluated directly in (E', cos theta) and transformed exactly",
    "--integrate-over": "projections are not implemented; integrate the CSV or use genie_diff_scanner.observables",
    "--xsec-alg": "only tune mode exists", "--process": "only tune mode exists",
    "--interaction-sum": "only tune mode exists", "--em-q2-min": "set the tune parameter instead: --param EM-Q2-min=VALUE",
}


SCANNER_FLAGS = {"--qel-bin-fold", "--initial-state-fold-event-phase-space", "--initial-state-fold-debug",
                 "--empirical-mec-shape-norm", "--no-qel-fold-scan-cache"}


def _strip_scanner_options(argv):
    """argv without the xsec_scan-only options, and [(option, value)] of those removed."""
    kept, ignored, i = [], [], 0
    while i < len(argv):
        flag, sep, value = argv[i].partition("=")
        if flag in SCANNER_FLAGS:
            ignored.append((flag, ""))
        elif flag in SCANNER_ONLY or flag.startswith(("--qel-", "--initial-state-fold", "--shape-norm")):
            if not sep:
                i += 1
                value = argv[i] if i < len(argv) else ""
            ignored.append((flag, value))
        else:
            kept.append(argv[i])
        i += 1
    return kept, ignored


class ScanError(ValueError):
    """A scan that cannot be run as configured."""


@dataclass
class Range:
    var: str
    low: float
    high: float
    n: int

    @classmethod
    def parse(cls, text):
        fields = text.split(":")
        if len(fields) != 4:
            raise ScanError(f"Range must have form VAR:MIN:MAX:N: {text}")
        low, high, n = float(fields[1]), float(fields[2]), int(fields[3])
        if not (math.isfinite(low) and math.isfinite(high)) or n <= 0:
            raise ScanError(f"Range needs finite ends and N > 0: {text}")
        return cls(variable(fields[0]), low, high, n)

    def values(self):
        return np.linspace(self.low, self.high, self.n) if self.n > 1 else np.array([self.low])

    def label(self):
        return f"{self.var}:{self.low:.6f}:{self.high:.6f}:{self.n}"


@dataclass
class Section:
    """One named scan: its target and the points it evaluates."""
    name: str
    target: int
    fixed: dict = field(default_factory=dict)
    ranges: list = field(default_factory=list)
    points_file: str | None = None


def variable(name):
    name = name.strip()
    if name not in ALIASES:
        raise ScanError(f"Unknown variable {name!r}; known: {', '.join(sorted(set(ALIASES)))}")
    return ALIASES[name]


def parse_fixed(text):
    name, sep, value = text.partition("=")
    if not sep:
        raise ScanError(f"Fixed value must have form VAR=VALUE: {text}")
    return variable(name), float(value)


def parse_parameter(text):
    name, sep, value = text.partition("=")
    if not sep:
        raise ScanError(f"A parameter must have form KEY=VALUE: {text}")
    return name.strip(), float(value)


# ---------------------------------------------------------------- kinematics

def lepton_masses(probe):
    """(incoming, outgoing) lepton masses; a neutrino's outgoing lepton is taken to be its charged partner."""
    a = abs(int(probe))
    if a in LEPTON_MASS:
        return LEPTON_MASS[a], LEPTON_MASS[a]
    if a in (12, 14, 16):
        return 0.0, LEPTON_MASS[a - 1]
    raise ScanError(f"Unsupported probe {probe}")


class OutOfPhaseSpace(Exception):
    pass


def solve(values, probe):
    """Complete kinematics of one point from E and two other lepton variables, as the scanner does.

    Returns every variable of ``OUTPUT_VARIABLES``. Raises OutOfPhaseSpace for an unphysical point and ScanError
    for one that is underconstrained or inconsistent.
    """
    mi, mf = lepton_masses(probe)
    M = PROTON_MASS
    if "E" not in values:
        raise ScanError("Every point needs the beam energy E")
    E = values["E"]
    v = dict(values)
    omega = None
    if "Eprime" in v:
        omega = E - v["Eprime"]
    elif "omega" in v:
        omega = v["omega"]
    elif "Tl" in v:
        omega = E - (v["Tl"] + mf)
    elif "y" in v:
        omega = v["y"] * E
    elif "Q2" in v and "W" in v:
        omega = (v["W"] ** 2 - M * M + v["Q2"]) / (2 * M)
    elif "Q2" in v and "xB" in v:
        omega = v["Q2"] / (2 * M * v["xB"])
    elif "Q2" in v and "q3" in v:
        omega = math.sqrt(max(0.0, v["q3"] ** 2 - v["Q2"]))
    if omega is None:
        raise ScanError("Kinematics are underconstrained: supply E plus enough of Eprime, omega, Tl, y, W, Q2, xB, q3, costheta_l")
    eprime = E - omega
    if eprime < mf or eprime > E:
        raise OutOfPhaseSpace("Derived Eprime is outside the physical range")
    pi, pf = math.sqrt(max(0.0, E * E - mi * mi)), math.sqrt(max(0.0, eprime * eprime - mf * mf))
    if "costheta_l" in v:
        cos = v["costheta_l"]
    elif "theta_l_deg" in v:
        cos = math.cos(math.radians(v["theta_l_deg"]))
    else:
        if "Q2" in v:
            q2 = v["Q2"]
        elif "W" in v:
            q2 = M * M + 2 * M * omega - v["W"] ** 2
        elif "xB" in v:
            q2 = 2 * M * omega * v["xB"]
        elif "q3" in v:
            q2 = v["q3"] ** 2 - omega ** 2
        else:
            raise ScanError("Kinematics are underconstrained: could not derive the lepton angle")
        cos = (-mi * mi - mf * mf + 2 * E * eprime - q2) / (2 * pi * pf) if pi > 0 and pf > 0 else 1.0
    if cos < -1 - 5e-4 or cos > 1 + 5e-4:
        raise OutOfPhaseSpace("Derived costheta_l is outside [-1,1]")
    cos = min(1.0, max(-1.0, cos))
    out = kinematics(E, eprime, cos, probe)
    if out["W"] is None:
        raise OutOfPhaseSpace("Derived W2 is not positive")
    for name, given in v.items():
        derived = out[name]
        if derived is not None and abs(derived - given) > 1e-6 * max(1.0, abs(given)):
            raise ScanError(f"Inconsistent kinematics: {name}={given} but the other variables give {derived:.9g}")
    return out


def kinematics(E, eprime, cos, probe):
    mi, mf = lepton_masses(probe)
    M = PROTON_MASS
    pi, pf = math.sqrt(max(0.0, E * E - mi * mi)), math.sqrt(max(0.0, eprime * eprime - mf * mf))
    omega = E - eprime
    q2 = max(0.0, -mi * mi - mf * mf + 2 * E * eprime - 2 * pi * pf * cos)
    w2 = M * M + 2 * M * omega - q2
    return dict(E=E, Eprime=eprime, Q2=q2, W=math.sqrt(w2) if w2 > 0 else None, omega=omega,
                q3=math.sqrt(omega * omega + q2), xB=q2 / (2 * M * omega) if omega != 0 else None, y=omega / E,
                costheta_l=cos, theta_l_deg=math.degrees(math.acos(cos)), Tl=eprime - mf)


def density_factor(diff, point, probe):
    """|d(Eprime, costheta_l) / d(diff)|: multiplies d2sigma/dEprime dcostheta_l into the density in ``diff``."""
    if tuple(diff) in (("Eprime", "costheta_l"), ("omega", "costheta_l"), ("Tl", "costheta_l")):
        return 1.0
    E, eprime, cos = point["E"], point["Eprime"], point["costheta_l"]

    def coordinates(x):
        k = kinematics(E, x[0], x[1], probe)
        return np.array([k[name] for name in diff], float)

    h = 1e-6
    jac = np.empty((2, 2))
    for j, step in enumerate(((h * max(1.0, eprime), 0.0), (0.0, h))):
        plus, minus = coordinates((eprime + step[0], cos + step[1])), coordinates((eprime - step[0], cos - step[1]))
        jac[:, j] = (plus - minus) / (2 * (step[0] + step[1]))
    det = abs(np.linalg.det(jac))
    if not det > 0:
        raise OutOfPhaseSpace(f"The map to {','.join(diff)} is singular here")
    return 1.0 / det


def points_of(section, probe, extra_fixed):
    """[(values given, solved kinematics or None, message)] of a section, in scan order."""
    fixed = {**extra_fixed, **section.fixed}
    rows = []
    if section.points_file:
        with open(section.points_file, newline="") as stream:
            reader = csv.DictReader(line for line in stream if not line.startswith("#"))
            for record in reader:
                values = dict(fixed)
                values.update({variable(k): float(x) for k, x in record.items() if k is not None and x not in (None, "")})
                rows.append(values)
    else:
        scanned = {r.var for r in section.ranges}
        clash = scanned & set(section.fixed)
        if clash:
            raise ScanError(f"{', '.join(sorted(clash))} is both fixed and scanned")
        grids = [r.values() for r in section.ranges]
        for combination in product(*grids) if grids else [()]:
            values = {k: v for k, v in fixed.items() if k not in scanned}
            values.update({r.var: float(x) for r, x in zip(section.ranges, combination)})
            rows.append(values)
    out = []
    for values in rows:
        try:
            out.append((values, solve(values, probe), ""))
        except OutOfPhaseSpace as error:
            out.append((values, None, str(error)))
    return out


# ---------------------------------------------------------------- evaluation

@dataclass
class Settings:
    tune: str
    probe: int
    target: int
    observable: str = "d2"
    diff: tuple = ("Eprime", "costheta_l")
    event_generator_list: str | None = None
    xsec_unit: str = "cm2"
    components: bool = False
    convention: str = "event"
    accuracy: float = 1e-3
    parameters: dict = field(default_factory=dict)
    jacobian: tuple = ()
    strict: bool = False

    def generators(self):
        from .tunes import resolve_tune
        name = self.event_generator_list or ("EM" if abs(self.probe) == 11 else "Default")
        return name, resolve_tune(self.tune).generators(name)


def evaluate(settings, section, extra_fixed=None):
    """Rows (dicts with the CSV columns, plus ``d/dKEY`` for a Jacobian) of one section."""
    if settings.observable == "total":
        return _evaluate_total(settings, section, extra_fixed or {})
    if settings.observable != "d2":
        raise ScanError("Only --observable d2 and --observable total are implemented")
    from .observables import lepton

    diff = tuple(settings.diff)
    if len(diff) != 2 or len(set(diff)) != 2 or "E" in diff:
        raise ScanError("--observable d2 needs two lepton variables in --diff, e.g. Eprime,costheta_l")
    unit_factor = 2 * np.pi * XSEC_UNITS[settings.xsec_unit]          # nb/(sr GeV) -> unit/(GeV unit cosine)
    unit = f"{settings.xsec_unit}/{UNITS[diff[0]]}/{UNITS[diff[1]]}"
    points = points_of(section, settings.probe, extra_fixed or {})
    physical = [i for i, (_, point, _) in enumerate(points) if point is not None]
    factors = {}
    for i in physical:
        try:
            factors[i] = density_factor(diff, points[i][1], settings.probe)
        except OutOfPhaseSpace as error:
            points[i] = (points[i][0], None, str(error))
    physical = [i for i in physical if points[i][1] is not None]
    totals, channels, jac_total, jac_channels = {}, {}, {}, {}
    names = ()
    if physical:
        kin = [points[i][1] for i in physical]
        where = lepton.Points(np.array([k["E"] for k in kin]), np.array([k["costheta_l"] for k in kin]),
                              np.array([k["Eprime"] for k in kin]))
        _, generators = settings.generators()
        spectrum = lepton.PointSpectrum(settings.tune, settings.probe, lepton.Target.nucleus(section.target), where,
                                        convention=settings.convention, generators=generators, accuracy=settings.accuracy,
                                        strict=True)
        if settings.jacobian:
            prediction, jacobian = spectrum.value_and_jacobian(settings.jacobian, settings.parameters, together=True)
            names = jacobian.names
        else:
            prediction, jacobian = spectrum.value(settings.parameters), None
        for j, i in enumerate(physical):
            scale = unit_factor * factors[i]
            totals[i] = prediction.total[j] * scale
            channels[i] = {name: values[j] * scale for name, values in prediction.channels.items()}
            if jacobian is not None:
                jac_total[i] = jacobian.total[j] * scale
                jac_channels[i] = {name: values[j] * scale for name, values in jacobian.channels.items()}
        channel_names = tuple(prediction.channels)
    else:
        channel_names = ()
    rows = []
    for row_id, (given, point, message) in enumerate(points):
        kin = point or {**{name: None for name in OUTPUT_VARIABLES}, **given}
        base = dict(row_id=row_id, observable="d2", unit=unit, **{k: kin.get(k) for k in OUTPUT_VARIABLES})
        if point is None:
            if settings.strict:
                raise ScanError(f"Point {row_id} of {section.name or 'the scan'} is invalid: {message}")
            rows.append(dict(base, component="total", value=0.0, status="invalid", message=message,
                             **{f"d/d{k}": 0.0 for k in settings.jacobian}))
            continue
        rows.append(dict(base, component="total", value=totals[row_id], status="ok", message="",
                         **{f"d/d{k}": jac_total[row_id][n] for n, k in enumerate(names)}))
        if settings.components:
            for name in channel_names:
                rows.append(dict(base, component=name, value=channels[row_id][name], status="ok", message="",
                                 **{f"d/d{k}": jac_channels[row_id][name][n] for n, k in enumerate(names)}))
    return rows


def _evaluate_total(settings, section, extra_fixed):
    from .models.tensor_em import GEV2_TO_NB
    from .tunes import build_tune

    fixed = {**extra_fixed, **section.fixed}
    if section.points_file:
        with open(section.points_file, newline="") as stream:
            energies = [float(r["E"]) for r in csv.DictReader(line for line in stream if not line.startswith("#"))]
    else:
        if any(r.var != "E" for r in section.ranges) or set(fixed) - {"E"}:
            raise ScanError("--observable total takes only the beam energy E")
        energies = list(section.ranges[0].values()) if section.ranges else [fixed["E"]]
    _, generators = settings.generators()
    model = build_tune(settings.tune, settings.probe, section.target, generators=generators, accuracy=settings.accuracy)
    factor = GEV2_TO_NB * XSEC_UNITS[settings.xsec_unit]
    e = np.asarray(energies, float)
    parts = {name: np.asarray(values) * factor for name, values in model.components(settings.parameters, e).items()}
    total = sum(parts.values()) if parts else np.zeros_like(e)
    derivative = (np.asarray(model.jacobian(settings.jacobian, settings.parameters, e)) * factor
                  if settings.jacobian else np.zeros((len(e), 0)))
    rows = []
    for i, energy in enumerate(e):
        base = dict(row_id=i, observable="total", unit=settings.xsec_unit, status="ok", message="",
                    **{k: (float(energy) if k == "E" else None) for k in OUTPUT_VARIABLES})
        rows.append(dict(base, component="total", value=float(total[i]),
                         **{f"d/d{k}": float(derivative[i, n]) for n, k in enumerate(settings.jacobian)}))
        if settings.components:
            for name, values in parts.items():
                rows.append(dict(base, component=name, value=float(values[i])))
    return rows


# ---------------------------------------------------------------- command line

def _parser():
    p = argparse.ArgumentParser(prog="genie-diff-scan", description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="Variables: " + ", ".join(OUTPUT_VARIABLES) + " (and the scanner's aliases). See docs/SCAN.md.")
    a = p.add_argument
    a("--mode", choices=["tune"], help="only tune mode exists; accepted for compatibility with xsec_scan")
    a("--tune", help="GENIE tune, e.g. GEM21_11a_00_000")
    a("--event-generator-list", help="GENIE generator list: Default, EM, CC, NC, ... (electrons default to EM)")
    a("--probe", type=int, help="probe PDG code")
    a("--target", type=int, help="target PDG code (one nucleus or free nucleon)")
    a("--observable", choices=["d2", "total", "d1"], help="d2 point density or total cross section (default d2)")
    a("--diff", help="the two variables of a d2 density (default Eprime,costheta_l)")
    a("--fixed", action="append", default=[], metavar="VAR=VALUE", help="repeatable")
    a("--scan", action="append", default=[], metavar="VAR:MIN:MAX:N", help="repeatable; several form a Cartesian product")
    a("--points", help="CSV of points with a header of variable names")
    a("--batch-config", help="INI file of named scans, as in xsec_scan")
    a("--xsec-unit", choices=sorted(XSEC_UNITS), help="default cm2")
    a("--components", action="store_true", default=None, help="also write one row per generator")
    a("--strict", action="store_true", default=None, help="stop at the first point outside phase space")
    a("--output", help="CSV to write (default: standard output)")
    a("--param", action="append", default=[], metavar="KEY=VALUE", help="set a tune parameter (GENIE XML key); repeatable")
    a("--jacobian", metavar="KEY[,KEY...]", help="add a column d/dKEY with the derivative of each row")
    a("--convention", choices=["event", "raw"], help="event: GENIE's event spectrum (default); raw: plain nuclear-state average")
    a("--accuracy", type=float, help="target relative accuracy of the folds (default 1e-3; 1e-2 is several times faster)")
    a("--list-parameters", action="store_true", help="print the tune's parameters for this probe and target and exit")
    return p


def read_batch(path):
    """([global] options, [Section]) of an xsec_scan batch file. Repeated keys are kept in order."""
    sections, current = [], None
    options = {}
    for number, raw in enumerate(Path(path).read_text().splitlines(), 1):
        line = raw.strip()
        if not line or line[0] in "#;":
            continue
        if line.startswith("["):
            header = line.strip("[]").split(None, 1)
            if header[0] == "global":
                current = options
            elif header[0] == "scan" and len(header) == 2:
                current = {"name": header[1].strip()}
                sections.append(current)
            else:
                raise ScanError(f"{path}:{number}: unknown section {line}")
            continue
        key, sep, value = line.partition("=")
        if not sep or current is None:
            raise ScanError(f"{path}:{number}: expected KEY = VALUE inside a section")
        current.setdefault(key.strip(), []).append(value.strip())
    if not sections:
        raise ScanError(f"{path}: no [scan NAME] sections")
    return options, sections


def _settings(args, batch_options):
    def option(name, default=None, convert=str):
        value = getattr(args, name.replace("-", "_"))
        if value not in (None, [], ""):
            return value
        if name in batch_options:
            text = batch_options[name][-1]
            return text.lower() == "true" if convert is bool else convert(text)
        return default

    missing = [name for name in ("tune", "probe") if option(name) is None]
    if option("target") is None and (args.list_parameters or not args.batch_config):
        missing.append("target")
    if missing:
        raise ScanError("Missing --" + ", --".join(missing))
    observable = option("observable", "d2")
    if observable == "d1":
        raise ScanError("--observable d1 is not implemented; use d2 or total")
    parameters = dict(parse_parameter(t) for t in batch_options.get("param", []) + args.param)
    jacobian = option("jacobian", "")
    return Settings(
        tune=option("tune"), probe=option("probe", convert=int), target=option("target", convert=int),
        observable=observable, diff=tuple(variable(x) for x in option("diff", "Eprime,costheta_l").split(",")),
        event_generator_list=option("event-generator-list"), xsec_unit=option("xsec-unit", "cm2"),
        components=bool(option("components", False, bool)), convention=option("convention", "event"),
        accuracy=float(option("accuracy", 1e-3, float)), parameters=parameters,
        jacobian=tuple(k.strip() for k in jacobian.split(",") if k.strip()), strict=bool(option("strict", False, bool)))


def _metadata(settings, args, argv, scans_label, list_name):
    from . import __version__
    from .genie_paths import genie_config_root
    root = genie_config_root().parent
    lines =[("command", ",".join(["genie-diff-scan", *argv])), ("tool", f"genie-diff-scanner {__version__}"), ("mode", "tune"),
             ("batch_config", args.batch_config or ""), ("tune", settings.tune), ("event_generator_list", list_name),
             ("probe", settings.probe), ("target", settings.target), ("observable", settings.observable),
             ("diff", ",".join(settings.diff) if settings.observable == "d2" else ""), ("scans", scans_label),
             ("xsec_unit", settings.xsec_unit), ("convention", settings.convention), ("accuracy", settings.accuracy),
             ("parameters", ";".join(f"{k}={v!r}" for k, v in settings.parameters.items())),
             ("jacobian", ",".join(settings.jacobian)), ("genie_config", str(root)), ("genie_commit", _genie_commit(root))]
    return [f"# {key},{value}" for key, value in lines]


def _genie_commit(root):
    """The commit recorded in a data bundle, else HEAD of a GENIE git checkout
    (without its working-tree changes), else empty."""
    commit_file = root / "GENIE_COMMIT"
    if commit_file.is_file():
        return commit_file.read_text().strip()
    import subprocess
    try:
        git = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel", "HEAD"],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return ""
    lines = git.stdout.split()
    # only a checkout of the configuration root itself, not an enclosing repository
    if git.returncode != 0 or len(lines) != 2 or Path(lines[0]).resolve() != root.resolve():
        return ""
    return f"{lines[1]} (checkout HEAD)"


def _format(value):
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.12g}"
    return str(value)


def list_parameters(settings, stream):
    from .tunes import build_tune
    list_name, generators = settings.generators()
    model = build_tune(settings.tune, settings.probe, settings.target, generators=generators, strict=False)
    stream.write(f"# {settings.tune}, probe {settings.probe}, target {settings.target}, list {list_name}\n")
    stream.write(f"# channels: {', '.join(model.channels)}\n")
    for name, reason in model.unsupported.items():
        stream.write(f"# unsupported: {name}: {reason}\n")
    stream.write("parameter,nominal,differentiable,channels\n")
    for key in sorted(model.parameters):
        value = model.parameters[key]
        users = [c.name for c in model.channels.values() if key in c.parameters]
        stream.write(f"{key},{value!r},{'yes' if key in model.differentiable else 'no'},{' '.join(users)}\n")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    argv_kept, ignored = _strip_scanner_options(argv)
    args = _parser().parse_args(argv_kept)
    try:
        import jax
        jax.config.update("jax_enable_x64", True)
        batch_options, batch_sections = read_batch(args.batch_config) if args.batch_config else ({}, None)
        for key in [k for k in batch_options if f"--{k}" in SCANNER_ONLY]:
            ignored.append((f"--{key}", batch_options.pop(key)[-1]))
        em_q2 = [value for flag, value in ignored if flag == "--em-q2-min"]
        ignored = [(flag, value) for flag, value in ignored if flag != "--em-q2-min"]
        for flag, value in ignored:
            why = SCANNER_ONLY.get(flag, "a setting of the scanner's own folds; use --accuracy")
            print(f"genie-diff-scan: ignoring xsec_scan option {flag}{' ' + value if value else ''}: {why}",
                  file=sys.stderr)
        settings = _settings(args, batch_options)
        if em_q2:
            settings.parameters.setdefault("EM-Q2-min", float(em_q2[-1]))
        if args.list_parameters:
            list_parameters(settings, sys.stdout)
            return 0
        if batch_sections is None:
            if args.points and args.scan:
                raise ScanError("Use either --points or --scan")
            sections = [Section("", settings.target, dict(parse_fixed(t) for t in args.fixed),
                                [Range.parse(t) for t in args.scan], args.points)]
            extra = {}
        else:
            sections = []
            for raw in batch_sections:
                unknown = set(raw) - {"name", "target", "fixed", "range", "points"}
                if unknown:
                    raise ScanError(f"[scan {raw['name']}]: unknown keys {sorted(unknown)}")
                if raw.get("target") is None and settings.target is None:
                    raise ScanError(f"[scan {raw['name']}] has no target and there is no global one")
                sections.append(Section(raw["name"], int(raw.get("target", [settings.target])[-1]),
                                        dict(parse_fixed(t) for t in raw.get("fixed", [])),
                                        [Range.parse(t) for t in raw.get("range", [])], raw.get("points", [None])[-1]))
            extra = dict(parse_fixed(t) for t in batch_options.get("fixed", []) + args.fixed)
        list_name, _ = settings.generators()
        scans_label = ";".join(r.label() for s in sections for r in s.ranges)
        header = _metadata(settings, args, argv, scans_label, list_name)
        header.append("# ignored_xsec_scan_options," + ";".join(f"{flag}={value}" for flag, value in ignored))
        columns = list(COLUMNS) + [f"d/d{k}" for k in settings.jacobian]
        if batch_sections is not None:
            columns[1:1] = ["batch", "target"]
        rows, offset, started = [], 0, time.perf_counter()
        for section in sections:
            begun = time.perf_counter()
            section_rows = evaluate(settings, section, extra)
            for row in section_rows:
                row["row_id"] += offset
                row.update(batch=section.name, target=section.target)
            offset += len({row["row_id"] for row in section_rows})
            rows.extend(section_rows)
            print(f"genie-diff-scan: {section.name or 'scan'}: {len(section_rows)} rows in {time.perf_counter() - begun:.1f} s",
                  file=sys.stderr)
    except (ScanError, KeyError, FileNotFoundError, NotImplementedError) as error:
        # unknown parameters, a missing GENIE tree, a configuration the library does not implement
        raise SystemExit(f"genie-diff-scan: {type(error).__name__}: {error}")
    target = args.output or batch_options.get("output", [""])[-1]
    if target:
        Path(target).parent.mkdir(parents=True, exist_ok=True)
    out = open(target, "w", newline="") if target else sys.stdout
    try:
        out.write("\n".join(header) + "\n")
        out.write(",".join(columns) + "\n")
        for row in rows:
            out.write(",".join(_csv_field(_format(row.get(c))) for c in columns) + "\n")
    finally:
        if target:
            out.close()
    print(f"genie-diff-scan: {offset} points, {len(rows)} rows, {time.perf_counter() - started:.1f} s"
          + (f" -> {target}" if target else ""), file=sys.stderr)
    return 0


def _csv_field(text):
    return '"' + text.replace('"', '""') + '"' if any(ch in text for ch in ',"\n') else text


if __name__ == "__main__":
    sys.exit(main())
