"""Standalone GENIE elastic/axial form-factor equations, in spacelike Q².

Source contract: GENIE b230cbdd, Physics/QuasiElastic/XSection/*FormFactor*.
The formulas are independently expressed here; upstream authors/terms and exact
source hashes are recorded in docs/dev/ELASTIC_PORT.md and the native receipt.
Parameters use the native resolved XML names. No XML, GENIE or ROOT is loaded.
Model selectors, polynomial order and Q4limit are static configuration choices.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
import jax.numpy as jnp

ELASTIC_MODELS = ("Dipole", "Galster", "BBA03", "BBA05", "BBA07", "ZExp")
AXIAL_MODELS = ("Dipole", "MArun", "ZExp")
# Native Constants.h, not PDG-library masses: BBA07 deliberately uses these.
NATIVE_PROTON_MASS = 0.938272081
NATIVE_NEUTRON_MASS = 0.939565413


def elastic_parameter_keys(model: str, kmax: int = 4) -> tuple[str, ...]:
    moments = ("AnomMagnMoment-P", "AnomMagnMoment-N")
    if model == "Dipole":
        return ("QEL-Mv",) + moments
    if model == "Galster":
        return ("EL-Mv", "Galster-Gen-p") + moments
    if model == "BBA03":
        return tuple(f"BBA03-{g}-a{k}" for g in ("Gep", "Gmp", "Gmn")
                     for k in (2, 4, 6, 8, 10, 12)) + ("BBA03-Gen-a", "BBA03-Gen-b", "BBA03-Q2Max", "EL-Mv") + moments
    if model == "BBA05":
        return tuple(f"BBA05-{g}-{k}" for g in ("Gep", "Gmp", "Gen", "Gmn")
                     for k in ("a0", "a1", "a2", "b1", "b2", "b3", "b4")) + moments
    if model == "BBA07":
        return tuple(f"BBA07-{g}-{k}" for g in ("Gep", "Gmp") for k in ("a1", "b1", "b2", "b3")) + tuple(f"BBA07-{g}-p{k}" for g in ("Gep", "Gmp", "Gen", "Gmn") for k in range(1, 8)) + moments
    if model == "ZExp":
        if kmax < 1:
            raise ValueError("Native ZExp requires Kmax > 0")
        return ("QEL-T0", "QEL-Tcut", "QEL-Gep0", "QEL-Gmp0", "QEL-Gen0", "QEL-Gmn0") + tuple(f"QEL-Z_{g}-{k}" for g in ("AP", "BP", "AN", "BN") for k in range(kmax))
    raise ValueError(f"Unsupported elastic form-factor model: {model}")


def axial_parameter_keys(model: str, kmax: int = 4) -> tuple[str, ...]:
    if model == "Dipole":
        return ("QEL-Ma", "QEL-FA0")
    if model == "MArun":
        return ("QEL-Ma", "QEL-FA0", "QEL-E0")
    if model == "ZExp" and kmax > 0:
        return ("QEL-T0", "QEL-Tcut", "QEL-FA0") + tuple(f"QEL-Z_A{k}" for k in range(1, kmax + 1))
    raise ValueError(f"Unsupported axial model/order: {model}/{kmax}")


def validate_parameters(parameters: Mapping[str, float], keys: tuple[str, ...]) -> None:
    """Host preflight rejects missing/extra dependencies, never invents zeros."""
    missing, extra = set(keys) - parameters.keys(), parameters.keys() - set(keys)
    if missing or extra:
        raise ValueError(f"Parameter mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    if not all(math.isfinite(float(parameters[k])) for k in keys):
        raise ValueError("Nonfinite form-factor parameter")


def _dipole(q2, mass):
    # Equivalent native ratio with its smooth mass=0, Q²>0 limit inside AD.
    # The joint mass=Q²=0 singularity stays undefined (0/0).
    mass2 = jnp.asarray(mass)**2
    return (mass2 / (mass2 + q2))**2


def _lagrange7(x, coefficients):
    # Explicit cardinal products work at nodes, unlike a barycentric quotient.
    return sum(coefficients[i] * math.prod(1 / ((i - j) / 6) for j in range(7) if j != i)
               * jnp.prod(jnp.stack([x - j / 6 for j in range(7) if j != i]), axis=0)
               for i in range(7))


def z_coordinate(q2, t0, tcut):
    a, b = jnp.sqrt(tcut + q2), jnp.sqrt(tcut - t0)
    return (a - b) / (a + b)


def z_coefficients(coefficients, normalization, t0, tcut, *, q4_limit: bool):
    """Recompute constrained coefficients inside AD, including moving t0/tcut.

    Q4limit imposes F(0)=normalization and F^(0..3)(z=1)=0. Solving
    these five linear constraints is algebraically equivalent to native
    FixQ4Limit's closed expressions; it avoids freezing native load-time work.
    """
    coefficients = jnp.asarray(coefficients)
    kmax = coefficients.shape[0]
    z0 = z_coordinate(0., t0, tcut)
    powers = jnp.arange(1, kmax + 1)
    if not q4_limit:
        return jnp.concatenate((jnp.atleast_1d(normalization - jnp.sum(coefficients * z0**powers)), coefficients))
    unknown = jnp.asarray([0, kmax + 1, kmax + 2, kmax + 3, kmax + 4])
    matrix = jnp.stack((z0**unknown, jnp.ones(5), unknown,
                        unknown*(unknown-1), unknown*(unknown-1)*(unknown-2)))
    rhs = jnp.stack((normalization - jnp.sum(coefficients*z0**powers),
                     -jnp.sum(coefficients), -jnp.sum(coefficients*powers),
                     -jnp.sum(coefficients*powers*(powers-1)),
                     -jnp.sum(coefficients*powers*(powers-1)*(powers-2))))
    solved = jnp.linalg.solve(matrix, rhs)
    full = jnp.concatenate((solved[:1], coefficients, solved[1:]))
    # The homogeneous polynomial with only the constant and four tail
    # powers is proportional to (1-z)^4 * sum(comb(j+3,3)*z^j).
    # Floating LU can report finite coefficients at an exact zero of this
    # normalization determinant (for example k=1, z0=-1/4).
    normalized_tail = jnp.polyval(jnp.asarray([math.comb(j+3,3) for j in range(kmax,-1,-1)],
                                              dtype=coefficients.dtype), z0)
    nonsingular = (z0 != 1.) & (normalized_tail != 0.)
    return jnp.where(nonsingular, full, jnp.nan)


def _z_value(q2, coefficients, normalization, t0, tcut, q4_limit):
    full = z_coefficients(coefficients, normalization, t0, tcut, q4_limit=q4_limit)
    return jnp.polyval(full[::-1], z_coordinate(q2, t0, tcut))


def elastic_form_factors(model: str, p, q2, hit_mass, *, isoscalar: bool = False,
                         proton_mass=NATIVE_PROTON_MASS, neutron_mass=NATIVE_NEUTRON_MASS,
                         kmax: int = 4, q4_limit: bool = True):
    """Return [Gep,Gmp,Gen,Gmn]; q2 >= 0 in GeV², masses in GeV.

    Galster isoscalar masses come from the resolved PDG library and must be
    supplied when that branch is selected. BBA07 defaults are native hard-coded
    Constants.h values, explicitly available for low-level provenance.
    Invalid spacelike coordinates return NaN, not a physical zero.
    """
    q2 = jnp.asarray(q2)
    if model in ("Dipole", "Galster"):
        gd = _dipole(q2, p["QEL-Mv" if model == "Dipole" else "EL-Mv"])
        gen = jnp.zeros_like(gd)
        if model == "Galster":
            mass = (proton_mass + neutron_mass)/2 if isoscalar else hit_mass
            tau = q2/(4*mass**2)
            gen = -p["AnomMagnMoment-N"]*tau*gd/(1+p["Galster-Gen-p"]*tau)
        values = (gd, p["AnomMagnMoment-P"]*gd, gen, p["AnomMagnMoment-N"]*gd)
    elif model == "BBA03":
        def fit(g, value):
            return 1/(1+sum(p[f"BBA03-{g}-a{2*i}"]*value**i for i in range(1, 7)))
        qmax = p["BBA03-Q2Max"]
        gp = jnp.where(q2 > qmax, fit("Gmp", q2)*fit("Gep", qmax)/fit("Gmp", qmax), fit("Gep", q2))
        # Native high-Q² ratio contains 0/0 when the proton moment is zero.
        # Do not promote the algebraically cancelled extension at that point.
        gp = jnp.where((q2 > qmax)&(p["AnomMagnMoment-P"] == 0), jnp.nan, gp)
        tau = q2/(4*hit_mass**2)
        gn = -p["AnomMagnMoment-N"]*p["BBA03-Gen-a"]*tau*_dipole(q2,p["EL-Mv"])/(1+p["BBA03-Gen-b"]*tau)
        values = (gp, p["AnomMagnMoment-P"]*fit("Gmp", q2), gn, p["AnomMagnMoment-N"]*fit("Gmn", q2))
    elif model == "BBA05":
        tau = q2/(4*hit_mass**2)
        def fit(g):
            return sum(p[f"BBA05-{g}-a{i}"]*tau**i for i in range(3))/(1+sum(p[f"BBA05-{g}-b{i}"]*tau**i for i in range(1,5)))
        values = (fit("Gep"),p["AnomMagnMoment-P"]*fit("Gmp"),fit("Gen"),p["AnomMagnMoment-N"]*fit("Gmn"))
    elif model == "BBA07":
        tp, tn = q2/(4*proton_mass**2), q2/(4*neutron_mass**2)
        # Algebraically equivalent to 2/(1+sqrt(1+1/t)); finite at t=0.
        xp, xn = (2*jnp.sqrt(t)/(jnp.sqrt(t)+jnp.sqrt(1+t)) for t in (tp,tn))
        def corr(g,x):
            return _lagrange7(x,[p[f"BBA07-{g}-p{i}"] for i in range(1,8)])
        def rational(g):
            return (1+p[f"BBA07-{g}-a1"]*tp)/(1+sum(p[f"BBA07-{g}-b{i}"]*tp**i for i in range(1,4)))
        gp, mp = corr("Gep",xp)*rational("Gep"), corr("Gmp",xp)*rational("Gmp")
        values = (gp,p["AnomMagnMoment-P"]*mp,corr("Gen",xn)*gp*1.7*tn/(1+3.3*tn),jnp.where(p["AnomMagnMoment-P"] == 0,jnp.nan,p["AnomMagnMoment-N"]*corr("Gmn",xn)*mp))
    elif model == "ZExp":
        values = tuple(_z_value(q2,jnp.stack([p[f"QEL-Z_{group}-{i}"] for i in range(kmax)]),p[f"QEL-{g}0"],p["QEL-T0"],p["QEL-Tcut"],q4_limit)
                       for g, group in zip(("Gep","Gmp","Gen","Gmn"),("AP","BP","AN","BN")))
    else:
        raise ValueError(f"Unsupported elastic model: {model}")
    result = jnp.stack(values,axis=-1)
    valid = jnp.isfinite(q2) & (q2 >= 0) & jnp.isfinite(hit_mass) & (hit_mass > 0)
    return jnp.where(valid[...,None], result, jnp.nan)


def axial_form_factor(model: str, p, q2, *, energy=1., target_a: int = 1,
                      kmax: int = 4, q4_limit: bool = True):
    if model in ("Dipole", "MArun"):
        ma = p["QEL-Ma"]
        if model == "MArun" and target_a > 2:
            ma = ma*(1+p["QEL-E0"]/energy)
        result = p["QEL-FA0"]*_dipole(q2,ma)
    elif model == "ZExp":
        result = _z_value(q2,jnp.stack([p[f"QEL-Z_A{i}"] for i in range(1,kmax+1)]),p["QEL-FA0"],p["QEL-T0"],p["QEL-Tcut"],q4_limit)
    else:
        raise ValueError(f"Unsupported axial model: {model}")
    return jnp.where(jnp.isfinite(q2)&(q2>=0)&(energy>0),result,jnp.nan)


def transverse_radicand(q2, amplitude, width):
    """Native magnetic multiplier squared and its zero-amplitude overflow flag."""
    safe_width = jnp.where(width == 0., 1., width)
    exponent = -q2/safe_width
    effective_amplitude = jnp.where(width == 0., 0., amplitude)
    # Native returns the bare form factors before evaluating exp when A=0.
    # Preserve the live A derivative on the ordinary finite exponential branch.
    overflow = (effective_amplitude == 0.) & ~jnp.isfinite(jnp.exp(exponent))
    safe_exponent = jnp.where(overflow, 0., exponent)
    safe_amplitude = jnp.where(overflow, 0., effective_amplitude)
    return 1. + safe_amplitude*q2*jnp.exp(safe_exponent), overflow


def transverse_enhancement(form_factors, q2, amplitude, width):
    """Apply already-resolved native isotope/range A,B to magnetic factors.

    Map resolution is external; missing-map/B=0 fallback is amplitude=0,width=1.
    For B != 0 the A=0 derivative is the continuous native limit, not the
    derivative of a selected zero-amplitude branch. B=0 uses native fallback;
    its B derivative is not qualified.
    """
    rt, _ = transverse_radicand(q2,amplitude,width)
    return jnp.asarray(form_factors)*jnp.stack((jnp.ones_like(rt),jnp.sqrt(rt),jnp.ones_like(rt),jnp.sqrt(rt)),axis=-1)
