"""Standalone leptonic kernels for the pinned GENIE NuElectron family.

All densities/integrals use natural GeV units. Native y=(E-E_e)/E is *not*
electron recoil T/E. NuElectron's native total also uses narrower KPhaseSpace
bounds than its raw XSec support; both integrals are explicit below.

Source contracts: NuElectronPXSec.cxx, IMDAnnihilationPXSec.cxx and
KPhaseSpace::YLim at GENIE b230cbdd. No native library is imported here.
"""
from typing import NamedTuple

import jax.numpy as jnp

from diff_xsec.core.contracts import Current, Measure, Prediction, Status, Target


ELECTRON_MASS = 5.109989461e-4
MUON_MASS = 1.056583745e-1
FERMI_CONSTANT = 1.16639e-5
NATIVE_Y_EPSILON = 1e-6

NU_ELECTRON_Y_MEASURE = Measure(("y_native",), "GeV^-2", "per_electron",
    support_description="y_native=1-(T_e+m_e)/E; electron at rest")
NU_ELECTRON_RECOIL_MEASURE = Measure(("T_e", "costheta_e"), "GeV^-3", "per_electron",
    kind="delta", support_description="delta(costheta_e-(1+m_e/E)*sqrt(T_e/(T_e+2*m_e))) dσ/dT_e")


class RecoilMeasure(NamedTuple):
    cosine: object
    dsigma_dT: object
    valid: object


def _check_probe(probe, current=None, *, model="NuElectron"):
    if model == "NuElectron":
        if probe not in (12, -12, 14, -14, 16, -16):
            raise ValueError("NuElectron supports the six neutrino/antineutrino flavors")
        expected = Current.MIXED if abs(probe) == 12 else Current.NC
    else:
        if probe != -12:
            raise ValueError("IMD annihilation requires an electron antineutrino")
        expected = Current.CC
    if current is not None and current != expected:
        raise ValueError(f"Unsupported {model} current: expected {expected.value}")


def target_electrons(target: Target, *, assume_free_electron=False):
    """Native Z multiplicity; an explicit electron target is per free electron."""
    if assume_free_electron or target.kind == "electron":
        return 1
    return target.Z


def _angle(parameters):
    if set(parameters) != {"WeinbergAngle"}:
        raise ValueError("NuElectron active XML physics parameters are exactly {'WeinbergAngle'}; inherited FermiConstant/FineStructureConstant are not read")
    return jnp.asarray(parameters["WeinbergAngle"])


def _valid(energy, electron_mass, fermi_constant, electrons):
    return (jnp.isfinite(energy) & (energy > 0) & jnp.isfinite(electron_mass)
            & (electron_mass > 0) & jnp.isfinite(fermi_constant) & (fermi_constant > 0)
            & jnp.isfinite(electrons) & (electrons >= 0) & (electrons == jnp.floor(electrons)))


def nu_electron_y_support(energy, *, electron_mass=ELECTRON_MASS):
    """Raw native differential support; it can extend below y_native=0."""
    energy = jnp.asarray(energy)
    maximum_recoil_fraction = 1 / (1 + .5 * electron_mass / energy)
    offset = 1 - electron_mass / energy
    return offset - maximum_recoil_fraction, offset


def _nu_coefficients(parameters, energy, probe, electron_mass, fermi_constant, electrons):
    angle = _angle(parameters)
    s = jnp.sin(angle)**2
    minus = (-.5 if abs(probe) == 12 else .5) - s
    plus = -s
    constant = minus**2 if probe > 0 else plus**2
    quadratic = plus**2 if probe > 0 else minus**2
    interference = plus * minus * electron_mass / energy
    prefactor = 2 * fermi_constant**2 * electron_mass * energy * electrons / jnp.pi
    return constant, quadratic, interference, prefactor


def nu_electron_dy(parameters, energy, y, *, probe, current=None, electrons=1,
                   electron_mass=ELECTRON_MASS, fermi_constant=FERMI_CONSTANT):
    """Native dσ/dy in GeV^-2, with exact support and all six flavor signs.

    Unknown parameters/currents fail structurally. Malformed numeric inputs
    return NaN; valid points outside support return physical zero. Compiled
    constants are explicit low-level inputs, not mislabeled active XML controls.
    """
    _check_probe(probe, current)
    energy, y = jnp.asarray(energy), jnp.asarray(y)
    a, b, c, norm = _nu_coefficients(parameters, energy, probe, electron_mass, fermi_constant, electrons)
    recoil = 1 - electron_mass / energy - y
    ymax = 1 / (1 + .5 * electron_mass / energy)
    support = (recoil >= 0) & (recoil <= ymax)
    value = norm * (a + b * (1 - recoil)**2 - c * recoil)
    valid = _valid(energy, electron_mass, fermi_constant, electrons) & jnp.isfinite(y) & jnp.isfinite(_angle(parameters))
    return jnp.where(valid, jnp.where(support, value, 0.), jnp.nan)


def nu_electron_integral(parameters, energy, y_lower, y_upper, *, probe, current=None,
                         electrons=1, electron_mass=ELECTRON_MASS, fermi_constant=FERMI_CONSTANT):
    """Exact polynomial integral over a native-y interval, clipped to raw support.

    All moving bounds remain in the autodiff graph. Coincident clipping bounds
    are piecewise smooth and do not have certified two-sided shape derivatives.
    """
    _check_probe(probe, current)
    energy, y_lower, y_upper = jnp.asarray(energy), jnp.asarray(y_lower), jnp.asarray(y_upper)
    a, b, c, norm = _nu_coefficients(parameters, energy, probe, electron_mass, fermi_constant, electrons)
    ymax = 1 / (1 + .5 * electron_mass / energy)
    offset = 1 - electron_mass / energy
    lower = jnp.clip(offset - y_upper, 0., ymax)
    upper = jnp.clip(offset - y_lower, 0., ymax)
    width = jnp.maximum(upper - lower, 0.)
    # Integrate around interval midpoint to avoid subtracting close primitives.
    middle = (upper + lower) / 2
    value = norm * width * (a + b * ((1 - middle)**2 + width**2 / 12) - c * middle)
    valid = (_valid(energy, electron_mass, fermi_constant, electrons)
             & jnp.isfinite(_angle(parameters)) & jnp.isfinite(y_lower) & jnp.isfinite(y_upper)
             & (y_lower <= y_upper))
    return jnp.where(valid, value, jnp.nan)


def nu_electron_full_support_total(parameters, energy, *, probe, **options):
    """Integral of raw XSec over its complete support; not GENIE Integral()."""
    lo, hi = nu_electron_y_support(energy, electron_mass=options.get("electron_mass", ELECTRON_MASS))
    return nu_electron_integral(parameters, energy, lo, hi, probe=probe, **options)


def native_leptonic_y_bounds(energy, final_lepton_mass, *, electron_mass=ELECTRON_MASS,
                            epsilon=NATIVE_Y_EPSILON):
    """KPhaseSpace::YLim; final mass is the native PDG-table mass, separately."""
    energy = jnp.asarray(energy)
    return jnp.zeros_like(energy) + epsilon, 1 - (final_lepton_mass**2 + electron_mass**2) / (2 * electron_mass * energy) - epsilon


def nu_electron_native_total(parameters, energy, *, probe, final_lepton_mass=ELECTRON_MASS,
                              epsilon=NATIVE_Y_EPSILON, **options):
    """Exact integral over native total-provider bounds, including 1e-6 cuts.

    Reversed native bounds at very low E are rejected as invalid, not accepted
    as negative cross sections. This function does not emulate GSL error.
    ``electrons`` is the total-provider multiplicity. Native Integral clones
    Interaction without its free-electron bit, so its multiplicity is target Z
    even when the original differential request was per free electron. Use
    full_support_total for the free-electron measure integral instead.
    """
    lo, hi = native_leptonic_y_bounds(energy, final_lepton_mass,
        electron_mass=options.get("electron_mass", ELECTRON_MASS), epsilon=epsilon)
    result = nu_electron_integral(parameters, energy, lo, hi, probe=probe, **options)
    valid = jnp.isfinite(final_lepton_mass) & (final_lepton_mass > 0) & jnp.isfinite(epsilon) & (epsilon >= 0)
    return jnp.where(valid, result, jnp.nan)


def nu_electron_recoil_measure(parameters, energy, recoil_energy, *, probe, **options):
    """Delta measure in electron recoil energy/angle for an electron at rest."""
    energy, recoil_energy = jnp.asarray(energy), jnp.asarray(recoil_energy)
    me = options.get("electron_mass", ELECTRON_MASS)
    y = 1 - (recoil_energy + me) / energy
    value = nu_electron_dy(parameters, energy, y, probe=probe, **options) / energy
    cosine = (1 + me / energy) * jnp.sqrt(jnp.maximum(recoil_energy, 0.) / (jnp.maximum(recoil_energy, 0.) + 2 * me))
    valid = jnp.isfinite(value) & jnp.isfinite(recoil_energy) & (recoil_energy >= 0)
    return RecoilMeasure(jnp.where(valid, cosine, jnp.nan), jnp.where(valid, value, jnp.nan), valid)


def nu_electron_recoil_bin(parameters, energy, recoil_lower, recoil_upper, *, probe,
                            cosine_lower=0., cosine_upper=1., **options):
    """Integrate the analytic delta measure over a recoil-energy/angle rectangle."""
    energy = jnp.asarray(energy)
    me = options.get("electron_mass", ELECTRON_MASS)
    def recoil_at_cosine(c):
        return 2 * me * energy**2 * c**2 / (me * (2 * energy + me) + energy**2 * (1 - c**2))
    lo = jnp.maximum(recoil_lower, recoil_at_cosine(cosine_lower))
    hi = jnp.minimum(recoil_upper, recoil_at_cosine(cosine_upper))
    # Empty intersections are physical zero, including completely outside bins.
    hi = jnp.maximum(hi, lo)
    value = nu_electron_integral(parameters, energy, 1 - (hi + me) / energy,
                                 1 - (lo + me) / energy, probe=probe, **options)
    valid = (jnp.isfinite(recoil_lower) & jnp.isfinite(recoil_upper)
             & (recoil_lower >= 0) & (recoil_lower <= recoil_upper)
             & jnp.isfinite(cosine_lower) & jnp.isfinite(cosine_upper)
             & (cosine_lower >= 0) & (cosine_lower <= cosine_upper) & (cosine_upper <= 1))
    return jnp.where(valid, value, jnp.nan)


def nu_electron_prediction(parameters, energy, y, *, probe, **options):
    """Shared component/status result; gradient status covers selected XML angle.

    Energy/mass/bin-boundary derivatives need their own support-domain checks.
    WeinbergAngle never moves this kernel's support.
    """
    value = nu_electron_dy(parameters, energy, y, probe=probe, **options)
    value = jnp.atleast_1d(value)[None, ...]
    status = jnp.where(~jnp.isfinite(value), Status.INVALID_INPUT,
                      jnp.where(value == 0, Status.PHYSICAL_ZERO, Status.OK))
    return Prediction(value, status, status, jnp.zeros_like(value))


def _no_annihilation_parameters(parameters):
    if parameters:
        raise ValueError("IMDAnnihilationPXSec has no active XML physics parameters; numerical integrator settings are not fit coordinates")


def imd_annihilation_threshold(*, electron_mass=ELECTRON_MASS, muon_mass=MUON_MASS):
    return jnp.maximum((muon_mass**2 - electron_mass**2) / (2 * electron_mass), 0.)


def imd_annihilation_y_support(energy, *, electron_mass=ELECTRON_MASS, muon_mass=MUON_MASS):
    energy = jnp.asarray(energy)
    two = 2 * electron_mass * energy
    offset = 1 - (muon_mass**2 + electron_mass**2) / two
    width = jnp.maximum(1 - muon_mass**2 / (two + electron_mass**2), 0.)
    return offset - width, offset


def imd_annihilation_dy(parameters, energy, y, *, probe=-12, current=None, electrons=1,
                        electron_mass=ELECTRON_MASS, muon_mass=MUON_MASS, fermi_constant=FERMI_CONSTANT):
    """Native inverse-muon-decay annihilation dσ/dy (GeV^-2), anti-nu_e only."""
    _no_annihilation_parameters(parameters)
    _check_probe(probe, current, model="IMDAnnihilation")
    energy, y = jnp.asarray(energy), jnp.asarray(y)
    two = 2 * electron_mass * energy
    recoil = 1 - y - (muon_mass**2 + electron_mass**2) / two
    maximum = 1 - muon_mass**2 / (two + electron_mass**2)
    value = fermi_constant**2 * electrons / jnp.pi * (two * (1-recoil)**2 - (muon_mass**2-electron_mass**2)*(1-recoil))
    valid = (_valid(energy, electron_mass, fermi_constant, electrons) & jnp.isfinite(y)
             & jnp.isfinite(muon_mass) & (muon_mass > electron_mass))
    return jnp.where(valid, jnp.where((recoil >= 0) & (recoil <= maximum), value, 0.), jnp.nan)


def imd_annihilation_integral(parameters, energy, y_lower, y_upper, *, probe=-12, current=None,
                              electrons=1, electron_mass=ELECTRON_MASS, muon_mass=MUON_MASS,
                              fermi_constant=FERMI_CONSTANT):
    """Exact integral with threshold and moving support; no frozen endpoint."""
    _no_annihilation_parameters(parameters)
    _check_probe(probe, current, model="IMDAnnihilation")
    energy, y_lower, y_upper = jnp.asarray(energy), jnp.asarray(y_lower), jnp.asarray(y_upper)
    two = 2 * electron_mass * energy
    offset = 1 - (muon_mass**2 + electron_mass**2) / two
    maximum = jnp.maximum(1 - muon_mass**2 / (two + electron_mass**2), 0.)
    lo, hi = jnp.clip(offset-y_upper, 0., maximum), jnp.clip(offset-y_lower, 0., maximum)
    width = jnp.maximum(hi-lo, 0.)
    middle = (lo+hi)/2
    value = fermi_constant**2 * electrons / jnp.pi * width * (two*((1-middle)**2+width**2/12)-(muon_mass**2-electron_mass**2)*(1-middle))
    valid = (_valid(energy, electron_mass, fermi_constant, electrons) & jnp.isfinite(muon_mass)
             & (muon_mass > electron_mass) & jnp.isfinite(y_lower) & jnp.isfinite(y_upper) & (y_lower <= y_upper))
    return jnp.where(valid, value, jnp.nan)


def imd_annihilation_full_support_total(parameters, energy, *, probe=-12, **options):
    lo, hi = imd_annihilation_y_support(energy, electron_mass=options.get("electron_mass", ELECTRON_MASS),
                                       muon_mass=options.get("muon_mass", MUON_MASS))
    return imd_annihilation_integral(parameters, energy, lo, hi, probe=probe, **options)


def imd_annihilation_native_total(parameters, energy, *, probe=-12, final_lepton_mass=MUON_MASS,
                                   epsilon=NATIVE_Y_EPSILON, **options):
    """Integral over native phase-space limits, using target Z for multiplicity.

    A small above-threshold region has reversed native integration limits; it
    is rejected, while below-threshold configurations are physical zero.
    """
    me, mm = options.get("electron_mass", ELECTRON_MASS), options.get("muon_mass", MUON_MASS)
    lo, hi = native_leptonic_y_bounds(energy, final_lepton_mass, electron_mass=me, epsilon=epsilon)
    value = imd_annihilation_integral(parameters, energy, lo, hi, probe=probe, **options)
    threshold = imd_annihilation_threshold(electron_mass=me, muon_mass=mm)
    below = jnp.asarray(energy) <= threshold
    value = jnp.where(below, 0., value)
    valid = (jnp.isfinite(energy) & (jnp.asarray(energy)>0) & jnp.isfinite(final_lepton_mass)
             & (final_lepton_mass > me) & jnp.isfinite(epsilon) & (epsilon >= 0)
             & _valid(energy, me, options.get("fermi_constant", FERMI_CONSTANT), options.get("electrons", 1))
             & jnp.isfinite(mm) & (mm > me))
    return jnp.where(valid, value, jnp.nan)
