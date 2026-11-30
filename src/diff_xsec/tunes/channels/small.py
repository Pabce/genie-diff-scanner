"""Coherent pion production and the small channels of a GENIE tune.

Generators built here and the one algorithm each accepts:

    COH-CC-PION, COH-NC-PION   genie::BergerSehgalCOHPiPXSec2015/Default
    QEL-CC-CHARM               genie::KovalenkoQELCharmPXSec/Default
    QEL-CC-LAMBDA              genie::PaisQELLambdaPXSec/Default
    NUE-EL                     genie::NuElectronPXSec/Default
    IMD                        genie::BardinIMDRadCorPXSec/Default
    IMD-ANH                    genie::IMDAnnihilationPXSec/Default
    DFR-CC, DFR-NC             genie::ReinDFRPXSec/Default

Each builder returns None where GENIE's interaction lists produce nothing for
the probe and target, and raises Unsupported when the tune selects another
algorithm or sub-algorithm. Cross sections are GeV^-2 per target.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ..api import Channel, Unsupported
from ...assets import grv98
from ...core import bardin as bardin_core
from ...core import coherent_bs as coherent_core
from ...core import strange_pais as pais_core
from ...core.contracts import Current, Target
from ...models import bardin_imd, bardin_integrals, charm_kovalenko, leptonic, strange_pais
from ...models import coherent_bs as coherent_point
from ...models import coherent_bs_integrals as coherent_total
from ...models import diffractive_rein
from ...models import diffractive_rein_split_integrals as diffractive_total
from ...models.free_weak import weak_q2_limits
from ...models.inelastic_phase_space import Constants as PhaseConstants

REPO = Path(__file__).resolve().parents[4]
GENIE_DATA = Path(os.environ.get('DIFF_XSEC_GENIE_DATA', '/Users/pbarham/opt/genie-dev/data'))
COHERENT_PION_INPUTS = REPO/'audit/full-port-execution-2026-10-31/coherent-bs/source/pion-inputs.json'
ION_MASSES = REPO/'config/cevns-heading15-target-catalogue.json'
DIFFRACTIVE_INPUTS = REPO/'audit/full-port-execution-2026-10-31/diffractive/standalone-integrals-tau-v1/inputs.json'
GRV98_GRID = GENIE_DATA/'evgen/pdfs/GRV98lo_patched.LHgrid'

PROTON, NEUTRON = 2212, 2112
FREE_PROTON = 1000010010
LEPTON_MASS = dict(coherent_core.LEPTON_MASSES)          # charged-lepton mass by |neutrino pdg|
NUCLEON_MASS = dict(pais_core.HIT_MASSES)
HYPERON_MASS = dict(pais_core.HYPERON_MASSES)
# GENIE takes the charmed-baryon masses from its own PDG table, which differs
# from the current PDG values (Lambda_c 2.2849, not 2.28646).
CHARM_MASS = {4122: 2.2849, 4212: 2.4535, 4222: 2.4529}
GF = pais_core.CONSTANTS['gf']
# Defaults compiled into KovalenkoQELCharmPXSec::LoadConfig; the XML normally sets none of them.
KOVALENKO_SOURCE_DEFAULTS = {'Scale-LambdaP': .8*.0102, 'Scale-SigmaP': .8*.0028, 'Scale-SigmaPP': .8*.0159,
                             'Res-DeltaM-Lambda': .56, 'Res-DeltaM-Sigma': .20, 'Mo': float(np.sqrt(.1))}
PAIS_HYPERONS = ((3122, PROTON), (3212, PROTON), (3112, NEUTRON))


def build(tune, generator, probe, target, *, accuracy=1e-3):
    builders = {'COH-CC-PION': _coherent, 'COH-NC-PION': _coherent, 'QEL-CC-CHARM': _charm,
                'QEL-CC-LAMBDA': _hyperon, 'NUE-EL': _nu_electron, 'IMD': _inverse_muon_decay,
                'IMD-ANH': _imd_annihilation, 'DFR-CC': _diffractive, 'DFR-NC': _diffractive}
    if generator not in builders:
        raise Unsupported(f'{generator} is not a coherent or small channel')
    if not jax.config.x64_enabled:
        raise RuntimeError("diff_xsec.tunes needs JAX x64: jax.config.update('jax_enable_x64', True)")
    if generator in ('COH-CC-PION', 'COH-NC-PION') and tune.model(generator)[0] == 'genie::ReinSehgalCOHPiPXSec':
        from . import coherent_rein_sehgal
        return coherent_rein_sehgal.build(tune, generator, probe, target, accuracy=accuracy)
    if abs(probe) not in LEPTON_MASS:
        return None
    return builders[generator](tune, generator, probe, target, _level(accuracy))


# ----------------------------------------------------------------------------
# shared helpers

def _level(accuracy):
    """0: 1e-3 production rule, 1: 1e-4 check rule, 2: anything finer."""
    return 0 if accuracy >= 1e-3 else 1 if accuracy >= 1e-4 else 2


def _ion(target):
    """(A, Z) of an ion code 10LZZZAAAI."""
    if target // 100000000 != 10:
        raise ValueError(f'Target must be an ion PDG code, got {target}')
    return (target // 10) % 1000, (target // 10000) % 1000


def _require_model(tune, generator, algorithm):
    selected = tune.model(generator)
    if selected != (algorithm, 'Default'):
        raise Unsupported(f'{generator}: {selected[0]}/{selected[1]} is not implemented, only {algorithm}/Default')
    return tune.algorithm(algorithm, 'Default')


def _require(settings, owner, key, expected):
    if settings.get(key) != expected:
        raise Unsupported(f'{owner}: {key}={settings.get(key)!r} is not implemented, only {expected!r}')


def _read(tune, owner, key, default=None):
    """(name, value) of a continuous key as the algorithm `owner` sees it.

    The name is the bare XML key unless the owner resolves it differently from
    CommonParam, in which case it is namespaced so the tune keeps two coordinates.
    """
    values = tune.algorithm(owner)
    if key not in values:
        if default is None:
            raise Unsupported(f'{owner} does not define {key}')
        return key, float(default)
    value = float(values[key])
    common = tune.sets('CommonParam.xml')
    shared = common.get('Tunable', {}).get(key)
    if shared is None:
        shared = next((s[key] for name, s in common.items() if name != 'Tunable' and key in s), value)
    return (key if float(shared) == value else f'{owner}:{key}'), value


def _q2_nodes(lower, upper, rule, breaks=(), offset=.5):
    """Gauss-Legendre Q2 nodes and weights on panels uniform in log(Q2 + offset):
    dipole-like densities fall over a few GeV^2 while the kinematic range grows
    like 2ME. `breaks` are Q2 values where the integrand has a kink; they become
    panel edges."""
    panels, order = rule
    x, w = np.polynomial.legendre.leggauss(order)
    a, b = jnp.log(lower + offset), jnp.log(upper + offset)
    edges = a + (b - a)*jnp.linspace(0., 1., panels + 1)
    if breaks:
        edges = jnp.sort(jnp.concatenate((edges, jnp.clip(jnp.log(jnp.asarray(breaks) + offset), a, b))))
    width = jnp.diff(edges)
    position = jnp.exp(edges[:-1, None] + width[:, None]*jnp.asarray((x + 1)/2))
    return (position - offset).ravel(), (width[:, None]*jnp.asarray(w/2)*position).ravel()


def _over_energies(kernel):
    """Apply a compiled scalar-energy kernel to each energy. The loop keeps the
    compiled kernel independent of how many energies are asked for."""
    def run(theta, energies):
        energies = jnp.atleast_1d(jnp.asarray(energies, dtype=jnp.float64))
        return jnp.stack([kernel(theta, energies[i]) for i in range(energies.shape[0])])
    return run


def _channel(generator, probe, target, algorithm, names, values, kernel, notes, constant=None):
    """Assemble a Channel. `names` are the public parameter names in the order
    of the kernel's parameter vector; `constant` maps positions the channel
    does not depend on to the values held there."""
    constant = constant or {}
    public = {name: value for i, (name, value) in enumerate(zip(names, values)) if i not in constant}
    run = _over_energies(kernel)

    def sigma(parameters, energies):
        if set(parameters) != set(public):
            raise KeyError(f'{generator} takes exactly {sorted(public)}')
        theta = jnp.stack([jnp.asarray(constant[i] if i in constant else parameters[name], dtype=jnp.float64)
                           for i, name in enumerate(names)]) if names else jnp.zeros(0)
        return run(theta, energies)

    return Channel(name=generator, probe=probe, target=target, algorithm=f'{algorithm}/Default',
                   parameters=public, sigma=sigma, differentiable=tuple(public), notes=tuple(notes))


def _is_zero_tangent(tangent):
    return isinstance(tangent, jax.custom_derivatives.SymbolicZero)


# ----------------------------------------------------------------------------
# coherent pion production: Berger-Sehgal 2015 on a nucleus at rest

@lru_cache(maxsize=None)
def _coherent_assets():
    data = json.loads(COHERENT_PION_INPUTS.read_text())
    return (coherent_point.PionNucleonFit(**data['fit']),
            coherent_point.PionNucleusTable(**data['nucleus_table']),
            json.loads(ION_MASSES.read_text())['masses'])


@lru_cache(maxsize=None)
def _coherent_kernel(current, mass_number, target_mass, lepton_mass, order):
    fit, table, _ = _coherent_assets()
    options = dict(mass_number=mass_number, target_mass=target_mass, lepton_mass=lepton_mass, current=current,
                   use_rs_pion_xsec=False, fit=fit, nucleus_table=table, constants=coherent_core.CONSTANTS)

    def pack(theta):
        return {'COH-Ma': theta[0], 'COH-Ro': theta[1], 'CabibboAngle': theta[2], 'integrator::COH-Q2-max': theta[3]}

    def integral(smooth, cap, energy):
        theta = jnp.concatenate((smooth, jnp.atleast_1d(cap)))
        return coherent_total.integral(pack(theta), energy, y_order=order, q_order=order, **options).value

    @jax.custom_jvp
    def value(theta, energy):
        return integral(theta[:3], theta[3], energy)

    def tangent(primals, tangents):
        # The Q2 nodes end at the COHXSec cap. Differentiate the integrand at a
        # fixed cap and add the cap's boundary term (the density integrated over
        # y on the Q2 = cap face) explicitly.
        (theta, energy), (direction, energy_direction) = primals, tangents
        direction = jnp.zeros_like(theta) if _is_zero_tangent(direction) else direction
        if _is_zero_tangent(energy_direction):
            out, slope = jax.jvp(lambda s: integral(s, theta[3], energy), (theta[:3],), (direction[:3],))
        else:
            out, slope = jax.jvp(lambda s, e: integral(s, theta[3], e), (theta[:3], energy),
                                 (direction[:3], energy_direction))
        face = coherent_total.q_cap_face(pack(theta), energy, y_order=order, **options)
        return out, slope + face*direction[3]

    value.defjvp(tangent, symbolic_zeros=True)
    return jax.jit(value)


def _coherent(tune, generator, probe, target, level):
    current = 'CC' if generator == 'COH-CC-PION' else 'NC'
    mass_number, _ = _ion(target)
    if mass_number < 2:
        return None                                   # GENIE: coherent scattering needs a nucleus
    algorithm = 'genie::BergerSehgalCOHPiPXSec2015'
    settings = _require_model(tune, generator, algorithm)
    _require(settings, algorithm, 'XSec-Integrator', 'genie::COHXSec/Default')
    _require(settings, algorithm, 'COH-UseRSPionXSec', False)
    masses = _coherent_assets()[2]
    if str(target) not in masses:
        raise Unsupported(f'{generator}: no ion mass for target {target}')
    owner = f'{algorithm}/Default'
    read = [_read(tune, owner, 'COH-Ma'), _read(tune, owner, 'COH-Ro'), _read(tune, owner, 'CabibboAngle'),
            _read(tune, 'genie::COHXSec/Default', 'COH-Q2-max')]
    names, values = zip(*read)
    lepton_mass = LEPTON_MASS[abs(probe)] if current == 'CC' else 0.
    kernel = _coherent_kernel(current, mass_number, float(masses[str(target)]), lepton_mass, (6, 10, 20)[level])
    notes = ['COHXSec integrates this algorithm over kASmallNum < Q2 < COH-Q2-max; COH-Q2-min and COH-t-max are not used by it',
             'identical for neutrinos and antineutrinos']
    constant = None
    if current == 'NC':
        constant = {2: values[2]}                     # the Cabibbo angle only enters the charged current
    return _channel(generator, probe, target, algorithm, names, values, kernel, notes, constant)


# ----------------------------------------------------------------------------
# diffractive pion production: Rein on a free proton

@lru_cache(maxsize=None)
def _diffractive_assets():
    data = json.loads(DIFFRACTIVE_INPUTS.read_text())
    table = diffractive_rein.PionTable(**{k: jnp.asarray(v, dtype=jnp.float64) for k, v in data['table'].items()})
    return table, diffractive_rein.Constants(**data['constants']), PhaseConstants(**data['phase_constants'])


@lru_cache(maxsize=None)
def _diffractive_kernel(current, lepton_mass, order):
    table, constants, phase = _diffractive_assets()
    integrand = dict(mass=constants.proton_mass, current=current, table=table, constants=constants)
    geometry = dict(integrand, lepton_mass=lepton_mass, phase_constants=phase, shared_tmax=True, t_order=order,
                    p_order=order, t_panels=4, physical=True, owner_cut=True, probe_mass=0.)

    def pack(theta):
        return {'DFR-Ma': theta[0], 'DFR-Beta': theta[1], 'phase::DFR-t-max': theta[2]}

    def nodes(theta, energy, **face):
        return diffractive_total.reduced_nodes(pack(theta), energy, **geometry, **face).reduced

    def on_nodes(theta, energy, rule):
        return diffractive_total.integrate_nodes(pack(theta), energy, rule, **integrand).value

    @jax.custom_jvp
    def value(theta, energy):
        return on_nodes(theta, energy, nodes(theta, energy))

    def tangent(primals, tangents):
        # Ma and beta only enter the integrand; t-max is the upper edge of the
        # t integration, so its derivative is the integrand on the t = t-max face.
        (theta, energy), (direction, energy_direction) = primals, tangents
        direction = jnp.zeros_like(theta) if _is_zero_tangent(direction) else direction
        rule = nodes(theta, energy)
        out, slope = jax.jvp(lambda s: on_nodes(jnp.concatenate((s, theta[2:])), energy, rule),
                             (theta[:2],), (direction[:2],))
        slope = slope + on_nodes(theta, energy, nodes(theta, energy, fixed_t=theta[2]))*direction[2]
        if not _is_zero_tangent(energy_direction):
            slope = slope + jax.jvp(lambda e: on_nodes(theta, e, nodes(theta, e)), (energy,), (energy_direction,))[1]
        return out, slope

    value.defjvp(tangent, symbolic_zeros=True)
    return jax.jit(value)


def _diffractive(tune, generator, probe, target, level):
    if target != FREE_PROTON:
        return None                                   # GENIE: diffraction off free protons only
    current = 'CC' if generator == 'DFR-CC' else 'NC'
    algorithm = 'genie::ReinDFRPXSec'
    settings = _require_model(tune, generator, algorithm)
    _require(settings, algorithm, 'XSec-Integrator', 'genie::DFRXSec/Default')
    owner = f'{algorithm}/Default'
    cap_name, cap = _read(tune, 'genie::DFRXSec/Default', 'DFR-t-max')
    phase_cap = tune.common('Diffractive')['DFR-t-max']          # read again by KPhaseSpace
    if float(phase_cap) != cap:
        raise Unsupported(f'{generator}: DFRXSec DFR-t-max={cap} differs from the phase-space value {phase_cap}')
    read = [_read(tune, owner, 'DFR-Ma'), _read(tune, owner, 'DFR-Beta'), (cap_name, cap)]
    names, values = zip(*read)
    lepton_mass = LEPTON_MASS[abs(probe)] if current == 'CC' else 0.
    kernel = _diffractive_kernel(current, lepton_mass, (24, 48, 96)[level])
    return _channel(generator, probe, target, algorithm, names, values, kernel,
                    ['identical for neutrinos and antineutrinos',
                     'DFR-t-max is one coordinate: the same CommonParam value caps KPhaseSpace and DFRXSec'])


# ----------------------------------------------------------------------------
# quasielastic charm: Kovalenko, neutrinos only

@lru_cache(maxsize=None)
def _grv98():
    if not GRV98_GRID.is_file():
        raise FileNotFoundError(f'GRV98 LO grid not found at {GRV98_GRID}; set DIFF_XSEC_GENIE_DATA')
    return grv98.prepare(grv98.load(GRV98_GRID))


@lru_cache(maxsize=None)
def _charm_kernel(probe, target, lepton_mass, rule):
    grid = _grv98()
    mass_number, protons = _ion(target)
    counts = {PROTON: protons, NEUTRON: mass_number - protons}
    nucleus = Target(target, mass_number, protons)
    channels = [(charm, hit) for charm, (hit, *_) in charm_kovalenko.CHANNELS.items() if counts[hit]]

    def one(theta, energy, charm, hit):
        mass, baryon = NUCLEON_MASS[hit], CHARM_MASS[charm]
        lower, upper, allowed = weak_q2_limits(energy, mass, baryon, lepton_mass)       # QELXSec limits
        allowed &= upper > lower
        energy = jnp.where(allowed, energy, 20.)
        # The GRV98 lookup scale is max(0.3, Q2) and the grid starts at 0.8 GeV^2: two kinks in Q2.
        q2, weight = _q2_nodes(jnp.where(allowed, lower, .1), jnp.where(allowed, upper, 1.), rule, breaks=(.3, .8))
        controls = {'charm': dict(zip(charm_kovalenko.KEYS, theta)), 'pdf': {}}
        density = jax.vmap(lambda q: charm_kovalenko.prediction(
            grid, controls, energy, q, target=nucleus, hit_pdg=hit, probe_pdg=probe, current=Current.CC,
            charm_pdg=charm, hit_mass=mass, resonance_mass=baryon, lepton_mass=lepton_mass, gf=GF,
            assume_free_nucleon=True).values[0])(q2)
        return jnp.where(allowed, counts[hit]*jnp.sum(weight*density), 0.)

    return jax.jit(lambda theta, energy: sum(one(theta, energy, charm, hit) for charm, hit in channels)), channels


def _charm(tune, generator, probe, target, level):
    if probe < 0:
        return None                                   # GENIE lists nu + N -> l- + charmed baryon only
    algorithm = 'genie::KovalenkoQELCharmPXSec'
    settings = _require_model(tune, generator, algorithm)
    _require(settings, algorithm, 'PDF-Set', 'genie::GRV98LO/Default')
    _require(settings, algorithm, 'XSec-Integrator', 'genie::QELXSec/Default')
    owner = f'{algorithm}/Default'
    read = [_read(tune, owner, key, KOVALENKO_SOURCE_DEFAULTS[key]) for key in charm_kovalenko.KEYS]
    names, values = zip(*read)
    kernel, channels = _charm_kernel(probe, target, LEPTON_MASS[probe], ((2, 6), (3, 10), (6, 20))[level])
    used = set()
    for charm, _hit in channels:
        used |= {charm_kovalenko.CHANNELS[charm][1], charm_kovalenko.CHANNELS[charm][2], 'Mo'}
    constant = {i: values[i] for i, key in enumerate(charm_kovalenko.KEYS) if key not in used}
    return _channel(generator, probe, target, algorithm, names, values, kernel,
                    ['sum of Lambda_c+ and Sigma_c+ on neutrons and Sigma_c++ on protons, stationary nucleons',
                     'parameters absent from the XML take the defaults compiled into KovalenkoQELCharmPXSec',
                     'Charm-Mass is not read by this algorithm'], constant)


# ----------------------------------------------------------------------------
# quasielastic hyperon production: Pais, antineutrinos only

@lru_cache(maxsize=None)
def _hyperon_kernel(probe, target, lepton_mass, rule):
    mass_number, protons = _ion(target)
    counts = {PROTON: protons, NEUTRON: mass_number - protons}
    nucleus = Target(target, mass_number, protons)
    constants = pais_core.CONSTANTS

    def controls(theta):
        p = dict(zip(pais_core.KEYS, theta))
        return {'CabibboAngle': p['CabibboAngle'],
                'form_factors': {'elastic': {k: p[k] for k in pais_core.ELASTIC_KEYS},
                                 'axial': {k: p[k] for k in pais_core.AXIAL_KEYS},
                                 'strange': {k: p[k] for k in pais_core.SU3_KEYS}}}

    def one(theta, energy, hyperon, hit):
        mass, recoil = NUCLEON_MASS[hit], HYPERON_MASS[hyperon]
        lower, upper, allowed = weak_q2_limits(energy, mass, recoil, lepton_mass)       # QELXSec limits
        allowed &= upper > lower
        energy = jnp.where(allowed, energy, 5.)
        q2, weight = _q2_nodes(jnp.where(allowed, lower, .1), jnp.where(allowed, upper, 1.), rule)
        density = strange_pais.prediction(
            controls(theta), energy, q2, target=nucleus, hit_pdg=hit, probe_pdg=probe, current=Current.CC,
            hyperon_pdg=hyperon, hit_mass=mass, hyperon_mass=recoil, lepton_mass=lepton_mass, gf=GF,
            assume_free_nucleon=True, pion_mass=constants['pion_mass'],
            proton_mass=constants['bba07_proton_mass'], neutron_mass=constants['bba07_neutron_mass']).values[0]
        return jnp.where(allowed, counts[hit]*jnp.sum(weight*density), 0.)

    channels = [(hyperon, hit) for hyperon, hit in PAIS_HYPERONS if counts[hit]]
    return jax.jit(lambda theta, energy: sum(one(theta, energy, hyperon, hit) for hyperon, hit in channels))


def _hyperon(tune, generator, probe, target, level):
    if probe > 0:
        return None                                   # Delta S = Delta Q: antineutrinos only
    algorithm = 'genie::PaisQELLambdaPXSec'
    settings = _require_model(tune, generator, algorithm)
    _require(settings, algorithm, 'FormFactorsAlg', 'genie::LwlynSmithFFDeltaS/Default')
    _require(settings, algorithm, 'XSec-Integrator', 'genie::QELXSec/Default')
    form = 'genie::LwlynSmithFFDeltaS/Default'
    choices = tune.algorithm(form)
    elastic, axial = 'genie::BBA07ELFormFactorsModel/Default', 'genie::DipoleAxialFormFactorModel/Default'
    _require(choices, form, 'ElasticFormFactorsModel', elastic)
    _require(choices, form, 'AxialFormFactorModel', axial)
    _require(choices, form, 'UseElFFTransverseEnhancement', False)
    read = []
    for key in pais_core.KEYS:
        owner = (f'{algorithm}/Default' if key == 'CabibboAngle' else axial if key in pais_core.AXIAL_KEYS
                 else form if key in pais_core.SU3_KEYS or key.startswith('AnomMagnMoment') else elastic)
        read.append(_read(tune, owner, key))
    names, values = zip(*read)
    kernel = _hyperon_kernel(probe, target, LEPTON_MASS[-probe], ((4, 8), (6, 12), (10, 24))[level])
    return _channel(generator, probe, target, algorithm, names, values, kernel,
                    ['sum of Lambda and Sigma0 on protons and Sigma- on neutrons, stationary nucleons',
                     'BBA07 elastic and dipole axial form factors only'])


# ----------------------------------------------------------------------------
# scattering on atomic electrons: Z electrons per target

def _electrons(target):
    return _ion(target)[1]


@lru_cache(maxsize=None)
def _nu_electron_kernel(probe, electrons):
    electron = leptonic.ELECTRON_MASS

    def kernel(theta, energy):
        # NuElectronXSec integrates y over KPhaseSpace::YLim; the polynomial integral is exact.
        lower, upper = leptonic.native_leptonic_y_bounds(energy, electron, electron_mass=electron)
        return leptonic.nu_electron_integral({'WeinbergAngle': theta[0]}, energy, lower, jnp.maximum(upper, lower),
                                             probe=probe, electrons=electrons)
    return jax.jit(kernel)


def _nu_electron(tune, generator, probe, target, level):
    electrons = _electrons(target)
    if electrons == 0:
        return None
    algorithm = 'genie::NuElectronPXSec'
    settings = _require_model(tune, generator, algorithm)
    _require(settings, algorithm, 'XSec-Integrator', 'genie::NuElectronXSec/Default')
    name, value = _read(tune, f'{algorithm}/Default', 'WeinbergAngle')
    return _channel(generator, probe, target, algorithm, (name,), (value,), _nu_electron_kernel(probe, electrons),
                    ['analytic; nu_e and anti-nu_e include the charged-current exchange term'])


@lru_cache(maxsize=None)
def _imd_kernel(electrons, order):
    pinned = bardin_core.CONSTANTS
    constants = bardin_imd.Constants(**{k: pinned[k] for k in bardin_imd.Constants._fields})

    def kernel(theta, energy):
        # The y support already carries the KPhaseSpace limits and the threshold.
        return bardin_integrals.full_support_total({}, energy, order=order, li2_order=order, electrons=electrons,
                                                   constants=constants, final_mass=pinned['final_mass'],
                                                   epsilon=pinned['epsilon'])
    return jax.jit(kernel)


def _inverse_muon_decay(tune, generator, probe, target, level):
    electrons = _electrons(target)
    if probe != 14 or electrons == 0:
        return None                                   # nu_mu e- -> mu- nu_e
    algorithm = 'genie::BardinIMDRadCorPXSec'
    settings = _require_model(tune, generator, algorithm)
    _require(settings, algorithm, 'XSec-Integrator', 'genie::IMDXSec/Default')
    return _channel(generator, probe, target, algorithm, (), (), _imd_kernel(electrons, (32, 64, 128)[level]),
                    ['one-loop radiative corrections of Bardin and Dokuchaeva; no XML physics parameters'])


@lru_cache(maxsize=None)
def _imd_annihilation_kernel(electrons):
    electron, muon = leptonic.ELECTRON_MASS, leptonic.MUON_MASS

    def kernel(theta, energy):
        lower, upper = leptonic.native_leptonic_y_bounds(energy, muon, electron_mass=electron)
        value = leptonic.imd_annihilation_integral({}, energy, lower, jnp.maximum(upper, lower), probe=-12,
                                                   electrons=electrons)
        return jnp.where(energy > leptonic.imd_annihilation_threshold(), value, 0.)
    return jax.jit(kernel)


def _imd_annihilation(tune, generator, probe, target, level):
    electrons = _electrons(target)
    if probe != -12 or electrons == 0:
        return None                                   # anti-nu_e e- -> mu- anti-nu_mu
    algorithm = 'genie::IMDAnnihilationPXSec'
    settings = _require_model(tune, generator, algorithm)
    _require(settings, algorithm, 'XSec-Integrator', 'genie::IMDXSec/Default')
    return _channel(generator, probe, target, algorithm, (), (), _imd_annihilation_kernel(electrons),
                    ['analytic; no XML physics parameters'])
