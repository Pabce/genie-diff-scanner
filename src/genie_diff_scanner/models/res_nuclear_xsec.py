"""Stationary nuclear weak RES densities from explicit elementary inputs.

Source: pinned GENIE b230cbdd ReinSehgalRESPXSec, BSKLNBaseRESPXSec2014 and
MKSPPPXSec2020. GENIE Collaboration attribution is retained in the elementary
and Pauli modules. This is a fixed, on-shell hit-nucleon state, with species
multiplicity; it is not a nuclear momentum, removal-energy or radius average.
All dimensions use GeV^-5. MK applies Pauli only to the pion-azimuth-integrated
three-dimensional measure, exactly as its native implementation does.
"""
import jax.numpy as jnp
from . import res_nuclear as nuclear, res_weak as rs, res_bskln as bs, res_mk as mk
from .free_weak import LEPTON_MASSES


def _check(spec, family, hit, measure):
    if not isinstance(spec, nuclear.NuclearSpec):
        raise TypeError('Explicit static NuclearSpec required')
    if (spec.family, spec.hit_pdg, spec.measure) != (family, hit, measure):
        raise ValueError('Nuclear family, hit species and measure must match the elementary density')


def _apply(value, active, w, q2, *, spec, mass, pion, table):
    # Native returns before its Pauli algebra outside elementary support.
    # Evaluate inactive geometry safely, keeping malformed active table/mass
    # inputs invalid even when the requested state has physical zero support.
    factor = nuclear.multiplier(jnp.where(active, w, 1.3),
                                jnp.where(active, q2, .2), spec=spec,
                                nucleon_mass=mass, pion_mass=pion, table=table)
    count = 1 if spec.assume_free else spec.count
    result = jnp.where(active, value*factor.value, value*count)
    return jnp.where(factor.valid, result, jnp.nan)


def _res_support(p, c, energy, w, q2, *, current, probe, hit, resonance):
    supported = rs.support(c, energy, w, q2, current=current, probe=probe, hit=hit)
    index = rs.res_em.INDEX[resonance]
    cap = c.masses[resonance] + jnp.minimum(p[rs.WIDTH_KEYS[index]], p[rs.WIDTH_KEYS[1]])*c.widths[resonance]
    same = (probe > 0 and hit == 2212) or (probe < 0 and hit == 2112)
    channel = not(current == 'CC' and not rs.DELTA[resonance] and same)
    return supported & channel & (w <= cap) & (w < p['Wcut'])


def rs_density(parameters, energy, w, q2, *, spec, current, probe, hit,
               resonance, counts, constants=rs.Constants(), tau_table=None,
               charged_pion_mass=.13957018, table=None):
    """Stationary RS d²sigma/dW dQ² per nucleus, GeV^-5."""
    _check(spec, 'RS', hit, 'WQ2')
    value = rs.density(parameters, energy, w, q2, current=current, probe=probe,
                       hit=hit, resonance=resonance, counts=counts,
                       constants=constants, tau_table=tau_table)
    active = _res_support(parameters, constants, energy, w, q2, current=current,
                          probe=probe, hit=hit, resonance=resonance)
    mass = constants.proton_mass if hit == 2212 else constants.neutron_mass
    return _apply(value, active, w, q2, spec=spec, mass=mass,
                  pion=charged_pion_mass, table=table)


def bskln_density(parameters, energy, w, q2, *, spec, current, probe, hit,
                  resonance, counts, constants=rs.Constants(), profile=bs.Profile(),
                  charged_pion_mass=.13957018, table=None):
    """Stationary BSKLN d²sigma/dW dQ² per nucleus, GeV^-5.

    The elementary provider's open angular-domain and normalization-cell
    restrictions apply without alteration. The profile is explicit.
    """
    _check(spec, 'BSKLN', hit, 'WQ2')
    value = bs.density(parameters, energy, w, q2, current=current, probe=probe,
                       hit=hit, resonance=resonance, counts=counts,
                       constants=constants, profile=profile,
                       charged_pion_mass=charged_pion_mass)
    active = _res_support(parameters, constants, energy, w, q2, current=current,
                          probe=probe, hit=hit, resonance=resonance)
    mass = constants.proton_mass if hit == 2212 else constants.neutron_mass
    return _apply(value, active, w, q2, spec=spec, mass=mass,
                  pion=charged_pion_mass, table=table)


def mk_density(parameters, energy, w, q2, cosine, *, spec, channel, probe,
               branching, constants=mk.Constants(), resonances=tuple(range(18)),
               phi=None, author_code=False, table=None):
    """Stationary MK d³ or d⁴sigma per nucleus, GeV^-5.

    Supplying phi selects the native four-dimensional measure with species
    count alone. Its azimuth integral must not be identified with the native
    three-dimensional Pauli-blocked density.
    """
    current, hit = mk.channel_info(channel, probe)
    _check(spec, 'MK', hit, 'WQ2ctp' if phi is None else 'WQ2ctpphi')
    value = mk.density(parameters, energy, w, q2, cosine, channel=channel,
                       probe=probe, branching=branching, constants=constants,
                       resonances=resonances, phi=phi, author_code=author_code)
    mass = (constants.proton_mass+constants.neutron_mass)/2
    ml = LEPTON_MASSES[abs(probe)] if current == 'CC' else 0.
    threshold = ((mass+constants.pion_mass+ml)**2-mass*mass)/(2*mass)
    wl, wh, ql, qh = mk.bounds(energy, w, final_mass=ml, constants=constants)
    wh = jnp.where(parameters['MK-WMax'] >= wl, jnp.minimum(wh, parameters['MK-WMax']), wh)
    active = (energy >= threshold) & (w >= wl) & (w <= wh) & (q2 >= ql) & (q2 <= qh)
    return _apply(value, active, w, q2, spec=spec, mass=mass,
                  pion=constants.pion_mass, table=table)
