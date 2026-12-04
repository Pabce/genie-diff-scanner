"""Checked named MAID RS-provider, RS-width, and literal fallback routes."""
import math

import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Current, Interaction, Parameter, Prediction, Status
from .prediction_adapter import compile_prediction
from ..models import maid_fallback, maid_helicity, maid_integrals, maid_nuclear, maid_nuclear_integrals
from ..models import maid_nuclear_projection, maid_projection, maid_rs_helicity, maid_rs_nuclear, maid_rs_xsec
from ..models import maid_rsbw, maid_rsbw_integrals, maid_rsbw_projection, maid_xsec, res_em, res_rs_em, res_weak


# Exact ordinary XML routes: provider configuration, amplitude source, Q-map,
# owning response contraction, native RS line shape and fallback child switch.
PROFILES = {
    'DirectAS-RSOriginal': ('RSOriginal', 'RSOriginal', 'RSLab', 'DirectAS', False, False),
    'DirectAS-RSOriginalP33': ('RSOriginalP33', 'RSOriginalP33', 'RSLab', 'DirectAS', False, False),
    'RSOriginalP33': ('RSOriginalP33', 'RSOriginalP33', 'RSLab', 'RSFBridge', False, False),
    'RSOriginalP33-QStar': ('RSOriginalP33-QStar', 'RSOriginalP33', 'QStar', 'RSFBridge', False, False),
    'DirectAS-RSOriginalBW': ('Default', 'MAID2007', 'RSLab', 'DirectAS', True, False),
    'DirectAS-RSOriginal-RSOriginalBW': ('RSOriginal', 'RSOriginal', 'RSLab', 'DirectAS', True, False),
    'DirectAS-RSOriginalP33-RSOriginalBW': ('RSOriginalP33', 'RSOriginalP33', 'RSLab', 'DirectAS', True, False),
    'UseRSFallback': ('Default', 'MAID2007', 'RSLab', 'DirectAS', False, True),
}


def compile_maid_variant(spec, *, interaction, observable, numerics=None, free_parameters=None):
    from .maid import _fit_bindings, _OWNING, _P33, _WIDTH

    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    target, probe, hit, resonance = interaction.target, interaction.probe_pdg, interaction.hit_pdg, interaction.native_channel
    free = target.kind == 'nucleon'
    nuclear = target.kind == 'nucleus' and target.A >= 2 and 0 < target.Z < target.A
    if ((not free and not nuclear) or (free and hit != target.pdg) or interaction.current != Current.EM
            or abs(probe) not in (11, 13, 15) or hit not in (2212, 2112)
            or interaction.process != 'RES' or resonance not in res_em.NAMES):
        raise ValueError('Explicit stationary MAID electromagnetic hit and resonance required')
    p33 = resonance == _P33
    name = spec['configuration']
    provider_config, source, q_convention, route, rs_width, fallback = PROFILES[name]
    ordinary = source == 'MAID2007'
    required = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters', 'assets',
                'constants', 'selectors', 'resonance_keys'} | ({'provider_fit'} if ordinary and not p33 else set())
    if set(spec) != required or spec['assets']:
        raise ValueError('Exact explicit resolved MAID provider manifest required')
    owner = 'genie::MAIDRESPXSec/'+name
    provider_owner = 'genie::MAIDHelicityAmplModelEM'+('p' if hit == 2212 else 'n')+'/'+provider_config
    fallback_owner = 'genie::ReinSehgalRESPXSec/EM-NoPauliBlock'
    selectors = {'HelicityAmplAlg': provider_owner, 'AmplitudeSource': source, 'RSQConvention': q_convention,
                 'UseRSFallbackForMissingResonances': fallback, 'ApplyRSNativeWCut': rs_width,
                 'assume_free_nucleon': free, 'BreitWignerMode': 'RSOriginal' if rs_width else 'MAIDW2'}
    if fallback:
        selectors['RSFallbackXSecAlg'] = fallback_owner
    if dict(spec['selectors']) != selectors or any(spec['selectors'][k] is not selectors[k] for k in (
            'UseRSFallbackForMissingResonances', 'ApplyRSNativeWCut', 'assume_free_nucleon')):
        raise ValueError('Declared amplitude, line-shape and child selections differ from the native configuration')
    if rs_width and nuclear:
        raise NotImplementedError('Native RSOriginal BW qualification is stationary free-hit')
    if fallback and observable != 'd2Sigma_dW_dQ2':
        raise NotImplementedError('Literal MAID fallback is exposed for its native W/Q² density')
    resonance_keys = tuple(spec['resonance_keys'])
    allowed = [{f'{key}@{resonance}'} for key in _WIDTH]
    if p33:
        allowed[0].add('DeltaMass')
        allowed[1].add('DeltaWidth')
        allowed[5].add('DeltaXr')
    if len(resonance_keys) != len(allowed) or any(key not in choices for key, choices in zip(resonance_keys, allowed)):
        raise ValueError('Explicit native resolved owning resonance keys required')
    if ordinary and not p33:
        has, groups = _fit_bindings(spec['provider_fit'], resonance, 'MAID2007')
        ff = tuple(key for row in groups for key in row)
        if resonance == 'P11(1440)' and has != (True, False, True):
            raise ValueError('The P11 fit consumes only A12 and S12')
    else:
        has, groups = (), ()
        ff = tuple('helicity:'+k for k in (maid_helicity.P33_SCALARS if ordinary else maid_rs_helicity.PARAMETERS))
    widths = res_weak.WIDTH_KEYS if rs_width else ()
    fb_names = tuple('fallback:'+k for k in res_rs_em.PARAMETERS) if fallback else ()
    p0 = spec['parameters']
    if set(p0) != set((*_OWNING, *resonance_keys, *ff, *widths, *fb_names)):
        raise ValueError('Complete distinct owning, helicity and optional fallback width controls required')
    c = dict(spec['constants'])
    keys = set(maid_xsec.Constants._fields) | {'lepton_mass'} | ({'neutral_pion_mass'} if rs_width or fallback else set())
    if set(c) != keys or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in c.values()):
        raise ValueError('Explicit finite physical constants required')
    ml = c.pop('lepton_mass')
    neutral = c.pop('neutral_pion_mass', None)
    physical = maid_xsec.Constants(**c)
    mass = physical.proton_mass if hit == 2212 else physical.neutron_mass
    index = res_em.NAMES.index(resonance)
    pole = res_weak.Constants().masses[index]
    if rs_width or fallback:
        line = res_rs_em.Constants(**c, neutral_pion_mass=neutral)
        norm_p = {k: p0[('fallback:' if fallback else '')+k] for k in res_weak.WIDTH_KEYS}
        counts = res_weak.normalization_counts(norm_p, line)
        if any(n < 3 or n > 25001 for n in counts):
            raise NotImplementedError('Native Simpson topology exceeds prepared count domain')
    options = maid_xsec.Options(route=route, correction='LinearToW2RSNativeMatch' if rs_width else 'None')
    args = dict(resonance=resonance, orbital=res_em.ORBITAL[index], hit=hit, probe=probe, constants=physical, options=options)
    if nuclear:
        args['target'] = target
    if rs_width:
        args.update(line_constants=line, count=counts[index], apply_cap=True)
    if not ordinary:
        args.update(pole_mass=pole, q_convention=q_convention)
    numerics = Numerics(order=24, relative_tolerance=3e-6) if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')

    density = observable == 'd2Sigma_dW_dQ2'
    projected = observable == 'd2Sigma_dEprime_dcostheta'
    integrated = observable == 'regular_WQ2_total'
    if density:
        coords = ('energy_GeV', 'W_GeV', 'Q2_GeV2')
        if rs_width:
            kernel, measure = maid_rsbw.density, maid_rsbw.MEASURE
        elif fallback:
            kernel = maid_fallback.density
            measure = maid_nuclear.MEASURE if nuclear else maid_fallback.MEASURE
            args.pop('target', None)
            args.update(constants=line, counts=counts)
        else:
            module = maid_rs_nuclear if nuclear else maid_rs_xsec
            kernel, measure = module.density, module.MEASURE
        args['lepton_mass'] = ml
    elif projected:
        coords = ('energy_GeV', 'Eprime_GeV', 'costheta_l')
        module = maid_rsbw_projection if rs_width else maid_nuclear_projection if nuclear else maid_projection
        kernel, measure = module.outgoing_density, module.MEASURE
        args.update(incident_mass=ml, final_mass=ml)
    elif integrated:
        coords = ('energy_GeV',)
        module = maid_rsbw_integrals if rs_width else maid_nuclear_integrals if nuclear else maid_integrals
        kernel, measure = module.regular_total, module.MEASURE
        args['lepton_mass'] = ml
    else:
        raise NotImplementedError('Unknown declared MAID RS-provider observable')
    if not ordinary:
        args['source' if density and not rs_width else 'rs_source'] = source

    def bound(p, row, **quadrature):
        own = {key: p[key] for key in _OWNING}
        res = maid_xsec.ResonanceParameters(*(p[key] for key in resonance_keys))
        hp = {} if groups else {key.removeprefix('helicity:'): p[key] for key in ff}
        opts = dict(args, **quadrature)
        if any(has):
            opts['coefficients'] = jnp.asarray([jnp.asarray([p[key] for key in group]) if group else jnp.zeros(5)
                                               for group in groups])
            opts['has'] = has
        extra = ()
        if rs_width:
            extra = ({key: p[key] for key in widths},)
        elif fallback:
            extra = ({key.removeprefix('fallback:'): p[key] for key in fb_names},)
        raw = kernel(own, res, hp, *extra, *row, **opts)
        status = raw.value_status
        if rs_width or fallback:
            # The elementary normalization quadrature is only valid within
            # the prepared native Simpson-count topology.
            from .weak_res import _topology
            values = extra[0]
            same, _ = _topology(values, line, index, counts[index])
            required = raw.used_fallback if fallback else True
            status = jnp.where(required & ~same & (status <= Status.PHYSICAL_ZERO), Status.UNSUPPORTED, status)
        gradient = jnp.where(raw.gradient_status == Status.UNQUALIFIED, status, raw.gradient_status)
        count = (target.Z if hit == 2212 else target.A-target.Z) if fallback and nuclear else 1
        return Prediction((raw.value*count)[None], status[None], gradient[None], jnp.full((1,), jnp.nan))

    def build(order):
        return lambda p, row: bound(p, row, w_order=order, q_order=order)

    fine = build(2*numerics.order) if integrated else bound
    coarse = build(numerics.order) if integrated else None

    def boundary(p, rows, selected):
        scale = ('RES-EM-XSecScale' in selected) & (p['RES-EM-XSecScale'] == 0)
        own_pole, pion = p[resonance_keys[0]], p['PionMass']
        pion_live = 'PionMass' in selected and not rs_width
        pole_live = resonance_keys[0] in selected and not rs_width
        width_tie = (pion_live or pole_live) & ((own_pole == mass+pion) | (own_pole == mass-pion))
        if (ordinary and p33) or (source == 'RSOriginalP33' and p33):
            width_tie |= ('helicity:DeltaMass' in selected) & (p['helicity:DeltaMass'] == mass)
        if integrated:
            return scale | width_tie | ((pion_live or 'Wcut' in selected) & (p['Wcut'] == mass+pion) & (not rs_width))
        if density:
            e, w, q = rows.T
        else:
            e = rows[:, 0]
            w, q, _ = maid_projection.to_wq2(*rows.T, mass=mass, incident_mass=ml, final_mass=ml)
        support = maid_xsec.support(physical, e, w, q, mass=mass, lepton_mass=ml)
        cut = ('Wcut' in selected) & (w == p['Wcut'])
        if fallback and groups:
            slopes = tuple(key for group in groups for key in group[1:])
            if resonance != 'P11(1440)' and any(key in selected for key in slopes):
                cut |= jnp.all(jnp.asarray([p[key] == 0 for key in slopes])) & (q > 1e-12) & (w < p['Wcut'])
        return scale | width_tie | (support & (cut | (pion_live & ((w == mass+pion) | (w == mass-pion)))))

    inactive = {resonance_keys[i] for i in (2, 3, 4, 5)} | {'EtaNMass'}
    if rs_width:
        inactive |= {resonance_keys[1], 'PionMass'} | (set(widths)-{widths[res_em.INDEX[index]]})
    if source == 'RSOriginal':
        inactive |= {'helicity:DeltaMass', 'helicity:RES-Zeta', 'helicity:RSOriginalPhase'}
    elif source == 'RSOriginalP33':
        inactive |= {'helicity:RES-Omega', 'helicity:RES-Zeta'}
        if not p33:
            inactive |= set(ff)
    if fallback:
        inactive |= {'fallback:'+key for key in ('RES-CC-XSecScale', 'RES-NC-XSecScale', 'RES-Zeta',
                                                'RES-Ma', 'WeinbergAngle', 'CKM-Vud')}
    registry = tuple(Parameter(provider_owner if key.startswith('helicity:') else fallback_owner
                               if key.startswith('fallback:') else owner,
                               'resolved XML', key.split(':', 1)[-1], activity='inactive' if key in inactive else 'active')
                     for key in p0)
    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=coords, measure=measure,
                              fine=fine, coarse=coarse, numerics=numerics, free_parameters=free_parameters,
                              registry=registry, boundary=boundary)
