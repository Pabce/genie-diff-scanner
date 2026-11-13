"""Checked named ordinary MAID electromagnetic point, projection and integral."""
import math

import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Current, Interaction, Prediction, Parameter, Status
from .prediction_adapter import compile_prediction
from ..models import maid_helicity, maid_integrals, maid_nuclear, maid_nuclear_integrals
from ..models import maid_nuclear_projection, maid_projection, maid_xsec, res_em


_P33 = 'P33(1232)'
_OWNING = ('RES-EM-XSecScale', 'Wcut', 'PionMass', 'EtaNMass')
_WIDTH = ('Mass', 'Width', 'PiBR', 'TwoPiBR', 'EtaBR', 'Xr')
_AMP = ('A12', 'A32', 'S12')
_FIT = ('A0', 'Alpha', 'A2', 'A4', 'Beta')
_VARIANTS = {
    'Default': ('Default', maid_xsec.Options()),
    'DirectAS': ('Default', maid_xsec.Options()),
    'DirectAS-MAID2008': ('MAID2008', maid_xsec.Options()),
    'DirectAS-MAID2007Width': ('Default', maid_xsec.Options(running_width='MAID2007')),
    'DirectAS-PiNChannelBW': ('Default', maid_xsec.Options(running_width='MAID2007', pion_numerator=True)),
    'DirectAS-NoDRJoin': ('Default', maid_xsec.Options(use_join=False)),
    'DirectAS-FullMAIDWidth': ('Default', maid_xsec.Options(running_width='MAID2007', total_width='FullMAID',
                                                          use_eta=True, use_two_pion=True)),
    'DirectAS-MAID2008LuisComparison': ('MAID2008-P33WidthScaled', maid_xsec.Options(
        running_width='MAID2007', total_width='FullMAID', use_eta=True, use_two_pion=True, use_join=False)),
}


def _fit_bindings(fit, resonance, source):
    if set(fit) != {'has', 'keys'} or len(fit['has']) != 3 or any(type(x) is not bool for x in fit['has']):
        raise ValueError('Explicit static native fit availability and coefficient keys required')
    has = tuple(fit['has'])
    if len(fit['keys']) != 3:
        raise ValueError('Explicit native A12, A32 and S12 fit groups required')
    groups = tuple(tuple(row) for row in fit['keys'])
    for amplitude, row, enabled in zip(_AMP, groups, has):
        if not enabled:
            if row:
                raise ValueError('Absent amplitudes must omit inactive coefficient keys')
            continue
        base = tuple(f'{amplitude}@{resonance}-{suffix}' for suffix in _FIT)
        if len(row) != 5 or any(key not in (f'helicity:{name}', f'helicity:{source}-{name}') for key, name in zip(row, base)):
            raise ValueError('Each active amplitude needs its five exact native winning coefficient reads')
    return has, groups


def compile_maid(spec, *, interaction, observable, numerics=None, free_parameters=None):
    if spec['configuration'] not in _VARIANTS:
        from .maid_variants import PROFILES, compile_maid_variant
        if spec['configuration'] not in PROFILES:
            raise NotImplementedError('No common route for the requested MAID owning configuration')
        return compile_maid_variant(spec, interaction=interaction, observable=observable, numerics=numerics,
                                    free_parameters=free_parameters)
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters', 'assets',
              'constants', 'selectors', 'resonance_keys'}
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    target, probe, hit, resonance = interaction.target, interaction.probe_pdg, interaction.hit_pdg, interaction.native_channel
    p33 = resonance == _P33
    if (set(spec) != fields | (set() if p33 else {'provider_fit'}) or spec['assets']):
        raise ValueError('Exact resolved named MAID manifest required')
    free = target.kind == 'nucleon'
    nuclear = target.kind == 'nucleus' and target.A >= 2 and 0 < target.Z < target.A
    if ((not nuclear and not free) or (free and hit != target.pdg) or interaction.current != Current.EM
            or abs(probe) not in (11, 13, 15) or hit not in (2212, 2112)
            or interaction.process != 'RES' or resonance not in res_em.NAMES):
        raise NotImplementedError('Explicit stationary MAID electromagnetic hit/resonance required')
    provider_config, options = _VARIANTS[spec['configuration']]
    provider = 'genie::MAIDHelicityAmplModelEM'+('p' if hit == 2212 else 'n')+'/'+provider_config
    source = 'MAID2007' if provider_config == 'Default' else 'MAID2008'
    expected = {'HelicityAmplAlg': provider, 'AmplitudeSource': source, 'UseRSFallbackForMissingResonances': False,
                'ApplyRSNativeWCut': False, 'assume_free_nucleon': free, 'BreitWignerMode': 'MAIDW2'}
    selectors = dict(spec['selectors'])
    if selectors != expected or any(selectors[key] is not expected[key] for key in (
            'UseRSFallbackForMissingResonances', 'ApplyRSNativeWCut', 'assume_free_nucleon')):
        raise NotImplementedError('Explicit matching named MAIDW2 selectors required')
    resonance_keys = tuple(spec['resonance_keys'])
    choices = [{f'{name}@{resonance}'} for name in _WIDTH]
    if p33:
        for index, key in ((0, 'DeltaMass'), (1, 'DeltaWidth'), (5, 'DeltaXr')):
            choices[index].add(key)
    if len(resonance_keys) != len(choices) or any(key not in allowed for key, allowed in zip(resonance_keys, choices)):
        raise ValueError('Explicit winning per-resonance controls or source fallback keys required')
    scale_width = p33 and provider_config == 'MAID2008-P33WidthScaled'
    has, groups = (None, ()) if p33 else _fit_bindings(spec['provider_fit'], resonance, source if hit == 2212 else 'MAID2007')
    if p33:
        ff = tuple('helicity:'+key for key in (*maid_helicity.P33_SCALARS, *(('LuisWidthScale',) if scale_width else ())))
    else:
        ff = tuple(key for group in groups for key in group)
        if resonance == 'P11(1440)' and has != (True, False, True):
            raise ValueError('The P11 fit consumes only the native A12 and S12 groups')
    if set(spec['parameters']) != set((*_OWNING, *resonance_keys, *ff)):
        raise ValueError('All represented owning, resonance and provider controls required')
    c = dict(spec['constants'])
    if set(c) != set(maid_xsec.Constants._fields) | {'lepton_mass'} or any(
            type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in c.values()):
        raise ValueError('Explicit positive finite MAID physical constants required')
    ml = c.pop('lepton_mass')
    constants = maid_xsec.Constants(**c)
    mass = constants.proton_mass if hit == 2212 else constants.neutron_mass
    orbital = 'SPDF'.index(resonance[0])
    child_options = dict(resonance=resonance, orbital=orbital, hit=hit, probe=probe, constants=constants, options=options)
    if nuclear:
        child_options['target'] = target
    numerics = Numerics(order=24, relative_tolerance=3e-6) if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')

    def evaluate(kernel, p, row, **other):
        owning = {key: p[key] for key in _OWNING}
        parameters = maid_xsec.ResonanceParameters(*(p[key] for key in resonance_keys))
        provider_values = {key.removeprefix('helicity:'): p[key] for key in ff} if p33 else {}
        args = dict(child_options, **other)
        if p33:
            args['apply_p33_width_scale'] = scale_width
        elif any(has):
            args['coefficients'] = jnp.asarray([jnp.asarray([p[key] for key in group]) if group else jnp.zeros(5)
                                               for group in groups])
            args['has'] = has
        raw = kernel(owning, parameters, provider_values, *row, **args)
        status = raw.value_status[None]
        gradient = jnp.where(raw.gradient_status[None] == Status.UNQUALIFIED, status, raw.gradient_status[None])
        return Prediction(raw.value[None], status, gradient, jnp.full((1,), jnp.nan))

    coarse = None
    if observable == 'd2Sigma_dW_dQ2':
        coordinates = ('energy_GeV', 'W_GeV', 'Q2_GeV2')
        child = maid_nuclear if nuclear else maid_xsec
        measure = child.MEASURE
        fine = lambda p, row: evaluate(child.density, p, row, lepton_mass=ml)
    elif observable == 'd2Sigma_dEprime_dcostheta':
        coordinates = ('energy_GeV', 'Eprime_GeV', 'costheta_l')
        child = maid_nuclear_projection if nuclear else maid_projection
        measure = child.MEASURE
        fine = lambda p, row: evaluate(child.outgoing_density, p, row, incident_mass=ml, final_mass=ml)
    elif observable == 'regular_WQ2_total':
        if not options.use_join or options.total_width != 'PionOnly':
            raise NotImplementedError('Regular MAID integral requires PionOnly weighted width and native DR join')
        coordinates = ('energy_GeV',)
        child = maid_nuclear_integrals if nuclear else maid_integrals
        measure = child.MEASURE

        def integrated(order):
            return lambda p, row: evaluate(child.regular_total, p, row, lepton_mass=ml, w_order=order, q_order=order)

        coarse, fine = integrated(numerics.order), integrated(2*numerics.order)
    else:
        raise NotImplementedError('Named MAID supports the declared density, outgoing projection and regular integral')

    def boundary(p, rows, selected):
        tie = ('RES-EM-XSecScale' in selected) & (p['RES-EM-XSecScale'] == 0)
        if p33:
            tie |= ('helicity:DeltaMass' in selected) & (p['helicity:DeltaMass'] == mass)
        pole, pion, eta = p[resonance_keys[0]], p['PionMass'], p['EtaNMass']
        masses = [(2, pion, 'PionMass')]
        if options.use_two_pion:
            masses.append((3, 2*pion, 'PionMass'))
        if options.use_eta:
            masses.append((4, eta, 'EtaNMass'))
        for branch, threshold, key in masses:
            tie |= ((key in selected) or (resonance_keys[0] in selected)) & (
                (pole == mass+threshold) | (pole == mass-threshold))
            if branch > 2 or options.pion_numerator or options.total_width == 'FullMAID':
                tie |= (resonance_keys[branch] in selected) & (p[resonance_keys[branch]] == 0)
        slopes = tuple(key for group in groups for key in group[1:])
        moves_provider = resonance != 'P11(1440)' and any(key in selected for key in slopes)
        provider_tie = moves_provider and jnp.all(jnp.asarray([p[key] == 0 for key in slopes]))
        if observable == 'regular_WQ2_total':
            return tie | (provider_tie & (p['Wcut'] > mass+pion)) | ((('PionMass' in selected) or ('Wcut' in selected)) & (p['Wcut'] == mass+pion))
        e = rows[:, 0]
        if observable == 'd2Sigma_dW_dQ2':
            w, q2 = rows[:, 1], rows[:, 2]
        else:
            w, q2, _ = maid_projection.to_wq2(*rows.T, mass=mass, incident_mass=ml, final_mass=ml)
        kinematic = maid_xsec.support(constants, e, w, q2, mass=mass, lepton_mass=ml)
        cut = options.use_join & ('Wcut' in selected) & (w == p['Wcut'])
        threshold = jnp.zeros_like(w, dtype=bool)
        for _, meson, key in masses:
            threshold |= (key in selected) & ((w == mass+meson) | (w == mass-meson))
        provider_tie &= (q2 > 1e-12) & ((not options.use_join) | (w < p['Wcut']))
        return tie | (kinematic & (cut | threshold | provider_tie))

    owner = 'genie::MAIDRESPXSec/'+spec['configuration']
    inactive = set()
    if not options.use_eta:
        inactive.update(('EtaNMass', resonance_keys[4]))
    if not options.use_two_pion:
        inactive.add(resonance_keys[3])
    if not options.pion_numerator and options.total_width != 'FullMAID':
        inactive.add(resonance_keys[2])
    if options.running_width == 'RSOriginal' and not options.use_two_pion and not options.eta_damping:
        inactive.add(resonance_keys[5])
    if not options.use_join:
        inactive.add('Wcut')
    registry = tuple(Parameter(provider if key.startswith('helicity:') else owner, 'resolved XML',
                               key.removeprefix('helicity:'), activity='inactive' if key in inactive else 'active')
                     for key in spec['parameters'])
    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=coordinates,
                              measure=measure, fine=fine, coarse=coarse, numerics=numerics,
                              free_parameters=free_parameters, registry=registry, boundary=boundary)
