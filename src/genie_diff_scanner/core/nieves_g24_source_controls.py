"""Checked G24 1 GeV total and independently qualified source tangents."""
import hashlib
import json
from importlib.resources import files
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from .compiled import Numerics
from .contracts import Current, Interaction, Measure, Parameter, Target
from .nieves_scaled_operators import with_yield_scaled_derivatives
from .prediction_adapter import compile_prediction, scalar_prediction

KEYS=('nuclear::SRC-Fraction','nuclear::LFG-MomentumCutOff')
DEFAULTS=(.151364,.7)
STEPS=(.001,.002)
FIXTURE_SHA='bf3c6d732e6f0f67f7c6112bf0157df2e6a6382d48a48dd333229c0c4332ac74'
TAG='G24_20i_06_22c/C12/numu-CC/1GeV/ZExp/ForcePositive/RPA+Coulomb'
SHARED_SRC_PROFILES = {
    TAG.replace('G24_20i_06_22c', tune)
    for tune in ('AR23_20i_00_000', 'G24_20i_00_000')
}
TOTAL='nieves_owning_total'
RADIUS='NUCL-R0'
RADIUS_NOMINAL=1.4
RADIUS_COLUMN=-1.7530311984992894e-21
REMOVAL='nuclear::RFG-NucRemovalE@Pdg=1000060120'
REMOVAL_NOMINAL=.01
SIGNED_REMOVAL_MIX_SHA='e44c0d76da412cb8c8b3d4ca55036621e56e39e11284501560906c353a6cc6db'
REMOVAL_COLUMN=-4.0706705078838963e-10
PMAX='nuclear::LFG-MomentumMax'
SCALE='CoulombScale'
LITERAL_MIX_SHA='d5993a3524e31d7f2ac8e955c9e97baa1a5b69db8fc417e7e9f8b9275d40005b'
LITERAL_NOMINAL=1.2870523553651388e-10
LITERAL_SCALE_COLUMN=1.59187327495921e-12

def compile_g24_source_controls(spec, *, interaction, observable, numerics=None, free_parameters=None, asset_root=None):
    supported=Interaction(14,Current.CC,Target(1000060120,12,6),'QEL',2112)
    profile = spec.get('reference_profile')
    if interaction!=supported or observable!=TOTAL or profile not in (TAG, *SHARED_SRC_PROFILES):
        raise ValueError('Expected the independently qualified G24 C12 charged-current total')
    radius_tangent = spec.get('generated_g24_r0_tangent', False)
    removal_tangent = spec.get('generated_g24_removal_tangent', False)
    finite_radius = spec.get('generated_g24_finite_r0', False)
    finite_removal = spec.get('generated_g24_finite_removal', False)
    signed_removal_mix = spec.get('generated_g24_signed_removal_mix', False)
    literal_scale = spec.get('generated_g24_literal_coulomb_scale', False)
    pmax_contact = spec.get('generated_g24_pmax_contact', False)
    literal_mix = spec.get('generated_g24_literal_coulomb_source_mix', False)
    if any(type(flag) is not bool for flag in (radius_tangent, removal_tangent, finite_radius, finite_removal, signed_removal_mix, literal_scale, pmax_contact, literal_mix)):
        raise ValueError('Expected boolean G24 nominal tangent selectors')
    shared_source = profile in SHARED_SRC_PROFILES
    if shared_source and (not literal_mix or pmax_contact or finite_radius or finite_removal or signed_removal_mix):
        raise ValueError('The 0.12 SRC tunes require the qualified literal Coulomb source mixture')
    source_defaults = (.12, .7) if shared_source else DEFAULTS
    if literal_mix and not literal_scale:
        raise ValueError('G24 literal field and source mixing requires the literal scale profile')
    if pmax_contact and (radius_tangent or removal_tangent or literal_scale):
        raise ValueError('The G24 pmax contact is checked at the nominal owning profile')
    if finite_radius:
        if not radius_tangent or removal_tangent:
            raise ValueError('The G24 finite R0 profile requires only the radius response')
        if free_parameters is None:
            free_parameters = (RADIUS,)
        elif tuple(free_parameters) != (RADIUS,):
            raise ValueError('The G24 finite R0 profile qualifies only the radius derivative')
    if signed_removal_mix:
        if not removal_tangent or radius_tangent or finite_removal:
            raise ValueError('G24 signed removal mixture requires fixed vertices and a discrete removal setting')
        if free_parameters is None:
            free_parameters = KEYS
    if finite_removal:
        if not removal_tangent or radius_tangent:
            raise ValueError('The G24 finite removal profile requires only the removal response')
        if free_parameters is None:
            free_parameters = (REMOVAL,)
        elif tuple(free_parameters) != (REMOVAL,):
            raise ValueError('The G24 finite removal profile qualifies only the removal derivative')
    if literal_scale:
        if radius_tangent or removal_tangent:
            raise ValueError('The G24 literal scale profile fixes radius and source controls')
        if free_parameters is None:
            free_parameters = (*KEYS,SCALE) if literal_mix else (SCALE,)
        elif not literal_mix and tuple(free_parameters) != (SCALE,):
            raise ValueError('The G24 literal scale profile qualifies only the scale derivative')
    expected = dict(zip(KEYS, source_defaults))
    if radius_tangent:
        expected[RADIUS] = RADIUS_NOMINAL
    if removal_tangent:
        expected[REMOVAL] = REMOVAL_NOMINAL
    if literal_scale:
        expected[SCALE] = 1.
    if pmax_contact:
        expected[PMAX] = 1.
    if (spec.get('schema_version')!=1 or spec.get('algorithm')!='genie::NievesQELCCPXSec'
            or spec.get('configuration')!='ZExp' or spec.get('parameters')!=expected):
        raise ValueError('Require the exact qualified G24 source coordinates and resolved values')
    selector = spec['generated_g24_source_rule']
    if selector is True:
        path = files('genie_diff_scanner.assets').joinpath('nieves_g24_source_controls.json')
    else:
        path = Path(selector)
        if asset_root is not None:
            path = Path(asset_root) / path
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=FIXTURE_SHA:
        raise ValueError('Bad identity for audited G24 physical source rule')
    source=json.loads(raw)
    assert source['schema_version']==1 and source['physics']==TAG
    def load(which,count):
        table=np.asarray(source['rows'][str(which)])
        if (table.shape!=(count,5) or not np.isfinite(table).all()
                or np.any(table<0) or np.any(table[:,2]>1)
                or abs(table[:,0].sum()-1)>2e-14 or np.any(table[:,1]>=.698)):
            raise ValueError('Incomplete G24 physical source basis')
        return jnp.asarray(table.T)
    old,new=load(2,876),load(3,1311)
    def literal_law(p, x):
        value = LITERAL_NOMINAL + LITERAL_SCALE_COLUMN * (p[SCALE] - 1.)
        return scalar_prediction(jnp.where(x[0]==1.,value,jnp.nan))
    def source_rate(rows, f, cut):
        w,k,q,u,v=rows
        core=(1-f)/(1-DEFAULTS[0])
        tail=(f/DEFAULTS[0])*(1/k-1/DEFAULTS[1])/(1/k-1/cut)
        return w@((core*u+tail*v)/(core*(1-q)+tail*q))

    def load_literal_mixed_law():
        contents = files('genie_diff_scanner.assets').joinpath('nieves_g24_literal_mix.json').read_bytes()
        if hashlib.sha256(contents).hexdigest() != LITERAL_MIX_SHA:
            raise ValueError('Bad identity for the qualified G24 literal mixture')
        table = np.asarray(json.loads(contents)['rows'])
        if (table.shape != (884,9) or not np.isfinite(table).all()
                or abs(table[:,0].sum()-1.) > 2e-14):
            raise ValueError('Incomplete G24 literal mixture rule')
        w,k,q,vr,vl,base,susceptibility,tail_base,tail_susceptibility = jnp.asarray(table.T)
        def point(p,x):
            f,cut = (p[key] for key in KEYS)
            scale = p[SCALE]
            full = base + (scale*vl-vr)*susceptibility
            tail = tail_base + (scale-1.)*vl*tail_susceptibility
            core_factor = (1.-f)/(1.-DEFAULTS[0])
            tail_factor = (f/DEFAULTS[0])*(1.-k/DEFAULTS[1])/(1.-k/cut)
            mixed = (core_factor*(full-tail)+tail_factor*tail)/(core_factor*(1.-q)+tail_factor*q)
            value = w @ jnp.where((q<1e-15)|(q>1.-1e-15),full,mixed)
            return scalar_prediction(jnp.where(x[0]==1.,value,jnp.nan))
        return point

    def law(rows):
        def point(p, x):
            value=source_rate(rows,*(p[k] for k in KEYS))
            if radius_tangent:
                value += RADIUS_COLUMN * (p[RADIUS] - RADIUS_NOMINAL)
            if removal_tangent:
                value += REMOVAL_COLUMN * (p[REMOVAL] - REMOVAL_NOMINAL)
            return scalar_prediction(jnp.where(x[0]==1.,value,jnp.nan))
        return point
    def load_signed_removal_law():
        tangent_bytes = files('genie_diff_scanner.assets').joinpath('nieves_g24_mixed_removal_tangent.json').read_bytes()
        if hashlib.sha256(tangent_bytes).hexdigest() != 'da40a6e52cb129b24da16c1db0853a270ef474a6400d7734837d3a416fd01f7b':
            raise ValueError('Bad identity for the analytic G24 mixed removal tangent')
        mixed_table = np.asarray(json.loads(tangent_bytes))
        if mixed_table.shape != (884,8) or not np.isfinite(mixed_table).all():
            raise ValueError('Incomplete analytic G24 mixed removal tangent')
        weight,fermi,share0,full0,dfull,tail0,dtail,dshare = jnp.asarray(mixed_table.T)
        content = files('genie_diff_scanner.assets').joinpath('nieves_g24_signed_removal_mix.json').read_bytes()
        if hashlib.sha256(content).hexdigest() != SIGNED_REMOVAL_MIX_SHA:
            raise ValueError('Bad identity for the finite signed G24 removal mixture')
        payload = json.loads(content)
        offsets = tuple(payload['knots'])
        table = np.asarray(payload['rows'])
        if (table.shape != (4,884,5) or not np.isfinite(table).all()
                or np.any(np.abs(table[:,:,0].sum(axis=1)-1.) > 5e-13)):
            raise ValueError('Incomplete finite signed G24 removal mixture')
        values = jnp.asarray(table)
        knots = jnp.asarray(offsets)
        def point(p,x):
            idx = jnp.argmax(p[REMOVAL] == knots)
            _,k,share,full,tail = values[idx].T
            f,cut = (p[key] for key in KEYS)
            cf = (1.-f)/(1.-DEFAULTS[0])
            tf = (f/DEFAULTS[0])*(1.-k/DEFAULTS[1])/(1.-k/cut)
            mix = (cf*(full-tail)+tf*tail)/(cf*(1.-share)+tf*share)
            rate = jnp.sum(jnp.where((share<1e-15)|(share>1.-1e-15),full,mix))
            # Quotient rule for the conditioned mixed histogram at nominal removal.
            # Both the tail response and its probability acquire a moving-cap term.
            relative = (f/DEFAULTS[0]) * (1-fermi/DEFAULTS[1]) / ((1-fermi/cut)*cf) - 1.
            norm = 1. + relative*share0
            shell = (full0 + relative*tail0)/norm
            slope = weight @ ((dfull + relative*(dtail-shell*dshare))/norm)
            nominal = source_rate(new,f,cut) + (p[REMOVAL]-REMOVAL_NOMINAL)*slope
            rate = jnp.where(p[REMOVAL]==REMOVAL_NOMINAL,nominal,rate)
            return scalar_prediction(jnp.where(x[0]==1.,rate,jnp.nan))
        return point, offsets
    if signed_removal_mix:
        signed_law, signed_knots = load_signed_removal_law()
    def domain(p):
        if pmax_contact and any(float(p[key]) != default for key, default in expected.items()):
            raise ValueError('The G24 pmax contact is verified only at the nominal source point')
        if literal_scale:
            if not .99 <= float(p[SCALE]) <= 1.01:
                raise ValueError('Finite literal G24 scale exceeds the matched signed scale range')
            if not literal_mix and any(float(p[key]) != expected[key] for key in KEYS):
                raise ValueError('Finite literal G24 scale requires the matched fixed source and signed scale range')
        elif finite_radius:
            if any(float(p[key]) != expected[key] for key in KEYS):
                raise ValueError('Finite G24 R0 requires the nominal correlated momentum law')
            if not RADIUS_NOMINAL - .002 <= float(p[RADIUS]) <= RADIUS_NOMINAL + .002:
                raise ValueError('Finite G24 R0 exceeds the checked signed radius range')
        elif signed_removal_mix:
            if float(p[REMOVAL]) not in (*signed_knots,REMOVAL_NOMINAL):
                raise ValueError('Use one of the four matched G24 signed removal settings')
        elif finite_removal:
            if any(float(p[key]) != expected[key] for key in KEYS):
                raise ValueError('Finite G24 removal requires the nominal correlated momentum law')
            if not REMOVAL_NOMINAL - 3e-5 <= float(p[REMOVAL]) <= REMOVAL_NOMINAL + 3e-5:
                raise ValueError('Finite G24 removal exceeds the checked signed range')
        elif (radius_tangent or removal_tangent) and any(float(p[key]) != default for key, default in expected.items()):
            raise ValueError('G24 mixed tangent composition is qualified at the nominal source point')
        if any(not v-h<=float(p[k])<=v+h for k,v,h in zip(KEYS,source_defaults,STEPS,strict=True)):
            raise ValueError('G24 active source coordinates exceed their independent signed qualification')
    param_registry=tuple(Parameter('genie::LocalFGM/SpectralFunctionLikeWithCorrelation',
             'IntegralNuclearModel',key.split('::')[1],activity='active',units=units)
             for key,units in zip(KEYS,('fraction','GeV'),strict=True))
    if radius_tangent:
        param_registry += (Parameter('genie::NievesQELCCPXSec','ZExp',RADIUS,activity='active',units='fm'),)
    if removal_tangent:
        param_registry += (Parameter('genie::LocalFGM/SpectralFunctionLikeWithCorrelation',
                                     'IntegralNuclearModel',REMOVAL.split('::')[1],
                                     activity='active',units='GeV'),)
    if literal_scale:
        param_registry += (Parameter('genie::NievesQELCCPXSec','ZExp',SCALE,activity='active',units='ratio'),)
    if pmax_contact:
        param_registry += (Parameter('genie::LocalFGM/SpectralFunctionLikeWithCorrelation',
                                     'IntegralNuclearModel',PMAX.split('::')[1],
                                     activity='active',units='GeV'),)
    available = None
    if pmax_contact:
        available = lambda parameters,points,selected: PMAX not in selected
    if signed_removal_mix:
        available = lambda parameters,points,selected: (REMOVAL not in selected) | (parameters[REMOVAL] == REMOVAL_NOMINAL)
        fine,coarse = signed_law,None
    elif literal_mix:
        fine,coarse = load_literal_mixed_law(),None
    elif literal_scale:
        fine,coarse = literal_law,None
    else:
        fine,coarse = law(new),law(old)
    adapter=compile_prediction(spec,interaction=interaction,observable=observable,coordinates=('beam_energy',),
             measure=Measure((),'GeV^-2','per_nucleus',kind='total'),fine=fine,coarse=coarse,
             numerics=Numerics(relative_tolerance=3e-6) if numerics is None else numerics,
             free_parameters=free_parameters,registry=param_registry,parameter_validator=domain,available=available)
    return with_yield_scaled_derivatives(adapter)
