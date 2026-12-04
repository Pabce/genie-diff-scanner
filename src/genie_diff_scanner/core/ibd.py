"""Checked free SV, total-only KLV oxygen and source-defined IBD map routing."""
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp

from .compiled import CompiledModel, Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction, Status
from ..models import ibd as model

SV = 'genie::StrumiaVissaniIBDPXSec'
KLV = 'genie::KLVOxygenIBDPXSec'
MAP = 'genie::IBDXSecMap'
CHILDREN = {SV+'/Default':SV,KLV+'/Default':KLV}
ASSET_SHA = 'd3fc69e50841b7d69bcb329ceed7b7eafe826b9c0961e2a125945bbca259a156'
O16 = 1000080160
SV_NATIVE = 'native_dSigma_dQ2'
SV_SUPPORT = 'supported_dSigma_dQ2'
Q2_BIN = 'Q2_bin'
TOTAL = 'total'
LEPTON_SPECTRUM = 'dSigma_dlepton_energy'
LEPTON_BIN = 'lepton_energy_bin'
LEPTON_RECT = 'lepton_energy_angle_bin'


@dataclass(frozen=True)
class CompiledIBD(CompiledModel):
    requires_checked_composition = True
    parameter_registry: tuple[Parameter,...] = ()
    parameter_defaults: tuple = ()
    route: model.MapSelection | None = None

    def raw_prediction(self, parameters, points):
        p,x = self._validate(parameters, points)
        if self.coarse_kernel is None:
            return super()._prediction(p,x)
        values=self.kernel(p,x)
        status=jnp.where(~jnp.isfinite(values),Status.INVALID_INPUT,
                         jnp.where(values==0,Status.PHYSICAL_ZERO,Status.OK))
        return Prediction(values[None,:],status[None,:],status[None,:],jnp.full_like(values[None,:],jnp.nan))

    def _selected(self,parameters,points):
        if len(set(self.free_parameters))!=len(self.free_parameters) or not set(self.free_parameters)<=set(self.parameter_names):
            raise ValueError('Select unique owning IBD XML coordinates')
        return super()._selected(parameters,points)


def _checked_options(values, expected):
    if set(values)!=set(expected) or any(type(v) not in (int,float) or not math.isfinite(v) or v<=0
                                         for v in values.values()):
        raise ValueError('Explicit positive finite IBD constants required')


def _read_oxygen(assets, probe):
    if set(assets)!={'oxygen_tables'}:
        raise ValueError('Explicit sealed KLV O16 table asset required')
    asset=assets['oxygen_tables']
    if set(asset)!={'path','sha256'} or asset['sha256']!=ASSET_SHA:
        raise ValueError('KLV table identity must match the sealed native table asset')
    path=Path(asset['path'])
    if not path.is_absolute():
        path=Path(__file__).resolve().parents[3]/path
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=ASSET_SHA:
        raise ValueError('KLV table byte identity mismatch')
    table=json.loads(data)[str(probe)]
    return tuple(table['knots_GeV']),tuple(table['total_GeV_minus2'])


def _map_declarations(spec):
    if spec['algorithm']!=MAP or spec['configuration']!='Default':
        raise ValueError('Explicit IBDXSecMap/Default manifest required')
    selectors=spec['selectors']
    if set(selectors)!={'IBDNucXSecModel','IsotopesUseSameModel','refinements','key_policy'}:
        raise ValueError('Explicit default, refinements, isotope mode and key policy required')
    refs=selectors['refinements']
    if any(type(k) is not str or not k.isascii() or not k.isdigit() or k!=str(int(k)) for k in refs):
        raise ValueError('Exact canonical decimal PDG spellings required')
    refs={int(k):v for k,v in refs.items()}
    default=selectors['IBDNucXSecModel']
    if any(type(v) is not str or '/' not in v for v in (default,*refs.values())):
        raise ValueError('Explicit native algorithm/configuration identities required')
    return default,refs,selectors['IsotopesUseSameModel'],selectors['key_policy']


def resolve_ibd_map(spec, target):
    """Pure selector diagnostics, separate from eager child constructibility."""
    default,refs,isotope,policy=_map_declarations(spec)
    return model.resolve_ibd_map(target,default_model=default,refinements=refs,
                                 isotopes_use_same_model=isotope,policy=policy)


def _validate_manifest(spec, algorithm):
    base={'schema_version','family_contract','algorithm','configuration','reference_profile',
          'parameters','assets','selectors'}
    extras={SV:{'constants','phase_space','numerical_assertion_epsilon'},KLV:set(),MAP:{'children'}}
    if (spec['algorithm'],spec['configuration'])!=(algorithm,'Default') or algorithm not in extras:
        raise NotImplementedError('Unsupported native IBD algorithm/configuration')
    if (set(spec)!=base|extras[algorithm] or type(spec['schema_version']) is not int or spec['schema_version']!=1
            or spec['family_contract']!='heading16-v1'):
        raise ValueError('Explicit heading16-v1 IBD manifest required')
    if not isinstance(spec['reference_profile'],str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit IBD reference profile required')


def _validate_child_dependencies(spec, algorithm):
    if algorithm==KLV:
        if spec['parameters'] or spec['selectors']:
            raise ValueError('KLV has neither physics XML nor adjustable model selectors')
        return
    if spec['assets'] or dict(spec['selectors'])!={'XSec-Integrator':'genie::QELXSec/Default'}:
        raise ValueError('Explicit SV QELXSec owner and no external assets required')
    defaults=spec['parameters']
    if set(defaults)!=set(model.KEYS) or any(type(v) not in (int,float) or not math.isfinite(v)
                                             for v in defaults.values()):
        raise ValueError('Exact finite six-coordinate SV manifest required')
    _checked_options(spec['constants'],model.Constants._fields)
    _checked_options(spec['phase_space'],model.PhaseSpace._fields)
    epsilon=spec['numerical_assertion_epsilon']
    if type(epsilon) not in (int,float) or not math.isfinite(epsilon) or epsilon<=0:
        raise ValueError('Explicit positive SV assertion threshold required')


def _eager_map_children(spec):
    default,refs,_,_=_map_declarations(spec)
    # Native SubAlg is called before inserting into the refinement map.
    # Consequently unused isotope refinements and collision losers still
    # have to be constructible, regardless of the selected target.
    names={default,*(child for key,child in refs.items() if model.is_native_map_refinement_key(key))}
    for name in sorted(names):
        if name not in CHILDREN:
            raise NotImplementedError(f'No constructible IBD map child {name}')
        if name not in spec['children']:
            raise ValueError(f'Missing manifest for eagerly loaded IBD child {name}')
        child=spec['children'][name]
        algorithm=CHILDREN[name]
        _validate_manifest(child,algorithm)
        _validate_child_dependencies(child,algorithm)
        if algorithm==KLV:
            _read_oxygen(child['assets'],-12)


def _fixed_sv_zero_guard(kernel, observable, options):
    """Prevent undefined inactive arithmetic from contaminating XML pullbacks."""
    probe, hit = options['probe'], options['hit']
    constants, phase = options['constants'], options['phase_space']
    mi, mf = ((phase.proton_mass,phase.neutron_mass) if hit==2212
              else (phase.neutron_mass,phase.proton_mass))

    @jax.jit
    def guarded(parameters, points):
        e=points[:,0]
        m=(constants.proton_mass+constants.neutron_mass)/2
        threshold=jnp.maximum(0.,((mf+phase.electron_mass)**2-mi*mi)/(2*mi))
        fixed=(e<=threshold)|(e>m/2)
        if observable!=SV_NATIVE:
            lo,hi,above=model.q2_limits(e,probe=probe,hit=hit,phase_space=phase)
            fixed |= ~above
            if observable==SV_SUPPORT:
                fixed |= (points[:,1]<lo)|(points[:,1]>hi)
            elif observable==Q2_BIN:
                fixed |= jnp.minimum(hi,points[:,2])<=jnp.maximum(lo,points[:,1])
            elif observable in (LEPTON_SPECTRUM,LEPTON_BIN,LEPTON_RECT):
                if observable==LEPTON_SPECTRUM:
                    q=2*mi*(e-points[:,1])+mi*mi-mf*mf
                    fixed |= (q<lo)|(q>hi)
                elif observable==LEPTON_BIN:
                    qlo=2*mi*(e-points[:,2])+mi*mi-mf*mf
                    qhi=2*mi*(e-points[:,1])+mi*mi-mf*mf
                    fixed |= jnp.minimum(hi,qhi)<=jnp.maximum(lo,qlo)
                else:
                    center=e+(mi*mi-mf*mf)/(2*mi)
                    lower=jnp.maximum(points[:,1],center-hi/(2*mi))
                    upper=jnp.minimum(points[:,2],center-lo/(2*mi))
                    fixed |= upper<=lower

        def mixed():
            def row(args):
                x, veto=args
                def value(): return kernel(parameters,x[None,:])[0]
                # The result on these vetoes is either invalid (and rejected
                # before differentiation) or identically zero in all XML
                # coordinates. The raw value is retained in both cases.
                return jax.lax.cond(veto,lambda:jax.lax.stop_gradient(value()),value)
            return jax.lax.map(row,(points,fixed))

        return jax.lax.cond(jnp.any(fixed),mixed,lambda:kernel(parameters,points))

    return guarded


def compile_ibd(spec, *, interaction, observable, numerics=None, free_parameters=None):
    """Compile the source-defined IBD model or the selected native child."""
    if not jax.config.x64_enabled:
        raise ValueError('IBD requires JAX x64')
    if not isinstance(interaction,Interaction):
        raise TypeError('Typed Interaction required')
    if interaction.process!='IBD' or interaction.current!=Current.CC or interaction.native_channel is not None:
        raise NotImplementedError('Explicit IBD CC process without a channel override required')
    if type(interaction.probe_pdg) is not int or interaction.probe_pdg not in (-12,12):
        raise NotImplementedError('The native IBD children require electron neutrino or antineutrino')
    algorithm=spec['algorithm']
    _validate_manifest(spec,algorithm)

    if algorithm==MAP:
        if spec['parameters'] or spec['assets']:
            raise ValueError('The IBD map itself owns neither physics XML nor table assets')
        _eager_map_children(spec)
        selected=resolve_ibd_map(spec,interaction.target)
        child=spec['children'][selected.model]
        compiled=compile_ibd(child,interaction=interaction,observable=observable,numerics=numerics,
                             free_parameters=free_parameters)
        return replace(compiled,algorithm=MAP,reference_profile=spec['reference_profile'],route=selected)

    _validate_child_dependencies(spec,algorithm)
    if algorithm==KLV:
        if observable!=TOTAL:
            raise NotImplementedError('KLV oxygen is total-only. Native XSec is a placeholder')
        if interaction.target.pdg!=O16 or interaction.hit_pdg not in (2212,2112):
            raise NotImplementedError('Native KLV requires O16 and an explicit stationary hit frame')
        if free_parameters is not None and tuple(free_parameters):
            raise ValueError('KLV has no physics XML selection')
        if numerics is not None and (type(numerics) is not Numerics or numerics!=Numerics()):
            raise ValueError('KLV interpolation has no quadrature override')
        knots,values=_read_oxygen(spec['assets'],interaction.probe_pdg)
        one=lambda p,row: model.oxygen_total(p,row[0],probe=interaction.probe_pdg,
                                            knots=knots,cross_sections=values)
        return CompiledIBD(KLV,'Default',spec['reference_profile'],interaction,observable,('energy_GeV',),
                           Measure((),'GeV^-2','per_nucleus',kind='total'),(),(),
                           jax.jit(lambda p,x:jax.vmap(lambda row:one(p,row))(x)))

    names=model.KEYS
    defaults=spec['parameters']
    selected=names if free_parameters is None else tuple(free_parameters)
    if len(set(selected))!=len(selected) or not set(selected)<=set(names):
        raise ValueError('Select unique owning SV XML coordinates')
    probe,hit=interaction.probe_pdg,interaction.hit_pdg
    model._channel(probe,hit)
    target=interaction.target
    if target.pdg!=(1000010010 if hit==2212 else 1000000010):
        raise NotImplementedError('The native SV owner requires the matching free-ion PDG, not a bare particle or nuclear target')
    epsilon=spec['numerical_assertion_epsilon']
    options=dict(probe=probe,hit=hit,constants=model.Constants(**spec['constants']),
                 phase_space=model.PhaseSpace(**spec['phase_space']),epsilon=epsilon)
    num=Numerics() if numerics is None else numerics
    if not isinstance(num,Numerics):
        raise TypeError('Typed SV quadrature policy required')
    coordinates, measure_coordinates, units, kind=(),(),'GeV^-2','integral'
    coarse=None
    if observable in (SV_NATIVE,SV_SUPPORT):
        density=model.strumia_vissani_native_dq2 if observable==SV_NATIVE else model.strumia_vissani_supported_dq2
        coordinates,measure_coordinates,units,kind=('Q2_GeV2',),('Q2',),'GeV^-4','density'
        fine=jax.jit(lambda p,x:density(p,x[:,0],x[:,1],**options))
    elif observable==LEPTON_SPECTRUM:
        coordinates,measure_coordinates,units,kind=('lepton_energy_GeV',),('E_lepton',),'GeV^-3','density'
        fine=jax.jit(lambda p,x:model.strumia_vissani_lepton_measure(p,x[:,0],x[:,1],**options).dsigma_d_energy)
    else:
        if observable==TOTAL:
            kind='total'
        elif observable==Q2_BIN:
            coordinates=('Q2_lower_GeV2','Q2_upper_GeV2')
        elif observable in (LEPTON_BIN,LEPTON_RECT):
            coordinates=('total_lepton_energy_lower_GeV','total_lepton_energy_upper_GeV')
            if observable==LEPTON_RECT:
                coordinates+=('cosine_lower','cosine_upper')
        else:
            raise NotImplementedError('Observable must use the SV native Q2 or physical outgoing-lepton measure')

        def batch(order):
            if observable==TOTAL:
                row=lambda p,x:model.strumia_vissani_integral(p,x[0],order=order,**options)
            elif observable==Q2_BIN:
                row=lambda p,x:model.strumia_vissani_integral(p,x[0],q2_lower=x[1],q2_upper=x[2],
                                                             order=order,**options)
            elif observable==LEPTON_BIN:
                row=lambda p,x:model.strumia_vissani_energy_bin(p,*x,order=order,**options)
            else:
                row=lambda p,x:model.strumia_vissani_lepton_angle_bin(p,*x[:3],cosine_lower=x[3],
                                                                     cosine_upper=x[4],order=order,**options)
            return jax.jit(lambda p,x:jax.vmap(lambda x_i:row(p,x_i))(x))
        coarse,fine=batch(num.order),batch(2*num.order)

    fine=_fixed_sv_zero_guard(fine,observable,options)
    if coarse is not None:
        coarse=_fixed_sv_zero_guard(coarse,observable,options)
    layers={'CabibboAngle':'CKM','QEL-FA0':'QuasiElastic','QEL-Ma':'QuasiElastic',
            'QEL-Mv':'QuasiElastic','AnomMagnMoment-P':'MagnMoments','AnomMagnMoment-N':'MagnMoments'}
    registry=tuple(Parameter(SV+'/Default','CommonParamList/'+layers[k],k,activity='active') for k in names)
    return CompiledIBD(SV,'Default',spec['reference_profile'],interaction,observable,
                       ('energy_GeV',)+coordinates,Measure(measure_coordinates,units,'per_nucleon',kind=kind),
                       names,selected,fine,coarse,num,registry,tuple((k,defaults[k]) for k in names))
