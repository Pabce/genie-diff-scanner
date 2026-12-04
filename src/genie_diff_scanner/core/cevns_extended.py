"""Checked Patton profiles across the pinned native target catalogue."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp

from .cevns import ALGORITHM, CONSTANTS, COORDINATES, UPPER, CEvNSNumerics, CompiledCEvNS
from .contracts import Current, Interaction, Measure, Prediction, Status
from ..models import cevns as c, cevns_extended as extended
from ..models.nuclear_general import Target as NuclearTarget
from ..numerics.moving_boundary import gauss_legendre

TARGET_CATALOGUE = Path(__file__).resolve().parents[3]/'config/cevns-heading15-target-catalogue.json'
CATALOGUE_DIGEST = 'b6fd87b38f9f1b5594c2568bd859ec5c0a1e4aa3d7137008e05c33a8a66b0957'
GENIE_COMMIT = 'b230cbdd6b35bedcd0725cd0962a9ff57d58d695'
POINT = {'dSigma_dQ2', 'native_dSigma_dTA', 'dSigma_dTA'}
TOTAL = 'support_split_total'
OWNING = 'native_default_owning_integral'
FLUX = {'flux_average_total': TOTAL, 'flux_average_Q2_bin': 'Q2_bin',
        'flux_average_recoil_bin': 'recoil_bin'}
EXTENDED_COORDINATES = {
    **COORDINATES, 'dSigma_dTA': ('energy_GeV', 'TA_GeV'), OWNING: ('energy_GeV',),
    'flux_average_total': (),
    'flux_average_Q2_bin': COORDINATES['Q2_bin'][1:],
    'flux_average_recoil_bin': COORDINATES['recoil_bin'][1:],
}
FIELDS = {'schema_version','algorithm','configuration','reference_profile','numerical_profile',
          'parameters','inactive_parameters','constants','target_pdg','target_mass_GeV','selectors','assets'}


@lru_cache(maxsize=8)
def _catalogue(path, payload):
    parsed=json.loads(payload)
    assert path
    if (set(parsed) != {'schema_version','native_commit','catalogue_sha256','masses'}
            or type(parsed['schema_version']) is not int or parsed['schema_version']!=1
            or parsed['native_commit']!=GENIE_COMMIT or parsed['catalogue_sha256']!=CATALOGUE_DIGEST):
        raise ValueError('Exact validated Patton target catalogue required')
    masses=parsed['masses']
    digest=hashlib.sha256(json.dumps(masses,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if digest!=CATALOGUE_DIGEST:
        raise ValueError('Patton target catalogue digest mismatch')
    return masses


def _read_catalogue(path):
    path=Path(path).expanduser().resolve()
    return _catalogue(str(path),path.read_bytes())


def make_cevns_manifest(target_pdg, *, catalogue_path=TARGET_CATALOGUE,
                        numerical_profile='converged', upper_multiplier=10.,
                        weinberg_angle=.501716712132, flux=None):
    """Resolve a verified native mass and construct a portable explicit recipe."""
    if type(target_pdg) is not int:
        raise ValueError('Exact integer Patton target PDG required')
    path=Path(catalogue_path).expanduser().resolve()
    mass=_read_catalogue(path).get(str(target_pdg))
    if mass is None:
        raise ValueError('Patton target absent from the validated native catalogue')
    result=dict(schema_version=1,algorithm=ALGORITHM,configuration='Default',
                reference_profile=f'heading15/{numerical_profile}/{target_pdg}',
                numerical_profile=numerical_profile,parameters={UPPER:upper_multiplier},
                inactive_parameters={'WeinbergAngle':weinberg_angle},constants=dict(CONSTANTS),
                target_pdg=target_pdg,target_mass_GeV=mass,
                selectors={'XSec-Integrator':'genie::CEvNSXSec/Default'},
                assets={'target_catalogue':str(path)})
    if flux is not None:
        result['flux']=dict(flux)
    return result


@dataclass(frozen=True)
class CEvNSExtendedNumerics(CEvNSNumerics):
    moment_order: int = 128
    flux_order: int = 24
    native_max_panels: int = 128

    def __post_init__(self):
        super().__post_init__()
        if type(self.flux_order) is not int or self.flux_order<2:
            raise ValueError('Flux order must be an integer >= 2')
        if type(self.native_max_panels) is not int or self.native_max_panels<1:
            raise ValueError('Positive integer adaptive panel capacity required')


def _flux_data(spec):
    if set(spec) != {'energy_knots_GeV','heights','normalize','units'}:
        raise ValueError('Explicit piecewise-linear flux data required')
    knots, heights=tuple(spec['energy_knots_GeV']),tuple(spec['heights'])
    if (len(knots)<2 or len(knots)!=len(heights)
            or any(type(v) not in (float,int) or not math.isfinite(v) or v<0 for v in (*knots,*heights))
            or any(b<=a for a,b in zip(knots,knots[1:])) or not any(h>0 for h in heights)
            or type(spec['normalize']) is not bool or not isinstance(spec['units'],str) or not spec['units']):
        raise ValueError('Flux knots/heights and normalization must define a finite nonzero measure')
    if spec['normalize']:
        heights=tuple(h/max(heights) for h in heights)
    return jnp.asarray(knots),jnp.asarray(heights),spec['normalize'],spec['units']


def compile_extended(spec, *, interaction, observable, numerics, free_parameters):
    if not jax.config.x64_enabled:
        raise ValueError('CEvNS requires JAX x64')
    if not isinstance(interaction,Interaction):
        raise TypeError('Typed Interaction required')
    if observable not in EXTENDED_COORDINATES:
        raise NotImplementedError('Unsupported Patton observable')
    is_flux=observable in FLUX
    if (set(spec)!=FIELDS|({'flux'} if is_flux else set())
            or type(spec['schema_version']) is not int or spec['schema_version']!=1):
        raise ValueError('Exact extended Patton manifest required')
    if ((spec['algorithm'],spec['configuration']) != (ALGORITHM,'Default')
            or spec['selectors']!={'XSec-Integrator':'genie::CEvNSXSec/Default'}):
        raise NotImplementedError('Only Patton Default with the owning CEvNSXSec Default is supported')
    profile=spec['numerical_profile']
    if (profile not in ('converged','native_default')
            or profile=='native_default' and observable not in POINT|{OWNING}
            or profile=='converged' and observable==OWNING):
        raise NotImplementedError('Keep the converged projection and native Default owning policy separate')
    if not isinstance(spec['reference_profile'],str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit reference profile required')
    target_info=interaction.target
    pdg=spec['target_pdg']
    if (interaction.current!=Current.NC or interaction.process!='CEvNS'
            or interaction.hit_pdg is not None or interaction.native_channel is not None
            or type(interaction.probe_pdg) is not int or abs(interaction.probe_pdg) not in (12,14,16)
            or target_info.kind!='nucleus' or target_info.A<2 or type(pdg) is not int or pdg!=target_info.pdg):
        raise NotImplementedError('Explicit NC neutrino and native nuclear Patton target required')
    if set(spec['assets'])!={'target_catalogue'}:
        raise ValueError('Explicit verified Patton target catalogue asset required')
    mass=_read_catalogue(spec['assets']['target_catalogue']).get(str(pdg))
    if mass is None or mass!=spec['target_mass_GeV'] or spec['constants']!=CONSTANTS:
        raise ValueError('Exact native target mass and fixed Patton constants required')
    if set(spec['parameters'])!={UPPER} or set(spec['inactive_parameters'])!={'WeinbergAngle'}:
        raise ValueError('Explicit active upper limit and inactive WeinbergAngle required')
    defaults=(*spec['parameters'].values(),*spec['inactive_parameters'].values())
    if not all(type(v) in (int,float) and math.isfinite(v) for v in defaults) or spec['parameters'][UPPER]<=0:
        raise ValueError('Finite XML defaults and positive upper limit required')
    selection=(UPPER,) if free_parameters is None else tuple(free_parameters)
    if selection not in ((),(UPPER,)):
        raise ValueError('Only the active upper-limit XML coordinate can be selected')
    numerics=CEvNSExtendedNumerics() if numerics is None else numerics
    if not isinstance(numerics,CEvNSExtendedNumerics):
        raise TypeError('Typed CEvNSExtendedNumerics required')

    target=NuclearTarget(target_info.A,target_info.Z)
    if is_flux:
        knots,heights,normalize,flux_units=_flux_data(spec['flux'])
    n=numerics
    m0,m1=gauss_legendre(n.moment_order),gauss_legendre(2*n.moment_order)
    q0,q1=gauss_legendre(n.order),gauss_legendre(2*n.order)
    f0,f1=gauss_legendre(n.flux_order),gauss_legendre(2*n.flux_order)
    default=profile=='native_default'
    native_moment_cap=min(n.native_max_panels,10000)
    native_transfer_cap=min(n.native_max_panels,500000)

    def run(u,x,m_rule,q_rule,f_rule):
        valid=jnp.isfinite(u)&(u>0)
        p=c.Parameters(upper_multiplier=jnp.where(valid,u,1.),**CONSTANTS)
        moments=(extended.native_moments(p,target,native_moment_cap) if default
                 else extended.compact_moments(p,target,m_rule))
        coeff=c.coefficients(p,moments.value)

        def row(point):
            if observable in POINT:
                return extended.point(p,target,mass,point[0],point[1],coeff,observable)
            if observable==OWNING:
                return extended.owning_integral(p,target,mass,point[0],coeff,native_transfer_cap)
            if is_flux:
                return extended.flux_integral(p,target,mass,point,coeff,q_rule,f_rule,
                                               FLUX[observable],knots,heights,normalize)
            return extended.integrated(p,target,mass,point[0],point[1:],coeff,q_rule,observable)

        prediction=jax.vmap(row,out_axes=1)(x)
        invalid=(prediction.value_status==Status.INVALID_INPUT)|~valid
        status=jnp.where(invalid,Status.INVALID_INPUT,
                jnp.where(~moments.converged,Status.NONCONVERGED,prediction.value_status))
        gradient=jnp.where(status>1,status,
                   jnp.where(~moments.regular,Status.UNDEFINED_DERIVATIVE,prediction.gradient_status))
        return Prediction(jnp.where(invalid,jnp.nan,prediction.values),status,gradient,prediction.errors),moments.value

    def calculation(u,x,rule):
        def values(v):
            result,moments=run(v,x,*rule)
            return result.values,(result,moments)
        _,derivative,(prediction,moments)=jax.jvp(values,(u,),(jnp.ones_like(u),),has_aux=True)
        return prediction,derivative,moments

    def assess(p,x):
        u=p[UPPER]
        if default:
            result,derivative,_=calculation(u,x,(m1,q1,f1))
            gradient=jnp.where((result.gradient_status<=1)&~jnp.isfinite(derivative),
                               Status.NONCONVERGED,result.gradient_status)
            return result._replace(gradient_status=gradient),derivative,jnp.full_like(derivative,jnp.nan)
        rules=((m0,q0,f0),(m1,q0,f0),(m1,q1,f0),(m1,q1,f1)) if is_flux else (
            ((m0,q0,f0),(m1,q0,f0)) if observable in POINT else ((m0,q0,f0),(m1,q0,f0),(m1,q1,f0)))
        outputs=[calculation(u,x,rule) for rule in rules]
        fine,derivative,moments=outputs[-1]
        mchange=jnp.abs(moments-outputs[0][2])
        moment_pass=jnp.all(mchange<=n.moment_tolerance*jnp.abs(moments))
        value_error=sum(jnp.abs(b[0].values-a[0].values) for a,b in zip(outputs,outputs[1:]))
        derivative_error=sum(jnp.abs(b[1]-a[1]) for a,b in zip(outputs,outputs[1:]))
        usable=jnp.all(jnp.stack([result.value_status<=1 for result,_,_ in outputs]),axis=0)
        budget=n.absolute_tolerance+n.relative_tolerance*jnp.abs(fine.values)
        status=jnp.where(fine.value_status>1,fine.value_status,
                 jnp.where(moment_pass&usable&(value_error<=budget),fine.value_status,Status.NONCONVERGED))
        sensitivity=jnp.maximum(jnp.abs(derivative),jnp.abs(fine.values)/jnp.maximum(1.,jnp.abs(u)))
        d_budget=n.derivative_absolute_tolerance+n.derivative_tolerance*sensitivity
        tied=jnp.any(jnp.stack([result.gradient_status==Status.UNDEFINED_DERIVATIVE
                               for result,_,_ in outputs]),axis=0)
        gradient=jnp.where(status>1,status,jnp.where(tied,Status.UNDEFINED_DERIVATIVE,
                   jnp.where(jnp.isfinite(derivative)&(derivative_error<=d_budget),status,Status.NONCONVERGED)))
        return Prediction(fine.values,status,gradient,value_error),derivative,derivative_error

    @jax.jit
    def raw(p,x):
        return run(p[UPPER],x,m1,q1,f1)[0]

    if observable in POINT:
        measure=c.Q2_MEASURE if observable=='dSigma_dQ2' else c.TA_MEASURE
    elif is_flux:
        integrated_units='GeV^-2' if normalize else f'GeV^-2 * {flux_units} * GeV'
        measure=Measure((),integrated_units,'per_nucleus',kind='integral',
                        support_description='Piecewise-linear flux over the physical transfer support')
    else:
        measure=Measure((),'GeV^-2','per_nucleus',kind='total' if observable in (TOTAL,OWNING) else 'integral',
                        support_description=f'{profile} Patton transfer projection')
    return CompiledCEvNS(ALGORITHM,'Default',spec['reference_profile'],interaction,observable,
                        EXTENDED_COORDINATES[observable],measure,(UPPER,),selection,
                        jax.jit(lambda p,x: raw(p,x).values[0]),numerics=numerics,
                        assessment_kernel=jax.jit(assess),prediction_kernel=raw)
