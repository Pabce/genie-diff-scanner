"""Explicit AGKY low-W multiplicity histogram and uncached DIS join.

Independent expression of GENIE's AGKYLowW2019 and KNOTunedQPMDISPXSec
contracts (GENIE Collaboration). Native value/derivative qualification is
pending. No events are generated. Existing C12 kernels are unchanged.
"""
import math
from typing import NamedTuple
import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln,logsumexp
from genie_diff_scanner.core import Current,Prediction,Status

SPECIES=('vp','vn','vbp','vbn')
SHAPE_KEYS=tuple(f'KNO-{name}-{species}' for name in ('Alpha','Beta','LevyC') for species in SPECIES)
WEIGHT_KEYS=tuple(f'DIS-HMultWgt-{species}-{current}-m{n}' for species in SPECIES for current in ('CC','NC','EM') for n in (2,3))
KEYS=SHAPE_KEYS+WEIGHT_KEYS+('Wcut',)


class Constants(NamedTuple):
    proton_mass:float=.938272081
    neutron_mass:float=.939565413
    pion_mass:float=.13957018


class Histogram(NamedTuple):
    values:jax.Array
    has_histogram:jax.Array
    native_arithmetic_defined:jax.Array
    multiplicity_cap_resolved:jax.Array


def species(probe_pdg,hit_pdg,current):
    if current not in (Current.CC,Current.NC,Current.EM):raise ValueError('Explicit weak or EM current required')
    probes=(11,-11,13,-13,15,-15) if current==Current.EM else (12,-12,14,-14,16,-16)
    if probe_pdg not in probes or hit_pdg not in (2212,2112):raise ValueError('Unsupported AGKY probe/nucleon channel')
    return ('v' if probe_pdg>0 else 'vb')+('p' if hit_pdg==2212 else 'n')


def multiplicity_histogram(parameters,w,*,probe_pdg,hit_pdg,current,low_mult_suppression=True,
                           renormalize=False,charm_event=False,multiplicity_cap=None,constants=Constants()):
    """Fixed bins n=2...18; absent native histogram is represented explicitly.

    The pinned source leaves fForceNeuGenLimit uninitialized. With cap=None,
    only max multiplicity<=10 is resolved. Explicit10/18 selects a mathematical
    branch, not a claim that the ordinary native factory initialized that bit.
    Signed XML weights are preserved as signed histogram values. Undefined
    native exp/pow/Gamma domains return NaN rather than a stable replacement.
    """
    if set(parameters)!=set(KEYS):raise ValueError('Complete AGKY multiplicity parameter closure required')
    if any(not isinstance(v,bool) for v in (low_mult_suppression,renormalize,charm_event)):
        raise ValueError('Histogram options are discrete booleans')
    if multiplicity_cap not in (None,10,18) or isinstance(multiplicity_cap,bool):raise ValueError('Explicit cap must be10 or18')
    sp=species(probe_pdg,hit_pdg,current);p=parameters;w=jnp.asarray(w)
    finite=jnp.all(jnp.isfinite(jnp.asarray(tuple(p.values())+tuple(constants))))&jnp.isfinite(w)&(w>0)
    nmax=jnp.floor(1+(w-constants.neutron_mass)/constants.pion_mass)
    has=(w>=(constants.proton_mass+constants.neutron_mass)/2+constants.pion_mass)&(nmax>=2)&(not charm_event)
    resolved=(nmax<=10) if multiplicity_cap is None else jnp.asarray(True)
    nmax=jnp.minimum(nmax,18 if multiplicity_cap is None else multiplicity_cap)
    use_shape=has&(nmax>2)
    mean=1.5*(p[f'KNO-Alpha-{sp}']+2*p[f'KNO-Beta-{sp}']*jnp.log(jnp.where(w>0,w,1.)))
    c=p[f'KNO-LevyC-{sp}'];safe_mean=jnp.where(use_shape&(mean>0),mean,1.);safe_c=jnp.where(use_shape&(c>0),c,1.)
    n=jnp.arange(2,19,dtype=jnp.float64);x=safe_c*n/safe_mean+1
    power=x*jnp.log(safe_c);gamma=gammaln(x)
    logp=jnp.log(2.)-safe_c+power-gamma-jnp.log(safe_mean)
    supported=n<=nmax;masked=jnp.where(supported,logp,-jnp.inf)
    # Inactive and absent histograms use finite traced algebra under vmap/AD.
    masked=jnp.where(has,masked,jnp.where(n==2,0.,-jnp.inf))
    probability=jax.nn.softmax(masked)
    probability=jnp.where(nmax<=2,jnp.where(n==2,1.,0.),probability)
    limit=math.log(float.fromhex('0x1.fffffffffffffp+1023'))
    low=math.log(float.fromhex('0x0.0000000000001p-1022'))
    safe_native=(mean>0)&(c>0)&(-c>low)&jnp.all(jnp.where(supported,
        (power<limit)&(power>low)&(gamma<limit)&(jnp.log(2.)-safe_c+power<limit)&(logp>low),True))
    safe_native &= logsumexp(masked)<limit
    arithmetic=(~use_shape)|safe_native
    if low_mult_suppression:
        current_name={Current.CC:'CC',Current.NC:'NC',Current.EM:'EM'}[current]
        weights=jnp.ones(17).at[0].set(p[f'DIS-HMultWgt-{sp}-{current_name}-m2']).at[1].set(p[f'DIS-HMultWgt-{sp}-{current_name}-m3'])
        apply=w<p['Wcut'];probability=probability*jnp.where(apply,weights,1.)
        if renormalize:
            total=jnp.sum(probability)
            probability=probability/jnp.where(apply&(total>0),total,1.)
    valid=finite&arithmetic&((~has)|resolved)
    values=jnp.where(valid,jnp.where(has,probability,jnp.zeros(17)),jnp.full(17,jnp.nan))
    return Histogram(values,has,finite&arithmetic,(~has)|resolved)


def histogram_prediction(parameters,w,*,constants=Constants(),**options):
    """Status-bearing histogram values; this is not an event probability law.

    Low-multiplicity weights may be signed or leave a subnormalized histogram.
    Integer multiplicity, active Wcut and zero-sum renormalization ties have
    undefined derivatives.
    Native arithmetic/cap ambiguity is unqualified, not a physical zero.
    """
    result=multiplicity_histogram(parameters,w,constants=constants,**options)
    valid=jnp.all(jnp.isfinite(jnp.asarray(tuple(parameters.values())+tuple(constants)+(w,))))&(w>0)
    defined=result.native_arithmetic_defined&result.multiplicity_cap_resolved
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~defined,Status.UNQUALIFIED,
        jnp.where(result.has_histogram,Status.OK,Status.PHYSICAL_ZERO)))
    thresholds=constants.neutron_mass+jnp.arange(1,18)*constants.pion_mass
    tie=jnp.any(jnp.asarray(w)==thresholds)
    if options.get('low_mult_suppression',True):tie |= result.has_histogram&(w==parameters['Wcut'])
    if options.get('low_mult_suppression',True) and options.get('renormalize',False):
        raw=multiplicity_histogram(parameters,w,constants=constants,
            **dict(options,renormalize=False))
        tie |= raw.has_histogram&(w<parameters['Wcut'])&(jnp.sum(raw.values)==0)
    if options.get('charm_event',False):tie=jnp.asarray(False)
    gradient=jnp.where(((status==Status.OK)|(status==Status.PHYSICAL_ZERO))&tie,Status.UNDEFINED_DERIVATIVE,status)
    return Prediction(result.values,jnp.full(17,status),jnp.full(17,gradient),jnp.zeros(17))


def uncached_join(parameters,hadronizer_parameters,energy,x,y,stored_w,*,probe_pdg,hit_pdg,current,
                  nucleon_mass,charm_event=False,multiplicity_cap=None,constants=Constants()):
    """Native uncached join factor with distinct reconstructed and stored W.

    Top Wcut and hadronizer Wcut are distinct consumer coordinates. The top
    factor uses W reconstructed with the PDG target mass; AGKY uses stored W.
    """
    if set(parameters)!={'Wcut','NRB-EM-XSecScale'}:raise ValueError('Explicit top join parameter closure required')
    species(probe_pdg,hit_pdg,current)
    e,x,y,ws=map(jnp.asarray,(energy,x,y,stored_w))
    w2=nucleon_mass*nucleon_mass+2*nucleon_mass*e*y*(1-x)
    wo=jnp.sqrt(jnp.maximum(w2,0.));threshold=constants.neutron_mass+constants.pion_mass+.001
    inside=(wo>threshold)&(wo<parameters['Wcut'])
    # The native outer join discards the hadronizer result outside this branch.
    hist=multiplicity_histogram(hadronizer_parameters,jnp.where(inside,ws,1.2),probe_pdg=probe_pdg,
        hit_pdg=hit_pdg,current=current,charm_event=charm_event,multiplicity_cap=multiplicity_cap,constants=constants)
    reduction=jnp.where(hist.has_histogram,jnp.sum(hist.values),1.)
    if current==Current.EM:reduction*=parameters['NRB-EM-XSecScale']
    value=jnp.where(inside,reduction,jnp.where(wo<=threshold,0.,1.))
    valid=(jnp.all(jnp.isfinite(jnp.asarray(tuple(parameters.values())+(e,x,y,ws,nucleon_mass))))
        &(parameters['Wcut']>0)&(e>0)&(nucleon_mass>0)&(x>=0)&(x<=1)&(y>=0)&(y<=1)&(ws>0))
    return jnp.where(valid,value,jnp.nan)
