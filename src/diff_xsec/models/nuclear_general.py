"""Native finite-histogram nuclear measures, independent of GENIE/ROOT.

Source contract: GENIE b230cbdd, Physics/NuclearState/{LocalFGM,
FGMBodekRitchie,NuclearUtils,FermiMomentumTable}.cxx. Equations are independently
expressed below; upstream copyright belongs to the GENIE Collaboration.

These are conditional measures at a specified radius (LocalFGM) or target kF
(BR), not an already radius-integrated cross section. ``Prob`` in GENIE returns
bin mass, not a density. Bin edges and fill abscissae are deliberately different.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple
import math
import xml.etree.ElementTree as ET
import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class Target:
    a: int
    z: int
    neutron: bool = False

    def __post_init__(self):
        if self.a < 2 or not 0 < self.z <= self.a:
            raise ValueError('A nuclear target requires A >= 2 and 0 < Z <= A')
        if self.count <= 0:
            raise ValueError('Requested nucleon species is absent')

    @property
    def count(self):
        return self.a-self.z if self.neutron else self.z

    @property
    def pdg(self):
        return 1000000000+10000*self.z+10*self.a


@dataclass(frozen=True)
class HistogramSpec:
    """Static native topology. Rebuild when int(1000*pmax) changes."""
    nbins: int

    def __post_init__(self):
        if self.nbins < 2:
            raise ValueError('Native histogram requires at least two bins')

    @classmethod
    def at(cls, pmax):
        if not math.isfinite(pmax) or pmax <= 0:
            raise ValueError('Invalid maximum momentum')
        return cls(int(1000*pmax))


class LocalParameters(NamedTuple):
    pmax: float = 1.0
    cutoff: float = .7
    src_fraction: float = 0.0


class BRParameters(NamedTuple):
    pmax: float = 4.0
    cutoff: float = .65


class Histogram(NamedTuple):
    edges: object
    masses: object
    valid: object
    normalization: object


def density_parameters(target):
    """Native hardcoded density service values; they are not XML fit controls."""
    a=target.a
    if a>20:
        return 'woods_saxon', {27:(3.07,.52),28:(3.07,.54),40:(3.53,.54),56:(4.10,.56),208:(6.62,.55)}.get(a,(a**.35,.54))
    if a>4:
        return 'mho', {7:(1.77,.327),12:(1.69,1.08),14:(1.76,1.23),16:(1.83,1.54)}.get(a,(1.75,-.4+.12*a))
    return 'mho',(1.9/math.sqrt(2),0.)


def density(radius, target, *, parameters=None, ring=0.):
    """Native radial density in fm^-3 (including rounded normalization)."""
    kind, default=density_parameters(target)
    a,b=default if parameters is None else parameters
    if kind=='woods_saxon':
        norm=3/(4*jnp.pi*a**3)/(1+(jnp.pi*b/a)**2)
        # Equivalent logistic form avoids 0*inf tangents when a valid large
        # vertex interval reaches the exponentially suppressed outer tail.
        return norm*jax.nn.sigmoid((a+jnp.minimum(ring,.75*a)-radius)/b)
    u=(radius/(a+jnp.minimum(ring,.3*a)))**2
    return (1+b*u)*jnp.exp(-u)/((5.568+8.353*b)*a**3)


def local_fermi_momentum(radius, target, *, hbarc=.1973269804, parameters=None, neutron=None):
    """Native local service, including a zero-count queried recoil species.

    The target still identifies an actually present initial hit. A separate
    species query does not construct an impossible generated-state target.
    """
    count=target.count if neutron is None else (target.a-target.z if neutron else target.z)
    if count==0:
        return jnp.zeros_like(jnp.asarray(radius,dtype=jnp.float64))
    rho=density(radius,target,parameters=parameters)
    zero=rho==0
    momentum=(3*jnp.pi**2*count*jnp.where(zero,1.,rho))**(1/3)*hbarc
    # The native floating-point tail has an exact zero-density branch. Its
    # constant Fermi momentum must not acquire a spurious cube-root infinity.
    return jnp.where(zero,0.,momentum)


def _histogram(raw, pmax, spec, valid):
    norm=jnp.sum(raw)*pmax/spec.nbins
    valid=valid&jnp.isfinite(norm)&(norm>0)&jnp.all(jnp.isfinite(raw))&jnp.all(raw>=0)
    masses=jnp.where(valid,raw/jnp.where(norm>0,norm,1)*pmax/spec.nbins,jnp.nan)
    return Histogram(jnp.arange(spec.nbins+1)*pmax/spec.nbins,masses,valid,norm)


def _native_fill_grid(pmax,spec):
    # Native forms dp first, then i*dp. Preserve that double operation order:
    # the last fill can round below pmax and remain in the last regular bin.
    # Barrier the denominator too: XLA otherwise replaces division by a known
    # integer with reciprocal multiplication, which changes endpoint rounding.
    denominator=jax.lax.optimization_barrier(jnp.asarray(spec.nbins-1,dtype=pmax.dtype))
    dp=jax.lax.optimization_barrier(pmax/denominator)
    return jnp.arange(spec.nbins)*dp



# Minimum binary64 kF for finite 3 / pow(kF, 3.) at the native p=0 fill.
# Its rounded cube must be at least (3 * 2**50 + 1) * 2**-1074.
# The midpoint below that cube rounds down to even. The first kF strictly
# above its cube root agrees with the linked ROOT/GENIE histogram.
_LOCAL_HISTOGRAM_MIN_KF = float.fromhex('0x1.250bfe1b082f6p-341')


def local_histogram_arithmetic_valid(kf):
    """Whether GENIE's first-bin coefficient is finite in binary64."""
    kf=jnp.asarray(kf, dtype=jnp.float64)
    return jnp.isfinite(kf) & (kf>0.) & (kf>=_LOCAL_HISTOGRAM_MIN_KF)


def local_histogram(p, kf, spec):
    """Native LocalFGM conditional momentum-bin masses, including SRC tail.

    A zero/empty public histogram has no normalized density. The explicitly
    separate accepted-sampler law in nuclear_measure handles ROOT's p=0 draw.
    """
    p=type(p)(*(jnp.asarray(v) for v in p));kf=jnp.asarray(kf)
    x=_native_fill_grid(p.pmax,spec)
    safe=jnp.where(x>0,x,1.)
    core=(x>0)&(x<=kf)
    # Suppress the arithmetic in the p=0 fill for regular kF. Its unsafe
    # native overflow branch is represented by the histogram validity guard.
    core_kf=jnp.where(core,kf,1.)
    tail=(kf>0)&(p.cutoff>kf)
    tail_cutoff=jnp.where(tail,p.cutoff,1.)
    tail_kf=jnp.where(tail,kf,1.)
    tail_den=jnp.where(tail,1/tail_kf-1/tail_cutoff,1.)
    raw=jnp.where(core,3*(1-p.src_fraction)*x*x/core_kf**3,
        jnp.where((x>kf)&(x<p.cutoff),p.src_fraction/tail_den/safe**2,0.))
    raw=jnp.where(x<p.pmax,raw,0.)
    # Native core branch still defines a normalized histogram when kF exceeds
    # the maximum or cutoff. An absent SRC tail does not invalidate the core.
    arithmetic=local_histogram_arithmetic_valid(kf)
    raw=jnp.where(arithmetic,raw,jnp.nan)
    valid=arithmetic&jnp.all(jnp.isfinite(jnp.asarray(p)))&(p.cutoff<=p.pmax)&(p.src_fraction>=0)&(p.src_fraction<=1)
    valid=valid&(jnp.floor(1000*p.pmax)==spec.nbins)
    return _histogram(raw,p.pmax,spec,valid)


def local_empty_histogram(p, kf, spec):
    """Finite empty histogram in a structurally valid LocalFGM configuration.

    Public probabilities remain undefined as a normalized law. Only the
    accepted-sampler compatibility profile may turn this case into a p=0 atom.
    Malformed inputs are never rescued by this predicate.
    """
    source = local_histogram(p, kf, spec)
    valid = (local_histogram_arithmetic_valid(kf) &
             jnp.all(jnp.isfinite(jnp.asarray(p))) &
             (p.cutoff <= p.pmax) & (p.src_fraction >= 0) &
             (p.src_fraction <= 1) & (jnp.floor(1000*p.pmax) == spec.nbins))
    return valid & (source.normalization == 0)


def br_histogram(p, kf, spec):
    """Native Bodek-Ritchie bin masses with live kF/cutoff/maximum."""
    p=type(p)(*(jnp.asarray(v) for v in p));kf=jnp.asarray(kf)
    x=_native_fill_grid(p.pmax,spec)
    safe=jnp.where(x>0,x,1.)
    alpha=(2*kf/jnp.pi)**2
    # Native scalar evaluation never consumes R when every fill is in the
    # core. Keep that inactive denominator finite also under vectorized AD.
    tail_den=jnp.where((kf<p.pmax)&(kf<p.cutoff),1-kf/p.pmax,1.)
    raw=jnp.where(x<=kf,3*x*x/kf**3*(1-6*alpha),
        jnp.where(x<p.cutoff,6/tail_den*alpha*kf/safe**2,0.))
    raw=jnp.where(x<p.pmax,raw,0.)
    valid=jnp.isfinite(kf)&jnp.all(jnp.isfinite(jnp.asarray(p)))&(kf>0)&(p.cutoff>0)&(p.cutoff<p.pmax)&(6*alpha<=1)
    valid=valid&(jnp.floor(1000*p.pmax)==spec.nbins)
    return _histogram(raw,p.pmax,spec,valid)


def bin_probability(histogram, momentum):
    """Mass selected by ROOT 6.40's uniform-axis FindBin, including edge ULPs."""
    n=histogram.masses.shape[0]
    momentum=jnp.asarray(momentum,dtype=histogram.edges.dtype)
    # ROOT computes the width first, then corrects a rounded quotient using
    # comparisons to width*index. floor(p/pmax*n) differs at internal edges.
    count=jax.lax.optimization_barrier(jnp.asarray(n,dtype=histogram.edges.dtype))
    width=jax.lax.optimization_barrier(histogram.edges[-1]/count)
    approximate=jnp.trunc(jnp.asarray(momentum)/width).astype(int)
    left=jax.lax.optimization_barrier(width*approximate)
    right=jax.lax.optimization_barrier(width*(approximate+1))
    i=approximate-(momentum<left).astype(int)+(right<=momentum).astype(int)
    # XLA CPU comparisons can flush subnormal inputs to signed zero. Native
    # ROOT still treats a negative subnormal as underflow, but accepts -0.
    bits=jax.lax.optimization_barrier(jax.lax.bitcast_convert_type(momentum,jnp.uint64 if momentum.dtype.itemsize==8 else jnp.uint32))
    negative=bits>jnp.asarray(1<<(8*momentum.dtype.itemsize-1),dtype=bits.dtype)
    inside=(~negative)&(momentum<histogram.edges[-1])
    value=jnp.where(inside,histogram.masses[jnp.clip(i,0,n-1)],0.)
    return jnp.where(histogram.valid&jnp.isfinite(momentum),value,jnp.nan)


def interval_probability(histogram, lower, upper):
    """Exact uniform-within-bin integral, with moving interval endpoint terms."""
    left,right=histogram.edges[:-1],histogram.edges[1:]
    overlap=jnp.maximum(0.,jnp.minimum(right,upper)-jnp.maximum(left,lower))
    return jnp.where(upper>=lower,jnp.sum(histogram.masses*overlap/(right-left)),jnp.nan)


def momentum_moment(histogram, power):
    if not isinstance(power,int) or power<0:
        raise ValueError('Moment power must be a nonnegative integer')
    a,b=histogram.edges[:-1],histogram.edges[1:]
    return jnp.sum(histogram.masses*(b**(power+1)-a**(power+1))/((power+1)*(b-a)))


def derivative_domain(p,kf,spec,names):
    """Reject native topology/step boundaries before requesting AD.

    Between fill crossings BR cutoff derivatives are zero; LocalFGM SRC retains
    cutoff dependence in its tail coefficient. Radius integration has moving-shell
    contributions and
    is deliberately not implemented by blindly differentiating fixed-r nodes.
    """
    known={'pmax','cutoff','kf'}|({'src_fraction'} if isinstance(p,LocalParameters) else set())
    unknown=set(names)-known
    if unknown:raise NotImplementedError('Unsupported nuclear dependencies: '+','.join(sorted(unknown)))
    if int(1000*p.pmax)!=spec.nbins:raise ValueError('Histogram topology mismatch')
    if 'pmax' in names and abs(1000*p.pmax-round(1000*p.pmax))<1e-9:
        raise ValueError('pmax lies on native integer histogram-topology boundary')
    if 'pmax' in names and (kf>=p.pmax or (isinstance(p,LocalParameters) and p.src_fraction>0 and p.cutoff==p.pmax)):
        raise ValueError('pmax derivative unavailable when final-fill floating-point membership can carry mass')
    # Match scalar native fill arithmetic, including a rounded-in endpoint.
    step=p.pmax/(spec.nbins-1)
    fills=[i*step for i in range(spec.nbins) if i*step<p.pmax]
    active_tail=p.cutoff>kf and (not isinstance(p,LocalParameters) or p.src_fraction>0)
    if set(names)&{'pmax','kf'} and min(abs(kf-x) for x in fills)<1e-12:
        raise ValueError('kF lies on a native histogram fill crossing')
    if active_tail and set(names)&{'pmax','cutoff'} and min(abs(p.cutoff-x) for x in fills)<1e-12:
        raise ValueError('cutoff lies on a native histogram fill crossing')
    return 'smooth_within_fixed_histogram_topology'


def binding_energy_per_nucleon(target):
    a,z=target.a,target.z
    if z==2:return {3:.0075/3,4:.0284/4}.get(a,0.)
    delta=11.2 if z%2==1 and a%2==1 else (-11.2 if z%2==0 and a%2==0 else 0.)
    return .001*(15.835*a-18.33*a**.667-23.20*(a-2*z)**2/a-.714*z*z/a**.333-delta/math.sqrt(a))/a


def parameterized_binding_energy(target):
    x=target.a**(1/3)/target.z
    return .05042772591+x*(-.11377355795+x*(.151598904-.08825307197*x))


def parameterized_fermi_momentum(target, *, neutron=None):
    x=1/target.a
    count=target.count if neutron is None else (target.a-target.z if neutron else target.z)
    return (.27+x*(-1.12887857491+x*(9.72670908033-39.53095724456*x)))*(2*count/target.a)**(1/3)


def resolve_removal_energy(registry,target,*,model='local',use_parametrization=False):
    """Return (live value, resolved key), preserving native first-isotope by Z.

    Pass the final inherited registry; this helper does not invent XML precedence.
    """
    if model not in ('local','br'):raise ValueError('Unknown removal-energy model')
    if model=='br' and use_parametrization and target.a>=6:
        return parameterized_binding_energy(target),'NuclearUtils::BindEnergyPerNucleonParametrization'
    prefix='RFG-NucRemovalE@Pdg='
    for key in sorted(registry):
        if not key.startswith(prefix):continue
        pdg=int(key[len(prefix):]);z=(pdg//10000)%1000;a=(pdg//10)%1000
        if z!=target.z:continue
        if model=='local' and not (1<=z<140 and z<=a<3*z):continue
        return jnp.maximum(registry[key],0.),key
    return binding_energy_per_nucleon(target),'NuclearUtils::BindEnergyPerNucleon'


def local_sampler_configuration_valid(src_fraction, replacement_sigma):
    """Native LocalFGM::LoadConfig gate, independent of replacement use."""
    return (src_fraction <= 0.) | (replacement_sigma > 0.)


def validate_local_sampler_configuration(src_fraction, replacement_sigma):
    if not local_sampler_configuration_valid(src_fraction, replacement_sigma):
        raise ValueError('Native LocalFGM requires positive SRC-Ermv-sigma when SRC-Fraction is positive')


def local_removal_energy(momentum,kf,mass,offset,*,momentum_dependent=False):
    if not momentum_dependent:return offset+jnp.zeros_like(momentum)
    return jnp.sqrt(mass*mass+kf*kf)+offset-jnp.sqrt(mass*mass+momentum*momentum)


def positive_removal_cap(kf, mass, offset):
    """Momentum cap for nonnegative correlated removal, including signed offsets."""
    energy = jnp.sqrt(mass*mass + kf*kf) + offset
    active = energy > mass
    argument = energy*energy - mass*mass
    cap = jnp.sqrt(jnp.where(active, argument, 1.))
    return jnp.where(active, cap, 0.)


def positive_removal_histogram(histogram,kf,mass,offset,*,momentum_dependent=False,use_mb=False):
    """Condition the joint deterministic-removal measure on E_removal>=0.

    Returns clipped bin upper edges and renormalized masses. This is the native
    ForcePositiveErmv rejection condition integrated exactly, not event sampling.
    Maxwell-Boltzmann replacement is explicitly unavailable: its sampler's
    saturated acceptance differs from its stated density and needs disposition.
    """
    if use_mb:raise NotImplementedError('SRC MB replacement needs a declared physics/sampler compatibility profile')
    # Keep clipping and endpoint subtraction as separate floating operations.
    # Fused AD compilation can otherwise turn max(edge,cap)-edge into tiny
    # signed residuals, violating the exact zero-width rejected-bin measure.
    edge=jax.lax.optimization_barrier(histogram.edges)
    cap = (positive_removal_cap(kf, mass, offset) if momentum_dependent else
           jnp.where(offset >= 0., edge[-1], 0.))
    hi=jax.lax.optimization_barrier(jnp.maximum(edge[:-1],jnp.minimum(edge[1:],cap)))
    accepted=histogram.masses*(hi-edge[:-1])/(edge[1:]-edge[:-1])
    norm=jnp.sum(accepted)
    valid=histogram.valid&jnp.isfinite(offset)&jnp.isfinite(norm)&(norm>0)
    if momentum_dependent:
        valid=valid&jnp.isfinite(kf)&(kf>0)&jnp.isfinite(mass)&(mass>0)&jnp.isfinite(cap)
    return edge[:-1],hi,jnp.where(valid,accepted/jnp.where(norm>0,norm,1),jnp.nan),jnp.where(valid,norm,jnp.nan)


def load_fermi_table(path,name='Default'):
    """Portable XML asset reader; absent named tables fail rather than fallback."""
    return load_fermi_table_bytes(Path(path).read_bytes(),name)


def load_fermi_table_bytes(payload,name='Default'):
    """Parse the same immutable bytes whose identity the caller verified."""
    if not isinstance(payload,bytes):raise TypeError('Immutable Fermi table bytes required')
    root=ET.fromstring(payload)
    if root.tag!='fermi_momentum_const':raise ValueError('Unexpected Fermi table XML root')
    selected=[e for e in root.findall('kf_table') if e.attrib.get('name','').strip()==name]
    if len(selected)!=1:raise ValueError('Missing or duplicate Fermi table: '+name)
    result={}
    for e in selected[0].findall('kf'):
        pdg=int(e.attrib['nucleus_pdgc'])
        if pdg in result:raise ValueError('Duplicate Fermi table nucleus')
        result[pdg]=(float(e.findtext('p')),float(e.findtext('n')))
    if not result or any(not math.isfinite(v) or v<=0 for row in result.values() for v in row):
        raise ValueError('Empty or invalid Fermi table')
    return result


def table_fermi_momentum(table,target, *, neutron=None):
    """Native exact-PDG match, then closest Z; sorted-PDG wins equal distances."""
    if not table:raise ValueError('Empty Fermi momentum table')
    key=target.pdg if target.pdg in table else min(sorted(table),key=lambda p:abs((p//10000)%1000-target.z))
    return table[key][int(target.neutron if neutron is None else neutron)],key


# Historical capability notes for this histogram module. Dedicated model
# modules and their validation documents record each family's current scope.
UNIMPLEMENTED={
    'SpectralFunc':'Portable joint (momentum,removal-energy) assets and interpolation not implemented.',
    'SpectralFunc1d':'Native asset parsing, target routing and joint removal prescription not implemented.',
    'EffectiveSF':'Native parameter graph and correlated removal measure not implemented.',
    'NuclearModelMap':'Resolved target/model dispatch not implemented.',
}
