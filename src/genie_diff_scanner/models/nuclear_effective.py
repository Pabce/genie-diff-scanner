"""EffectiveSF finite histogram and initial channel measure, pure JAX.

Native source: GENIE b230cbdd Physics/NuclearState/EffectiveSF.cxx and
FermiMover.cxx, Framework/Utils/ConfigIsotopeMapUtils.cxx. Equations credited to
GENIE Collaboration and Brian Coopersmith. This is not an inclusive QE fold.
"""
from dataclasses import dataclass
from typing import NamedTuple
import math
import re
import jax.numpy as jnp
from . import nuclear_general as n

SHAPE_KEYS=('bs','bp','alpha','beta','c1','c2','c3')

class Parameters(NamedTuple):
    pmax: float
    cutoff: float
    bs: float
    bp: float
    alpha: float
    beta: float
    c1: float
    c2: float
    c3: float
    binding: float
    fraction_1p1h: float
    transverse_modifier: float=1.

@dataclass(frozen=True)
class Spec:
    histogram: n.HistogramSpec
    transverse_enhancement: bool=False
    eject_second_nucleon: bool=True

    @property
    def channels(self):
        return ('1p1h','2p2h_eject' if self.eject_second_nucleon else '2p2h_noeject')


def _candidate_suffixes(registry,target,keys):
    # Native loops load exact PDGs only for 1<=Z<140, Z<=A<3Z.
    exact=f'@Pdg={target.pdg}'
    if 1<=target.z<140 and target.z<=target.a<3*target.z and all(k+exact in registry for k in keys):
        yield exact
    ranges=set()
    for key in registry:
        match=re.fullmatch(re.escape(keys[0])+r'@LowA=(\d+);HighA=(\d+)',key)
        if match:
            lo,hi=map(int,match.groups())
            if 1<=lo<=hi<420 and lo<=target.a<=hi:ranges.add((lo,hi))
    for lo,hi in sorted(ranges):
        suffix=f'@LowA={lo};HighA={hi}'
        if all(k+suffix in registry for k in keys):yield suffix


def resolve(registry,target):
    """Resolved effective parameters and exact native source keys.

    All seven shape parameters must coexist at one exact-PDG or A-range key.
    Scalar maps resolve independently. Lower (LowA,HighA) wins overlapping
    ranges, and an exact isotope takes precedence over every range.
    """
    suffix=next(_candidate_suffixes(registry,target,SHAPE_KEYS),None)
    if suffix is None:raise NotImplementedError('No native EffectiveSF shape for target')
    values=[registry[k+suffix] for k in SHAPE_KEYS]
    keys={k:k+suffix for k in SHAPE_KEYS}
    extra=[]
    for public,native,default in [('binding','BindingEnergy',0.),('fraction_1p1h','f1p1h',1.),('transverse_modifier','TransEnhf1p1hMod',1.)]:
        selected=next(_candidate_suffixes(registry,target,(native,)),None)
        key=native+selected if selected is not None else None
        extra.append(registry[key] if key else default);keys[public]=key
    # Optional GetParamDef controls remain XML coordinates when their resolved
    # baseline comes from the native default rather than an explicit XML leaf.
    keys.update(pmax='MomentumMax',cutoff='MomentumCutOff')
    continuous=(registry.get('MomentumMax',1.),registry.get('MomentumCutOff',.65),*values,*extra)
    return Parameters(*(jnp.asarray(v,dtype=jnp.float64) for v in continuous)),keys


def histogram(p,spec):
    """Native effective momentum bin mass; every normalization input stays live."""
    p=Parameters(*(jnp.asarray(v) for v in p));x=n._native_fill_grid(p.pmax,spec.histogram)
    y=x/.197;safe_y=jnp.where(y>0,y,1.)
    s=p.c1*jnp.exp(-(p.bs*y)**2)
    shell=p.c2*(p.bp*y)**2*jnp.exp(-(p.bp*y)**2)
    tail=p.c3*safe_y**p.beta*jnp.exp(-p.alpha*(y-2))
    raw=(3.14159265/4)*(s+shell+tail)*y*y/.197/1.01691371
    raw=jnp.where((x<=p.cutoff)&(x<p.pmax),raw,0.)
    valid=jnp.all(jnp.isfinite(jnp.asarray(p[:9])))&(p.pmax>0)&(p.cutoff>0)&(p.cutoff<=p.pmax)&(p.beta>=0)&(jnp.floor(1000*p.pmax)==spec.histogram.nbins)
    return n._histogram(raw,p.pmax,spec.histogram,valid)


def positive_component_mixture(p,spec):
    """Exact s/shell/tail mixture for optional component-wise quadrature.

    The native histogram remains the measure. Unit-coefficient basis laws
    carry no c1/c2/c3 dependence in their Gaussian abscissae; all coefficient
    dependence is retained in their common mixture normalization. This
    numerical representation requires three positive, nonempty components.
    The combined histogram continues to support other valid coefficient sets.
    """
    coefficients=jnp.asarray([p.c1,p.c2,p.c3])
    basis=tuple(histogram(p._replace(c1=float(i==0),c2=float(i==1),c3=float(i==2)),spec)
                for i in range(3))
    amplitudes=coefficients*jnp.stack([h.normalization for h in basis])
    total=jnp.sum(amplitudes)
    valid=(jnp.all(jnp.isfinite(coefficients))&jnp.all(coefficients>0)&
           jnp.all(jnp.stack([h.valid for h in basis]))&jnp.isfinite(total)&(total>0)&
           histogram(p,spec).valid)
    return basis,jnp.where(valid,amplitudes/total,jnp.nan),valid


def positive_component_histograms(p,spec):
    """Positive submeasures whose sum is the combined normalized histogram."""
    basis,probabilities,valid=positive_component_mixture(p,spec)
    coefficients=(p.c1,p.c2,p.c3)
    return tuple(h._replace(masses=h.masses*probabilities[i],valid=valid,
        normalization=coefficients[i]*h.normalization) for i,h in enumerate(basis))


def binding_energy(p):
    """Native ReturnBindingEnergy: nonpositive selected values become zero."""
    return jnp.where(jnp.isfinite(p.binding),jnp.maximum(p.binding,0.),jnp.nan)


def channel_weights(p,spec):
    """Unit channel probabilities [1p1h,2p2h], including native TE selection.

    The second channel's eject/no-eject label is discrete; its initial energy
    prescription is the same. Native fallback values are part of this rule.
    """
    fraction=jnp.where((p.fraction_1p1h>=0)&(p.fraction_1p1h<=1),p.fraction_1p1h,1.)
    modifier=jnp.where(p.transverse_modifier>0,p.transverse_modifier,1.) if spec.transverse_enhancement else 1.
    first=jnp.clip(fraction/modifier,0.,1.)
    valid=jnp.isfinite(p.fraction_1p1h)
    if spec.transverse_enhancement:valid=valid&jnp.isfinite(p.transverse_modifier)
    return jnp.where(valid,jnp.stack((first,1-first)),jnp.nan)


def initial_energies(p,momentum,nucleon_mass,other_nucleon_mass,nucleus_mass,deuteron_mass,*,force_momentum_dependent=False):
    """Native FermiMover channel energies before its threshold/Pauli vetoes.

    The independent FermiMover momentum-dependent-removal switch supersedes
    the EffectiveSF 2p2h formula for both channels when explicitly selected.
    The final array axis is [1p1h,2p2h]; preceding axes retain momentum points.
    """
    w=binding_energy(p)
    one=nucleon_mass-w-momentum**2/(2*(nucleus_mass-nucleon_mass))
    two=one if force_momentum_dependent else deuteron_mass-2*w-jnp.sqrt(momentum**2+other_nucleon_mass**2)
    finite=jnp.all(jnp.isfinite(jnp.array([nucleon_mass,other_nucleon_mass,nucleus_mass,deuteron_mass])))&jnp.isfinite(momentum)&(momentum>=0)
    valid=finite&(nucleon_mass>0)&(other_nucleon_mass>0)&(nucleus_mass>nucleon_mass)&(deuteron_mass>0)
    return jnp.where(valid[...,None],jnp.stack((one,two),axis=-1),jnp.nan)


def derivative_domain(p,spec,names):
    known=set(Parameters._fields)
    if set(names)-known:raise NotImplementedError('Unknown EffectiveSF controls')
    if not all(math.isfinite(v) for v in p):raise ValueError('Nonfinite EffectiveSF parameters')
    if not bool(histogram(p,spec).valid):raise ValueError('Invalid EffectiveSF histogram')
    if 'pmax' in names and abs(1000*p.pmax-round(1000*p.pmax))<1e-9:raise ValueError('Native integer histogram boundary')
    if 'pmax' in names and p.cutoff==p.pmax:raise ValueError('Final-fill rounding can carry mass')
    fills=[i*p.pmax/(spec.histogram.nbins-1) for i in range(spec.histogram.nbins)]
    if set(names)&{'pmax','cutoff'} and min(abs(x-p.cutoff) for x in fills)<1e-12:raise ValueError('Cutoff on native fill boundary')
    if 'binding' in names and p.binding==0:raise ValueError('Binding fallback boundary')
    if 'fraction_1p1h' in names and p.fraction_1p1h in (0.,1.):raise ValueError('Channel fallback boundary')
    if spec.transverse_enhancement:
        if 'transverse_modifier' in names and p.transverse_modifier==0:raise ValueError('Transverse modifier fallback boundary')
        if set(names)&{'fraction_1p1h','transverse_modifier'} and p.transverse_modifier>0 and p.fraction_1p1h==p.transverse_modifier:raise ValueError('Saturated channel probability boundary')
    if 'beta' in names and p.beta==0:raise ValueError('One-sided beta boundary')
    return 'fixed histogram topology; native channel/fallback branches'
