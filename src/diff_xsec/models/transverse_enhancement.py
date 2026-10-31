"""Native transverse-enhancement isotope/range dispatch and live coefficients.

Source: GENIE b230cbdd, TransverseEnhancementFFModel and ConfigIsotopeMapUtils
(GENIE Collaboration; Brian Coopersmith). Static map topology is separate from
continuous XML values. No native library or XML is read by this module.
"""
from dataclasses import dataclass
import re
from typing import NamedTuple
import jax.numpy as jnp
from .elastic_form_factors import transverse_enhancement


@dataclass(frozen=True)
class Selection:
    amplitude_key: str | None
    width_key: str | None
    loaded_keys: tuple[str, ...]
    ignored_keys: tuple[str, ...]

    @property
    def active_keys(self):
        if self.amplitude_key is None or self.width_key is None:
            return ()
        return (self.amplitude_key, self.width_key)


class Enhancement(NamedTuple):
    values: object
    valid: object
    nonsmooth: object


def select(parameters, *, target_a: int, target_z: int) -> Selection:
    """Exact-isotope first, then lexicographically first inclusive A range.

    The native loader only enumerates 1<=Z<140, Z<=A<3Z and 1<=LowA<=HighA<420.
    Keys outside that enumeration (including noncanonical spelling) are ignored,
    and reported here. A and B resolve independently; missing either disables TE.
    """
    if type(target_a) is not int or type(target_z) is not int or target_a<1 or not 0<=target_z<=target_a:
        raise ValueError('Target A/Z must be physical static integers')
    maps={kind:({},[]) for kind in ('A','B')};loaded=[];ignored=[]
    for key in parameters:
        match=re.fullmatch(r'MagFF_RT_([AB])@Pdg=([0-9]+)',key)
        accepted=False
        if match:
            kind,raw=match.groups();pdg=int(raw)
            z=(pdg//10000)%1000;a=(pdg//10)%1000
            if 1<=z<140 and z<=a<3*z and key==f'MagFF_RT_{kind}@Pdg={1000000000+z*10000+a*10}':
                maps[kind][0][pdg]=key;accepted=True
        else:
            match=re.fullmatch(r'MagFF_RT_([AB])@LowA=([0-9]+);HighA=([0-9]+)',key)
            if match:
                kind,low,high=match.groups();lo,hi=int(low),int(high)
                if 1<=lo<=hi<420 and key==f'MagFF_RT_{kind}@LowA={lo};HighA={hi}':
                    maps[kind][1].append((lo,hi,key));accepted=True
        (loaded if accepted else ignored).append(key)
    pdg=1000000000+target_z*10000+target_a*10
    def resolve(kind):
        isotopes,ranges=maps[kind]
        return isotopes.get(pdg,next((key for lo,hi,key in sorted(ranges) if lo<=target_a<=hi),None))
    return Selection(resolve('A'),resolve('B'),tuple(sorted(loaded)),tuple(sorted(ignored)))


def apply(parameters, selection: Selection, form_factors, q2) -> Enhancement:
    """Return native values and explicit B=0/RT=0 derivative boundaries.

    B=0 uses the native identity fallback; a B derivative is unqualified there.
    A=0 with B!=0 has the ordinary continuous derivative, including XML A values
    whose nominal value is zero. Missing maps have no active continuous controls.
    """
    q2=jnp.asarray(q2);ff=jnp.asarray(form_factors)
    if ff.shape[-1]!=4:raise ValueError('Expected [Gep,Gmp,Gen,Gmn]')
    valid=jnp.isfinite(q2)&(q2>=0)&jnp.all(jnp.isfinite(ff),axis=-1)
    for key in selection.loaded_keys:valid &= jnp.isfinite(parameters[key])
    if not selection.active_keys:
        return Enhancement(jnp.where(valid[...,None],ff,jnp.nan),valid,jnp.zeros_like(q2,dtype=bool))
    a,b=(parameters[k] for k in selection.active_keys)
    safe_b=jnp.where(b==0,1.,b)
    rt=1+jnp.where(b==0,0.,a)*q2*jnp.exp(-q2/safe_b)
    values=transverse_enhancement(ff,q2,a,b)
    valid &= jnp.isfinite(rt)&(rt>=0)
    return Enhancement(jnp.where(valid[...,None],values,jnp.nan),valid,(b==0)|(rt==0))
