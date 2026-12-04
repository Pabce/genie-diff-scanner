"""Named, scaled XML fit coordinates with explicit bounds and optional priors."""
from dataclasses import dataclass
import math
import jax.numpy as jnp
from genie_diff_scanner.parameters import g21
from genie_diff_scanner.observables import c12


@dataclass(frozen=True)
class Coordinate:
    name: str
    scale: float = 1.
    lower: float | None = None
    upper: float | None = None
    prior_mean: float | None = None
    prior_sigma: float | None = None


@dataclass(frozen=True)
class FitSpec:
    free: tuple[Coordinate,...]

    @classmethod
    def from_dict(cls,data):
        if set(data)!={'free'}:
            raise ValueError('Fit specification requires exactly the free field')
        return cls(tuple(Coordinate(**c) if isinstance(c,dict) else Coordinate(c) for c in data['free']))

    def bind(self,parameters=c12.Parameters()):
        if not self.free:
            raise ValueError('Select at least one free coordinate')
        controls=tuple(g21.resolve(c.name) for c in self.free)
        names=tuple(c.canonical for c in controls)
        if len(set(names))!=len(names):
            raise ValueError('Duplicate physical coordinate after alias canonicalization')
        centers=tuple(float(c12.get(parameters,n)) for n in names)
        for coordinate,control,value in zip(self.free,controls,centers):
            if not math.isfinite(coordinate.scale) or coordinate.scale<=0:
                raise ValueError('Coordinate scales must be positive and finite')
            if not math.isfinite(value) or (control.positive and value<=0) or (control.nonnegative and value<0):
                raise ValueError(f'Invalid nominal value: {control.name}')
            for limit in (coordinate.lower,coordinate.upper):
                if limit is not None and not math.isfinite(limit):raise ValueError('Bounds must be finite or null')
            if coordinate.lower is not None and value<coordinate.lower or coordinate.upper is not None and value>coordinate.upper:
                raise ValueError(f'Nominal value outside bounds: {control.name}')
            if coordinate.lower is not None and coordinate.upper is not None and coordinate.lower>=coordinate.upper:
                raise ValueError('Bounds must span a nonempty interval')
            if (coordinate.prior_mean is None)!=(coordinate.prior_sigma is None):raise ValueError('Specify both prior mean and sigma')
            if coordinate.prior_sigma is not None and (not math.isfinite(coordinate.prior_sigma) or coordinate.prior_sigma<=0 or not math.isfinite(coordinate.prior_mean)):
                raise ValueError('Prior must have a finite mean and positive finite sigma')
            if control.name=='PDF-Q2min' and value==.8:
                raise ValueError('PDF-Q2min=0.8 is nonsmooth; choose a differentiable reference point')
        return BoundFit(self,parameters,controls,centers)


@dataclass(frozen=True)
class BoundFit:
    spec: FitSpec
    fixed: c12.Parameters
    controls: tuple[g21.Control,...]
    centers: tuple[float,...]

    @property
    def names(self):return tuple(c.canonical for c in self.controls)

    def physical(self,z):
        if jnp.shape(z)!=(len(self.controls),):raise ValueError('Incorrect coordinate vector shape')
        return jnp.asarray(self.centers)+jnp.asarray([c.scale for c in self.spec.free])*z

    def unpack(self,z):
        p=self.fixed
        for c,x in zip(self.controls,self.physical(z)):p=c12.replace(p,c.canonical,x)
        return p

    def valid(self,z):
        x=self.physical(z);valid=jnp.all(jnp.isfinite(x))
        for value,c,control in zip(x,self.spec.free,self.controls):
            if c.lower is not None:valid &= value>=c.lower
            if c.upper is not None:valid &= value<=c.upper
            if control.positive:valid &= value>0
            if control.nonnegative:valid &= value>=0
            if control.name=='PDF-Q2min':valid &= value!=.8
        return valid

    def prior_chi2(self,z):
        result=jnp.asarray(0.)
        for value,c in zip(self.physical(z),self.spec.free):
            if c.prior_sigma is not None:result += ((value-c.prior_mean)/c.prior_sigma)**2
        return result
