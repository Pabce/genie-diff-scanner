"""C12 LocalFGM histogram measure and the default FermiMover binding branch.

The native histogram is piecewise constant in momentum, NOT a continuous p^2
law. Radius is integrated over its moving histogram-activation shells. No
accepted-state renormalization is applied. See docs/NUCLEAR_RES_DIS.md.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from jax.scipy.special import erf


class Parameters(NamedTuple):
    target_mass: float = 11.1748631
    remnant_masses: tuple = (10.2525479,10.2540193)
    density_a: float = 1.69
    density_alpha: float = 1.08
    r0: float = 1.4
    hbarc: float = .1973269804


# Native histogram topology is a numerical/discrete control: int(1000*pmax).
# Only the audited pmax=1, uncorrelated LocalFGM branch is implemented here.
NBINS=1000
PMAX=1.


def rho(p,r):
    u=(r/p.density_a)**2
    return (1+p.density_alpha*u)*jnp.exp(-u)/((5.568+8.353*p.density_alpha)*p.density_a**3)


def fermi_momentum(p,r):
    return (3*jnp.pi**2*6*rho(p,r))**(1/3)*p.hbarc


def bound_energy(p,momentum,neutron):
    mr=jnp.asarray(p.remnant_masses)[jnp.asarray(neutron,dtype=int)]
    return p.target_mass-jnp.sqrt(mr*mr+momentum*momentum)


def radial_integral(p,r):
    """Integral r^2 rho dr; common normalization cancels in radial weights."""
    t=r/p.density_a
    i2=jnp.sqrt(jnp.pi)/4*erf(t)-t*jnp.exp(-t*t)/2
    i4=1.5*i2-t**3*jnp.exp(-t*t)/2
    return i2+p.density_alpha*i4


@jax.custom_jvp
def _descending_root(logt,alpha):
    lo=jnp.maximum(0.,1-1/alpha)+jnp.zeros_like(logt)
    hi=jnp.full_like(logt,1024.)
    def step(_,ab):
        a,b=ab;mid=(a+b)/2;above=jnp.log1p(alpha*mid)-mid>logt
        return jnp.where(above,mid,a),jnp.where(above,b,mid)
    a,b=jax.lax.fori_loop(0,70,step,(lo,hi));return (a+b)/2


@_descending_root.defjvp
def _descending_jvp(primals,tangents):
    logt,alpha=primals;dl,da=tangents;u=_descending_root(logt,alpha)
    return u,(dl-u/(1+alpha*u)*da)/(alpha/(1+alpha*u)-1)


@jax.custom_jvp
def _ascending_root(logt,alpha):
    lo=jnp.zeros_like(logt);hi=jnp.maximum(0.,1-1/alpha)+lo
    def step(_,ab):
        a,b=ab;mid=(a+b)/2;below=jnp.log1p(alpha*mid)-mid<logt
        return jnp.where(below,mid,a),jnp.where(below,b,mid)
    a,b=jax.lax.fori_loop(0,70,step,(lo,hi));return (a+b)/2


@_ascending_root.defjvp
def _ascending_jvp(primals,tangents):
    logt,alpha=primals;dl,da=tangents;u=_ascending_root(logt,alpha)
    return u,(dl-u/(1+alpha*u)*da)/(alpha/(1+alpha*u)-1)


def radial_survival(p,k):
    """Radial probability that local kF exceeds k, including both MHO roots."""
    a=p.density_a;alpha=p.density_alpha;rmax=3*p.r0*12**(1/3)
    logt=3*jnp.log(k/(p.hbarc)) + jnp.log((5.568+8.353*alpha)*a**3/(18*jnp.pi**2))
    peak=jnp.maximum(0.,1-1/alpha);logpeak=jnp.log1p(alpha*peak)-peak
    # Inactive roots use regular interior arguments, never singular peak roots.
    active=logt<logpeak
    outer=_descending_root(jnp.where(active,logt,logpeak-1.),alpha)
    rhi=jnp.minimum(a*jnp.sqrt(outer),rmax)
    ascending=(alpha>1)&(logt>0)&active
    safealpha=jnp.where(alpha>1,alpha,2.)
    safelog=jnp.where(ascending,logt,(jnp.log(safealpha)-(1-1/safealpha))/2)
    inner=_ascending_root(safelog,safealpha)
    rlo=jnp.where(ascending,jnp.minimum(a*jnp.sqrt(inner),rmax),0.)
    return jnp.where(active,(radial_integral(p,rhi)-radial_integral(p,rlo))/radial_integral(p,rmax),0.)


def momentum_weights(p):
    """Mass of each native momentum bin, plus the scanner empty-grid atom p=0.

    At radius r, active fill momenta are i/(N-1); their normalized bin masses
    are i^2/sum_{j<=n}j^2. Histogram bin edges instead are i/N. The last fill
    is overflow and is excluded. Both shell boundaries and normalization are
    inside AD. The very small empty-grid radial tail is retained at p=0.
    """
    i=jnp.arange(1,NBINS-1,dtype=jnp.float64)
    survival=radial_survival(p,i*PMAX/(NBINS-1))
    shells=survival-jnp.concatenate([survival[1:],jnp.zeros(1)])
    sums=i*(i+1)*(2*i+1)/6
    suffix=jnp.cumsum((shells/sums)[::-1])[::-1]
    return i*i*suffix,1-survival[0]


def valid(p,c):
    flat=jnp.concatenate([jnp.ravel(jnp.asarray(x)) for x in p])
    separation=p.target_mass-jnp.asarray(p.remnant_masses)
    maxkf=fermi_momentum(p,p.density_a*jnp.sqrt(jnp.maximum(0.,1-1/p.density_alpha)))
    # Guarantees timelike struck states, x<1 on native W support, and that
    # the fixed momentum histogram contains the entire uncorrelated support.
    return (jnp.all(jnp.isfinite(flat))&jnp.all(flat>0)&jnp.all(separation>maxkf+.002)&
            jnp.all(separation<jnp.minimum(c.proton_mass,c.neutron_mass))&(maxkf<.99))


CAPABILITIES={
    'C12-mass':'target_mass','B11-mass':'remnant_masses[0]','C11-mass':'remnant_masses[1]',
    'C12-density-a':'density_a','C12-density-alpha':'density_alpha','NUCL-R0':'r0','hbarc':'hbarc',
}
UNSUPPORTED={
    'SRC-Fraction':'correlated momentum tail requires a different normalized measure',
    'LFG-MomentumMax':'integer histogram topology and extent are fixed at the audited 1 GeV',
    'LFG-MomentumCutOff':'inactive in the uncorrelated branch',
    'RFG-NucRemovalE@Pdg=1000060120':'inactive in remnant-mass RES/DIS binding; active in MEC',
    'KeepHitNuclOnMassShell':'discrete binding branch',
    'MomentumDependentErmv':'discrete binding branch',
    'LFG-MomentumDependentErmv':'discrete binding branch',
    'SRC-Ermv-C':'inactive in this binding branch','SRC-Ermv-sigma':'inactive in this binding branch',
}


def require_parameters(names):
    for name in names:
        if name not in CAPABILITIES:raise NotImplementedError(name+': '+UNSUPPORTED.get(name,'unsupported nuclear dependency'))
    return tuple(CAPABILITIES[name] for name in names)
