"""G21 EM dipole resonance model, all 18 FKR resonances on p/n.

Independently expressed squared helicity strengths and running-width line
shapes; see docs/dev/RES_DIS.md for source attribution and compatibility details.
Output is per struck nucleon in nb/(GeV^3), d2 sigma / dW dQ2.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.models.inelastic_common import Common, mass, supported, common_valid, on_boundary
from genie_diff_scanner.models.tensor_em import Prediction, OK, INVALID, NONSMOOTH, GEV2_TO_NB

NAMES=('P33(1232)','S11(1535)','D13(1520)','S11(1650)','D13(1700)',
       'D15(1675)','S31(1620)','D33(1700)','P11(1440)','P33(1600)',
       'P13(1720)','F15(1680)','P31(1910)','P33(1920)','F35(1905)',
       'F37(1950)','P11(1710)','F17(1970)')
INDEX=(0,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,2,2)
ORBITAL=(1,0,2,0,2,2,0,2,1,1,1,3,1,1,3,3,1,3)


class Parameters(NamedTuple):
    scale: float = 1.
    mv: float = 0.84
    omega: float = 1.05
    masses: tuple = (1.233,1.535,1.52,1.65,1.7,1.675,1.62,1.7,1.44,1.57,1.72,1.68,1.91,1.92,1.905,1.95,1.71,2.02)
    widths: tuple = (.12,.15,.125,.15,.1,.155,.14,.25,.2,.25,.2,.125,.22,.25,.3,.24,.11,.3)
    nwidths: tuple = (6.,4.,2.) # oscillator index 0, 1, 2


def line_shape(w, masses, widths, orbital, c):
    """Unnormalised native running-width BW, including its subthreshold tail.

    The native BW normalization integrates from W=.001, including W<M_N-m_pi.
    Keep that convention; the physical cross section still has a pion threshold.
    """
    mn=(c.proton_mass+c.neutron_mass)/2
    def momentum_squared(v):
        return ((v*v-mn*mn-c.neutral_pion_mass**2)**2-4*mn*mn*c.neutral_pion_mass**2)/(4*v*v)
    a=momentum_squared(w);b=momentum_squared(masses)
    # Safe masked power protects AD through the zero-width interval.
    ratio=jnp.where(a>0,a,1.)/b
    gamma=widths*jnp.where(a>0,ratio**(jnp.asarray(orbital)+.5),0.)
    return gamma/(2*jnp.pi*((w-masses)**2+gamma*gamma/4))


def normalizations(p, c, rule):
    """Recompute within the differentiated function; never cache over parameters.

    Sine mapping resolves the square-root endpoints of L=0 resonances. Nodes
    are split at the two pion branch points and at the resonance peak.
    """
    mr=jnp.asarray(p.masses);wr=jnp.asarray(p.widths);ls=jnp.asarray(ORBITAL)
    upper=mr+jnp.asarray(p.nwidths)[jnp.asarray(INDEX)]*wr
    mn=(c.proton_mass+c.neutron_mass)/2
    edges=jnp.stack([jnp.full(18,.001),jnp.full(18,mn-c.neutral_pion_mass),
                     jnp.full(18,mn+c.neutral_pion_mass),mr,upper])
    lower=edges[:-1];width=edges[1:]-lower
    t=rule.nodes[:,None,None]
    u=(1-jnp.cos(jnp.pi*t))/2
    x=lower[None,:,:]+width[None,:,:]*u
    jac=width[None,:,:]*jnp.pi*jnp.sin(jnp.pi*t)/2
    return jnp.sum(rule.weights[:,None,None]*jac*line_shape(x,mr,wr,ls,c),axis=(0,1))


def amplitudes(lam,r,t,s,neutron):
    """Two transverse and one longitudinal EM helicity amplitudes.

    EM has equal left/right strengths and equal squared longitudinal +/-.
    Entries are ordered by NAMES; no parameter-dependent coefficient is cached.
    """
    z=jnp.zeros_like(r);lr=lam*r;l2r=lam*lr;lt=lam*t
    ls=lam*s;l2s=lam*ls;sq=jnp.sqrt
    a1p=jnp.stack([-sq(2.)*r,sq(3.)*t+sq(1.5)*lr,sq(1.5)*t-sq(3.)*lr,z,z,z,
        sq(3.)*t-lr/sq(6.),sq(1.5)*t+lr/sq(3.),-sq(3.)/2*l2r,l2r/sq(6.),
        -sq(2.7)*lt-sq(.6)*l2r,-3/sq(5.)*lt+3/sq(10.)*l2r,-l2r/sq(15.),
        l2r/sq(15.),l2r/sq(35.),-sq(6/35)*l2r,sq(3/8)*l2r,z])
    a3p=jnp.stack([-sq(6.)*r,z,3/sq(2.)*t,z,z,z,z,3/sq(2.)*t,z,l2r/sq(2.),
        3/sq(10.)*lt,-sq(18/5)*lt,z,-l2r/sq(5.),sq(18/35)*l2r,-sq(2/7)*l2r,z,z])
    a0p=jnp.stack([z,-sq(1.5)*ls,-sq(3.)*ls,z,z,z,-sq(1.5)*ls,-sq(3.)*ls,
        -sq(3.)/2*l2s,z,sq(.6)*l2s,3/sq(10.)*l2s,z,z,z,z,sq(3/8)*l2s,z])
    a1n=a1p.at[1].set(-sq(3.)*t-lr/sq(6.)).at[2].set(-sq(1.5)*t+lr/sq(3.))
    a1n=a1n.at[3].set(-lr/sq(6.)).at[4].set(-lr/sq(30.)).at[5].set(sq(.3)*lr)
    a1n=a1n.at[8].set(l2r/sq(3.)).at[10].set(2/sq(15.)*l2r).at[11].set(-sq(.4)*l2r)
    a1n=a1n.at[16].set(-l2r/sq(24.)).at[17].set(sq(3/35)*l2r)
    a3n=a3p.at[2].set(-3/sq(2.)*t).at[4].set(-3/sq(10.)*lr).at[5].set(sq(.6)*lr)
    a3n=a3n.at[10].set(z).at[11].set(z).at[17].set(l2r/sq(7.))
    a0n=a0p.at[1].set(sq(1.5)*ls).at[2].set(sq(3.)*ls).at[8].set(z).at[10].set(z).at[11].set(z).at[16].set(-sq(3/8)*l2s)
    return tuple(jnp.where(neutron,n,p) for n,p in ((a1n,a1p),(a3n,a3p),(a0n,a0p)))


def strengths(lam,r,t,s,neutron):
    a1,a3,a0=amplitudes(lam,r,t,s,neutron)
    return a1*a1+a3*a3,a0*a0


def raw_channels(p,c,energy,w,q2,neutron,norms):
    """Interior formula; callers enforce support and recompute norms in AD."""
    m=mass(c,neutron);v=(w*w-m*m+q2)/(2*m);q=jnp.sqrt(v*v+q2)
    u=(2*energy-v+q)/(2*energy);vv=(2*energy-v-q)/(2*energy)
    ir=jnp.asarray(INDEX)
    gv=(1+q2/(4*w*w))**((1-ir)/2)/(1+q2/(p.mv*p.mv))**2
    mq=m*q/w;d=(w+m)**2+q2;root=jnp.sqrt(2/p.omega)
    lam=root*mq
    r=jnp.sqrt(2.)*mq*(w+m)/d;t=1/(3*w*root)
    s=(q2/(q*q))*(3*w*m-q2-m*m)/(6*m*m)
    # Every helicity amplitude is linear in the common vector form factor.
    # Factor it out before constructing the 18 strengths, avoiding an 18x18
    # intermediate whose off-diagonal entries were previously discarded.
    tr,lo=strengths(lam,r,t,s,neutron)
    tr=tr*gv*gv;lo=lo*gv*gv
    sig0=c.alpha*c.alpha*jnp.pi/q2/(q*q)*w/m
    value=sig0*((u*u+vv*vv)*w/m*tr+4*u*vv*m/w*(q*q)/q2*lo)
    mr=jnp.asarray(p.masses);wr=jnp.asarray(p.widths)
    # Native if/else chain also applies the general cap to index 0/2.
    upper=mr+jnp.minimum(jnp.asarray(p.nwidths)[ir],p.nwidths[1])*wr
    return jnp.where((w<c.wcut)&(w<=upper),jnp.maximum(value,0)*line_shape(w,mr,wr,jnp.asarray(ORBITAL),c)/norms*p.scale*GEV2_TO_NB,0.)


def parameters_valid(p,c):
    mr=jnp.asarray(p.masses);wr=jnp.asarray(p.widths)
    flat=jnp.concatenate([jnp.asarray((p.scale,p.mv,p.omega)),mr,wr,jnp.asarray(p.nwidths)])
    return (common_valid(c)&jnp.all(jnp.isfinite(flat))&(p.scale>=0)&(p.mv>0)&(p.omega>0)&
            jnp.all(mr>(c.proton_mass+c.neutron_mass)/2+c.neutral_pion_mass)&jnp.all(wr>0)&jnp.all(jnp.asarray(p.nwidths)>0))


def density(p,c,energy,w,q2,neutron,rule):
    valid=((neutron==False)|(neutron==True))&parameters_valid(p,c)&jnp.all(jnp.isfinite(jnp.asarray((energy,w,q2))))&(energy>c.electron_mass)&(w>0)&(q2>0)
    def calculate():
        vals=jax.lax.cond(supported(c,energy,w,q2,neutron),lambda:raw_channels(p,c,energy,w,q2,neutron,normalizations(p,c,rule)),lambda:jnp.zeros(18))
        upper=jnp.asarray(p.masses)+jnp.minimum(jnp.asarray(p.nwidths)[jnp.asarray(INDEX)],p.nwidths[1])*jnp.asarray(p.widths)
        edge=on_boundary(c,energy,w,q2,neutron)|(w==(c.proton_mass+c.neutron_mass)/2+c.neutral_pion_mass)|(w==c.wcut)|(q2==c.q2_min)|jnp.any(w==upper)
        return Prediction(vals,jnp.where(edge,NONSMOOTH,OK))
    return jax.lax.cond(valid,calculate,lambda:Prediction(jnp.full(18,jnp.nan),jnp.asarray(INVALID)))


def value_and_jacobian(p,c,energy,w,q2,neutron,rule):
    result=density(p,c,energy,w,q2,neutron,rule)
    g=jax.jacrev(lambda pp:density(pp,c,energy,w,q2,neutron,rule).channels)(p)
    return result,jax.tree.map(lambda v:jnp.where(result.status==OK,v,jnp.nan),g)
