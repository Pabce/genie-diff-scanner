"""Developing stationary nuclear MK three-dimensional density integrals.

Fresh SPP total calls the blocked W/Q²/cos(theta_pi) measure, sets both skip
bits and uses its distinct integrator Wcut. Supported integration additionally
retains MK-WMax. The explicit-phi density has no native Pauli factor and is
not substituted here. Raw rules require independent qualification.
"""
import jax
import jax.numpy as jnp
import numpy as np
from . import res_mk as mk,res_mk_integrals as free,res_nuclear as nuclear,res_nuclear_xsec as full
from .res_mk_panels import continuous_panels
from .res_nuclear_integrals import RawIntegral,pauli_interfaces


def _integral(parameters,energy,*,retain_model_cut,spec,channel,probe,branching,
              constants=mk.Constants(),resonances=tuple(range(18)),table=None,
              integrator_wcut=-1.,author_code=False,w_lower=None,w_upper=None,
              w_order=16,q_order=24,pion_order=24):
    current,hit=mk.channel_info(channel,probe);full._check(spec,'MK',hit,'WQ2ctp')
    for order in (w_order,q_order,pion_order):
        if type(order) is not int or order<2:raise ValueError('Static Gaussian orders >=2 required')
    e=jnp.asarray(energy);c=constants;mass=(c.proton_mass+c.neutron_mass)/2
    valid=jnp.isfinite(e)&(e>0)&jnp.isfinite(integrator_wcut)
    valid &= jnp.isfinite(mk.density(parameters,20.,1.4,.3,0.,channel=channel,probe=probe,
        branching=branching,constants=c,resonances=resonances,author_code=author_code))
    kf,_=nuclear.fermi_momentum(spec,table)
    if kf is not None:valid &= jnp.isfinite(kf)&(kf>0)
    for bound in (w_lower,w_upper):
        if bound is not None:valid &= jnp.isfinite(bound)&(bound>0)
    if w_lower is not None and w_upper is not None:valid &= w_upper>=w_lower
    safe_e=jnp.where(valid,e,5.)
    lo,hi,mf,threshold=free._geometry(parameters,safe_e,channel,probe,c,integrator_wcut,retain_model_cut)
    if w_lower is not None:lo=jnp.maximum(lo,w_lower)
    if w_upper is not None:hi=jnp.minimum(hi,w_upper)
    nonempty=valid&(e>=threshold)&(hi>lo)
    wn,ww=np.polynomial.legendre.leggauss(w_order);qn,qw=np.polynomial.legendre.leggauss(q_order);cn,cw=np.polynomial.legendre.leggauss(pion_order)
    wt=jnp.asarray((wn+1)/2);ww=jnp.asarray(ww/2);qt=jnp.asarray((qn+1)/2);qw=jnp.asarray(qw/2);cn=jnp.asarray(cn);cw=jnp.asarray(cw)
    def calculate():
        edges=continuous_panels(lo,hi,jnp.array([parameters['MK-NonResBkg-VWmin'],parameters['MK-NonResBkg-VWmax']]),jnp.asarray(c.masses))
        def at_w(w):
            _,_,ql,qh=mk.bounds(safe_e,w,final_mass=mf,constants=c)
            if mf==0.:ql=jnp.asarray(0.)
            ql,qh=jax.lax.optimization_barrier((ql,qh))
            if kf is None:cuts=jnp.array([ql,ql])
            else:
                roots,present=pauli_interfaces(w,kf,family='MK',nucleon_mass=mass,pion_mass=c.pion_mass)
                cuts=jnp.where(present&(roots>ql)&(roots<qh),roots,ql)
            qedges=jax.lax.optimization_barrier(jnp.sort(jnp.concatenate((jnp.array([ql,qh]),cuts))))
            def qpanel(pair):
                a,b=pair
                def nonzero():
                    sa,sb=free._sqrt_nonnegative(a),free._sqrt_nonnegative(b)
                    sq=sa+(sb-sa)*qt;q=sq*sq
                    density=mk.raw(parameters,safe_e,w,q[:,None],cn[None,:],channel=channel,probe=probe,
                        branching=branching,constants=c,resonances=resonances,author_code=author_code)
                    factor=nuclear.multiplier(w,q,spec=spec,nucleon_mass=mass,pion_mass=c.pion_mass,table=table)
                    return jnp.dot(qw*2*sq*(sb-sa)*factor.value,density@cw)
                return jax.lax.cond(b>a,nonzero,lambda:jnp.asarray(0.))
            return jnp.sum(jax.lax.map(qpanel,(qedges[:-1],qedges[1:])))
        def panel(pair):
            a,b=pair
            def nonzero():
                u=(1-jnp.cos(jnp.pi*wt))/2;w=a+(b-a)*u;wj=(b-a)*jnp.pi*jnp.sin(jnp.pi*wt)/2
                return jnp.dot(ww*wj,jax.lax.map(at_w,w))
            return jax.lax.cond(b>a,nonzero,lambda:jnp.asarray(0.))
        return jnp.sum(jax.lax.map(panel,(edges[:-1],edges[1:])))
    result=jax.lax.cond(nonempty,calculate,lambda:jnp.asarray(0.))
    valid &= jnp.isfinite(result)
    return RawIntegral(jnp.where(valid,result,jnp.nan),valid,jnp.asarray(jnp.nan))


def native_total(parameters,energy,**kwargs):
    """Raw fresh CC SPP three-dimensional total, GeV^-2 per nucleus.

    Native NC sqrt(Q²min) floating-point failures remain outside this profile.
    MK-WMax is inactive; optional integrator_wcut is a distinct live control.
    """
    current,_=mk.channel_info(kwargs['channel'],kwargs['probe'])
    if current=='NC':raise NotImplementedError('Native MK NC total geometry remains undefined; use supported_integral')
    return _integral(parameters,energy,retain_model_cut=False,**kwargs)


def supported_integral(parameters,energy,**kwargs):
    """Raw blocked three-dimensional supported-density integral, GeV^-2."""
    return _integral(parameters,energy,retain_model_cut=True,**kwargs)
