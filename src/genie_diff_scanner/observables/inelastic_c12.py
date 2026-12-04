"""Boundary-resolved C12 nuclear RES/DIS point spectra.

Integrate the native LocalFGM histogram, rotate momentum angles about q, and
use W as the polar coordinate. Joins, caps, multiplicity and PDF partitions
remain parameter-dependent. Values are per nucleus, nb/(GeV unit cosine).
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.models import res_em,dis_em,nuclear_c12,inelastic_bound as bound
from genie_diff_scanner.models.inelastic_common import Common,mass
from genie_diff_scanner.assets.grv98 import diagonal_crossings
from genie_diff_scanner.models.tensor_em import Prediction,OK,INVALID,NONSMOOTH,NONCONVERGED


class Parameters(NamedTuple):
    common: Common = Common()
    res: res_em.Parameters = res_em.Parameters()
    dis: dis_em.Parameters = dis_em.Parameters()
    nuclear: nuclear_c12.Parameters = nuclear_c12.Parameters()
    nuclear_dis: bound.NuclearDIS = bound.NuclearDIS()


class Rules(NamedTuple):
    momentum: object
    w: object
    phi: object
    normalization: object


def rules(momentum=2,w=6,phi=6,normalization=256):
    from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
    return Rules(*(gauss_legendre(n) for n in (momentum,w,phi,normalization)))


def _boundary_coefficients(grid,p,q2,neutron,join,component=None):
    """Each W boundary squared is A*M^2 + B*M + D."""
    c=p.common;pdg=mass(c,neutron)
    knots=jnp.concatenate([grid.x,diagonal_crossings(grid,jnp.maximum(q2,p.dis.pdf_q2_min))])
    yy=2*(q2+p.dis.b)/knots-2*p.dis.a
    dd=(yy*yy-4*c.proton_mass*c.proton_mass*q2)/(2*jnp.where(yy>0,yy,1.))
    caps=jnp.asarray(p.res.masses)+jnp.minimum(jnp.asarray(p.res.nwidths)[jnp.asarray(res_em.INDEX)],p.res.nwidths[1])*jnp.asarray(p.res.widths)
    threshold=c.neutron_mass+c.charged_pion_mass
    hard=jnp.asarray([c.neutron_mass+2e-6,c.wcut,(c.proton_mass+c.neutron_mass)/2+c.neutral_pion_mass])
    thresholds=c.neutron_mass+jnp.arange(1,18)*c.charged_pion_mass
    physical=jnp.concatenate([hard,caps,thresholds])
    outer=jnp.array([c.wcut,threshold+.001])
    if join is not None:outer=jnp.concatenate([outer,join.x])
    pdf=jnp.concatenate([jnp.where(yy>0,dd-q2,1e6),jnp.array([q2*(1/p.nuclear_dis.x_cap-1)])])
    a=jnp.concatenate([jnp.zeros_like(physical),jnp.ones_like(outer),jnp.ones_like(pdf)])
    b=jnp.concatenate([jnp.zeros_like(physical),(outer*outer-pdg*pdg)/pdg,jnp.zeros_like(pdf)])
    d=jnp.concatenate([physical*physical,jnp.zeros_like(outer),pdf])
    count=3+len(p.res.masses)
    if component=='res':return a[:count],b[:count],d[:count]
    if component=='dis':
        if join is None:raise ValueError('DIS component partitions require the cached native join')
        # Cached DIS has one physical pion floor; other multiplicity thresholds
        # belong to its reconstructed-W spline, not physical W.
        take=jnp.concatenate([jnp.array([0,count]),jnp.arange(len(physical),len(a))])
        return a[take],b[take],d[take]
    if component is not None:raise ValueError('Unknown boundary component')
    return a,b,d


def w_boundaries(grid,p,m,q2,neutron,lo,hi,join=None):
    a,b,d=_boundary_coefficients(grid,p,q2,neutron,join)
    roots=jnp.sqrt(jnp.maximum(a*m*m+b*m+d,1e-30))
    return jnp.sort(jnp.clip(jnp.concatenate([jnp.array([lo,hi]),roots]),lo,hi))


def momentum_boundaries(grid,p,e,ep,cosine,neutron,join,component=None,*,coefficients=None):
    """Resolve where W partitions enter/leave the momentum-angle domain.

    Split each polar branch at its stationary point before finding crossings.
    For these boundary forms and positive outer-mass coefficient there is at
    most one such point. Each final root has an implicit derivative, independent
    of the bisection iterations. Search brackets are only numerical aids.
    """
    _,_,q0,q3,q2,_=bound.lab_kinematics(p.common,e,ep,cosine)
    a,b,d=_boundary_coefficients(grid,p,q2,neutron,join,component) if coefficients is None else coefficients
    a=a[None,:,None];b=b[None,:,None];d=d[None,:,None]
    peak=p.nuclear.density_a*jnp.sqrt(jnp.maximum(0.,1-1/p.nuclear.density_alpha))
    top=nuclear_c12.fermi_momentum(p.nuclear,peak)+.002
    shape=(2,a.shape[1],1)
    sign=jnp.array([-1.,1.])[:,None,None]
    def equation(pn):
        en=nuclear_c12.bound_energy(p.nuclear,pn,neutron);m2=en*en-pn*pn
        m=jnp.sqrt(m2)
        return m2+2*en*q0-q2+sign*2*pn*q3-(a*m2+b*m+d)
    def derivative(pn):return jax.jvp(equation,(pn,),(jnp.ones_like(pn),))[1]
    zero=jnp.zeros(shape);end=jnp.full(shape,top);sl=derivative(zero);sh=derivative(end)
    def stationary_step(_,ab):
        l,h=ab;mid=(l+h)/2;left=derivative(mid)*sl>0
        return jnp.where(left,mid,l),jnp.where(left,h,mid)
    l,h=jax.lax.fori_loop(0,48,stationary_step,(zero,end))
    turn=jnp.where(sl*sh<0,(l+h)/2,end)
    low=jnp.concatenate([zero,turn],axis=-1);high=jnp.concatenate([turn,end],axis=-1)
    fl=equation(low);fh=equation(high);exists=(fl*fh<0)
    def solve(f,guess):
        def step(_,ab):
            l,h=ab;mid=(l+h)/2;left=f(mid)*fl>0
            return jnp.where(left,mid,l),jnp.where(left,h,mid)
        l,h=jax.lax.fori_loop(0,48,step,(low,high));return (l+h)/2
    def tangent(g,y):
        slope=g(jnp.ones_like(y))
        return y/jnp.where(jnp.abs(slope)>1e-20,slope,1.)
    roots=jax.lax.custom_root(equation,(low+high)/2,solve,tangent)
    roots=jnp.where(exists,roots,0.).ravel()
    edges=jnp.arange(nuclear_c12.NBINS,dtype=jnp.float64)/nuclear_c12.NBINS
    return jnp.sort(jnp.concatenate([edges,roots]))


def _acos_clipped(x):
    interior=(x>-1)&(x<1)
    return jnp.where(interior,jnp.arccos(jnp.where(interior,x,0.)),jnp.where(x<=-1,jnp.pi,0.))


def _positive_sqrt(x):
    return jnp.where(x>0,jnp.sqrt(jnp.where(x>0,x,1.)),0.)


def angular_integral(grid,p,e,ep,cosine,pn,neutron,rule,norms,join=None):
    c=p.common;ki,kf,q0,q3,q2,qvec=bound.lab_kinematics(c,e,ep,cosine)
    en=nuclear_c12.bound_energy(p.nuclear,pn,neutron);m=jnp.sqrt(en*en-pn*pn)
    center=m*m+2*en*q0-q2;spread=2*pn*q3
    lower=jnp.maximum(c.neutron_mass+2e-6,jnp.sqrt(jnp.maximum(center-spread,1e-30)))
    upper=jnp.maximum(lower,jnp.sqrt(jnp.maximum(center+spread,1e-30)))
    edges=w_boundaries(grid,p,m,q2,neutron,lower,upper,join)
    widths=jnp.diff(edges)
    wn=edges[:-1,None]+widths[:,None]*rule.w.nodes
    cosq=qvec[2]/q3;sinq=_positive_sqrt(1-cosq*cosq)
    def at(w):
        t=jnp.clip((center-w*w)/spread,-1.,1.)
        a=(en*e-pn*t*cosq*ki)/m
        b=pn*_positive_sqrt(1-t*t)*sinq*ki/m
        # Native support depends on the hit-rest energy. Integrate its allowed
        # azimuth interval explicitly rather than differentiating a mask.
        emin=jnp.stack([bound.minimum_energy(c,m,w,q2,neutron,False),bound.minimum_energy(c,m,w,q2,neutron,True)])
        arg=(a-emin)/jnp.where(b>0,b,1.)
        low=jnp.where(b>0,_acos_clipped(arg),jnp.where(a>emin,0.,jnp.pi))
        phi=low[:,None]+(jnp.pi-low[:,None])*rule.phi.nodes
        er=a-b*jnp.cos(phi)
        def rr(energy):return jnp.sum(res_em.raw_channels(p.res,c,energy,w,q2,neutron,norms))
        def dd(energy):return bound.dis_raw(grid,p.dis,c,p.nuclear_dis,energy,m,w,q2,neutron,join)
        value=jnp.stack([jax.vmap(rr)(er[0]),jax.vmap(dd)(er[1])])
        jac=2*m*jnp.sqrt(jnp.maximum(er*er-c.electron_mass**2,0.))*kf/w
        # Uniform orientation: dcos(gamma)/2 = W dW/(2 p |q|), dphi/pi.
        return 6*jnp.sum(value*jac*rule.phi.weights,axis=-1)*(1-low/jnp.pi)*w/spread
    values=jax.vmap(jax.vmap(at))(wn)
    return jnp.sum(values*widths[:,None,None]*rule.w.weights[None,:,None],axis=(0,1))


def integral(grid,p,e,ep,cosine,rule,join_mode='scanner_cached'):
    """Unchecked differentiable integral; accept via refinement below."""
    norms=res_em.normalizations(p.res,p.common,rule.normalization)
    weights,atom=nuclear_c12.momentum_weights(p.nuclear)
    def species(neutron):
        if join_mode=='scanner_cached':
            from genie_diff_scanner.models.dis_join import build
            join=build(p.dis,p.common,neutron)
        elif join_mode=='direct':join=None
        else:raise ValueError('Choose scanner_cached or direct DIS joining')
        edges=momentum_boundaries(grid,p,e,ep,cosine,neutron,join)
        def bin_value(lo,hi):
            pn=lo+(hi-lo)*rule.momentum.nodes
            index=jnp.clip(jnp.floor(pn*nuclear_c12.NBINS).astype(int)-1,0,len(weights)-1)
            ww=jnp.where(pn>=1/nuclear_c12.NBINS,weights[index]*nuclear_c12.NBINS,0.)
            vals=jax.vmap(lambda pp:angular_integral(grid,p,e,ep,cosine,pp,neutron,rule,norms,join))(pn)
            return jnp.sum(vals*(ww*rule.momentum.weights)[:,None],axis=0)*(hi-lo)
        def step(total,ends):
            lo,hi=ends;mid=(lo+hi)/2
            i=jnp.clip(jnp.floor(mid*nuclear_c12.NBINS).astype(int)-1,0,len(weights)-1)
            value=jax.lax.cond((hi>lo)&(weights[i]>0)&(mid>=1/nuclear_c12.NBINS),lambda:bin_value(lo,hi),lambda:jnp.zeros(2))
            return total+value,None
        total,_=jax.lax.scan(jax.checkpoint(step),jnp.zeros(2),(edges[:-1],edges[1:]))
        zero=bound.state(grid,p,p.nuclear,p.nuclear_dis,e,ep,cosine,jnp.zeros(3),neutron,norms,join)
        return total+atom*zero
    q2=bound.lab_kinematics(p.common,e,ep,cosine)[4]
    return jax.lax.cond(q2>=p.common.q2_min,lambda:species(False)+species(True),lambda:jnp.zeros(2))


def valid(p,e,ep,cosine):
    nd=p.nuclear_dis;flat=jnp.concatenate([jnp.ravel(jnp.asarray(v)) for v in nd])
    lower=p.common.neutron_mass+2*p.common.charged_pion_mass
    mean=jnp.asarray(p.dis.kno_alpha)[:,None]+2*jnp.asarray(p.dis.kno_beta)[:,None]*jnp.log(jnp.array([lower,jnp.maximum(lower,p.common.wcut)]))
    mean_valid=(p.common.wcut<=lower)|jnp.all(mean>0)
    return (res_em.parameters_valid(p.res,p.common)&dis_em.parameters_valid(p.dis,p.common)&nuclear_c12.valid(p.nuclear,p.common)&
            jnp.all(jnp.isfinite(flat))&(nd.x_cap>0)&(nd.x_cap<=1)&(nd.power>0)&mean_valid&
            jnp.all(jnp.isfinite(jnp.asarray([e,ep,cosine])))&(e>=ep)&(ep>p.common.electron_mass)&(jnp.abs(cosine)<=1))


def join_valid(p,join_mode):
    if join_mode=='direct':return jnp.asarray(True)
    if join_mode!='scanner_cached':raise ValueError('Choose scanner_cached or direct DIS joining')
    # A zero first multiplicity weight changes the native knot-search topology.
    # This implementation deliberately rejects that branch, rather than freeze
    # the parameter-dependent search or return a misleading zero derivative.
    return (p.common.wcut>p.common.neutron_mass+p.common.charged_pion_mass+.001)&jnp.all(jnp.asarray(p.dis.mult2)>0)


def nonsmooth(p,e,ep,cosine,join_mode,*,include_pdf_floor=True):
    c=p.common;q2=bound.lab_kinematics(c,e,ep,cosine)[4]
    edge=(q2==c.q2_min)|(p.res.nwidths[0]==p.res.nwidths[1])|(p.res.nwidths[2]==p.res.nwidths[1])
    if include_pdf_floor:edge|=(q2<.8)&(p.dis.pdf_q2_min==.8)
    edge|=(q2==p.dis.pdf_q2_min)|(q2==p.dis.f1f2_q2_min)|(q2==.35)
    fills=jnp.arange(1,nuclear_c12.NBINS-1)/float(nuclear_c12.NBINS-1)
    peak=p.nuclear.density_a*_positive_sqrt(jnp.maximum(0.,1-1/p.nuclear.density_alpha))
    edge|=jnp.any(fills==nuclear_c12.fermi_momentum(p.nuclear,peak))
    edge|=jnp.any(fills==nuclear_c12.fermi_momentum(p.nuclear,3*p.nuclear.r0*12**(1/3)))
    if join_mode=='scanner_cached':
        knots=jnp.linspace(c.neutron_mass+c.charged_pion_mass+.001,c.wcut+.1,300)
        thresholds=c.neutron_mass+jnp.arange(1,18)*c.charged_pion_mass
        edge|=jnp.any(knots[:,None]==thresholds[None,:])|jnp.any(knots==c.wcut)
    return edge


class Checked(NamedTuple):
    prediction: Prediction
    value_error: jax.Array


def checked_density(grid,p,e,ep,cosine,rule,refined_rule,rtol=2e-4,atol=1e-7,join_mode='scanner_cached'):
    def calculate():
        a=integral(grid,p,e,ep,cosine,rule,join_mode);b=integral(grid,p,e,ep,cosine,refined_rule,join_mode)
        error=jnp.abs(a-b);good=jnp.all(jnp.isfinite(b))&jnp.all(error<=atol+rtol*jnp.abs(b))
        status=jnp.where(good,OK,NONCONVERGED)
        return Checked(Prediction(b,status),error)
    return jax.lax.cond(valid(p,e,ep,cosine)&join_valid(p,join_mode),calculate,lambda:Checked(Prediction(jnp.full(2,jnp.nan),jnp.asarray(INVALID)),jnp.full(2,jnp.nan)))


class CheckedJacobian(NamedTuple):
    prediction: Prediction
    jacobian: object
    value_error: jax.Array
    gradient_error: object


def checked_value_and_jacobian(grid,p,e,ep,cosine,rule,refined_rule,rtol=2e-4,atol=1e-6,
                               parameter_names=None,join_mode='scanner_cached'):
    """Both values and derivatives must refine; static parameter names optional.

    No selection differentiates the entire parameter tree, including nuclear
    coefficients and masses. At the nominal PDF floor that Jacobian is flagged
    nonsmooth. A selected fit can hold that dependency fixed explicitly.
    """
    fn=lambda pp,r:integral(grid,pp,e,ep,cosine,r,join_mode)
    if parameter_names is None:
        theta=p;unpack=lambda x:x
    else:
        from genie_diff_scanner.models.nuclear_parameters import get,replace
        if not parameter_names or len(set(parameter_names))!=len(parameter_names):raise ValueError('Select unique parameter names')
        theta=jnp.array([get(p,n) for n in parameter_names])
        def unpack(t):
            pp=p
            for n,x in zip(parameter_names,t):pp=replace(pp,n,x)
            return pp
    v=fn(p,rule);v2=fn(p,refined_rule)
    # Reverse mode scales with two output components, not the number of inputs.
    jac=lambda r:jax.jacrev(lambda t:fn(unpack(t),r))(theta)
    g=jac(rule);g2=jac(refined_rule)
    err=jnp.abs(v-v2);ge=jax.tree.map(lambda a,b:jnp.abs(a-b),g,g2)
    good=jnp.all(jnp.isfinite(v2))&jnp.all(err<=atol+rtol*jnp.abs(v2))
    for a,b in zip(jax.tree.leaves(ge),jax.tree.leaves(g2)):
        good&=jnp.all(jnp.isfinite(b))&jnp.all(a<=atol+rtol*jnp.abs(b))
    collision=nonsmooth(p,e,ep,cosine,join_mode,include_pdf_floor=parameter_names is None or 'PDF-Q2min' in parameter_names or 'dis.pdf_q2_min' in parameter_names)
    status=jnp.where(~(valid(p,e,ep,cosine)&join_valid(p,join_mode)),INVALID,
                     jnp.where(collision,NONSMOOTH,jnp.where(good,OK,NONCONVERGED)))
    return CheckedJacobian(Prediction(jnp.where(status==INVALID,jnp.nan,v2),status),
                           jax.tree.map(lambda x:jnp.where(status==OK,x,jnp.nan),g2),err,ge)
