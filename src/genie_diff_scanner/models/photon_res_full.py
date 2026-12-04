"""Source-defined PhotonRES chart integrals with explicit one-sided poles."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import high_energy_born as born, he_native_arithmetic as native
from .dis_integrals import _ordered_edges
from .photon_res import KEYS
from ..numerics.genie_spline import evaluate
from ..core.contracts import Prediction, Status


class Geometry(NamedTuple):
    lower: object
    upper: object
    pole: object
    s: object
    valid: object
    arithmetic: object
    nonempty: object
    x0: object
    lower_candidates: object
    upper_candidates: object


def _spline_coefficients(spline, panel):
    """Native cubic or asymmetric linear segment, in local unit coordinate."""
    panel = jnp.clip(panel, 0, spline.x.size-2)
    left, right = spline.y[panel], spline.y[panel+1]
    h = spline.x[panel+1]-spline.x[panel]
    a, b = spline.second[panel]*h*h/6, spline.second[panel+1]*h*h/6
    eps = .001*jnp.finfo(jnp.float64).eps
    left_zero, right_zero = jnp.abs(left)<eps, jnp.abs(right)<eps
    both_zero = left_zero & right_zero
    linear = left_zero | right_zero
    slope = jnp.where(both_zero, 0., jnp.where(left_zero,right,left))
    return (jnp.where(linear,0.,left), jnp.where(linear,slope,right-left-2*a-b),
            jnp.where(linear,0.,3*a), jnp.where(linear,0.,b-a), h)


def _polynomial(c, t):
    return c[0]+t*(c[1]+t*(c[2]+t*c[3]))


def _side_value(spline, x, right):
    side = 'right' if right else 'left'
    i = jnp.clip(jnp.searchsorted(spline.x,x,side=side)-1,0,spline.x.size-2)
    c = _spline_coefficients(spline,i)
    t = (x-spline.x[i])/c[-1]
    value = _polynomial(c,t)
    # At exact knots use the segment's own one-sided limit. Cubic
    # coefficients need not numerically sum to the exact stored endpoint.
    eps = .001*jnp.finfo(jnp.float64).eps
    yl, yr = spline.y[i], spline.y[i+1]
    lz, rz = jnp.abs(yl)<eps, jnp.abs(yr)<eps
    edge_hi = jnp.where(lz&rz,0.,jnp.where(rz,yl,yr))
    value = jnp.where(x==spline.x[i+1],edge_hi,value)
    inside = (x>=spline.x[0])&(x<=spline.x[-1])
    inside &= (x<spline.x[-1]) if right else (x>spline.x[0])
    return jnp.where(inside,value,0.)



def _side_slope(spline,x,right):
    side='right' if right else 'left'
    i=jnp.clip(jnp.searchsorted(spline.x,x,side=side)-1,0,spline.x.size-2)
    _,a,b,c,h=_spline_coefficients(spline,i)
    t=(x-spline.x[i])/h
    inside=(x>=spline.x[0])&(x<=spline.x[-1])
    inside &= (x<spline.x[-1]) if right else (x>spline.x[0])
    return jnp.where(inside,(a+t*(2*b+3*c*t))/h,0.)

def geometry(spline, parameters, energy, *, hit_mass, outgoing_mass, pion, bounds):
    p = parameters
    e, m, ml = map(jnp.asarray,(energy,hit_mass,outgoing_mass))
    box = jnp.asarray(bounds)
    if box.shape != (2,2):
        raise ValueError('Two ordered native-chart intervals required')
    valid = (jnp.all(jnp.isfinite(box)) & jnp.all(box[:,1]>=box[:,0])
             & jnp.all(box[:,0]>=jnp.asarray([-1.,0.])) & jnp.all(box[:,1]<=1.)
             & jnp.all(jnp.isfinite(jnp.asarray(tuple(p.values())+(e,m,ml))))
             & (e>0) & (m>0) & (ml>=0) & (p['Q2Grid-Min']>0))
    es = jnp.where(valid,e,1e5)
    x0 = jnp.where(valid,p['Q2Grid-Min'],1.)/2/es/m
    s = born.s_invariant(m,es)
    arithmetic = jnp.isfinite(s)&(s>0)&jnp.isfinite(x0)&(x0>0)
    # When the logarithmic chart is reversed or collapsed, its only
    # possible intersection with the source SF range is the x=1 endpoint.
    logx = jnp.log(jnp.where(arithmetic,x0,1.))
    chart = jnp.exp(logx*(1-box[1]))
    mass_edge = ml*ml/s
    w_edge = jnp.maximum(p['Xsec-Wmin'],0.)**2/s if pion else 0.
    lower = jnp.asarray([w_edge,chart[0],p['XGrid-Min'],mass_edge,spline.x[0]])
    upper = jnp.asarray([chart[1],spline.x[-1]])
    lo,hi = jnp.max(lower),jnp.min(upper)
    nonempty = valid&arithmetic&spline.valid&(x0<1)&(hi>lo)&(box[0,1]>box[0,0])
    return Geometry(lo,hi,m*m/s,s,valid,arithmetic,nonempty,x0,lower,upper)


def _amplitude(sr, n1, outgoing_mass, interference, constants, *, divide_excess=False):
    # On the active side this is the exact zero-incoming-mass invariant.
    # Below it, both native amplitude terms are clipped to zero.
    excess = jnp.maximum(sr-outgoing_mass*outgoing_mass,0.)
    t = excess*(n1-1)/2
    index = 2 if interference else 0
    if divide_excess:
        c=born.couplings(constants)
        ts=(1-n1)/2*(outgoing_mass**2-t)
        if interference:
            u=born.u_invariant(0.,outgoing_mass,sr,t)
            weak_a=c.gav*(c.gae+c.gbe)/(u-c.mz2)/c.cw2/c.sw2
            weak_b=c.gav*(c.gae-c.gbe)/(u-c.mz2)/c.cw2/c.sw2
            return born.rho2(c.alpha)*(ts*born.rho2(weak_a+1/(sr-c.mw2)/c.sw2)+sr*born.rho2(weak_b))
        return ts*born.rho2(c.alpha/c.sw2/(sr-c.mw2))
    return jnp.maximum(0.,born.matrix_elements(sr,t,0.,outgoing_mass,constants=constants)[...,index])


def prediction(spline, parameters, energy, *, hit_mass, outgoing_mass, outgoing_pdg,
               probe_pdg, constants, count, bounds=((-1.,1.),(0.,1.)),
               order=(8,8)):
    """Deterministic finite bin or full chart with checked singular geometry.

    Integrate in x, so the native log span cancels analytically. Panels with
    a nonzero one-sided pole residue diverge. A zero-residue polynomial is
    divided exactly by x−xp on a touching panel, without an exclusion band.
    """
    if set(parameters)!=set(KEYS):
        raise ValueError('All three PhotonRES owning controls required')
    if len(order)!=2 or any(type(n) is not int or n<2 for n in order):
        raise ValueError('Two static Gaussian orders >=2 required')
    pion = outgoing_pdg in (111,211,-211)
    interference = abs(outgoing_pdg)+1==abs(probe_pdg)
    g = geometry(spline,parameters,energy,hit_mass=hit_mass,outgoing_mass=outgoing_mass,
                 pion=pion,bounds=bounds)
    reaches_left = (g.lower<g.pole)&(g.upper>=g.pole)
    reaches_right = (g.lower<=g.pole)&(g.upper>g.pole)
    sf_l = _side_value(spline,g.pole,False)
    sf_r = _side_value(spline,g.pole,True)
    active_pole = g.nonempty&(count!=0)&(hit_mass*hit_mass>outgoing_mass*outgoing_mass)
    divergent = active_pole&((reaches_left&(sf_l!=0))|(reaches_right&(sf_r!=0)))
    box = jnp.asarray(bounds)
    valid = g.valid&jnp.all(jnp.isfinite(jnp.asarray(constants)))&jnp.all(jnp.asarray(constants)>0)

    def integrate():
        resonances = (constants.mass_w**2+constants.mass_w*constants.width_w*
                      jnp.asarray([-64.,-16.,-4.,-1.,0.,1.,4.,16.,64.]))/g.s
        edges = _ordered_edges(jnp.clip(jnp.concatenate((jnp.asarray([g.lower,g.upper,g.pole]),
                                                  spline.x,resonances)),g.lower,g.upper))
        a,b = edges[:-1],edges[1:]
        width = b-a
        live = width>0
        near = jnp.minimum(jnp.abs(a-g.pole),jnp.abs(b-g.pole))
        use_log = live&(near>0)
        gap = jnp.where(use_log,near,1.)
        log_width = jnp.log1p(jnp.where(use_log,width/gap,0.))
        xu,xw = np.polynomial.legendre.leggauss(order[1])
        u = jnp.asarray((xu+1)/2)
        step = gap[:,None]*jnp.expm1(log_width[:,None]*u)
        sign = jnp.where(a>=g.pole,1.,-1.)
        start = jnp.where(sign>0,a,b)
        log_x = start[:,None]+sign[:,None]*step
        linear_x = a[:,None]+width[:,None]*u
        x = jnp.where(use_log[:,None],log_x,linear_x)
        x = jnp.where(live[:,None],x,.5)

        panel = jnp.searchsorted(spline.x,(a+b)/2,side='right')-1
        panel = jnp.clip(panel,0,spline.x.size-2)
        c = _spline_coefficients(spline,panel)
        t = (x-spline.x[panel,None])/c[-1][:,None]
        cc = tuple(v[:,None] for v in c)
        sf = _polynomial(cc,t)
        tp = (g.pole-spline.x[panel])/c[-1]
        tp = tp[:,None]
        quotient = (cc[1]+cc[2]*(t+tp)+cc[3]*(t*t+t*tp+tp*tp))/cc[-1]
        # On a touching zero-residue panel the full polynomial has the
        # factor (x−xp). On other panels dx cancels the pole denominator.
        weighted_sf = jnp.where(use_log[:,None],sf*sign[:,None]*log_width[:,None],
                                quotient*width[:,None])
        weighted_sf = jnp.where(live[:,None],weighted_sf*jnp.asarray(xw/2)/(g.s*x),0.)
        az,aw = np.polynomial.legendre.leggauss(order[0])
        n1 = box[0,0]+(box[0,1]-box[0,0])*jnp.asarray((az+1)/2)
        w1 = (box[0,1]-box[0,0])*jnp.asarray(aw/2)
        matrix = _amplitude((x*g.s)[...,None],n1,outgoing_mass,interference,constants)
        if hit_mass==outgoing_mass:
            # A vanishing Born numerator can cancel the pole even when SF
            # is nonzero. Use the analytically divided matrix on touching panels.
            divided = _amplitude((x*g.s)[...,None],n1,outgoing_mass,interference,
                                 constants,divide_excess=True)
            touching = live[:,None]&~use_log[:,None]
            weighted_sf = jnp.where(touching,sf*width[:,None]*jnp.asarray(xw/2)/x,weighted_sf)
            matrix = jnp.where(touching[...,None],divided,matrix)
        return jnp.pi/4 * count * (64.41/10.63 if pion else 1.) * jnp.sum(
            weighted_sf*jnp.sum(matrix*w1,axis=-1))

    value = jax.lax.cond(valid&g.nonempty&~divergent&(count!=0),integrate,lambda: jnp.asarray(0.))
    status = jnp.where(~valid,Status.INVALID_INPUT,
             jnp.where(~spline.valid,Status.MISSING_ASSET,
             jnp.where(divergent,Status.DIVERGENT,
             jnp.where(~g.arithmetic|~jnp.isfinite(value),Status.NONCONVERGED,
             jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))))
    gradient = jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status)
    return Prediction(jnp.where(status<=Status.PHYSICAL_ZERO,value,jnp.nan)[None],
                      status[None],gradient[None],jnp.full((1,),jnp.nan))


def point(spline, parameters, energy, n1, n2, *, hit_mass, outgoing_mass,
          outgoing_pdg, probe_pdg, constants, count):
    """Literal native density, including signed finite values and isolated failures."""
    pion=outgoing_pdg in (111,211,-211)
    g=geometry(spline,parameters,energy,hit_mass=hit_mass,outgoing_mass=outgoing_mass,
               pion=pion,bounds=((n1,n1),(n2,n2)))
    logx=jnp.log(jnp.where(g.arithmetic,g.x0,1.))
    x=jnp.exp(native.fused(-logx,n2,logx))
    s=native.s_invariant(hit_mass,energy)
    sr=x*s
    t=native.t_invariant(0.,outgoing_mass,sr,n1)
    index=2 if abs(outgoing_pdg)+1==abs(probe_pdg) else 0
    matrix=jnp.maximum(0.,born.matrix_elements(sr,t,0.,outgoing_mass,constants=constants)[...,index])
    supported=x>=parameters['XGrid-Min']
    if pion:
        supported &= jnp.sqrt(sr)>=parameters['Xsec-Wmin']
    sf=evaluate(spline,x)
    value=jnp.pi/4/native.fused(-hit_mass,hit_mass,sr)*sf*(-logx)*matrix*count
    if pion:
        value *= 64.41/10.63
    value=jnp.where(supported,value,0.)
    status=jnp.where(~g.valid,Status.INVALID_INPUT,
             jnp.where(~spline.valid,Status.MISSING_ASSET,
             jnp.where(~g.arithmetic|~jnp.isfinite(value),Status.NONCONVERGED,
             jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK))))
    return Prediction(jnp.where(status<=Status.PHYSICAL_ZERO,value,jnp.nan)[None],
                      status[None],status[None],jnp.full((1,),jnp.nan))
