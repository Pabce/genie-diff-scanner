"""Boundary-resolved elementary RES/DIS W integrals at fixed E and Q2.

This is a physical-kernel extension of the earlier analytic boundary prototype,
not the C12 nuclear fold or an experimental electron energy/angle bin.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.models import res_em, dis_em
from genie_diff_scanner.assets.grv98 import diagonal_crossings
from genie_diff_scanner.models.inelastic_common import Common, mass
from genie_diff_scanner.models.tensor_em import Prediction, OK, INVALID, NONSMOOTH, NONCONVERGED


class Parameters(NamedTuple):
    common: Common = Common()
    res: res_em.Parameters = res_em.Parameters()
    dis: dis_em.Parameters = dis_em.Parameters()


def boundaries(grid,p,energy,q2,neutron,lower,upper):
    c=p.common;m=mass(c,neutron);s=m*m+2*m*energy+c.electron_mass**2
    kk=s*(q2+c.electron_mass**2)/(m*energy)
    wmax2=s+c.electron_mass**2-(kk*kk+4*s*c.electron_mass**2)/(2*kk)
    wmax=jnp.sqrt(jnp.maximum(wmax2,1e-30))
    wmax=jnp.minimum(wmax,jnp.sqrt(s)-c.electron_mass-1e-6)
    # Exact inversion xi(W,Q2)=PDF x knot; differentiate knot motion too.
    knots=jnp.concatenate([grid.x,diagonal_crossings(grid,jnp.maximum(q2,p.dis.pdf_q2_min))])
    yy=2*(q2+p.dis.b)/knots-2*p.dis.a
    dd=(yy*yy-4*c.proton_mass*c.proton_mass*q2)/(2*jnp.where(yy>0,yy,1.))
    roots2=dd+m*m-q2
    roots=jnp.sqrt(jnp.where((yy>0)&(roots2>0),roots2,1.))
    roots=jnp.where((yy>0)&(roots2>0),roots,lower)
    ir=jnp.asarray(res_em.INDEX)
    caps=jnp.asarray(p.res.masses)+jnp.minimum(jnp.asarray(p.res.nwidths)[ir],p.res.nwidths[1])*jnp.asarray(p.res.widths)
    mn=(c.proton_mass+c.neutron_mass)/2
    hard=jnp.asarray([lower,upper,c.wcut,c.neutron_mass+2e-6,
                      c.neutron_mass+c.charged_pion_mass+.001,wmax,mn+c.neutral_pion_mass])
    thresholds=c.neutron_mass+jnp.arange(1,18)*c.charged_pion_mass
    return jnp.sort(jnp.clip(jnp.concatenate([hard,caps,thresholds,roots]),lower,upper))


def integral(grid,p,energy,q2,neutron,lower,upper,rule,norm_rule):
    """Two components [sum RES, DIS], units nb/GeV^2, no division by bin width.

    Call checked_integral before accepting derivatives. Fixed quadrature rules
    are numerical controls; all interval endpoints and BW norms stay in AD.
    """
    c=p.common
    edges=boundaries(grid,p,energy,q2,neutron,lower,upper)
    widths=jnp.diff(edges)
    # Keep collapsed intervals at their actual endpoint. Their value is zero,
    # but moving coincident partition points can have opposite width derivatives;
    # those cancel only when both use the density at that same endpoint.
    nodes=edges[:-1,None]+widths[:,None]*rule.nodes
    norms=res_em.normalizations(p.res,c,norm_rule)
    def at(w):
        from genie_diff_scanner.models.inelastic_common import supported
        def inside():
            return jnp.stack([jnp.sum(res_em.raw_channels(p.res,c,energy,w,q2,neutron,norms)),dis_em.raw(grid,p.dis,c,energy,w,q2,neutron)])
        return jax.lax.cond(supported(c,energy,w,q2,neutron),inside,lambda:jnp.zeros(2))
    values=jax.vmap(jax.vmap(at))(nodes)
    return jnp.sum(values*widths[:,None,None]*rule.weights[None,:,None],axis=(0,1))


class Checked(NamedTuple):
    value: jax.Array
    jacobian: object
    status: jax.Array
    value_error: jax.Array
    gradient_error: object


def checked_integral(grid,p,energy,q2,neutron,lower,upper,rule,refined_rule,norm_rule,refined_norm_rule,rtol=2e-5,atol=1e-8,parameter_names=None):
    """Accept both value and every parameter derivative only after refinement.

    Exact boundary collisions and Q2 interpolation/cut kinks are rejected for
    gradients. This is an error estimate, not a mathematical error bound.
    With parameter_names (a static tuple of native names), differentiate only
    that fit subset and return a [component,parameter] matrix. The nominal PDF
    floor kink does not invalidate other parameters when PDF-Q2min is fixed.
    Use jax.jit(..., static_argnames=('parameter_names',)) for this option.
    """
    fn=lambda pp,r,nr:integral(grid,pp,energy,q2,neutron,lower,upper,r,nr)
    v=fn(p,rule,norm_rule);v2=fn(p,refined_rule,refined_norm_rule)
    if parameter_names is None:
        differentiate=fn;variables=p
    else:
        from genie_diff_scanner.models.inelastic_parameters import get,replace
        if not parameter_names or len(set(parameter_names))!=len(parameter_names):
            raise ValueError('Select a nonempty, unique tuple of parameter names')
        variables=jnp.asarray([get(p,name) for name in parameter_names])
        def differentiate(theta,r,nr):
            pp=p
            for name,x in zip(parameter_names,theta):pp=replace(pp,name,x)
            return fn(pp,r,nr)
    g=jax.jacfwd(differentiate)(variables,rule,norm_rule)
    g2=jax.jacfwd(differentiate)(variables,refined_rule,refined_norm_rule)
    err=jnp.abs(v-v2);ge=jax.tree.map(lambda a,b:jnp.abs(a-b),g,g2)
    good=(jnp.all(jnp.isfinite(v2))&jnp.all(err<=atol+rtol*jnp.abs(v2)))
    for e,b in zip(jax.tree.leaves(ge),jax.tree.leaves(g2)):
        good &= jnp.all(jnp.isfinite(b))&jnp.all(e<=atol+rtol*jnp.abs(b))
    c=p.common
    valid=(((neutron==False)|(neutron==True))&res_em.parameters_valid(p.res,c)&dis_em.parameters_valid(p.dis,c)&(upper>lower)&
           (lower>0)&(energy>c.electron_mass)&(q2>0)&jnp.all(jnp.isfinite(jnp.asarray((lower,upper,energy,q2)))))
    # Piecewise differentiability: endpoint joins, cap switches and Q2 knots.
    collision=(c.wcut==lower)|(c.wcut==upper)|(q2==c.q2_min)|(q2==p.dis.pdf_q2_min)|(q2==p.dis.f1f2_q2_min)|(q2==.35)|jnp.any(q2==grid.q2)
    thresholds=c.neutron_mass+jnp.arange(1,18)*c.charged_pion_mass
    caps=jnp.asarray(p.res.masses)+jnp.minimum(jnp.asarray(p.res.nwidths)[jnp.asarray(res_em.INDEX)],p.res.nwidths[1])*jnp.asarray(p.res.widths)
    collision|=jnp.any(thresholds==lower)|jnp.any(thresholds==upper)|jnp.any(thresholds==c.wcut)|jnp.any((caps<c.wcut)&(caps==lower))|jnp.any((caps<c.wcut)&(caps==upper))|jnp.any(caps==c.wcut)
    if parameter_names is None or "PDF-Q2min" in parameter_names:
        collision|=(q2<.8)&(p.dis.pdf_q2_min==.8)
    collision|=(p.res.nwidths[0]==p.res.nwidths[1])|(p.res.nwidths[2]==p.res.nwidths[1])
    status=jnp.where(~valid,INVALID,jnp.where(collision,NONSMOOTH,jnp.where(good,OK,NONCONVERGED)))
    return Checked(jnp.where(valid,v2,jnp.nan),jax.tree.map(lambda a:jnp.where(status==OK,a,jnp.nan),g2),status,err,ge)
