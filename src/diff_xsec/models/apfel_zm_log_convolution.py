"""Unqualified continuous geometric-grid NLO convolution in log coordinates.

The geometric relation x_alpha=x0*exp(alpha*step) is applied algebraically,
before floating-point knot construction. This is a separate continuous
pre-storage profile, not literal APFEL knot-roundoff/DGAUSS/float32 storage.
u=-log(y)/step makes interpolation-cell boundaries exact integers and retains
all step dependence in coefficients, measure and local terms. No grid inputs
are accepted or silently projected onto a geometric grid.
"""
import jax
import jax.numpy as jnp
import numpy as np
from .apfel_zm_coefficients import Constants


def _coefficients_log(t,constants):
    # Evaluating 1-exp(-t) loses relative precision at the plus endpoint.
    # expm1 and log(y)=-t retain the same continuous coefficients there.
    z=jnp.exp(-t)
    one_minus_z=-jnp.expm1(-t)
    l1=jnp.log(one_minus_z)
    cf,tr,zeta2=constants
    common=-(1+z)*l1+(1+z*z)*t/one_minus_z
    c2a=2*cf*(common+3+2*z)
    singular=2*cf*(2*l1-1.5)/one_minus_z
    local=2*cf*(l1*l1-1.5*l1-(2*zeta2+4.5))
    c2g=4*tr*((one_minus_z**2+z*z)*(l1+t)-8*z*z+8*z-1)
    cla,clg=4*cf*z,16*tr*z*one_minus_z
    c3a=2*cf*(common+2+z)
    return jnp.stack((c2a,singular,local,c2g,cla,clg,c3a,singular,local),axis=-1)


def first_row(step, intervals: int, degree: int, *, order=64, constants=Constants()):
    """Continuous first-row five-coefficient array; raw/unqualified profile."""
    if degree not in (3,5) or type(intervals) is not int or not 1<=intervals<=200:
        raise ValueError('Static HEDIS degree3/5 and1..200 intervals required')
    if type(order) is not int or not 2<=order<=128:
        raise ValueError('Static order2..128 required')
    step=jnp.asarray(step)
    z,w=np.polynomial.legendre.leggauss(order)
    z,w=jnp.asarray((z+1)/2),jnp.asarray(w/2)

    def entry(alpha):
        cells=jnp.maximum(alpha-degree,0)+jnp.arange(degree+1)
        active=cells[:,None]<=alpha
        u=cells[:,None]+z[None,:]**3
        y=jnp.exp(-step*u)
        safe_t=jnp.where(active,step*u,1.)
        j=alpha-cells[:,None]
        regular=jnp.ones_like(u)
        minus_one=jnp.zeros_like(u)
        for delta in range(degree+1):
            included=j!=delta
            denom=jnp.where(included,j-delta,1)
            # Difference form keeps the u=0 roots exact for alpha>0.
            factor=(u-cells[:,None]-delta)/denom
            regular*=jnp.where(included,factor,1.)
            term=jnp.where(included,(u-alpha)/denom,0.)
            minus_one=minus_one+term+minus_one*term
        local_weight=jnp.asarray(alpha==0,dtype=step.dtype)
        singular=jnp.where(alpha==0,minus_one,regular)
        regular=jnp.where(alpha==0,1+minus_one,regular)
        c=_coefficients_log(safe_t,constants)
        values=jnp.stack((c[...,0]*regular+c[...,1]*singular,c[...,3]*regular,
                          c[...,4]*regular,c[...,5]*regular,
                          c[...,6]*regular+c[...,7]*singular),axis=-1)
        jacobian=3*z[None,:]**2*w[None,:]*step*y
        total=jnp.sum(jnp.where(active[...,None],values*jacobian[...,None],0.),axis=(0,1))
        local=_coefficients_log(step*(alpha+1),constants)
        return total+local_weight*jnp.array((local[2],0.,0.,0.,local[8]))

    rows=jax.vmap(entry)(jnp.arange(intervals))
    valid=jnp.isfinite(step)&(step>0)&(jnp.exp(-step*intervals)>0)
    return jnp.where(valid,rows,jnp.nan)
