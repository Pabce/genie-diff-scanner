"""ROOT 6.40 TMath J0/J1 numerical profile used by the AR current.

Independent Horner evaluation of its published rational/asymptotic coefficients:
https://github.com/root-project/root/blob/v6-40-00/math/mathcore/src/TMath.cxx
The branch at |x|=8 is retained; it is not an exact Bessel-function identity.
"""
import jax.numpy as jnp


def _poly(x,coefficients):
    result=jnp.zeros_like(x)+coefficients[-1]
    for a in coefficients[-2::-1]:result=a+x*result
    return result


def j0_j1(x):
    x=jnp.asarray(x);a=jnp.abs(x);safe=jnp.where(a>=8,a,8.);z=8/safe;y=z*z
    def high(shift,p,q):
        return jnp.sqrt(.636619772/safe)*(jnp.cos(safe-shift)*_poly(y,p)-z*jnp.sin(safe-shift)*_poly(y,q))
    j0=high(.785398164,(1.,-.001098628627,.00002734510407,-.000002073370639,.0000002093887211),(-.01562499995,.0001430488765,-.000006911147651,.0000007621095161,-.0000000934935152))
    j1=high(2.356194491,(1.,.00183105,-.00003516396496,.000002457520174,-.000000240337019),(.04687499995,-.0002002690873,.000008449199096,-.00000088228987,.000000105787412))
    u=jnp.where(a<8,x,0.);s=u*u
    low0=_poly(s,(57568490574.,-13362590354.,651619640.7,-11214424.18,77392.33017,-184.9052456))/_poly(s,(57568490411.,1029532985.,9494680.718,59272.64853,267.8532712,1.))
    low1=u*_poly(s,(72362614232.,-7895059235.,242396853.1,-2972611.439,15704.48260,-30.16036606))/_poly(s,(144725228442.,2300535178.,18583304.74,99447.43394,376.9991397,1.))
    return jnp.where(a<8,low0,j0),jnp.where(a<8,low1,jnp.where(x<0,-j1,j1))
