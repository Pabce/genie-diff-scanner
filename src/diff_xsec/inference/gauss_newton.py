"""Damped least-squares directions in scaled fit coordinates.

The fit driver still projects onto its native compatibility domain and uses
its existing objective acceptance gate. Rank-deficient directions use the
minimum-norm solution; no parameter is removed or fixed.
"""
import numpy as np


def direction(residual,jacobian,radius=2.):
    r=np.asarray(residual,dtype=float);j=np.asarray(jacobian,dtype=float)
    if (r.ndim!=1 or j.ndim!=2 or j.shape[0]!=len(r) or not j.shape[1] or
        not np.isfinite(r).all() or not np.isfinite(j).all() or not np.isfinite(radius) or radius<=0):
        raise ValueError('Finite residual/Jacobian and positive trust radius required')
    u,s,vt=np.linalg.svd(j,full_matrices=False)
    if not len(s) or s[0]==0:return np.zeros(j.shape[1])
    keep=s>np.finfo(float).eps*max(j.shape)*s[0]
    ur=u.T@r
    def solve(damping):
        factor=np.divide(s,s*s+damping,out=np.zeros_like(s),where=keep)
        return -vt.T@(factor*ur)
    step=solve(0.)
    if np.linalg.norm(step)<=radius:return step
    lo=0.;hi=max(s[0]**2,1e-30)
    while np.linalg.norm(solve(hi))>radius:hi*=4
    for _ in range(60):
        mid=(lo+hi)/2
        if np.linalg.norm(solve(mid))>radius:lo=mid
        else:hi=mid
    return solve(hi)
