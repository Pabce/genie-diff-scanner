"""Nonnegative physical component-scale profiling with exact branch derivatives.

For whitened prediction ``basis @ scales + offset``, enumerate the small active
set (three component scales in the C12 fit). The original nonlinear parameters
remain outer coordinates; the profiled scales remain fitted physical parameters.
Degenerate or changing-active-set solutions expose no invented Jacobian.
"""
from dataclasses import dataclass
from itertools import combinations
import numpy as np


@dataclass(frozen=True)
class Solution:
    scales: np.ndarray
    residual: np.ndarray
    active: np.ndarray
    rank: int
    objective: float
    gradient: np.ndarray
    differentiable: bool
    status: str
    profile_jacobian: np.ndarray | None
    scale_jacobian: np.ndarray | None


def solve(basis,target,offset=None, *, basis_jacobian=None,offset_jacobian=None,
          rcond=None,branch_tolerance=1e-10):
    """Solve a small NNLS problem and differentiate its strict, full-rank branch.

    Arrays are already whitened: basis (N,K), target/offset (N,), basis_jacobian
    (N,K,P) and offset_jacobian (N,P). K<=10 bounds active-set enumeration. The
    objective is mean squared residual, matching the fit's chi2-per-point scale.
    Nonnegative physical scales are the only bounds handled here; additional
    bounds or priors must be represented explicitly by the caller or rejected.

    Active means pinned to zero. Strict complementarity and positive free
    scales certify a local active branch; a full-column-rank free basis is also
    required for coefficient derivatives. At a rank/active transition values
    are returned with status and both Jacobians set to None, so the caller can
    use its general constrained optimizer rather than a fabricated gradient.
    """
    a=np.asarray(basis,dtype=float);y=np.asarray(target,dtype=float)
    o=np.zeros_like(y) if offset is None else np.asarray(offset,dtype=float)
    if (a.ndim!=2 or not all(a.shape) or a.shape[1]>10 or y.shape!=(len(a),) or o.shape!=y.shape or
        not all(np.isfinite(x).all() for x in (a,y,o)) or
        not np.isfinite(branch_tolerance) or branch_tolerance<0 or
        rcond is not None and (not np.isfinite(rcond) or rcond<0)):
        raise ValueError('Finite compatible NNLS inputs and nonnegative tolerances required')
    n,k=a.shape;cutoff=np.finfo(float).eps*max(a.shape) if rcond is None else rcond
    rhs=y-o;eps=np.finfo(float).eps
    coef_tol=64*eps*max(1.,np.linalg.norm(rhs))/max(np.linalg.norm(a),np.finfo(float).tiny)
    best=None
    for count in range(k+1):
        for subset in combinations(range(k),count):
            indices=np.asarray(subset,dtype=int);coeff=np.zeros(k)
            if count:
                coeff[indices]=np.linalg.lstsq(a[:,indices],rhs,rcond=cutoff)[0]
                if np.any(coeff[indices]<-coef_tol):continue
                coeff=np.maximum(coeff,0.)
            residual=a@coeff-rhs;loss=float(np.dot(residual,residual))
            if best is None:best=(loss,coeff,residual);continue
            tie=64*eps*max(1.,loss,best[0],float(np.dot(rhs,rhs)))
            if loss<best[0]-tie or abs(loss-best[0])<=tie and np.linalg.norm(coeff)<np.linalg.norm(best[1]):
                best=(loss,coeff,residual)
    loss,coeff,residual=best
    # Tiny coefficients are not silently set to zero; they mark a branch whose
    # derivatives are uncertain at the requested numerical precision.
    active=coeff==0.;free=np.flatnonzero(~active);af=a[:,free]
    u,s,vt=np.linalg.svd(af,full_matrices=False)
    rank=int(np.count_nonzero(s>cutoff*(s[0] if len(s) else 0.)))
    gradient=a.T@residual
    stationarity_scale=max(1.,np.linalg.norm(a)*np.linalg.norm(residual))
    tol=branch_tolerance*stationarity_scale
    if np.any(gradient[active]<-max(tol,256*eps*stationarity_scale)):
        raise ArithmeticError('NNLS active-set solution failed its KKT condition')
    strict_free=not len(free) or bool(np.all(coeff[free]>branch_tolerance*max(1.,np.linalg.norm(coeff))))
    strict_active=not np.any(active) or bool(np.all(gradient[active]>tol))
    status=('rank_deficient' if rank<len(free) else 'active_transition' if not(strict_free and strict_active)
            else 'active_bound' if np.any(active) else 'interior')
    differentiable=status in ('active_bound','interior')
    pj=sj=None
    if basis_jacobian is not None or offset_jacobian is not None:
        aj=None if basis_jacobian is None else np.asarray(basis_jacobian,dtype=float)
        oj=None if offset_jacobian is None else np.asarray(offset_jacobian,dtype=float)
        if (aj is not None and (aj.ndim!=3 or aj.shape[:2]!=a.shape or not np.isfinite(aj).all()) or
            oj is not None and (oj.ndim!=2 or oj.shape[0]!=n or not np.isfinite(oj).all())):
            raise ValueError('Invalid variable-projection derivative dimensions or values')
        p=aj.shape[2] if aj is not None else oj.shape[1]
        if (oj is not None and oj.shape[1]!=p) or p==0:raise ValueError('Derivative coordinates must agree')
        aj=np.zeros((n,k,p)) if aj is None else aj
        oj=np.zeros((n,p)) if oj is None else oj
        if differentiable:
            direct=np.einsum('nkp,k->np',aj,coeff)+oj
            sj=np.zeros((k,p))
            if len(free):
                # Differentiate A_F^T r=0. The residual-dependent second term
                # is essential; just projecting direct onto I-AA+ is not exact.
                moving_transpose=np.einsum('nkp,n->kp',aj[:,free,:],residual)
                sj[free]=-vt.T@((u.T@direct)/s[:,None]+(vt@moving_transpose)/(s*s)[:,None])
            pj=direct+a@sj
    return Solution(coeff,residual,active,rank,loss/n,gradient,differentiable,status,pj,sj)
