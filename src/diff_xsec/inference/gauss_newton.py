"""Damped least-squares directions in scaled fit coordinates.

The fit driver still projects onto its native compatibility domain and uses
its existing objective acceptance gate. Rank-deficient directions use the
minimum-norm solution; no parameter is removed or fixed.
"""
from dataclasses import dataclass
import numpy as np


def _inputs(residual,jacobian,radius):
    r=np.asarray(residual,dtype=float);j=np.asarray(jacobian,dtype=float)
    if (r.ndim!=1 or not len(r) or j.ndim!=2 or j.shape[0]!=len(r) or not j.shape[1] or
        not np.isfinite(r).all() or not np.isfinite(j).all() or not np.isfinite(radius) or radius<=0):
        raise ValueError('Finite residual/Jacobian and positive trust radius required')
    return r,j


def sensitivity_metric(jacobian, *, floor=1., reference=1., maximum=None):
    """Conservative diagonal metric from RMS whitened column sensitivities.

    ``norm(metric * step)`` defines the radius. The default floor of one never
    enlarges a weak column's step compared with the existing scaled coordinates;
    in particular, an almost flat R0 column is not divided by its tiny norm.
    This metric changes only the trust geometry, not the objective or parameters.
    """
    j=np.asarray(jacobian,dtype=float)
    if (j.ndim!=2 or not all(j.shape) or not np.isfinite(j).all() or
        not np.isfinite(floor) or floor<1 or not np.isfinite(reference) or reference<=0 or
        maximum is not None and (not np.isfinite(maximum) or maximum<floor)):
        raise ValueError('Finite Jacobian and conservative positive metric limits required')
    metric=np.maximum(floor,np.linalg.norm(j,axis=0)/(np.sqrt(len(j))*reference))
    return metric if maximum is None else np.minimum(metric,maximum)


def predicted_reduction(residual,jacobian,step):
    """Reduction of mean squared residual for the actual (possibly projected) step."""
    r,j=_inputs(residual,jacobian,1.)
    step=np.asarray(step,dtype=float)
    if step.shape!=(j.shape[1],) or not np.isfinite(step).all():
        raise ValueError('Finite step matching Jacobian columns required')
    change=j@step
    return float(-(2*np.dot(r,change)+np.dot(change,change))/len(r))


@dataclass(frozen=True)
class Step:
    step: np.ndarray
    damping: float
    rank: int
    metric_norm: float
    predicted_reduction: float
    boundary: bool


def solve(residual,jacobian,radius=2., *, metric=None,damping=0.,rcond=None):
    """SVD trust-region least squares, including an optional damping lower bound.

    The returned step minimizes ||r+Jd||² + damping*||metric*d||² within the
    supplied radius. If the radius binds, damping is increased to satisfy it.
    Rank-deficient directions use the minimum metric-norm solution. Predicted
    objective reduction excludes damping and must be recomputed after projection.
    """
    r,j=_inputs(residual,jacobian,radius)
    metric=np.ones(j.shape[1]) if metric is None else np.asarray(metric,dtype=float)
    if (metric.shape!=(j.shape[1],) or not np.isfinite(metric).all() or np.any(metric<=0) or
        not np.isfinite(damping) or damping<0 or
        rcond is not None and (not np.isfinite(rcond) or rcond<0)):
        raise ValueError('Finite positive metric and nonnegative damping/rcond required')
    scaled=j/metric
    u,s,vt=np.linalg.svd(scaled,full_matrices=False)
    cutoff=(np.finfo(float).eps*max(j.shape) if rcond is None else rcond)*(s[0] if len(s) else 0.)
    keep=s>cutoff
    ur=u.T@r
    def candidate(lam):
        factor=np.divide(s,s*s+lam,out=np.zeros_like(s),where=keep)
        return -vt.T@(factor*ur)
    transformed=candidate(damping);used=float(damping)
    if np.linalg.norm(transformed)>radius:
        lo=used;hi=max(used,s[0]**2,1e-30)
        while np.linalg.norm(candidate(hi))>radius:hi*=4
        for _ in range(60):
            mid=(lo+hi)/2
            if np.linalg.norm(candidate(mid))>radius:lo=mid
            else:hi=mid
        used=hi;transformed=candidate(hi)
    step=transformed/metric;norm=float(np.linalg.norm(transformed))
    return Step(step,used,int(np.count_nonzero(keep)),norm,
                predicted_reduction(r,j,step),bool(norm>=.99*radius))


def direction(residual,jacobian,radius=2.):
    """Backward-compatible unscaled-metric direction used by earlier runners."""
    return solve(residual,jacobian,radius).step


def solve_in_box(residual,jacobian,lower,upper,radius=2., *,damping=0.):
    """Trust-region least-squares step ``d`` with ``lower <= d <= upper`` (bounds on the step, lower <= 0 <= upper).

    The unbounded step is found first. Every coordinate it would carry past a bound is put on that bound, and the
    others are solved again against the residual those moves leave, within what is left of the radius, until no
    coordinate is past. Clipping the unbounded step instead keeps the other coordinates' share of a correlated
    move whose partner was cut short, which can raise the objective; then only a much shorter step is accepted.
    A coordinate with ``lower == upper == 0`` does not move. Identity metric.
    """
    r,j=_inputs(residual,jacobian,radius)
    lower=np.asarray(lower,dtype=float);upper=np.asarray(upper,dtype=float)
    if (lower.shape!=(j.shape[1],) or upper.shape!=lower.shape or np.isnan(lower).any() or np.isnan(upper).any() or
        np.any(lower>0) or np.any(upper<0) or not np.isfinite(damping) or damping<0):
        raise ValueError('Step bounds must bracket zero for every coordinate')
    step=np.zeros(j.shape[1]);fixed=(lower==0)&(upper==0);used=float(damping);rank=0
    for _ in range(j.shape[1]+1):
        free=~fixed;left=radius*radius-float(step[fixed]@step[fixed])
        if not free.any() or left<=0:break
        inner=solve(r+j[:,fixed]@step[fixed],j[:,free],radius=np.sqrt(left),damping=damping)
        trial=step.copy();trial[free]=inner.step;used=inner.damping;rank=inner.rank
        low=free&(trial<lower);high=free&(trial>upper)
        if not (low|high).any():
            step=trial;break
        step[low]=lower[low];step[high]=upper[high];fixed|=low|high
    norm=float(np.linalg.norm(step))
    return Step(step,used,rank+int(np.count_nonzero(fixed&(step!=0))),norm,predicted_reduction(r,j,step),bool(norm>=.99*radius))
