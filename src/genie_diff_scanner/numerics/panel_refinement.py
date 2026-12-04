"""Experimental current-vector panel selection using every derivative column.

The caller supplies lower/higher estimates for the SAME physical panels and
must refine every unresolved integration axis. Differences estimate numerical
error; they are not rigorous bounds. Computing both Jacobians is intentionally
included in pilot timings before claiming any net integration speedup.
"""
from dataclasses import dataclass
import numpy as np
from genie_diff_scanner.numerics.refinement import Budget


@dataclass(frozen=True)
class Selection:
    refine: object
    value: float
    jacobian: object
    remaining_value_sigma: float
    remaining_gradient_sigma: float


def select(lower,higher,sigma,budget=Budget()):
    """Replace difficult panels, guarding the L1 sum of unrefined differences.

    One component at a time; values have shape(panel), Jacobians(panel,column).
    The returned mixed sum still needs an independent higher-order check.
    """
    low,jlow=map(np.asarray,lower);high,jhigh=map(np.asarray,higher)
    if (low.ndim!=1 or jlow.ndim!=2 or low.shape!=high.shape or jlow.shape!=jhigh.shape or
        jlow.shape[0]!=len(low) or jlow.shape[1]<1 or not np.isfinite(sigma) or sigma<=0):
        raise ValueError('Expected matching scalar-panel values and Jacobians, positive error')
    if not all(np.isfinite(x).all() for x in (low,high,jlow,jhigh)):
        raise ValueError('Nonfinite panel estimates cannot be qualified')
    dv=abs(high-low)/sigma;dg=abs(jhigh-jlow)/sigma
    score=np.maximum(dv/budget.value_sigma,np.max(dg/budget.gradient_sigma,axis=1))
    selected=np.zeros(len(low),dtype=bool);rv=float(dv.sum());rg=dg.sum(axis=0)
    for i in np.argsort(-score,kind='stable'):
        if rv<=budget.value_sigma and np.all(rg<=budget.gradient_sigma):break
        selected[i]=True
        # Re-sum rather than subtract to avoid accepting a negative roundoff
        # residual after replacing the last nonzero panel.
        rv=float(dv[~selected].sum());rg=dg[~selected].sum(axis=0)
    return Selection(selected,float(np.where(selected,high,low).sum()),
                     np.where(selected[:,None],jhigh,jlow).sum(axis=0),
                     rv,float(np.max(rg)))
