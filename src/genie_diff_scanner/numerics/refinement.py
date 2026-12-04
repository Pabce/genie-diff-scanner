"""Deterministic local rule selection using values AND parameter derivatives.

Differences of adjacent rules are numerical error estimates, not rigorous
bounds. Independent high-order/native qualification remains a caller duty.
The callback is evaluated at the current parameters; no estimate is reused
across a parameter change. Component cancellation cannot hide a failed check.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Budget:
    value_sigma: float = .005
    gradient_sigma: float = .005

    def __post_init__(self):
        if not all(np.isfinite(x) and x>0 for x in (self.value_sigma,self.gradient_sigma)):
            raise ValueError('Finite positive accuracy budgets required')

    def assess(self,lower,higher,sigma):
        value,jac=map(np.asarray,lower);reference,reference_jac=map(np.asarray,higher)
        if (value.shape!=reference.shape or jac.shape!=reference_jac.shape or
            jac.shape[:-1]!=value.shape or not np.isfinite(sigma) or sigma<=0):
            raise ValueError('Expected matching component values/Jacobians and positive point error')
        if not all(np.isfinite(x).all() for x in (value,jac,reference,reference_jac)):
            raise ValueError('Nonfinite prediction is not a quadrature error estimate')
        dv=abs(value-reference)/sigma;dg=abs(jac-reference_jac)/sigma
        return dict(max_value_sigma=float(dv.max()),max_gradient_sigma=float(dg.max()),
                    passed=bool(np.all(dv<=self.value_sigma) and np.all(dg<=self.gradient_sigma)))


class RefinementFailure(RuntimeError):
    def __init__(self,records):
        self.records=records
        super().__init__('No available quadrature pair meets the value/gradient budget')


def select_rule(evaluators,sigma,budget=Budget(),progress=None):
    """Evaluate increasingly accurate rules, return the first qualified upper.

    Evaluators are zero-argument callables bound to ONE parameter vector and
    point. Each returns component values and their scaled-coordinate Jacobian.
    Results are accepted per component and column, never after summing them.
    The higher rule is returned, along with all attempted comparison receipts.
    """
    if len(evaluators)<2:raise ValueError('At least two rules are required')
    lower=evaluators[0]();records=[]
    for level,evaluate in enumerate(evaluators[1:],1):
        higher=evaluate();record=dict(lower_level=level-1,upper_level=level,**budget.assess(lower,higher,sigma))
        records.append(record)
        if progress is not None:progress(record)
        if record['passed']:return higher,level,records
        lower=higher
    raise RefinementFailure(records)


def objective_difference(lower,higher,data,error):
    """Loss/gradient discrepancy for the no-prior mean squared residual loss.

    Used alongside component checks when an optimizer approaches stationarity:
    a small pointwise difference can still dominate a small loss gradient.
    """
    def objective(pair):
        value,jac=map(np.asarray,pair);r=(value.sum(axis=1)-data)/error
        return np.mean(r*r),2*np.mean(r[:,None]*jac.sum(axis=1)/error[:,None],axis=0)
    la,ga=objective(lower);lb,gb=objective(higher)
    return dict(loss_difference=float(abs(la-lb)),gradient_difference=abs(ga-gb),reference_gradient=gb)
