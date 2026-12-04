"""Local C12 quadrature selection with current-vector derivative checks.

This wrapper selects an integration rule, not a physics configuration. Like
SparseFold, it requires caller-validated parameters/GENIE compatibility. It
never reuses an error estimate at a changed vector. Independent reference and
native qualification remain necessary because adjacent-rule differences are
estimates, not rigorous bounds.
"""
from dataclasses import dataclass
import numpy as np
from genie_diff_scanner.numerics.refinement import Budget,select_rule
from genie_diff_scanner.observables import inelastic_c12 as f
from genie_diff_scanner.observables.shared_c12 import SharedParameters
from genie_diff_scanner.observables.sparse_c12 import SparseFold


@dataclass(frozen=True)
class LocalRule:
    momentum: int
    w: int
    phi: int
    join_stride: int = 1


RES_RULES=(LocalRule(2,6,4),LocalRule(2,10,4),LocalRule(2,14,4),
           LocalRule(2,20,4),LocalRule(3,28,6))
DIS_RULES=(LocalRule(2,2,4,16),LocalRule(2,3,6,8),LocalRule(3,4,6,4),
           LocalRule(3,4,6,1))


@dataclass(frozen=True)
class AdaptiveResult:
    value: object
    jacobian: object
    level: int
    comparisons: tuple
    selected_nodes: int
    evaluated_nodes: int
    z: object
    point: object


class AdaptiveFold:
    """Escalate one component's local rule using every selected derivative.

    Values inherit SparseFold units, nb/(GeV unit cosine); sigma MUST be in
    these same units. For the released per-sr data use 2*pi*error_random.
    Error budgets apply to each component and scaled parameter column.
    """
    def __init__(self,folds,budget=Budget()):
        self.folds=tuple(folds);self.budget=budget
        if len(self.folds)<2:raise ValueError('At least two local rules required')
        self.shared_factory=self.folds[0].shared_factory
        component=self.folds[0].component
        if component not in ('res','dis'):raise ValueError('Select RES or DIS separately')
        norm=self.folds[0].rule.normalization
        for fold in self.folds:
            if fold.component!=component:raise ValueError('Local rules must describe one component')
            if fold.shared_factory is not self.shared_factory:raise ValueError('Local rules must share one current-vector factory')
            other=fold.rule.normalization
            if not (np.array_equal(norm.nodes,other.nodes) and np.array_equal(norm.weights,other.weights)):
                raise ValueError('Shared normalization rules must agree')

    @classmethod
    def build(cls,model,bound,component,*,rules=None,normalization=256,chunk=16384,
              budget=Budget(),shared_factory=None,derivative_mode='fused',angular_mode='factored'):
        if component not in ('res','dis'):raise ValueError('Select RES or DIS separately')
        rules=tuple(rules if rules is not None else RES_RULES if component=='res' else DIS_RULES)
        factory=shared_factory or SharedParameters(bound,f.rules(normalization=normalization).normalization)
        folds=[SparseFold(model,bound,f.rules(r.momentum,r.w,r.phi,normalization),chunk=chunk,
                          component=component,shared_factory=factory,join_stride=r.join_stride,
                          derivative_mode=derivative_mode,angular_mode=angular_mode) for r in rules]
        return cls(folds,budget)

    def evaluate(self,z,point,sigma,*,shared=None,progress=None):
        if not np.isfinite(sigma) or sigma<=0:raise ValueError('Finite positive same-unit point error required')
        if shared is not None and not np.array_equal(shared.z,z):
            raise ValueError('Shared quantities must match current parameters')
        # The rule gate always checks derivatives, including during value-only
        # optimizer queries. Upgrade a current value-only shared snapshot.
        snapshot=self.shared_factory.prepare(z,True) if shared is None or getattr(shared,'jacobian',None) is None else shared
        counts={}
        def evaluate(level):
            value,jacobian,nodes=self.folds[level].evaluate(z,point,True,shared=snapshot)
            counts[level]=sum(nodes)
            return value,jacobian
        result,level,records=select_rule([lambda level=i:evaluate(level) for i in range(len(self.folds))],sigma,self.budget,progress)
        return AdaptiveResult(*result,level,tuple(records),counts[level],sum(counts.values()),
                              np.asarray(z).copy(),np.asarray(point).copy())


class AdaptiveComponent:
    """Point-error adapter with the same call convention as SparseFold.

    A value-only call still pays for the derivative accuracy gate. ``sigma``
    is a point-specific experimental error in raw SparseFold units.
    """
    def __init__(self,adaptive,sigma):
        if not np.isfinite(sigma) or sigma<=0:raise ValueError('Finite positive same-unit point error required')
        self.adaptive,self.sigma=adaptive,sigma
        self.component=adaptive.folds[0].component
        self.last_receipt=None

    def evaluate(self,z,point,gradient=True,shared=None):
        self.last_receipt=None
        result=self.adaptive.evaluate(z,point,self.sigma,shared=shared)
        self.last_receipt=dict(backend='direct_adaptive',level=result.level,
                               comparisons=result.comparisons,
                               selected_nodes=result.selected_nodes,
                               evaluated_nodes=result.evaluated_nodes)
        jac=result.jacobian if gradient else np.zeros_like(result.jacobian)
        return result.value,jac,[result.evaluated_nodes]
