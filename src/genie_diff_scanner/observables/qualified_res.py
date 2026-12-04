"""Current-vector qualification of prepared RES, with direct-fold fallback."""
import numpy as np
from genie_diff_scanner.numerics.refinement import Budget,RefinementFailure


class QualifiedRES:
    component='res'

    def __init__(self,lower,upper,sigma,*,fallback=None,budget=Budget()):
        if not np.isfinite(sigma) or sigma<=0:raise ValueError('Positive raw-unit data error required')
        self.lower,self.upper,self.sigma=lower,upper,sigma
        self.fallback,self.budget=fallback,budget
        self.last_receipt=None

    def evaluate(self,z,point,gradient=True,shared=None):
        # Check derivatives even for a value-only query. A cached value must
        # never bypass the accuracy gate used by the optimizer's gradient.
        low,glow,_=self.lower.evaluate(z,point,True,shared=shared)
        high,ghigh,_=self.upper.evaluate(z,point,True,shared=shared)
        receipt=self.budget.assess((low,glow),(high,ghigh),self.sigma)
        self.last_receipt=dict(primitive_comparison=receipt,backend='cumulative')
        if receipt['passed']:
            return high,ghigh if gradient else np.zeros_like(ghigh),[]
        if self.fallback is None:raise RefinementFailure([receipt])
        result=self.fallback.evaluate(z,point,self.sigma,shared=shared)
        self.last_receipt.update(backend='direct_adaptive',level=result.level,comparisons=result.comparisons)
        return result.value,result.jacobian if gradient else np.zeros_like(result.jacobian),[result.evaluated_nodes]
