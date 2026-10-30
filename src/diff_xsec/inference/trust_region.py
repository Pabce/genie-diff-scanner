"""Serializable actual/predicted-reduction controller for projected GN steps.

Native feasibility and numerical qualification remain the caller's contract.
Pass the actual projected displacement, and residuals from a feasible, qualified
trial. A failed/invalid trial is represented by ``trial_residual=None``.
"""
from dataclasses import asdict,dataclass
import numpy as np
from .gauss_newton import _inputs,predicted_reduction


@dataclass(frozen=True)
class State:
    radius: float = 2.
    damping: float = 0.
    accepted: int = 0
    rejected: int = 0

    def __post_init__(self):
        if (not np.isfinite(self.radius) or self.radius<=0 or
            not np.isfinite(self.damping) or self.damping<0 or
            any(isinstance(v,bool) or not isinstance(v,(int,np.integer)) or v<0
                for v in (self.accepted,self.rejected))):
            raise ValueError('Invalid trust-region state')

    def to_dict(self):
        return dict(radius=float(self.radius),damping=float(self.damping),
                    accepted=int(self.accepted),rejected=int(self.rejected))

    @classmethod
    def from_dict(cls,value):return cls(**value)


@dataclass(frozen=True)
class Policy:
    minimum_radius: float = 1e-5
    maximum_radius: float = 16.
    acceptance_ratio: float = .1
    shrink_ratio: float = .25
    expand_ratio: float = .75
    shrink_factor: float = .5
    expand_factor: float = 2.
    boundary_fraction: float = .8
    damping_floor: float = 1e-12
    damping_ceiling: float = 1e30
    prediction_absolute_floor: float = 0.
    prediction_relative_floor: float = 64*np.finfo(float).eps

    def __post_init__(self):
        if (not all(np.isfinite(v) for v in asdict(self).values()) or
            not 0<self.minimum_radius<=self.maximum_radius or
            not 0<=self.acceptance_ratio<=self.shrink_ratio<self.expand_ratio or
            not 0<self.shrink_factor<1 or self.expand_factor<=1 or
            not 0<self.boundary_fraction<=1 or
            not 0<self.damping_floor<=self.damping_ceiling or
            min(self.prediction_absolute_floor,self.prediction_relative_floor)<0):
            raise ValueError('Invalid trust-region policy')


@dataclass(frozen=True)
class Assessment:
    state: State
    accept: bool
    rho: float | None
    actual_reduction: float | None
    predicted_reduction: float
    metric_norm: float
    reason: str

    def to_dict(self):
        value=asdict(self);value['state']=self.state.to_dict();return value


def prediction_floor(residual,policy=Policy()):
    """Roundoff floor; callers may set a larger independently qualified error floor."""
    r=np.asarray(residual,dtype=float)
    if r.ndim!=1 or not len(r) or not np.isfinite(r).all():raise ValueError('Invalid residual')
    return float(policy.prediction_absolute_floor+policy.prediction_relative_floor*max(1.,np.mean(r*r)))


def assess(state,residual,jacobian,step,trial_residual, *, metric=None,
           step_damping=None,policy=Policy()):
    """Accept/reject and adapt using mean-square reductions of the actual step.

    Constraints may change its direction and length. No unprojected prediction
    is used, and a short constrained step cannot trigger radius expansion merely
    because the original unconstrained GN proposal reached the trust boundary.
    """
    r,j=_inputs(residual,jacobian,state.radius)
    step=np.asarray(step,dtype=float)
    metric=np.ones(j.shape[1]) if metric is None else np.asarray(metric,dtype=float)
    damping=state.damping if step_damping is None else step_damping
    if (step.shape!=(j.shape[1],) or not np.isfinite(step).all() or
        metric.shape!=step.shape or not np.isfinite(metric).all() or np.any(metric<=0) or
        not np.isfinite(damping) or damping<0):
        raise ValueError('Invalid actual trust-region step or metric')
    norm=float(np.linalg.norm(metric*step));predicted=predicted_reduction(r,j,step)
    rho=None;actual=None;accept=False;reason='invalid_trial'
    if trial_residual is not None:
        trial=np.asarray(trial_residual,dtype=float)
        if trial.shape!=r.shape:raise ValueError('Trial residual shape changed')
        if np.isfinite(trial).all():
            # Difference-of-squares form is less cancellation-prone near a fit.
            actual=float(np.dot(r-trial,r+trial)/len(r))
            if 0<predicted<=prediction_floor(r,policy):
                reason='prediction_below_precision'
            elif predicted>0 and np.isfinite(predicted):
                rho=actual/predicted
                accept=bool(actual>0 and rho>=policy.acceptance_ratio)
                reason='accepted' if accept else 'insufficient_reduction'
            else:reason='nonpositive_prediction'
    unresolved=reason=='prediction_below_precision'
    shrink=(not accept or rho<policy.shrink_ratio) and not unresolved
    radius=state.radius
    if shrink:
        radius=max(policy.minimum_radius,state.radius*policy.shrink_factor)
        damping=min(policy.damping_ceiling,4*max(damping,policy.damping_floor))
    elif rho is not None and rho>policy.expand_ratio:
        if norm>=policy.boundary_fraction*state.radius:
            radius=min(policy.maximum_radius,state.radius*policy.expand_factor)
        damping=max(0.,damping/2)
    radius=float(np.clip(radius,policy.minimum_radius,policy.maximum_radius))
    updated=State(radius,float(damping),state.accepted+int(accept),state.rejected+int(not accept))
    return Assessment(updated,accept,rho,actual,predicted,norm,reason)
