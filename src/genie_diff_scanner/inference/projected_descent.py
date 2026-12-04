"""Box-constrained descent and feasible finite differences for diagnostics."""
import numpy as np


def scaled_bounds(bound):
    lower=[];upper=[]
    for c,control,center in zip(bound.spec.free,bound.controls,bound.centers):
        lo=c.lower;hi=c.upper
        if control.nonnegative or control.positive:lo=max(0.,lo) if lo is not None else 0.
        # Nudge inward so reconstruction center+scale*z respects the bound
        # despite floating-point rounding. Positive controls cannot hit zero.
        lower.append(np.nextafter((lo-center)/c.scale,np.inf) if lo is not None else -np.inf)
        upper.append(np.nextafter((hi-center)/c.scale,-np.inf) if hi is not None else np.inf)
    return np.asarray(lower),np.asarray(upper)


def projected_step(z,gradient,alpha,lower,upper):
    return np.clip(np.asarray(z)-alpha*np.asarray(gradient),lower,upper)


def projected_gradient(z,gradient,lower,upper):
    return np.asarray(z)-projected_step(z,gradient,1.,lower,upper)


def feasible_difference(function,z,index,h):
    """Central FD in the interior; second-order inward FD at a boundary."""
    z=np.asarray(z);delta=np.eye(len(z))[index]*h
    f0=float(function(z));fp=float(function(z+delta));fm=float(function(z-delta))
    if np.isfinite(fp) and np.isfinite(fm):return (fp-fm)/(2*h),'central'
    if np.isfinite(fp):
        fpp=float(function(z+2*delta))
        if np.isfinite(fpp):return (-3*f0+4*fp-fpp)/(2*h),'forward_second_order'
    if np.isfinite(fm):
        fmm=float(function(z-2*delta))
        if np.isfinite(fmm):return (3*f0-4*fm+fmm)/(2*h),'backward_second_order'
    return np.nan,'no_feasible_stencil'
