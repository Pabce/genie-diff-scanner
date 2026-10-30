"""Limited-memory inverse-Hessian directions; feasibility stays in line search."""
import numpy as np


def update(memory,step,gradient_change,capacity=10):
    step=np.asarray(step);gradient_change=np.asarray(gradient_change)
    curvature=float(step@gradient_change)
    if curvature>1e-10*np.linalg.norm(step)*np.linalg.norm(gradient_change) and curvature>0:
        return (memory+[(step,gradient_change)])[-capacity:]
    return memory


def direction(gradient,memory):
    g=np.asarray(gradient);q=g.copy();alphas=[]
    for s,y in reversed(memory):
        alpha=float(s@q)/(s@y);alphas.append(alpha);q-=alpha*y
    if memory:
        s,y=memory[-1];q*=float(s@y)/(y@y)
    for (s,y),alpha in zip(memory,reversed(alphas)):
        beta=float(y@q)/(s@y);q+=s*(alpha-beta)
    result=-q
    if not np.isfinite(result).all() or float(g@result)>=0:result=-g
    return result
