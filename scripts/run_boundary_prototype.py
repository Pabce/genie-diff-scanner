#!/usr/bin/env python3
"""Write a bounded, reproducible analytic moving-boundary experiment (not G21)."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import jaxlib
import numpy as np
from genie_diff_scanner.numerics.join_prototype import Parameters, bin_value_and_grad, low_shape, high_shape
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre


def exact_integral(p, lo, hi):
    c=min(max(p.wcut,lo),hi)
    res=(math.atan((c-p.mass)/p.width)-math.atan((lo-p.mass)/p.width))/math.pi
    def continuum(a,b):
        return (math.exp(-p.slope*a)-math.exp(-p.slope*b))/p.slope
    return p.res_scale*res+p.dis_scale*(p.nrb_scale*p.suppression*continuum(lo,c)+continuum(c,hi))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('Output exists; choose a fresh receipt path')
    p=Parameters();n=exact_integral(p,1.4,1.9);z=exact_integral(p,1.08,2.2)
    exact_value=p.total_rate*n/z
    jump=float(low_shape(p.wcut,p)-high_shape(p.wcut,p))
    exact_cut_gradient=p.total_rate*jump*(z-n)/(z*z)
    rows=[]
    for order in (16,32,64,96):
        print(f'Boundary prototype: order {order}',flush=True)
        result,grad=bin_value_and_grad(p,1.4,1.9,1.08,2.2,gauss_legendre(order))
        rows.append({'order':order,'status':int(result.status),'value':float(result.value),
                     'gradient':dict(zip(p._fields,map(float,grad))),
                     'value_absolute_error':abs(float(result.value)-exact_value),
                     'wcut_derivative_absolute_error':abs(float(grad.wcut)-exact_cut_gradient)})
    rule=gauss_legendre(128);w=1.08+1.12*rule.nodes
    def mask_integral(c):
        return 1.12*jnp.dot(rule.weights,jnp.where(w<c,low_shape(w,p),high_shape(w,p)))
    naive=float(jax.grad(mask_integral)(p.wcut))
    assert rows[-1]['status']==0 and rows[-1]['value_absolute_error']<1e-11
    assert rows[-1]['wcut_derivative_absolute_error']<1e-10
    assert naive==0 and abs(jump)>0.01
    root=Path(__file__).resolve().parents[1]
    sources=[Path(__file__)]+sorted((root/'src').rglob('*.py'))+[root/'uv.lock']
    receipt={
        'purpose':'Analytic join/normalization derivative prototype. Arbitrary test units; no G21 prediction.',
        'versions':{'python':sys.version.split()[0],'jax':jax.__version__,'jaxlib':jaxlib.__version__,'numpy':np.__version__},
        'platform':platform.platform(),'devices':[str(d) for d in jax.devices()],'x64':jax.config.x64_enabled,
        'source_sha256':{str(s.relative_to(root)):hashlib.sha256(s.read_bytes()).hexdigest() for s in sources},
        'parameters':p._asdict(),'domain':[1.08,2.2],'bin':[1.4,1.9],
        'exact_value':exact_value,'exact_normalized_wcut_derivative':exact_cut_gradient,
        'incorrect_frozen_denominator_derivative':p.total_rate*jump/z,
        'exact_unnormalized_wcut_derivative':jump,'incorrect_fixed_mask_derivative':naive,
        'refinement':rows,
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    # Exclusive creation preserves previous evidence even if a second process races.
    with args.output.open('x') as stream:json.dump(receipt,stream,indent=2,allow_nan=False);stream.write('\n')
    print(f'Validated analytic value and boundary term; wrote {args.output}',flush=True)

if __name__=='__main__':main()
