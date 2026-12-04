#!/usr/bin/env python3
"""Evaluate the standalone joint measure from explicitly supplied local assets."""
import argparse,json
import jax
jax.config.update('jax_enable_x64',True)
from genie_diff_scanner.models import nuclear_general as n,nuclear_spectral as s
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--asset',required=True);p.add_argument('--connectivity',required=True);p.add_argument('--a',type=int,required=True);p.add_argument('--z',type=int,required=True);p.add_argument('--momentum',type=float,default=.2);p.add_argument('--removal',type=float,default=.04)
a=p.parse_args();grid=s.load(a.asset,a.connectivity,n.Target(a.a,a.z))
state=s.joint_rule(grid,gauss_legendre(3));moments=s.moments(grid,gauss_legendre(3));raw=s.probability(grid,a.momentum,a.removal)
print(json.dumps(dict(native_weight=float(raw),normalized_density_per_GeV2=float(raw/state.normalization),moments=dict(zip(('normalization','p_GeV','removal_GeV','p2_GeV2','removal2_GeV2','p_removal_GeV2'),map(float,moments)))),indent=2,allow_nan=False))
