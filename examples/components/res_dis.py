#!/usr/bin/env python3
"""Independent elementary G21 RES/DIS values and six-dial W-bin Jacobian."""
import argparse
import jax
jax.config.update('jax_enable_x64',True)
from genie_diff_scanner.assets.grv98 import load
from genie_diff_scanner.observables.inelastic_w import Parameters,checked_integral
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre

ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--pdf-grid',required=True);args=ap.parse_args()
grid=load(args.pdf_grid)
names=('RES-EM-XSecScale','RES-Mv','RES-Omega','DIS-EM-XSecScale','NRB-EM-XSecScale','Wcut')
f=jax.jit(checked_integral,static_argnames=('parameter_names',))
for neutron in (False,True):
    result=f(grid,Parameters(),4.,.43,neutron,1.12,2.18,gauss_legendre(32),gauss_legendre(64),gauss_legendre(128),gauss_legendre(256),parameter_names=names)
    print(('neutron' if neutron else 'proton')+' elementary integral, E=4 GeV, Q2=.43 GeV^2, W=1.12..2.18 GeV')
    print('status:',int(result.status),'[RES, DIS] nb/GeV^2:',result.value)
    if int(result.status)!=0:raise RuntimeError('Integral/gradient acceptance failed')
    for name,column in zip(names,result.jacobian.T):print(name,':',column)
