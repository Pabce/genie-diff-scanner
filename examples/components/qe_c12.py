#!/usr/bin/env python3
"""Standalone C12 QE example: explicit external tables, no GENIE/ROOT imports."""
import argparse
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
from genie_diff_scanner.models.qe_c12 import load_c12, Parameters, value_and_jacobian
from genie_diff_scanner.observables.qe_bins import Bin, checked_bin
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--tensor-dir',type=Path,required=True)
parser.add_argument('--asset-policy',choices=['strict','g21_verified_zero_tail'],default='strict')
args=parser.parse_args()
model,assets=load_c12(args.tensor_dir/'SuSAv2_1000060120_QE_EM_proton.dat',
                     args.tensor_dir/'SuSAv2_1000060120_QE_EM_neutron.dat',asset_policy=args.asset_policy)
p=Parameters(q2_min=.03)
print('Evaluating C12 QE point and bin, with Q2 >= 0.03 GeV^2',flush=True)
point,g=value_and_jacobian(model,p,.56313,.42137,.9037)
bin=Bin(.39,.47,.87,.99)
result=checked_bin(model,p,.56,bin,gauss_legendre(8),gauss_legendre(16))
print(json.dumps({'assets':[{'path':a.path,'sha256':a.sha256,'compatibility_zero_rows':a.compatibility_zero_rows} for a in assets],
 'point_nb_per_GeV_per_cosine':point.species.tolist(),'point_status':int(point.status),
 'point_parameter_jacobian':{k:x.tolist() for k,x in zip(p._fields,g)},
 'bin_integral_nb':result.prediction.species.tolist(),'bin_status':int(result.prediction.status),
 'bin_mean_nb_per_GeV_per_sr':(result.prediction.species/((bin.eprime_max-bin.eprime_min)*(bin.cosine_max-bin.cosine_min)*2*3.141592653589793)).tolist(),
 'bin_parameter_jacobian':{k:x.tolist() for k,x in zip(p._fields,result.jacobian)}},indent=2,allow_nan=False))
if int(result.prediction.status)!=0:raise SystemExit('Bin not accepted')
