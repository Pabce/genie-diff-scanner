#!/usr/bin/env python3
"""Standalone inclusive C12 MEC, external tensor only; no GENIE/ROOT runtime."""
import argparse
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
from genie_diff_scanner.models.mec_c12 import load_c12, Parameters, value_and_jacobian, CHANNELS
from genie_diff_scanner.observables.mec_bins import Bin, checked_bin
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--tensor-dir',type=Path,required=True)
args=parser.parse_args()
model,assets=load_c12(args.tensor_dir/'SuSAv2_1000060120_MEC_EM.dat')
p=Parameters(q2_min=.03)
print('Evaluating inclusive C12 MEC, Q2 >= 0.03 GeV^2; strict external tensor',flush=True)
point,jac=value_and_jacobian(model,p,.56313,.32137,.8037)
b=Bin(.29,.39,.85,.99)
r=checked_bin(model,p,.56,b,gauss_legendre(8),gauss_legendre(16))
if int(point.status)!=0 or int(r.prediction.status)!=0:
    raise SystemExit(f'Calculation not accepted: point={point.status}, bin={r.prediction.status}')
print(json.dumps({'channels':CHANNELS,'assets':[{'path':a.path,'sha256':a.sha256,'compatibility_zero_rows':a.compatibility_zero_rows} for a in assets],
 'point_nb_per_GeV_per_cosine':point.channels.tolist(),'point_parameter_jacobian':{k:v.tolist() for k,v in zip(p._fields,jac)},
 'bin':b._asdict(),'bin_integral_nb':r.prediction.channels.tolist(),
 'bin_mean_nb_per_GeV_per_sr':(r.prediction.channels/((b.eprime_max-b.eprime_min)*(b.cosine_max-b.cosine_min)*2*3.141592653589793)).tolist(),
 'bin_parameter_jacobian':{k:v.tolist() for k,v in zip(p._fields,r.jacobian)},'status':int(r.prediction.status)},indent=2,allow_nan=False))
