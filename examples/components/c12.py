#!/usr/bin/env python3
"""Standalone four-component C12 point prediction; external assets, no GENIE."""
import argparse,time,json
import jax
jax.config.update('jax_enable_x64',True)
from genie_diff_scanner.observables import c12,inelastic_c12

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--tensor-dir',required=True);ap.add_argument('--pdf-grid',required=True)
ap.add_argument('--asset-policy',choices=['strict','g21_verified_zero_tail'],default='strict')
ap.add_argument('--join-mode',choices=['scanner_cached','direct'],default='scanner_cached')
ap.add_argument('--energy',type=float,default=2.222);ap.add_argument('--eprime',type=float,default=1.1)
ap.add_argument('--cosine',type=float,default=.9);ap.add_argument('--jacobian',action='store_true')
args=ap.parse_args();model,assets=c12.load(args.tensor_dir,args.pdf_grid,qe_asset_policy=args.asset_policy)
p=c12.Parameters();r=inelastic_c12.rules(2,6,6);rr=inelastic_c12.rules(4,10,8)
print('Compiling and checking C12 components'+(' and eight fit derivatives' if args.jacobian else ''),flush=True)
t=time.monotonic()
if args.jacobian:
    fn=jax.jit(c12.value_and_jacobian,static_argnames=('parameter_names','join_mode'))
    result=fn(model,p,args.energy,args.eprime,args.cosine,r,rr,parameter_names=c12.INITIAL_FIT,join_mode=args.join_mode)
    prediction=result.prediction
else:
    prediction=jax.jit(c12.density,static_argnames=('join_mode',))(model,p,args.energy,args.eprime,args.cosine,r,rr,join_mode=args.join_mode)
prediction.components.block_until_ready()
data={'units':'nb/(GeV unit cosine), per nucleus','join_mode':args.join_mode,'components':dict(zip(c12.CHANNELS,prediction.components.tolist())),
      'statuses':prediction.statuses.tolist(),'refinement_error':prediction.errors.tolist(),'total':float(prediction.total),'seconds_including_compile':time.monotonic()-t}
if args.jacobian:data.update(parameter_names=c12.INITIAL_FIT,jacobian=result.jacobian.tolist())
print(json.dumps(data,indent=2,allow_nan=False))
