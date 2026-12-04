#!/usr/bin/env python3
"""Add joint-fit dof diagnostics to an existing Sealock trial without refitting."""
import argparse,json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from benchmark_sealock_fit import assemble_files,digest,save,SCALES
from genie_diff_scanner.observables import c12,prepared_c12
from validation_progress import progress
from fit_quality import report

ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('run',type=Path);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
a.output.parent.mkdir(parents=True,exist_ok=True)
identity=json.loads((a.run/'identity.json').read_text());summary=json.loads((a.run/'summary.json').read_text())
receipt={'run_identity_sha256':digest(a.run/'identity.json'),'summary_sha256':digest(a.run/'summary.json'),
         'predictions_sha256':digest(a.run/'predictions.npz')}
jpath=a.output.with_suffix('.jacobian.npz');jreceipt=jpath.with_suffix('.receipt.json')
with np.load(a.run/'predictions.npz') as z:data=z['data'];prediction=z['final'].sum(axis=1)
if jpath.exists() and jreceipt.exists():
    old=json.loads(jreceipt.read_text())
    if old['inputs']!=receipt or old['output_sha256']!=digest(jpath):raise ValueError('Jacobian receipt mismatch')
    with np.load(jpath) as z:jac=z['weighted_jacobian']
else:
    for path,sha in identity['source'].items():
        if digest(path)!=sha:raise ValueError('Physics source changed since this trial: '+path)
    paths=[a.run/'level-1'/f'point-{i:03d}.npz' for i in range(len(data))]
    with progress('Verify and stream saved fine quadrature'):
        for path in paths:
            if digest(path)!=json.loads(path.with_suffix('.json').read_text())['sha256']:raise ValueError('Bad point receipt')
        plan=assemble_files(paths,c12.Parameters())
    theta=np.array([summary['parameters'][n] for n in c12.INITIAL_FIT])
    with progress('Evaluate final residual Jacobian for shared-fit dof'):
        derivative=jax.jit(jax.jacfwd(prepared_c12.values,argnums=1))(plan,theta)
        jac=np.asarray(derivative).sum(axis=1)*SCALES/(2*np.pi*data['error_random_nb_sr_GeV'][:,None])
    np.savez(jpath,weighted_jacobian=jac)
    save(jreceipt,{'inputs':receipt,'output_sha256':digest(jpath)})
quality=report(data,prediction,jac);quality['inputs']=receipt
save(a.output,quality)
print(json.dumps(quality,indent=2),flush=True)
