#!/usr/bin/env python3
"""Independent finite-difference check of a saved Sealock trial loss."""
import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path('scripts').resolve()))
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from benchmark_sealock_fit import assemble_files,NOMINAL,SCALES,digest
from genie_diff_scanner.observables import c12,prepared_c12 as fast
from validation_progress import progress
run=Path(sys.argv[1]);summary=json.loads((run/'summary.json').read_text())
paths=[run/'level-1'/f'point-{i:03d}.npz' for i in range(250)]
identity=json.loads((run/'identity.json').read_text())
for path in paths:
 if digest(path)!=json.loads(path.with_suffix('.json').read_text())['sha256']:raise ValueError('Invalid point receipt')
for path,sha in identity['source'].items():
 if digest(path)!=sha:raise ValueError('Source changed since fit')
if digest(identity['data']['path'])!=identity['data']['sha256']:raise ValueError('Data changed since fit')
with progress('Assemble final independent diagnostic'):plan=assemble_files(paths,c12.Parameters())
data=np.genfromtxt(identity['data']['path'],delimiter=',',names=True)
y=jnp.asarray(data['xsec_nb_sr_GeV']);err=jnp.asarray(data['error_random_nb_sr_GeV'])
# Pass the plan as data through the benchmark; do not embed its large arrays in a compiled constant.
def loss(plan,z):return jnp.mean(((fast.values(plan,NOMINAL+SCALES*z).sum(axis=1)/(2*jnp.pi)-y)/err)**2)
fn=jax.jit(loss);vg=jax.jit(jax.value_and_grad(loss,argnums=1));checks=[]
for label,theta in [('initial',NOMINAL),('final',np.array([summary['parameters'][n] for n in c12.INITIAL_FIT]))]:
 z=(theta-NOMINAL)/SCALES;v,g=vg(plan,z);g=np.asarray(g)
 fds=[]
 for h in [1e-4,1e-5]:
  fd=[]
  for i in range(8):
   d=np.eye(8)[i]*h;fd.append(float((fn(plan,z+d)-fn(plan,z-d))/(2*h)))
  fds.append(fd)
 error=np.max(abs(g-np.array(fds[-1])))
 checks.append({'point':label,'gradient':g.tolist(),'finite_difference_steps_scaled':[1e-4,1e-5],'finite_differences':fds,'max_absolute_difference':float(error)})
 np.testing.assert_allclose(g,fds[-1],rtol=2e-3,atol=2e-4)
 print(checks[-1],flush=True)
(run/'finite-differences.json').write_text(json.dumps(checks,indent=2)+'\n')
