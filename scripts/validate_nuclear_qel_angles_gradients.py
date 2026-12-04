#!/usr/bin/env python3
"""Bridge independent native FF/XML differences through a parameter-independent angular rotation."""
import argparse,fcntl,hashlib,json,os
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_qel_angles as a,nuclear_qel_com as q,nuclear_general as n,free_weak as w
ROOT=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(path,data):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve()
 if out.exists():ap.error('Fresh bridge directory required')
 source=ROOT/'audit/full-port-execution-2026-10-31/nuclear-qel-com/gradients-v3';identity=json.loads((source/'identity.json').read_text())
 for group in ('sources','xml','pdg'):
  for p,h in identity[group].items():assert sha(p)==h,(group,p)
 assert sha(ROOT/'out/reference/nuclear_qel_com')==identity['build']['binary_sha256']
 out.mkdir(parents=True);files=[ROOT/'src/genie_diff_scanner/models/nuclear_qel_angles.py',Path(__file__),source/'cases.json',source/'summary.json',source/'identity.json'];save(out/'identity.json',dict(source_native_identity=identity,current_sources={str(p):sha(p) for p in files},scope='42 XML coordinates only; angular rotation, native support and solid-angle Jacobian do not depend on these FF/rate controls'))
 cases=json.loads((source/'cases.json').read_text());header=json.loads((source/'xml-0-0.0001-1.jsonl').read_text().splitlines()[0]);base_header=json.loads((ROOT/'audit/full-port-execution-2026-10-31/nuclear-qel-com/points-v3/pauli-1.jsonl').read_text().splitlines()[0]);p={k:float(v['value']) for name in ('elastic_registry','axial_registry','registry') for k,v in base_header[name].items() if k in w.cc_parameter_keys()};keys=w.cc_parameter_keys();images={};records=[]
 with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
  print('Waiting for angular XML bridge lock',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);contexts=[];slopes=[]
  for row in cases:
   state=q.State(*(jnp.asarray(row[key]) for key in ('momentum','removal_input','nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf')));spec=q.Spec(n.Target(row['a'],row['z'],row['probe']>0),row['probe'],row['binding_mode']);frame=a.frame(state,spec,row['energy']);lab=jnp.array(row['lepton']);star=q._boost(lab[:3],lab[3],-frame.beta);phi=jnp.arctan2(jnp.dot(star[:3],frame.y_axis),jnp.dot(star[:3],frame.x_axis));contexts.append((row,state,spec,phi));slopes.append(float(frame.q2_slope))
  slopes=np.array(slopes);base=np.array([r['value'] for r in cases])/slopes
  def values(params):return jnp.stack([a.differential(params,state,spec,row['energy'],row['q2'],phi).total for row,state,spec,phi in contexts])
  np.testing.assert_allclose(values(p),base,rtol=3e-12,atol=1e-25);jac=jax.jit(jax.jacfwd(values))(p)
  for index,key in enumerate(keys):
   steps=[];scale=max(1.,abs(p[key]));ad=np.array(jac[key])
   for relative in (1e-4,3e-5):
    h=relative*scale;outputs=[]
    for sign in (-1,1):
     label=f'xml-{index}-{relative}-{sign}';receipt=json.loads((source/f'{label}.receipt.json').read_text());path=source/f'{label}.jsonl';assert receipt['request_sha256']==sha(source/f'{label}.txt') and receipt['output_sha256']==sha(path)
     assert receipt['command'][-1]==f'{key}={p[key]+sign*h:.17g}'
     for image,digest in receipt['images'].items():
      if image not in images:assert sha(image)==digest;images[image]=digest
      else:assert images[image]==digest
     native=[json.loads(line) for line in path.read_text().splitlines()];outputs.append(np.array([r['value'] for r in native[1:]])/slopes)
    fd=(outputs[1]-outputs[0])/(2*h);error=float(np.max(abs(ad-fd)/np.maximum(np.maximum(abs(fd),abs(base)/scale),1e-30)));assert error<3e-6,(key,error)
    steps.append(dict(step=h,ad=ad.tolist(),native_fd=fd.tolist(),max_scaled_error=error))
   records.append(dict(key=key,steps=steps));save(out/'progress.json',records);print(f'Beam-angle XML {index+1}/{len(keys)} {key}: {max(r["max_scaled_error"] for r in steps):.3g}',flush=True)
  save(out/'summary.json',dict(passed=True,coordinates=len(records),steps=2,cases=len(cases),max_scaled_error=max(r['max_scaled_error'] for c in records for r in c['steps']),new_native_calls=0,source_native_receipt_count=4*len(records),measure='dQ2 dphi_beam',state_derivatives_qualified=False,angular_integral_qualified=False));save(out/'images.json',images)
if __name__=='__main__':main()
