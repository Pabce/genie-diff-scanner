#!/usr/bin/env python3
"""Checkpointed native two-step XML and fixed-state gradients for nuclear COM."""
import argparse,fcntl,hashlib,json,os,shutil,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_qel_com as q,nuclear_general as n,free_weak as w
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev');sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path,obj):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',required=True,type=Path);ap.add_argument('--resume',action='store_true');ap.add_argument('--reuse-native-from',type=Path);ap.add_argument('--max-xml',type=int);args=ap.parse_args()
 if any(os.environ.get(k) for k in ('GXMLPATH','GENIE_REWEIGHT','GENIE_PDG_TABLE')):ap.error('Unset native overrides')
 out=args.output.resolve();binary=ROOT/'out/reference/nuclear_qel_com';build=json.loads((ROOT/'out/reference/nuclear-qel-com-build.json').read_text());pilot=ROOT/'audit/full-port-execution-2026-10-31/nuclear-qel-com/pilot-v1';original=json.loads((pilot/'identity.json').read_text())
 if build!=original['build'] or build['source_sha256']!=sha(ROOT/'reference/nuclear_qel_com.cxx') or build['binary_sha256']!=sha(binary):ap.error('Native pilot identity changed')
 for path,digest in original['sources'].items():
  if path.startswith(str(GENIE)) and sha(path)!=digest:ap.error('Native source changed')
 for path,digest in {**original['xml'],**original['pdg']}.items():
  if sha(path)!=digest:ap.error('Native XML/PDG identity changed')
 original['pdg']['/opt/homebrew/Cellar/root/6.40.00/etc/root/pdg_table.txt']=sha('/opt/homebrew/Cellar/root/6.40.00/etc/root/pdg_table.txt')
 identity=dict(original, sources={path:sha(path) for path in original['sources']},gradient_script_sha256=sha(Path(__file__)),gates={'scaled_derivative':3e-6},steps=[1e-4,3e-5])
 if out.exists():
  if not args.resume or json.loads((out/'identity.json').read_text())!=identity:ap.error('Fresh output or matching resume required')
 else:out.mkdir(parents=True);write(out/'identity.json',identity)
 seed=args.reuse_native_from.resolve() if args.reuse_native_from else None
 if seed:
  previous=json.loads((seed/'identity.json').read_text())
  for key in ('build','genie_commit','xml'):
   if previous[key]!=identity[key]:ap.error('Native reuse identity mismatch: '+key)
  for path,digest in previous['pdg'].items():
   if identity['pdg'].get(path)!=digest:ap.error('Native PDG reuse mismatch')
 receipt=json.loads((pilot/'pauli-1.receipt.json').read_text());assert receipt['output_sha256']==sha(pilot/'pauli-1.jsonl')
 for path,digest in receipt['images'].items():
  if sha(path)!=digest:raise RuntimeError('Native pilot runtime changed')
 records=[json.loads(line) for line in (pilot/'pauli-1.jsonl').read_text().splitlines()];meta=records[0];p={k:float(v['value']) for name in ('elastic_registry','axial_registry','registry') for k,v in meta[name].items() if k in w.cc_parameter_keys()};keys=w.cc_parameter_keys();assert set(p)==set(keys)
 cases=[r for r in records[1:] if abs(r['probe'])==14 and r['cosine']==.2 and r['momentum'][0]>.1 and (r['a']==12 or r['binding_mode']=='UseNuclearModel')]
 def input_row(r):return [r['probe'],r['a'],r['z'],r['energy'],*r['momentum'],r['removal_input'],r['radius'],r['cosine'],r['phi'],r['binding_mode']]
 inputs=[input_row(r) for r in cases];text=''.join(' '.join(map(str,row))+'\n' for row in inputs)
 def native(label,rows,overrides=()):
  req=out/f'{label}.txt';dest=out/f'{label}.jsonl';rec=out/f'{label}.receipt.json';request=''.join(' '.join(map(str,row))+'\n' for row in rows);req.write_text(request);cmd=[str(binary),str(req),str(dest),'1',*overrides]
  if seed and not rec.exists() and (seed/rec.name).exists():
   old=json.loads((seed/rec.name).read_text())
   if old['request_sha256']!=sha(req) or old['command'][0]!=cmd[0] or old['command'][3:]!=cmd[3:] or old['output_sha256']!=sha(seed/dest.name) or any(sha(p)!=h for p,h in old['images'].items()):raise RuntimeError('Native reuse inputs/output/runtime mismatch')
   shutil.copyfile(seed/dest.name,dest);shutil.copyfile(seed/f'{label}.log',out/f'{label}.log');write(rec,dict(old,command=cmd,reused_from=str(seed)))
  if rec.exists():
   old=json.loads(rec.read_text())
   if old['command']!=cmd or old['request_sha256']!=sha(req) or old['output_sha256']!=sha(dest) or any(sha(p)!=h for p,h in old['images'].items()):raise RuntimeError('Native checkpoint changed')
  else:
   if dest.exists():raise RuntimeError('Unreceipted output preserved')
   start=time.monotonic()
   with (out/f'{label}.log').open('w') as log:subprocess.run(cmd,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
   header=json.loads(dest.read_text().splitlines()[0]);write(rec,dict(command=cmd,request_sha256=sha(req),output_sha256=sha(dest),seconds=time.monotonic()-start,images={p:sha(p) for p in header['loaded_images'] if Path(p).is_file()}))
  return [json.loads(line) for line in dest.read_text().splitlines()]
 functions=[]
 for row in cases:
  state=q.State(*(jnp.asarray(row[key]) for key in ('momentum','removal_input','nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf')));spec=q.Spec(n.Target(row['a'],row['z'],row['probe']>0),row['probe'],row['binding_mode']);functions.append((row,state,spec))
 def values(parameters):return jnp.stack([q.differential(parameters,state,spec,row['energy'],row['cosine'],row['phi']).total for row,state,spec in functions])
 with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
  print('Waiting for nuclear COM gradient lock',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
  base=np.array([r['value'] for r in cases]);np.testing.assert_allclose(values(p),base,rtol=2e-12,atol=1e-25);jac=jax.jit(jax.jacfwd(values))(p);checks=[]
  for index,key in enumerate(keys):
   if args.max_xml is not None and index>=args.max_xml:break
   ad=np.array(jac[key]);scale=max(1.,abs(p[key]));coordinate=[]
   for relative_step in (1e-4,3e-5):
    h=relative_step*scale;output=[]
    for sign in (-1,1):output.append(native(f'xml-{index}-{relative_step}-{sign}',inputs,[f'{key}={p[key]+sign*h:.17g}']))
    for records in output:
     resolved={k:v['value'] for name in ('elastic_registry','axial_registry','registry') for k,v in records[0][name].items() if k in keys};assert resolved[key]!=p[key]
    fd=(np.array([r['value'] for r in output[1][1:]])-np.array([r['value'] for r in output[0][1:]]))/(2*h)
    denominator=np.maximum(abs(fd),abs(base)/scale);error=float(np.max(abs(ad-fd)/np.maximum(denominator,1e-30)))
    if error>3e-6:write(out/'failure.json',dict(key=key,step=h,ad=ad.tolist(),native_fd=fd.tolist(),scaled_error=error));raise AssertionError('XML native derivative mismatch')
    coordinate.append(dict(step=h,ad=ad.tolist(),native_fd=fd.tolist(),max_scaled_error=error))
   checks.append(dict(key=key,steps=coordinate,observed_nonzero=bool(np.any(abs(ad)>1e-25))));write(out/'xml-progress.json',checks);print(f'Nuclear COM XML {index+1}/{len(keys)} {key}: {max(c["max_scaled_error"] for c in coordinate):.3g}',flush=True)
  # Geometry/state derivatives are independently perturbed native input rows.
  geometry=[];georows=[];jobs=[];variables=('px','py','pz','removal','energy','cosine','phi')
  for index,(row,state,spec) in enumerate(functions):
   def f(v):return q.differential(p,state._replace(momentum=v[:3],removal=v[3]),spec,v[4],v[5],v[6]).total
   v=jnp.array([*row['momentum'],row['removal_input'],row['energy'],row['cosine'],row['phi']]);ad=np.array(jax.jacfwd(f)(v))
   for coordinate,name in enumerate(variables):
    for step in (1e-5,3e-6):
     ids=[]
     for sign in (-1,1):
      new=list(inputs[index]);slot=(4,5,6,7,3,9,10)[coordinate];new[slot]+=sign*step;ids.append(len(georows));georows.append(new)
     jobs.append((index,name,step,ad[coordinate],ids))
  geonative=native('geometry',georows)[1:]
  for index,name,step,ad,ids in jobs:
   fd=(geonative[ids[1]]['value']-geonative[ids[0]]['value'])/(2*step);error=float(abs(ad-fd)/max(abs(fd),abs(base[index]),1e-30))
   if error>3e-6:write(out/'failure.json',dict(case=index,coordinate=name,step=step,ad=ad,native_fd=fd,scaled_error=error));raise AssertionError('Native state derivative mismatch')
   geometry.append(dict(case=index,coordinate=name,step=step,ad=float(ad),native_fd=fd,scaled_error=error))
  write(out/'geometry.json',geometry);write(out/'cases.json',cases)
  write(out/'summary.json',dict(passed=True,complete_xml=len(checks)==len(keys),xml_coordinates=len(checks),xml_comparisons=2*len(checks),fixed_state_cases=len(cases),geometry_comparisons=len(geometry),max_xml_scaled_error=max(s['max_scaled_error'] for c in checks for s in c['steps']),max_geometry_scaled_error=max(g['scaled_error'] for g in geometry),native_total_qualified=False,nuclear_average_qualified=False))
if __name__=='__main__':main()
