#!/usr/bin/env python3
"""All-XML regular SM finite-bin qualification; checkpoint and yield per column."""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_smith_moniz as sm,nuclear_smith_moniz_integrals as model
from genie_diff_scanner.models.nuclear_general import Target
from validate_nuclear_histogram_quadrature import slot,save
from validate_nuclear_smith_moniz import verify_xml_namespace
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-smith-moniz-integrals';GENIE=Path('/Users/pbarham/opt/genie-dev')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True,type=Path);ap.add_argument('--resume',action='store_true');args=ap.parse_args();out=args.output.resolve()
 prior=read(BASE/'pilot-v1/identity.json');assert read(BASE/'pilot-v1/summary.json')['passed'];assert all(sha(p)==v for p,v in prior['files'].items()) and all(sha(p)==v for p,v in prior['external'].items());verify_xml_namespace(GENIE/'config',prior['external'])
 binary=ROOT/'out/reference/nuclear_smith_moniz_integrals';assert sha(binary)==prior['build']['binary_sha256'] and all(sha(p)==v for p,v in prior['build']['sources'].items())
 cases=prior['cases'];meta,*_=map(json.loads,(BASE/'pilot-v1/probe14-order12/native.jsonl').read_text().splitlines())
 parameters={k:float(v['value']) for section in ('elastic_registry','axial_registry','registry') for k,v in meta[section].items() if k in sm.PARAMETER_KEYS};assert set(parameters)==set(sm.PARAMETER_KEYS)
 keys=tuple(parameters);nominal=np.array([parameters[k] for k in keys]+[.228,.228,.025,8.,.3,.6]);coordinates=keys+('kf_p','kf_n','binding','energy','qlo','qhi')
 native_rows=[json.loads((BASE/f'pilot-v1/probe{case[2]}-order12/native.jsonl').read_text().splitlines()[1]) for case in cases]
 nominal[-6]=next(r['resolved_fermi_momentum'] for r in native_rows if r['probe']<0);nominal[-5]=next(r['resolved_fermi_momentum'] for r in native_rows if r['probe']>0)
 nominal[-4]=native_rows[0]['resolved_binding_energy'];assert all(r['resolved_binding_energy']==nominal[-4] for r in native_rows)
 constants=sm.Constants(*(meta[k] for k in sm.Constants._fields))
 identity=dict(files={**prior['files'],str(Path(__file__)):sha(__file__),str(BASE/'pilot-v1/identity.json'):sha(BASE/'pilot-v1/identity.json'),str(BASE/'pilot-v1/summary.json'):sha(BASE/'pilot-v1/summary.json')},external=prior['external'],build=prior['build'],coordinates=coordinates,nominal=nominal.tolist(),steps=[1e-4,3e-5],orders=[[8,8,96],[12,12,96],[12,12,192]],native_value_gate=3e-10,rule_value_gate=3e-7,gradient_gate=3e-6,scope='Six C12 signs/flavors E8 Q2[.3,.6], complete regular Fermi transfer interval, BBA07/Dipole; all42 FF/model XML + proton/neutron Fermi cells + removal offset + E/Q2 bounds; no full total')
 identity=json.loads(json.dumps(identity))
 if out.exists():assert args.resume and read(out/'identity.json')==identity
 else:out.mkdir(parents=True);save(out/'identity.json',identity)
 ident=sha(out/'identity.json')
 def evaluate(x,order):
  p=dict(zip(keys,x[:len(keys)]));results=[]
  for row in native_rows:
   mi,mf,mt,ml=[row[k] for k in ('initial_mass','final_mass','target_mass','lepton_mass')]
   medium=sm.Medium(mi,mf,mt,ml,x[-6] if row['probe']<0 else x[-5],x[-4]);spec=sm.Spec(Target(12,6,row['probe']>0),row['probe'])
   results.append(model.integral(p,medium,spec,x[-3],row['residual_mass'],x[-2],x[-1],constants=constants,q_order=order[0],nu_order=order[1],momentum_order=order[2]).values[0])
  return jnp.stack(results)
 pure=[]
 for order in identity['orders']:
  path=out/('pure-%d-%d-%d.json'%tuple(order))
  with slot('Smith-Moniz bin all48 derivatives order '+str(order)):
   assert all(sha(p)==v for p,v in identity['files'].items())
   if path.exists():record=read(path);assert record['identity']==ident
   else:
    start=time.monotonic();fn=jax.jit(lambda x:evaluate(x,order));grad=jax.jit(jax.jacfwd(lambda x:evaluate(x,order)));value=np.asarray(fn(jnp.array(nominal)));jac=np.asarray(grad(jnp.array(nominal)));assert np.isfinite(value).all() and np.isfinite(jac).all()
    record=dict(identity=ident,order=order,value=value.tolist(),jacobian=jac.tolist(),seconds=time.monotonic()-start);save(path,record)
   pure.append(record);print({'rule':order,'seconds':record['seconds']},flush=True)
  time.sleep(2)
 scales=np.maximum(abs(nominal),.01);normalizer=abs(np.asarray(pure[1]['value']))
 refinement=[]
 for coarse,fine in ((pure[0],pure[1]),(pure[1],pure[2])):
  v=float(np.max(abs(np.asarray(coarse['value'])-fine['value'])/normalizer));g=float(np.max(abs(np.asarray(coarse['jacobian'])-fine['jacobian'])*scales[None,:]/normalizer[:,None]));r=dict(coarse=coarse['order'],fine=fine['order'],value=v,gradient=g);refinement.append(r);save(out/'refinement.json',refinement);assert v<identity['rule_value_gate'] and g<identity['gradient_gate'],r
 jac=np.asarray(pure[1]['jacobian']);baseline_native=np.array([r['value'] for r in native_rows]);assert np.max(abs(np.asarray(pure[1]['value'])-baseline_native)/normalizer)<identity['native_value_gate']
 def native(label,x,key):
  folder=out/label;folder.mkdir(exist_ok=True);request=folder/'request.txt';output=folder/'native.jsonl';receipt=folder/'native.receipt.json'
  rows=[[12,6,c[2],*x[-3:],12,12] for c in cases];content=''.join(' '.join(map(str,r))+'\n' for r in rows)
  if request.exists():assert request.read_text()==content
  else:request.write_text(content)
  settings={'FermiMomentumTable':'SuSA','RFG-UseParametrization':0}
  if key in keys:settings[key]=x[coordinates.index(key)]
  elif key in ('kf_p','kf_n'):settings['KF@1000060120:'+key[-1]]=x[coordinates.index(key)]
  elif key=='binding':settings['RFG-NucRemovalE@Pdg=1000060120']=x[-4]
  command=[str(binary),str(request),str(output)]+[f'{k}={v}' for k,v in settings.items()]
  if receipt.exists():
   r=read(receipt);assert r['command']==command and sha(request)==r['request_sha256'] and sha(output)==r['output_sha256'];assert all(sha(p)==v for p,v in r['images'].items())
  else:
   assert not output.exists();start=time.monotonic()
   with (folder/'native.log').open('w') as log:run=subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT)
   run.check_returncode();m=json.loads(output.read_text().splitlines()[0]);save(receipt,dict(command=command,request_sha256=sha(request),output_sha256=sha(output),seconds=time.monotonic()-start,images={p:sha(p) for p in m['loaded_images'] if Path(p).is_file()}))
  m,*rs=map(json.loads,output.read_text().splitlines());assert len(rs)==6 and m['fermi_table_name']=='SuSA' and not m['table_fallback_allowed']
  assert str(m['utility_registry']['RFG-UseParametrization']['value']).lower() in ('0','false')
  resolved={k:float(v['value']) for group in ('elastic_registry','axial_registry','registry') for k,v in m[group].items() if k in keys}
  assert all(resolved[k]==x[i] for i,k in enumerate(keys))
  for row,case,base in zip(rs,rows,native_rows):
   assert [row[k] for k in ('a','z','probe','energy','qlo','qhi','qorder','nuorder')]==case
   assert row['resolved_fermi_momentum']==x[-6 if row['probe']<0 else -5] and row['resolved_binding_energy']==x[-4]
   assert row['valid_process'] and not row['owning_native_integral']
   medium=sm.Medium(*(row[k] for k in ('initial_mass','final_mass','target_mass','lepton_mass','resolved_fermi_momentum','resolved_binding_energy')))
   geometry=model.geometry(medium,row['residual_mass'],row['energy'],row['qlo'],row['qhi']);assert bool(geometry.valid) and bool(geometry.supported) and not bool(geometry.tie)
  return np.array([r['value'] for r in rs]),[request,output,receipt]
 checks=[]
 for i,key in enumerate(coordinates):
  done=out/f'coordinate-{i:02d}.json'
  if done.exists():r=read(done);assert r['identity']==ident and all(sha(p)==v for p,v in r['files'].items());checks.extend(r['checks']);continue
  with slot(f'Smith-Moniz bin native XML/input {i+1}/{len(coordinates)} {key}'):
   assert all(sha(p)==v for p,v in identity['files'].items());records=[];files=[]
   for fraction in identity['steps']:
    h=fraction*scales[i];pair=[]
    for sign in (-1,1):
     x=nominal.copy();x[i]+=sign*h;values,paths=native(f'coordinate-{i:02d}-h{fraction:g}-s{sign}',x,key);pair.append(values);files.extend(paths)
    fd=(pair[1]-pair[0])/(2*h);err=float(np.max(abs(fd-jac[:,i])*scales[i]/normalizer));record=dict(key=key,step=h,scaled_error=err,native_fd=fd.tolist(),analytic=jac[:,i].tolist());save(out/f'coordinate-{i:02d}-h{fraction:g}-comparison.json',record);assert err<identity['gradient_gate'],record;records.append(record)
   result=dict(identity=ident,checks=records,files={str(p):sha(p) for p in files});save(done,result);checks.extend(records);save(out/'progress.json',dict(completed=i+1,required=len(coordinates),maximum_scaled_fd=max(r['scaled_error'] for r in checks)));print({'completed':i+1,'key':key,'scaled_fd':max(r['scaled_error'] for r in records)},flush=True)
  time.sleep(2)
 save(out/'summary.json',dict(passed=True,scope=identity['scope'],coordinates=len(coordinates),two_step_checks=len(checks),maximum_scaled_native_fd=max(r['scaled_error'] for r in checks),maximum_value_refinement=max(r['value'] for r in refinement),maximum_gradient_refinement=max(r['gradient'] for r in refinement),native_default_total_qualified=False))
if __name__=='__main__':main()
