#!/usr/bin/env python3
"""Nominal stationary no-RPA Nieves all-control native integral qualification.

Two C12 E2 signed-muon states; no Pauli, Coulomb, shift or debug average. All42
FF/model controls plus actual selected p/n table cells, removal and energy are
live. Direct two-step native integral FD remains distinct from point evidence.
"""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,time
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_nieves_stationary as m,nuclear_qel_com as com,nuclear_general as n,free_weak as w
from validate_nuclear_histogram_quadrature import slot,save
from validate_nuclear_smith_moniz import verify_xml_namespace
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-nieves-stationary';GENIE=Path('/Users/pbarham/opt/genie-dev');sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true');args=ap.parse_args();out=args.output.resolve()
 pilot=BASE/'pilot-v1';assert read(pilot/'summary.json')['passed'];prior=read(pilot/'identity.json');assert all(sha(p)==h for p,h in prior['files'].items()) and all(sha(p)==h for p,h in prior['external'].items());verify_xml_namespace(GENIE/'config',prior['external'])
 native_path=pilot/'profile-0/tolerance-1/native.jsonl';meta,*rows=map(json.loads,native_path.read_text().splitlines());assert len(rows)==2;keys=tuple(w.cc_parameter_keys());params={k:float(v['value']) for group in ['registry','elastic_registry','axial_registry'] for k,v in meta[group].items() if k in keys};assert set(params)==set(keys)
 names=(*keys,'KF@1000060120:p','KF@1000060120:n','removal','energy');nominal=np.array([params[k] for k in keys]+meta['table_entries']['1000060120']+[.025,2.]);scale=np.maximum(abs(nominal),1e-3);scale[-2]=.1
 binary=ROOT/'out/reference/nuclear_nieves_stationary';build=prior['build'];assert sha(binary)==build['binary_sha256'];proof=ROOT/'audit/full-port-execution-2026-10-31/review-nieves-stationary-ff-composition/result.json';composition=read(proof);assert composition['state']=='passed_bounded_source_composition_review'
 for p,h in composition['files'].items():assert sha(ROOT/p)==h
 files={**prior['files'],str(Path(__file__)):sha(__file__),str(pilot/'summary.json'):sha(pilot/'summary.json'),str(native_path):sha(native_path),str(proof):sha(proof)}
 identity=dict(files=files,external=prior['external'],build=build,keys=names,nominal=nominal.tolist(),scales=scale.tolist(),orders=[32,64],native_tolerance=1e-10,fd_fractions=[1e-4,3e-5],value_gate=3e-7,gradient_gate=3e-6,scope='C12 E2 nu_mu/anti_nu_mu, zero momentum BR/Default ordered Lindhard table, Er.025, UseNuclearModel; RPA/Coulomb/shift/debug/Pauli off. All46 refined partials and direct native two-step integrals. No active-root topology, nuclear average, arbitrary-target/tune/default owning Integral promotion.')
 if out.exists():assert args.resume and read(out/'identity.json')==json.loads(json.dumps(identity))
 else:out.mkdir(parents=True);save(out/'identity.json',identity)
 ident=sha(out/'identity.json');states=[m.State(*(jnp.asarray(r[k]) for k in ['removal_input','nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf'])) for r in rows];specs=[com.Spec(n.Target(12,6,r['probe']>0),r['probe'],'UseNuclearModel',False) for r in rows]
 def evaluate(theta,order):
  p=dict(zip(keys,theta[:42]));outcomes=[]
  for row,state,spec in zip(rows,states,specs):
   kfp,kfn,er,e=theta[42:];kfi,kff=(kfn,kfp) if row['probe']>0 else (kfp,kfn)
   outcomes.append(m.integral(p,state._replace(removal=er),spec,e,order=order,lindhard_kf_initial=kfi,lindhard_kf_final=kff,gf=meta['gf'],pion_mass=meta['pion_mass'],q2_min=meta['q2_min']).values[0])
  return jnp.stack(outcomes)
 pure=[]
 for order in identity['orders']:
  path=out/f'pure-order{order}.json'
  with slot(f'Stationary Nieves all46 pure value/Jacobian order{order}'):
   if path.exists():r=read(path);assert r['identity']==ident
   else:
    start=time.monotonic();fn=jax.jit(lambda x:evaluate(x,order));ad=jax.jit(jax.jacrev(lambda x:evaluate(x,order)));value=fn(jnp.asarray(nominal));jac=ad(jnp.asarray(nominal));jax.block_until_ready((value,jac));r=dict(identity=ident,order=order,values=np.asarray(value).tolist(),jacobian=np.asarray(jac).tolist(),seconds=time.monotonic()-start);save(path,r)
   assert np.isfinite(r['values']).all() and np.isfinite(r['jacobian']).all()
  time.sleep(2);pure.append(r);print({'pure_order':order,'seconds':r['seconds'],'values':r['values']},flush=True)
 values=np.array(pure[-1]['values']);jac=np.array(pure[-1]['jacobian']);den=np.maximum(abs(values),1e-28);refine=float(np.max(abs(jac-np.array(pure[0]['jacobian']))*scale/den[:,None]));vr=float(np.max(abs(values-np.array(pure[0]['values']))/den));assert refine<identity['gradient_gate'] and vr<identity['value_gate'];save(out/'refinement.json',dict(value=vr,gradient=refine))
 def native(label,theta):
  d=out/'native'/label;d.mkdir(parents=True,exist_ok=True);request=d/'request.txt';output=d/'native.jsonl';receipt=d/'receipt.json';content=''.join(f'{r["probe"]} 12 6 {theta[-1]:.17g} 0 0 0 {theta[-2]:.17g} 1.3 .6 .71 UseNuclearModel\n' for r in rows)
  if request.exists():assert request.read_text()==content
  else:request.write_text(content)
  overrides={name:float(theta[i]) for i,name in enumerate(names[:44]) if theta[i]!=nominal[i]};command=[str(binary),str(request),str(output),'0','0','VertexGenerator','1.4','1.','0.','BR','Default','0',str(identity['native_tolerance'])]+[f'{k}={v:.17g}' for k,v in sorted(overrides.items())]
  if receipt.exists():
   r=read(receipt);assert r['command']==command and r['request_sha256']==sha(request) and r['output_sha256']==sha(output) and all(sha(p)==h for p,h in r['images'].items())
  else:
   assert not output.exists();start=time.monotonic()
   with (d/'native.log').open('w') as log:run=subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT,timeout=180)
   run.check_returncode();header=json.loads(output.read_text().splitlines()[0]);save(receipt,dict(command=command,request_sha256=sha(request),output_sha256=sha(output),seconds=time.monotonic()-start,images={p:sha(p) for p in header['loaded_images'] if Path(p).is_file()}))
  header,*actual_rows=map(json.loads,output.read_text().splitlines());actual={k:float(v['value']) for g in ['registry','elastic_registry','axial_registry'] for k,v in header[g].items() if k in keys};assert actual==dict(zip(keys,theta[:42]));assert header['table_entries']['1000060120']==theta[42:44].tolist()
  assert header['provider']=='genie::FGMBodekRitchie' and header['provider_config']=='Default' and header['lindhard_table_name']=='Default' and not any(header[k] for k in ['resolved_rpa','resolved_coulomb','resolved_pauli','print_debug_data','lindhard_lfg_empty_target'])
  for original,r in zip(rows,actual_rows):
   assert r['probe']==original['probe'] and r['a']==12 and r['z']==6 and r['momentum']==[0,0,0] and r['binding_mode']=='UseNuclearModel' and r['removal_input']==theta[-2] and r['energy']==theta[-1] and r['radius']==1.3 and not r['assume_free'] and r['selected_shift']==0
   assert r['lindhard_kf_initial']==theta[43 if r['probe']>0 else 42] and r['lindhard_kf_final']==theta[42 if r['probe']>0 else 43]
   assert r['angular_status']==0 and r['angular_integral']>0 and np.isfinite(r['angular_integral']) and r['relative_tolerance']==identity['native_tolerance']
   assert abs(r['value']-r['public_bridge'])/max(abs(r['value']),1e-28)<3e-12
  return np.array([r['angular_integral'] for r in actual_rows])
 with slot('Stationary Nieves refined native nominal'):
  fine=native('nominal',nominal);agreement=float(max(abs(fine-values)/den));native_refine=float(max(abs(fine-np.array([r['angular_integral'] for r in rows]))/den));assert max(agreement,native_refine)<identity['value_gate'];save(out/'nominal.json',dict(native=fine.tolist(),pure=values.tolist(),agreement=agreement,native_refinement=native_refine))
 time.sleep(2);checks=[]
 for col,name in enumerate(names):
  path=out/f'coordinate-{col}.json'
  with slot(f'Stationary Nieves direct integrated XML/geometry {col+1}/46 {name}'):
   assert all(sha(p)==h for p,h in files.items())
   if path.exists():c=read(path);assert c['identity']==ident and c['key']==name
   else:
    steps=[]
    for fraction in identity['fd_fractions']:
     h=float(fraction*scale[col]);pair=[]
     for sign in [-1,1]:
      theta=nominal.copy();theta[col]+=sign*h;pair.append(native(f'c{col}-h{fraction}-s{sign}',theta))
     fd=(pair[1]-pair[0])/(2*h);error=float(max(abs(fd-jac[:,col])*scale[col]/den));steps.append(dict(step=h,native_fd=fd.tolist(),pure_ad=jac[:,col].tolist(),scaled_error=error));save(out/f'coordinate-{col}-h{fraction}.json',dict(identity=ident,key=name,**steps[-1]));print({'coordinate':col+1,'key':name,'fraction':fraction,'error':error},flush=True);assert error<identity['gradient_gate']
    c=dict(identity=ident,key=name,column=col,steps=steps);save(path,c)
   checks.append(c);save(out/'progress.json',dict(completed=len(checks),checks=checks))
  time.sleep(2)
 save(out/'summary.json',dict(passed=True,scope=identity['scope'],coordinates=46,native_fd_steps=92,maximum_native_fd=max(s['scaled_error'] for c in checks for s in c['steps']),value_refinement=vr,gradient_refinement=refine,native_agreement=agreement,raw_gradients_remain_unqualified=True,checks=checks))
if __name__=='__main__':main()
