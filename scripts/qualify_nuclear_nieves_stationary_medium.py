#!/usr/bin/env python3
"""Bounded actual-provider stationary RPA all-control integral qualification.

Native direct integral FD is independent adaptive cosine, while pure live
Lindhard interfaces are integrated in logarithmic Q2. Every phase checkpoints.
"""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,time
import numpy as np
from validate_nuclear_histogram_quadrature import slot,save
from validate_nuclear_smith_moniz import verify_xml_namespace
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-nieves-stationary-medium';GENIE=Path('/Users/pbarham/opt/genie-dev')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())
def evaluate(theta,identity,order):
 import jax.numpy as jnp
 from genie_diff_scanner.models import nuclear_nieves_stationary_medium as m,nuclear_qel_com as com,nuclear_general as n
 keys=identity['keys'][:42];p=dict(zip(keys,theta[:42]));meta=identity['meta'];outcomes=[]
 for row in identity['rows']:
  state=m.State(*(jnp.asarray(row[k]) for k in ['removal_input','nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf']))
  target=n.Target(12,6,row['probe']>0);spec=com.Spec(target,row['probe'],'UseNuclearModel',True)
  kfp,kfn,er,e,radius=theta[42:];table={int(k):tuple(v) for k,v in meta['table_entries'].items()};table[1000060120]=(kfp,kfn)
  # Native PauliBlocker follows the global model, independent of Nieves' BR
  # IntegralNuclearModel selector. Its actual global LFG branch is asserted.
  pauli=n.local_fermi_momentum(radius,n.Target(12,6,not target.neutron),hbarc=meta['pauli_hbarc'])
  result=m.integral(p,state._replace(removal=er,pauli_kf=pauli),spec,e,radius=radius,local_branch=False,table=table,order=order,hbarc=meta['pauli_hbarc'],gf=meta['gf'],pion_mass=meta['pion_mass'],q2_min=meta['q2_min'])
  outcomes.append(result)
 return jnp.stack([r.values[0] for r in outcomes]),jnp.stack([r.value_status[0] for r in outcomes])
def pure_worker(out,order):
 import jax
 jax.config.update('jax_enable_x64',True)
 import jax.numpy as jnp
 identity=read(out/'identity.json');assert all(sha(p)==h for p,h in identity['files'].items());start=time.monotonic();theta=jnp.asarray(identity['nominal'])
 value,status=jax.jit(lambda t:evaluate(t,identity,order))(theta);print('RPA stationary value/status complete; compiling reverse Jacobian',order,flush=True)
 jac=jax.jit(jax.jacrev(lambda t:evaluate(t,identity,order)[0]))(theta);jax.block_until_ready((value,status,jac))
 assert np.isfinite(value).all() and np.isfinite(jac).all() and np.all(np.asarray(status)<=1)
 save(out/f'pure-order{order}.json',dict(identity=sha(out/'identity.json'),order=order,values=np.asarray(value).tolist(),statuses=np.asarray(status).tolist(),jacobian=np.asarray(jac).tolist(),seconds=time.monotonic()-start));print('RPA stationary Jacobian checkpointed',order,flush=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true');ap.add_argument('--pure-worker',type=int);args=ap.parse_args();out=args.output.resolve()
 if args.pure_worker is not None:return pure_worker(out,args.pure_worker)
 pilot=BASE/'pilot-v2';assert read(pilot/'summary.json')['passed'];prior=read(pilot/'identity.json');assert all(sha(p)==h for p,h in prior['files'].items()) and all(sha(p)==h for p,h in prior['external'].items());verify_xml_namespace(GENIE/'config',prior['external'])
 native_path=pilot/'profile-1/tolerance-1/native.jsonl';meta,*rows=map(json.loads,native_path.read_text().splitlines());assert len(rows)==2
 from genie_diff_scanner.models import free_weak as w
 keys=tuple(w.cc_parameter_keys());params={k:float(v['value']) for group in ['registry','elastic_registry','axial_registry'] for k,v in meta[group].items() if k in keys};assert set(params)==set(keys)
 names=(*keys,'KF@1000060120:p','KF@1000060120:n','removal','energy','radius');nominal=np.array([params[k] for k in keys]+meta['table_entries']['1000060120']+[.025,2.,1.3]);scales=np.maximum(abs(nominal),1e-3);scales[-3]=.1
 build_path=ROOT/'out/reference/nuclear-nieves-stationary-medium-xml-build.json';build=read(build_path);binary=ROOT/'out/reference/nuclear_nieves_stationary_medium_xml';assert sha(binary)==build['binary_sha256'] and all(sha(p)==h for p,h in build['sources'].items())
 paths=[Path(__file__),pilot/'summary.json',native_path,build_path,BASE/'pauli-provenance-v1/source-bridge.json']
 identity=dict(files={**prior['files'],**{str(p):sha(p) for p in paths}},external=prior['external'],build=build,keys=names,nominal=nominal.tolist(),scales=scales.tolist(),orders=[64,128],native_tolerance=1e-10,fd_fractions=[1e-4,3e-5],kf_fd_fractions=[1e-6,3e-7],value_gate=3e-7,gradient_gate=3e-6,meta=meta,rows=rows,scope='C12 E2 nu_mu/anti_nu_mu zero momentum, BR/Default ordered Lindhard, actual global LFG Pauli on, RPA on, Er.025/r1.3/UseNuclearModel; Coulomb/Qshift/debug off. All47 refined partials/direct native two-step integrals, bounded unchanged veto/log topology. No nuclear average, owning total or generic active-root derivative promotion.')
 if out.exists():assert args.resume and read(out/'identity.json')==json.loads(json.dumps(identity))
 else:out.mkdir(parents=True);save(out/'identity.json',identity)
 ident=sha(out/'identity.json');pure=[]
 for order in identity['orders']:
  path=out/f'pure-order{order}.json'
  with slot(f'Stationary RPA all47 pure value/Jacobian order{order}'):
   if not path.exists():
    with (out/f'pure-order{order}.stdout').open('w') as log:r=subprocess.run([str(ROOT/'.venv/bin/python'),str(Path(__file__)), '--output',str(out),'--pure-worker',str(order)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=300)
    r.check_returncode()
   record=read(path);assert record['identity']==ident and np.isfinite(record['values']).all() and np.isfinite(record['jacobian']).all();pure.append(record)
  time.sleep(2);print({'pure_order':order,'seconds':record['seconds'],'values':record['values']},flush=True)
 values=np.array(pure[-1]['values']);jac=np.array(pure[-1]['jacobian']);den=np.maximum(abs(values),1e-28);refine=float(np.max(abs(jac-np.array(pure[0]['jacobian']))*scales/den[:,None]));vr=float(np.max(abs(values-np.array(pure[0]['values']))/den));save(out/'refinement.json',dict(value=vr,gradient=refine));assert refine<identity['gradient_gate'] and vr<identity['value_gate']
 def native(label,theta):
  d=out/'native'/label;d.mkdir(parents=True,exist_ok=True);request=d/'request.txt';output=d/'native.jsonl';receipt=d/'receipt.json';content=''.join(f'{row["probe"]} 12 6 {theta[-2]:.17g} 0 0 0 {theta[-3]:.17g} {theta[-1]:.17g} .6 .71 UseNuclearModel\n' for row in rows)
  if request.exists():assert request.read_text()==content
  else:request.write_text(content)
  overrides={name:float(theta[i]) for i,name in enumerate(names[:44]) if theta[i]!=nominal[i]};command=[str(binary),str(request),str(output),'1','1','VertexGenerator','1.4','1.','0.','BR','Default','0',str(identity['native_tolerance'])]+[f'{k}={v:.17g}' for k,v in sorted(overrides.items())]
  if receipt.exists():
   r=read(receipt);assert r['command']==command and r['request_sha256']==sha(request) and r['output_sha256']==sha(output) and all(sha(p)==h for p,h in r['images'].items())
  else:
   assert not output.exists();start=time.monotonic()
   with (d/'native.log').open('w') as log:run=subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT,timeout=30)
   run.check_returncode();header=json.loads(output.read_text().splitlines()[0]);save(receipt,dict(command=command,request_sha256=sha(request),output_sha256=sha(output),seconds=time.monotonic()-start,images={p:sha(p) for p in header['loaded_images'] if Path(p).is_file()}))
  header,*actual_rows=map(json.loads,output.read_text().splitlines());actual={k:float(v['value']) for g in ['registry','elastic_registry','axial_registry'] for k,v in header[g].items() if k in keys};assert actual==dict(zip(keys,theta[:42])) and header['table_entries']['1000060120']==theta[42:44].tolist()
  assert header['provider']=='genie::FGMBodekRitchie' and header['provider_config']=='Default' and header['lindhard_table_name']=='Default' and header['resolved_rpa'] and header['resolved_pauli'] and not any(header[k] for k in ['resolved_coulomb','print_debug_data','lindhard_lfg_empty_target'])
  assert header['pauli_global_provider']=='genie::LocalFGM' and header['pauli_global_config']=='Default' and header['pauli_lfg_empty_target']
  for original,row in zip(rows,actual_rows):
   assert row['probe']==original['probe'] and row['a']==12 and row['z']==6 and row['momentum']==[0,0,0] and row['binding_mode']=='UseNuclearModel' and row['removal_input']==theta[-3] and row['energy']==theta[-2] and row['radius']==theta[-1] and not row['assume_free'] and row['selected_shift']==0
   assert row['lindhard_kf_initial']==theta[43 if row['probe']>0 else 42] and row['lindhard_kf_final']==theta[42 if row['probe']>0 else 43]
   # Independent closed C12 MHO density readback, including native rounded
   # density normalization, avoids importing a production resolver here.
   r=theta[-1];aa=1.69;alpha=1.08;t=(r/aa)**2;rho=(1+alpha*t)*np.exp(-t)/((5.568+8.353*alpha)*aa**3);expected=(3*np.pi**2*6*rho)**(1/3)*header['pauli_hbarc']
   assert abs(row['pauli_kf']-expected)<3e-15
   assert row['angular_status']==0 and row['angular_integral']>0 and np.isfinite(row['angular_integral']) and row['relative_tolerance']==identity['native_tolerance']
   assert abs(row['value']-row['public_bridge'])/max(abs(row['value']),1e-28)<3e-12
  return np.array([r['angular_integral'] for r in actual_rows])
 with slot('Stationary RPA refined native nominal'):
  fine=native('nominal',nominal);agreement=float(max(abs(fine-values)/den));native_refine=float(max(abs(fine-np.array([r['angular_integral'] for r in rows]))/den));save(out/'nominal.json',dict(native=fine.tolist(),pure=values.tolist(),agreement=agreement,native_refinement=native_refine));assert max(agreement,native_refine)<identity['value_gate']
 time.sleep(2);checks=[]
 for col,name in enumerate(names):
  path=out/f'coordinate-{col}.json'
  with slot(f'Stationary RPA direct integrated XML/geometry {col+1}/47 {name}'):
   assert all(sha(p)==h for p,h in identity['files'].items())
   if path.exists():c=read(path);assert c['identity']==ident and c['key']==name
   else:
    steps=[]
    for fraction in identity['kf_fd_fractions'] if col in (42,43) else identity['fd_fractions']:
     h=float(fraction*scales[col]);pair=[]
     for sign in [-1,1]:
      theta=nominal.copy();theta[col]+=sign*h;pair.append(native(f'c{col}-h{fraction}-s{sign}',theta))
     fd=(pair[1]-pair[0])/(2*h);error=float(max(abs(fd-jac[:,col])*scales[col]/den));steps.append(dict(step=h,native_fd=fd.tolist(),pure_ad=jac[:,col].tolist(),scaled_error=error));save(out/f'coordinate-{col}-h{fraction}.json',dict(identity=ident,key=name,**steps[-1]));print({'coordinate':col+1,'key':name,'fraction':fraction,'error':error},flush=True);assert error<identity['gradient_gate']
    c=dict(identity=ident,key=name,column=col,steps=steps);save(path,c)
   checks.append(c);save(out/'progress.json',dict(completed=len(checks),checks=checks))
  time.sleep(2)
 save(out/'summary.json',dict(passed=True,scope=identity['scope'],coordinates=47,native_fd_steps=94,maximum_native_fd=max(s['scaled_error'] for c in checks for s in c['steps']),value_refinement=vr,gradient_refinement=refine,native_agreement=agreement,raw_gradients_remain_unqualified=True,topology_proof_pending=True,checks=checks))
if __name__=='__main__':main()
