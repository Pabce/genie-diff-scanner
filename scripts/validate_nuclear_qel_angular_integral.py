#!/usr/bin/env python3
"""Checkpointed native angular totals and moving-state/XML derivatives.

The shared lock is released between coordinate batches. Cached native outputs
require matching request, linked image, binary, source and XML identities.
"""
import argparse,contextlib,fcntl,hashlib,json,os,subprocess,time,threading,shutil
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_qel_angular_integral as ai,nuclear_qel_com as q,nuclear_general as n,free_weak as w
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev');sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(path,data):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)
@contextlib.contextmanager
def slot(label):
 with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
  stop=threading.Event();start=time.monotonic()
  def pulse():
   while not stop.wait(20):print(label+f': waiting or active {time.monotonic()-start:.0f}s; completed batches checkpointed',flush=True)
  worker=threading.Thread(target=pulse,daemon=True);worker.start();print(label,flush=True)
  try:fcntl.flock(lock,fcntl.LOCK_EX);yield
  finally:stop.set();worker.join()
 time.sleep(.1)
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',required=True,type=Path);ap.add_argument('--resume',action='store_true');ap.add_argument('--max-xml',type=int);ap.add_argument('--reuse-native-from',type=Path);args=ap.parse_args();out=args.output.resolve()
 if any(os.environ.get(k) for k in ('GXMLPATH','GENIE_REWEIGHT','GENIE_PDG_TABLE')):ap.error('Unset native overrides')
 base=ROOT/'audit/full-port-execution-2026-10-31/nuclear-qel-com/points-v3';prior=json.loads((base/'identity.json').read_text());binary=ROOT/'out/reference/nuclear_qel_angular_integral';build=json.loads((ROOT/'out/reference/nuclear-qel-angular-integral-build.json').read_text())
 assert build['source_sha256']==sha(ROOT/'reference/nuclear_qel_angular_integral.cxx') and build['header_sha256']==sha(ROOT/'reference/nuclear_qel_angular_native.h') and build['binary_sha256']==sha(binary)
 for group in ('xml','pdg'):
  for p,h in prior[group].items():assert sha(p)==h
 sources=[ROOT/f'src/genie_diff_scanner/models/{name}.py' for name in ('nuclear_qel_angular_integral','nuclear_qel_angles','nuclear_qel_com','nuclear_general','free_weak','free_weak_com','elastic_form_factors')]+[ROOT/'src/genie_diff_scanner/core/contracts.py',ROOT/'reference/catalogue_json.h',Path(__file__)]
 identity={**prior,'build':build,'genie_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=GENIE,text=True).strip(),'sources':{**{p:h for p,h in prior['sources'].items() if str(GENIE) in p},**{str(p):sha(p) for p in sources}},'scope':'Fixed nuclear-state native angular total; not nuclear-state average or event sampler','native_relative_tolerances':[1e-8,1e-10],'orders':[32,64]}
 assert identity['genie_commit']=='b230cbdd6b35bedcd0725cd0962a9ff57d58d695'
 for p,h in identity['sources'].items():assert sha(p)==h
 if out.exists():
  if not args.resume or json.loads((out/'identity.json').read_text())!=identity:ap.error('Fresh output or identical resume required')
 else:out.mkdir(parents=True);save(out/'identity.json',identity)
 seed=args.reuse_native_from.resolve() if args.reuse_native_from else None
 if seed:
  old=json.loads((seed/'identity.json').read_text())
  for key in ('build','genie_commit','xml','pdg'):assert old[key]==identity[key]
  for path,digest in old['sources'].items():
   if str(GENIE) in path:assert identity['sources'][path]==digest
 def native(label,rows,tolerance=1e-10,overrides=()):
  request=out/f'{label}.txt';request.write_text(''.join(' '.join(map(str,row))+'\n' for row in rows));dest=out/f'{label}.jsonl';receipt=out/f'{label}.receipt.json';command=[str(binary),str(request),str(dest),'1',str(tolerance),*overrides]
  if seed and not receipt.exists() and (seed/receipt.name).exists():
   old=json.loads((seed/receipt.name).read_text());assert old['request_sha256']==sha(request) and old['output_sha256']==sha(seed/dest.name) and old['command'][0]==command[0] and old['command'][3:]==command[3:];assert all(sha(p)==h for p,h in old['images'].items())
   shutil.copyfile(seed/dest.name,dest);shutil.copyfile(seed/f'{label}.log',out/f'{label}.log');save(receipt,{**old,'command':command,'reused_from':str(seed)})
  if receipt.exists():
   rec=json.loads(receipt.read_text());assert rec['command']==command and rec['request_sha256']==sha(request) and rec['output_sha256']==sha(dest);assert all(sha(p)==h for p,h in rec['images'].items())
  else:
   assert not dest.exists(),'Unreceipted output preserved'
   start=time.monotonic()
   with (out/f'{label}.log').open('w') as log:subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
   meta=json.loads(dest.read_text().splitlines()[0]);save(receipt,dict(command=command,request_sha256=sha(request),output_sha256=sha(dest),seconds=time.monotonic()-start,images={p:sha(p) for p in meta['loaded_images'] if Path(p).is_file()}))
  result=[json.loads(line) for line in dest.read_text().splitlines()];assert len(result)==len(rows)+1
  if any(r['integration_failures']!=0 or not np.isfinite(r['value']) for r in result[1:]):save(out/'native-failure.json',dict(label=label,rows=result[1:]));raise AssertionError('Native adaptive projection failed')
  return result
 source=base/'pauli-1.jsonl';rec=json.loads((base/'pauli-1.receipt.json').read_text());assert sha(source)==rec['output_sha256'];assert all(sha(p)==h for p,h in rec['images'].items());records=[json.loads(line) for line in source.read_text().splitlines()]
 cases=[r for r in records[1:] if r['cosine']==.2 and r['momentum'][0]>.1 and ((r['a']==12 and abs(r['probe'])==14) or r['binding_mode']=='UseNuclearModel')]
 def input_row(r):return [r['probe'],r['a'],r['z'],r['energy'],*r['momentum'],r['removal_input'],r['radius'],r['cosine'],r['phi'],r['binding_mode']]
 inputs=[input_row(r) for r in cases]
 with slot('Angular totals: native refinement and standalone 32/64 rules'):
  rough=native('baseline-1e-08',inputs,1e-8);fine=native('baseline-1e-10',inputs);meta=fine[0];params={k:float(v['value']) for name in ('elastic_registry','axial_registry','registry') for k,v in meta[name].items() if k in w.cc_parameter_keys()};keys=w.cc_parameter_keys();contexts=[];values=[];saved_values=json.loads((out/'values-progress.json').read_text()) if (out/'values-progress.json').exists() else []
  for index,row in enumerate(fine[1:]):
   state=q.State(*(jnp.asarray(row[key]) for key in ('momentum','removal_input','nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf')));spec=q.Spec(n.Target(row['a'],row['z'],row['probe']>0),row['probe'],row['binding_mode']);contexts.append((row,state,spec));rule_values=[]
   if index<len(saved_values):
    previous=saved_values[index];assert previous['case']==index and previous['probe']==row['probe'] and previous['binding_mode']==row['binding_mode'] and previous['native']==row['value'] and previous['orders']==[32,64]
    values.append(previous);print('Angular value checkpoint reused',index+1,flush=True);continue
   for order in (32,64):rule_values.append(float(jax.jit(lambda p:ai.integral(p,state,spec,row['energy'],order=order,phi_order=order).total)(params)))
   denominator=max(abs(row['value']),1e-25);native_change=abs(rough[index+1]['value']-row['value'])/denominator;refinement=abs(rule_values[1]-rule_values[0])/denominator;error=abs(rule_values[1]-row['value'])/denominator
   if native_change>3e-7 or refinement>3e-7 or error>1e-8:save(out/'value-failure.json',dict(index=index,native_change=native_change,refinement=refinement,error=error));raise AssertionError('Angular value/refinement gate failed')
   values.append(dict(case=index,a=row['a'],probe=row['probe'],binding_mode=row['binding_mode'],orders=[32,64],values=rule_values,native=row['value'],native_relative_refinement=native_change,relative_refinement=refinement,max_relative_error=error));save(out/'values-progress.json',values);print('Angular value',index+1,'/',len(cases),row['probe'],row['binding_mode'],'native error',error,flush=True)
 selected=[i for i,(r,_,_) in enumerate(contexts) if r['a']==12 and r['probe'] in (14,-14,16) and r['binding_mode']=='UseNuclearModel'];selected_inputs=[inputs[i] for i in selected];small=[contexts[i] for i in selected];base_values=np.array([r['value'] for r,_,_ in small])
 with slot('Angular XML derivatives: standalone rule refinement'):
  def evaluate(p,order):return jnp.stack([ai.integral(p,state,spec,r['energy'],order=order,phi_order=order).total for r,state,spec in small])
  checkpoint=out/'xml-jacobian.json'
  if checkpoint.exists():
   saved=json.loads(checkpoint.read_text());assert saved['parameters']==params and saved['selected_cases']==selected and saved['native_values']==base_values.tolist()
   jac={k:jnp.array(v) for k,v in saved['fine'].items()};coarse={k:jnp.array(v) for k,v in saved['coarse'].items()};assert set(jac)==set(keys)
   print('Angular XML Jacobian checkpoint reused',flush=True)
  else:
   coarse=jax.jit(jax.jacfwd(lambda p:evaluate(p,32)))(params);jac=jax.jit(jax.jacfwd(lambda p:evaluate(p,64)))(params)
   save(checkpoint,dict(parameters=params,selected_cases=selected,native_values=base_values.tolist(),fine={k:np.array(v).tolist() for k,v in jac.items()},coarse={k:np.array(v).tolist() for k,v in coarse.items()}))
  grad_ref={key:float(np.max(abs(np.array(jac[key])-np.array(coarse[key]))*max(1.,abs(params[key]))/np.maximum(abs(base_values),1e-25))) for key in keys};save(out/'xml-refinement.json',grad_ref)
  if max(grad_ref.values())>3e-6:raise AssertionError('XML derivative rule refinement failed')
 checks=[]
 for index,key in enumerate(keys):
  if args.max_xml is not None and index>=args.max_xml:break
  with slot(f'Angular XML {index+1}/{len(keys)} {key}'):
   records=[];scale=max(1.,abs(params[key]));ad=np.array(jac[key])
   for relative in (1e-4,3e-5):
    h=relative*scale;pair=[]
    for sign in (-1,1):
     output=native(f'xml-{index}-{relative}-{sign}',selected_inputs,overrides=[f'{key}={params[key]+sign*h:.17g}']);resolved={k:float(v['value']) for name in ('elastic_registry','axial_registry','registry') for k,v in output[0][name].items() if k in keys};assert resolved[key]!=params[key];pair.append(np.array([r['value'] for r in output[1:]]))
    fd=(pair[1]-pair[0])/(2*h);error=float(np.max(abs(ad-fd)/np.maximum(np.maximum(abs(fd),abs(base_values)/scale),1e-25)))
    if error>3e-6:save(out/'xml-failure.json',dict(key=key,step=h,ad=ad.tolist(),native_fd=fd.tolist(),scaled_error=error));raise AssertionError('Angular XML native FD failed')
    records.append(dict(step=h,ad=ad.tolist(),native_fd=fd.tolist(),max_scaled_error=error))
   checks.append(dict(key=key,steps=records));save(out/'xml-progress.json',checks);print('Angular XML complete',index+1,key,'error',max(r['max_scaled_error'] for r in records),flush=True)
 # Radius updates use the actual native LocalFGM and Pauli conversion constants.
 geo=[];geometry_functions=[];geovectors=[]
 with slot('Angular moving-state derivative rule refinement'):
  saved_geo=json.loads((out/'geometry-refinement.json').read_text()) if (out/'geometry-refinement.json').exists() else []
  for geo_index,(row,state,spec) in enumerate(small):
   def make_function(state,spec,order):
    def fn(v):
     initial=spec.target;final=n.Target(initial.a,initial.z,not initial.neutron)
     modified=state._replace(momentum=v[:3],removal=v[3],kf_initial=n.local_fermi_momentum(v[5],initial,hbarc=meta['local_hbarc']),kf_final=n.local_fermi_momentum(v[5],final,hbarc=meta['local_hbarc']),pauli_kf=n.local_fermi_momentum(v[5],final,hbarc=meta['pauli_hbarc']))
     return ai.integral(params,modified,spec,v[4],order=order,phi_order=order).total
    return fn
   v=jnp.array([*row['momentum'],row['removal_input'],row['energy'],row['radius']])
   if geo_index<len(saved_geo):
    previous=saved_geo[geo_index];assert previous['probe']==row['probe'];geo.append(previous);geometry_functions.append(np.array(previous['gradient']));geovectors.append(np.array(v));print('Angular moving-state Jacobian checkpoint reused',geo_index+1,flush=True);continue
   fn=make_function(state,spec,64);np.testing.assert_allclose(fn(v),row['value'],rtol=1e-8,atol=1e-25);g=np.array(jax.jit(jax.grad(fn))(v));coarse_g=np.array(jax.jit(jax.grad(make_function(state,spec,32)))(v));change=float(np.max(abs(g-coarse_g)*np.maximum(abs(np.array(v)),1.)/max(abs(row['value']),1e-25)));geo.append(dict(probe=row['probe'],gradient=g.tolist(),max_scaled_refinement=change));assert change<3e-6;geometry_functions.append(g);geovectors.append(np.array(v));save(out/'geometry-refinement.json',geo)
  save(out/'geometry-refinement.json',geo)
 geometry=[];names=('px','py','pz','removal','energy','radius');slots=(4,5,6,7,3,8)
 for coordinate,name in enumerate(names):
  with slot('Angular moving-state native FD '+name):
   rows=[];jobs=[]
   for index,(r,_,_) in enumerate(small):
    for h in (1e-5,3e-6):
     ids=[]
     for sign in (-1,1):
      new=list(selected_inputs[index]);new[slots[coordinate]]+=sign*h;ids.append(len(rows));rows.append(new)
     jobs.append((index,h,ids))
   output=native('geometry-'+name,rows)[1:]
   for index,h,ids in jobs:
    fd=(output[ids[1]]['value']-output[ids[0]]['value'])/(2*h);ad=geometry_functions[index][coordinate];scale=max(1.,abs(geovectors[index][coordinate]));error=float(abs(ad-fd)/max(abs(fd),abs(base_values[index])/scale,1e-25))
    if error>5e-5:save(out/'geometry-failure.json',dict(case=index,coordinate=name,step=h,ad=float(ad),native_fd=fd,scaled_error=error));raise AssertionError('Angular moving-state FD failed')
    geometry.append(dict(case=index,coordinate=name,step=h,ad=float(ad),native_fd=fd,scaled_error=error))
   save(out/'geometry-progress.json',geometry);print('Angular moving-state complete',name,flush=True)
 for p,h in identity['sources'].items():assert sha(p)==h,'Processing source changed'
 save(out/'summary.json',dict(passed=True,scope=identity['scope'],value_cases=len(cases),max_value_relative_error=max(r['max_relative_error'] for r in values),max_value_refinement=max(r['relative_refinement'] for r in values),complete_xml=len(checks)==len(keys),xml_coordinates=len(checks),xml_steps=2,xml_fixed_states=len(small),max_xml_scaled_error=max(r['max_scaled_error'] for c in checks for r in c['steps']),max_xml_refinement=max(grad_ref.values()),geometry_coordinates=6,geometry_comparisons=len(geometry),max_geometry_scaled_error=max(r['scaled_error'] for r in geometry),max_geometry_refinement=max(r['max_scaled_refinement'] for r in geo),nuclear_average_qualified=False))
if __name__=='__main__':main()
