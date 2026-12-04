#!/usr/bin/env python3
"""Checkpointed RPA-on/no-Coulomb fixed-state native XML qualification."""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_nieves_medium as model,nuclear_qel_com as com,nuclear_general as n,free_weak as w
from validate_nuclear_histogram_quadrature import slot,save
from validate_nuclear_smith_moniz import verify_xml_namespace
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-nieves';GENIE=Path('/Users/pbarham/opt/genie-dev')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true');a=ap.parse_args();out=a.output.resolve();pilot=BASE/'medium-pilot-v2'
 assert read(pilot/'summary.json')['passed'];prior=read(pilot/'identity.json');assert all(sha(p)==h for p,h in prior['files'].items()) and all(sha(p)==h for p,h in prior['external'].items());verify_xml_namespace(GENIE/'config',prior['external'])
 build=read(pilot/'build.json');binary=ROOT/'out/reference/nuclear_nieves_medium';assert sha(binary)==build['binary_sha256'] and all(sha(p)==h for p,h in build['sources'].items())
 meta,*allrows=[json.loads(line) for line in (pilot/'pauli-1.jsonl').read_text().splitlines()];rows=[r for r in allrows if r['energy']==8 and r['cosine']==.6];assert len(rows)==72 and all(r['value']>0 for r in rows)
 parameters={k:float(v['value']) for group in ('elastic_registry','axial_registry','registry') for k,v in meta[group].items() if k in w.cc_parameter_keys()};assert set(parameters)==set(w.cc_parameter_keys());keys=tuple(parameters);x=np.array([parameters[k] for k in keys])
 def provenance(m,data,values):
  reg=m['registry'];ff=m['ff_registry']
  assert reg['RPA']['value'] is True and reg['Coulomb']['value'] is False and reg['PrintDebugData']['value'] is False and reg['DoPauliBlocking']['value'] is True and 'QvalueShifterAlg' not in reg
  assert reg['FormFactorsAlg']['value']==dict(name='genie::LwlynSmithFFCC',config='Dipole')
  assert ff['ElasticFormFactorsModel']['value']==dict(name='genie::BBA07ELFormFactorsModel',config='Default') and ff['AxialFormFactorModel']['value']==dict(name='genie::DipoleAxialFormFactorModel',config='Default') and ff['UseElFFTransverseEnhancement']['value'] is False
  assert m['lindhard_lfg_empty_target'] is True and m['lindhard_table_name']=='inactive' and m['nuclear_registry']['NuclearModel']['value']==dict(name='genie::LocalFGM',config='Default')
  assert reg['PauliBlockerAlg']['value']==dict(name='genie::PauliBlocker',config='Default') and m['native_small']==model.NATIVE_SMALL
  resolved={k:float(v['value']) for group in ('elastic_registry','axial_registry','registry') for k,v in m[group].items() if k in keys};assert all(resolved[k]==values[i] for i,k in enumerate(keys))
  for r,base in zip(data,rows):
   for key in ('probe','a','z','energy','momentum','removal_input','radius','cosine','phi','binding_mode'):assert r[key]==base[key]
   assert r['assume_free']==(r['binding_mode']=='OnShell')
   target=n.Target(r['a'],r['z'],r['probe']>0);final=n.Target(r['a'],r['z'],r['probe']<0)
   initial_kf=float(n.local_fermi_momentum(r['radius'],target,hbarc=m['pauli_hbarc']));final_kf=float(n.local_fermi_momentum(r['radius'],final,hbarc=m['pauli_hbarc']))
   assert abs(initial_kf/r['lindhard_kf_initial']-1)<3e-13 and abs(final_kf/r['lindhard_kf_final']-1)<3e-13
   for key in ('nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf','lindhard_kf_initial','lindhard_kf_final'):assert r[key]==base[key]
 sources={**prior['files'],str(Path(__file__)):sha(__file__),str(pilot/'summary.json'):sha(pilot/'summary.json'),str(pilot/'pauli-1.jsonl'):sha(pilot/'pauli-1.jsonl')}
 identity=dict(files=sources,external=prior['external'],build=build,parameters=parameters,steps=[1e-4,3e-5],value_gate=3e-11,gradient_gate=3e-6,scope='72 C12/Ar40/Pb208 six-flavor E8 cosine.6 fixed-state points, two momenta and UseNuclearModel/OnShell, Pauli on, RPA on/Coulomb off, no QvalueShifter, all42 FF/model XML; no state derivative/average/integral claim')
 if out.exists():assert a.resume and read(out/'identity.json')==identity
 else:out.mkdir(parents=True);save(out/'identity.json',identity)
 ident=sha(out/'identity.json');states=[com.State(*(jnp.asarray(r[k]) for k in ('momentum','removal_input','nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf'))) for r in rows]
 def evaluate(v):
  p=dict(zip(keys,v));out=[]
  for r,state in zip(rows,states):
   spec=com.Spec(n.Target(r['a'],r['z'],r['probe']>0),r['probe'],r['binding_mode'],True)
   out.append(model.differential(p,state,spec,r['energy'],r['cosine'],r['phi'],radius=r['radius'],hbarc=meta['pauli_hbarc'],gf=meta['gf'],pion_mass=meta['pion_mass'],q2_min=meta['q2_min']).values[0])
  return jnp.stack(out)
 with slot('Nieves fixed-state all42 XML derivatives'):
  provenance(meta,rows,x);path=out/'pure.json'
  if path.exists():pure=read(path);assert pure['identity']==ident
  else:
   start=time.monotonic();v=np.asarray(jax.jit(evaluate)(jnp.array(x)));jac=np.asarray(jax.jit(jax.jacfwd(evaluate))(jnp.array(x)));assert np.isfinite(v).all() and np.isfinite(jac).all();pure=dict(identity=ident,values=v.tolist(),jacobian=jac.tolist(),seconds=time.monotonic()-start);save(path,pure)
  expected=np.array([r['value'] for r in rows]);denom=np.maximum(abs(expected),1e-28);error=float(np.max(abs(np.asarray(pure['values'])-expected)/denom));assert error<identity['value_gate'];jac=np.asarray(pure['jacobian'])
 time.sleep(2)
 content=''.join(' '.join(map(str,(r['probe'],r['a'],r['z'],r['energy'],*r['momentum'],r['removal_input'],r['radius'],r['cosine'],r['phi'],r['binding_mode'])))+'\n' for r in rows)
 checks=[]
 for i,key in enumerate(keys):
  done=out/f'coordinate-{i:02d}.json'
  if done.exists():r=read(done);assert r['identity']==ident and all(sha(p)==h for p,h in r['files'].items());checks.extend(r['checks']);continue
  with slot(f'Nieves native XML {i+1}/{len(keys)} {key}'):
   assert all(sha(p)==h for p,h in sources.items());records=[];files=[];scale=max(abs(x[i]),.01)
   for fraction in identity['steps']:
    h=fraction*scale;pair=[]
    for sign in (-1,1):
     folder=out/f'coordinate-{i:02d}-h{fraction:g}-s{sign}';folder.mkdir(exist_ok=True);request=folder/'request.txt';output=folder/'native.jsonl';receipt=folder/'receipt.json'
     if request.exists():assert request.read_text()==content
     else:request.write_text(content)
     changed=x.copy();changed[i]+=sign*h;command=[str(binary),str(request),str(output),'1',f'{key}={changed[i]}']
     if receipt.exists():
      rec=read(receipt);assert rec['command']==command and sha(request)==rec['request_sha256'] and sha(output)==rec['output_sha256'];assert all(sha(p)==v for p,v in rec['images'].items())
     else:
      assert not output.exists();start=time.monotonic()
      with (folder/'native.log').open('w') as log:r=subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT)
      r.check_returncode();m=json.loads(output.read_text().splitlines()[0]);save(receipt,dict(command=command,request_sha256=sha(request),output_sha256=sha(output),seconds=time.monotonic()-start,images={p:sha(p) for p in m['loaded_images'] if Path(p).is_file()}))
     m,*data=map(json.loads,output.read_text().splitlines());assert len(data)==72;provenance(m,data,changed);pair.append(np.array([r['value'] for r in data]));files.extend((request,output,receipt))
    fd=(pair[1]-pair[0])/(2*h);err=float(np.max(abs(fd-jac[:,i])*scale/denom));record=dict(key=key,step=h,scaled_error=err,native_fd=fd.tolist(),analytic=jac[:,i].tolist());save(out/f'coordinate-{i:02d}-h{fraction:g}-comparison.json',record);assert err<identity['gradient_gate'],record;records.append(record)
   save(done,dict(identity=ident,checks=records,files={str(p):sha(p) for p in files}));checks.extend(records);save(out/'progress.json',dict(completed=i+1,required=len(keys),maximum_scaled_native_fd=max(r['scaled_error'] for r in checks)));print({'key':key,'completed':i+1,'maximum_scaled':max(r['scaled_error'] for r in records)},flush=True)
  time.sleep(2)
 save(out/'summary.json',dict(passed=True,scope=identity['scope'],points=len(rows),coordinates=len(keys),two_step_checks=len(checks),maximum_value_relative=error,maximum_scaled_native_fd=max(r['scaled_error'] for r in checks),state_derivatives_or_integrals_qualified=False))
if __name__=='__main__':main()
