#!/usr/bin/env python3
"""Selected native Fermi-table XML cells and a live radius partial."""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_nieves_fermi as model
from genie_diff_scanner.models.nuclear_general import Target
from validate_nuclear_histogram_quadrature import slot,save
from validate_nuclear_smith_moniz import verify_xml_namespace
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-nieves-fermi';GENIE=Path('/Users/pbarham/opt/genie-dev')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())
FIELDS=('density','central_density','kf_initial','kf_final','symmetric_kf')


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true');args=ap.parse_args();out=args.output.resolve();pilot=BASE/'pilot-v1'
 assert read(pilot/'summary.json')['passed'];prior=read(pilot/'identity.json');assert all(sha(p)==h for p,h in prior['files'].items()) and all(sha(p)==h for p,h in prior['external'].items());verify_xml_namespace(GENIE/'config',prior['external'])
 binary=ROOT/'out/reference/nuclear_nieves_fermi';assert sha(binary)==prior['build']['binary_sha256'] and all(sha(p)==h for p,h in prior['build']['sources'].items())
 sources={**prior['files'],str(Path(__file__)):sha(__file__),str(pilot/'summary.json'):sha(pilot/'summary.json')}
 cases=[[a,z,sign,q,dq,.939] for a,z in ((12,6),(40,18),(208,82)) for sign in (1,-1) for q,dq in ((.005,.05),(.06,.35),(.2,.6))]
 profiles={}
 for name in ('Default','SuSA'):
  path=pilot/f'BR-{name}/native.jsonl';sources[str(path)]=sha(path);meta=json.loads(path.read_text().splitlines()[0]);table={int(k):v for k,v in meta['table_entries'].items()};selected=[]
  for a,z in ((12,6),(40,18),(208,82)):
   ion=1000000000+10000*z+10*a;key=ion if ion in table else min(sorted(table),key=lambda p:abs((p//10000)%1000-z))
   for species in ('p','n'):
    if (key,species) not in selected:selected.append((key,species))
  parameters={f'KF@{key}:{species}':table[key][species=='n'] for key,species in selected};parameters['radius']=1.3;profiles[name]=dict(parameters=parameters,selected=selected,table=table,hbarc=meta['hbarc'],pion_mass=meta['pion_mass'])
 identity=dict(files=sources,external=prior['external'],build=prior['build'],profiles=profiles,cases=cases,steps=[1e-4,3e-5],value_gate=3e-10,gradient_gate=3e-6,scope='Non-LFG CNCTCL dependency: all selected C12/Ar40/Pb208 table cells in each Default/SuSA profile plus radius;18states/profile, both CC species/sign orderings, small-q0 EF2 branch; no cross-section/average/total derivative claim')
 # JSON normalizes integer table keys and tuple selectors before resume comparison.
 identity=json.loads(json.dumps(identity))
 if out.exists():assert args.resume and read(out/'identity.json')==identity
 else:out.mkdir(parents=True);save(out/'identity.json',identity)
 ident=sha(out/'identity.json');summaries=[]
 for name,profile in profiles.items():
  folder=out/name;folder.mkdir(exist_ok=True);keys=tuple(profile['parameters']);x=np.asarray(list(profile['parameters'].values()));scales=np.maximum(abs(x),.01);selected=profile['selected'];baseline=profile['table']
  def portable(v):
   table={key:jnp.asarray(value) for key,value in baseline.items()}
   for i,(key,species) in enumerate(selected):table[key]=table[key].at[int(species=='n')].set(v[i])
   return table
  def evaluate(v):
   table=portable(v);values=[]
   for a,z,sign,q,dq,mass in cases:
    target=Target(a,z,sign>0);inp=model.resolve(target,v[-1],local_branch=False,hbarc=profile['hbarc'],table=table)
    pol=model.polarization(target,v[-1],q,dq,mass,local_branch=False,hbarc=profile['hbarc'],pion_mass=profile['pion_mass'],is_neutrino=sign>0,table=table)
    values.append(jnp.concatenate((jnp.asarray(inp[:5]),pol.coefficients,jnp.asarray((pol.imaginary,pol.t0,pol.r00)))))
   return jnp.stack(values)
  pure_path=folder/'pure.json'
  with slot('Nieves table/radius AD '+name):
   assert all(sha(p)==h for p,h in sources.items())
   if pure_path.exists():pure=read(pure_path);assert pure['identity']==ident
   else:
    start=time.monotonic();values=np.asarray(jax.jit(evaluate)(jnp.asarray(x)));jac=np.asarray(jax.jit(jax.jacfwd(evaluate))(jnp.asarray(x)));assert np.isfinite(values).all() and np.isfinite(jac).all();pure=dict(identity=ident,values=values.tolist(),jacobian=jac.tolist(),seconds=time.monotonic()-start);save(pure_path,pure)
  time.sleep(2);values=np.asarray(pure['values']);jac=np.asarray(pure['jacobian'])
  def native(v,label):
   directory=folder/label;directory.mkdir(exist_ok=True);request=directory/'request.txt';output=directory/'native.jsonl';receipt=directory/'receipt.json';p=dict(zip(keys,v))
   content=''.join(' '.join(map(str,(a,z,sign,p['radius'],q,dq,mass)))+'\n' for a,z,sign,q,dq,mass in cases)
   if request.exists():assert request.read_text()==content
   else:request.write_text(content)
   command=[str(binary),str(request),str(output),'BR',name]+[f'{key}={p[key]}' for key in keys[:-1]]
   if receipt.exists():
    r=read(receipt);assert r['command']==command and sha(request)==r['request_sha256'] and sha(output)==r['output_sha256'] and all(sha(p)==h for p,h in r['images'].items())
   else:
    assert not output.exists();start=time.monotonic()
    with (directory/'native.log').open('w') as log:r=subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT,timeout=120)
    r.check_returncode();meta=json.loads(output.read_text().splitlines()[0]);save(receipt,dict(command=command,request_sha256=sha(request),output_sha256=sha(output),seconds=time.monotonic()-start,images={p:sha(p) for p in meta['loaded_images'] if Path(p).is_file()}))
   meta,*rows=map(json.loads,output.read_text().splitlines());assert len(rows)==len(cases) and meta['table_active'] and not meta['lfg_empty_target'] and meta['table_name']==name and meta['provider']=='genie::FGMBodekRitchie' and meta['provider_config']=='Default'
   expected={key:list(value) for key,value in baseline.items()}
   for i,(key,species) in enumerate(selected):expected[key][species=='n']=float(v[i])
   assert {int(k):value for k,value in meta['table_entries'].items()}==expected
   assert meta['hbarc']==profile['hbarc'] and meta['pion_mass']==profile['pion_mass']
   for row,(a,z,sign,q,dq,mass) in zip(rows,cases):
    assert [row[k] for k in ('a','z','sign','radius','q0','momentum','mass')]==[a,z,sign,float(v[-1]),q,dq,mass]
    ion=1000000000+10000*z+10*a;key=ion if ion in expected else min(sorted(expected),key=lambda k:abs((k//10000)%1000-z));assert row['selected_table_key']==key
    assert row['kf_initial']==expected[key][sign>0] and row['kf_final']==expected[key][sign<0]
   vector=np.asarray([[row[k] for k in FIELDS]+row['coefficients']+[row[k] for k in ('imaginary','t0','r00')] for row in rows])
   return vector,[request,output,receipt]
  with slot('Nieves table/radius nominal native '+name):expected,nominal_files=native(x,'nominal')
  time.sleep(2);denom=np.maximum(abs(expected),1e-12);error=float(np.max(abs(values-expected)/denom));save(folder/'nominal-comparison.json',dict(maximum_scaled=error,files={str(p):sha(p) for p in nominal_files}));assert error<identity['value_gate']
  checks=[]
  for i,key in enumerate(keys):
   done=folder/f'coordinate-{i:02d}.json'
   if done.exists():
    record=read(done);assert record['identity']==ident and all(sha(p)==h for p,h in record['files'].items()) and all(c['scaled_error']<identity['gradient_gate'] for c in record['checks']);checks.extend(record['checks']);continue
   with slot(f'Nieves {name} selected cell/radius {i+1}/{len(keys)} {key}'):
    assert all(sha(p)==h for p,h in sources.items());results=[];files=[]
    for fraction in identity['steps']:
     step=fraction*scales[i];pair=[]
     for sign in (-1,1):
      changed=x.copy();changed[i]+=sign*step;vector,paths=native(changed,f'coordinate-{i:02d}-h{fraction:g}-s{sign}');pair.append(vector);files.extend(paths)
     fd=(pair[1]-pair[0])/(2*step);scaled=float(np.max(abs(fd-jac[...,i])*scales[i]/denom));record=dict(key=key,step=step,scaled_error=scaled,native_fd=fd.tolist(),analytic=jac[...,i].tolist());save(folder/f'coordinate-{i:02d}-h{fraction:g}.json',record);assert scaled<identity['gradient_gate'],record;results.append(record)
    save(done,dict(identity=ident,checks=results,files={str(p):sha(p) for p in files}));checks.extend(results);save(folder/'progress.json',dict(completed=i+1,required=len(keys)));print(name,key,'two native steps passed',max(c['scaled_error'] for c in results),flush=True)
   time.sleep(2)
  summary=dict(passed=True,profile=name,points=len(cases),selected_XML_cells=len(keys)-1,state_coordinates=['radius'],two_step_checks=len(checks),maximum_value_scaled=error,maximum_scaled_native_fd=max(c['scaled_error'] for c in checks));save(folder/'summary.json',summary);summaries.append(summary)
 save(out/'summary.json',dict(passed=True,scope=identity['scope'],profiles=summaries,total_two_step_checks=sum(p['two_step_checks'] for p in summaries),cross_section_or_integral_qualified=False))
if __name__=='__main__':main()
