#!/usr/bin/env python3
"""Resume the four geometry columns after preserving the coarse KF topology crossing."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,time
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_nieves_stationary as m,nuclear_qel_com as com,nuclear_general as n
from validate_nuclear_histogram_quadrature import slot,save
from validate_nuclear_smith_moniz import verify_xml_namespace
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-nieves-stationary';OUT=BASE/'geometry-continuation-v1';OLD=BASE/'derivatives-v1';GENIE=Path('/Users/pbarham/opt/genie-dev')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())
prior=read(OLD/'identity.json');files=dict(prior['files']);files.update(prior['external']);verify_xml_namespace(GENIE/'config',prior['external'])
paths=[OLD/'identity.json',OLD/'pure-order32.json',OLD/'pure-order64.json',OLD/'refinement.json',OLD/'nominal.json',OLD/'coordinate-42-h0.0001.json',Path(__file__)]
old_checks=[read(OLD/f'coordinate-{col}.json') for col in range(42)];paths.extend(OLD/f'coordinate-{col}.json' for col in range(42))
for r in old_checks:assert all(s['scaled_error']<prior['gradient_gate'] for s in r['steps'])
files.update({str(p):sha(p) for p in paths});assert all(sha(p)==h for p,h in files.items())
identity=dict(files=files,prior_identity_sha256=sha(OLD/'identity.json'),columns=list(range(42,46)),kf_fractions=[1e-6,3e-7],other_fractions=prior['fd_fractions'],gradient_gate=prior['gradient_gate'],scope='Same nominal two stationary C12 states and source as preserved all46 campaign; two KF steps confined to the same open support topology, plus removal and energy. Reuses all42 completed FF/model native checks and both full46 pure rules. No active-root or tie derivative promotion.')
OUT.mkdir(parents=True,exist_ok=True)
if (OUT/'identity.json').exists():assert read(OUT/'identity.json')==identity
else:save(OUT/'identity.json',identity)
ident=sha(OUT/'identity.json');theta=np.array(prior['nominal']);scales=np.array(prior['scales']);names=prior['keys'];jac=np.array(read(OLD/'pure-order64.json')['jacobian']);values=np.array(read(OLD/'pure-order64.json')['values']);den=np.maximum(abs(values),1e-28)
pilot=BASE/'pilot-v1';meta,*rows=map(json.loads,(pilot/'profile-0/tolerance-1/native.jsonl').read_text().splitlines());states=[m.State(*(jnp.asarray(r[k]) for k in ['removal_input','nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf'])) for r in rows];specs=[com.Spec(n.Target(12,6,r['probe']>0),r['probe'],'UseNuclearModel',False) for r in rows]

def geometry(vector):
 out=[]
 for row,state,spec in zip(rows,states,specs):
  p,k,er,e=vector;kfi,kff=(k,p) if row['probe']>0 else (p,k)
  s=m.support(state._replace(removal=er),spec,e,lindhard_kf_initial=kfi,lindhard_kf_final=kff,q2_min=meta['q2_min'])
  out.append((s.low,s.high,s.valid,s.nonempty,s.boundary,s.active_roots))
 return out

def serialize(data):return [dict(low=float(r[0]),high=float(r[1]),valid=bool(r[2]),nonempty=bool(r[3]),boundary=bool(r[4]),active_roots=np.asarray(r[5]).tolist()) for r in data]
with slot('Stationary Nieves classify preserved KF failure and same-topology steps'):
 assert all(sha(p)==h for p,h in files.items());fn=jax.jit(geometry);nominal=serialize(fn(jnp.asarray(theta[42:])));classifications=[]
 for col in range(42,46):
  fractions=identity['kf_fractions'] if col<44 else identity['other_fractions']
  for fraction in fractions:
   for sign in [-1,1]:
    vector=theta.copy();vector[col]+=sign*fraction*scales[col];g=serialize(fn(jnp.asarray(vector[42:])))
    assert all(r['valid'] and r['nonempty'] and not r['boundary'] and r['active_roots']==b['active_roots'] for b,r in zip(nominal,g))
    classifications.append(dict(column=col,fraction=fraction,sign=sign,geometry=g))
 coarse=[]
 for sign in [-1,1]:
  vector=theta.copy();vector[42]+=sign*prior['fd_fractions'][0]*scales[42];coarse.append(dict(sign=sign,geometry=serialize(fn(jnp.asarray(vector[42:])))))
 assert any(r['active_roots']!=b['active_roots'] for c in coarse for b,r in zip(nominal,c['geometry']))
 save(OUT/'topology.json',dict(nominal=nominal,preserved_failed_coarse_KF=coarse,accepted_stencil_nodes=classifications))
time.sleep(2)

def native(label,vector):
 d=OUT/'native'/label;d.mkdir(parents=True,exist_ok=True);request=d/'request.txt';output=d/'native.jsonl';receipt=d/'receipt.json'
 content=''.join(f'{r["probe"]} 12 6 {vector[-1]:.17g} 0 0 0 {vector[-2]:.17g} 1.3 .6 .71 UseNuclearModel\n' for r in rows)
 if request.exists():assert request.read_text()==content
 else:request.write_text(content)
 overrides={name:float(vector[i]) for i,name in enumerate(names[:44]) if vector[i]!=theta[i]};command=[str(ROOT/'out/reference/nuclear_nieves_stationary'),str(request),str(output),'0','0','VertexGenerator','1.4','1.','0.','BR','Default','0',str(prior['native_tolerance'])]+[f'{k}={v:.17g}' for k,v in sorted(overrides.items())]
 if receipt.exists():
  r=read(receipt);assert r['command']==command and r['request_sha256']==sha(request) and r['output_sha256']==sha(output) and all(sha(p)==h for p,h in r['images'].items())
 else:
  assert not output.exists();start=time.monotonic()
  with (d/'native.log').open('w') as log:r=subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT,timeout=60)
  r.check_returncode();header=json.loads(output.read_text().splitlines()[0]);save(receipt,dict(command=command,request_sha256=sha(request),output_sha256=sha(output),seconds=time.monotonic()-start,images={p:sha(p) for p in header['loaded_images'] if Path(p).is_file()}))
 header,*rr=map(json.loads,output.read_text().splitlines());actual={k:float(v['value']) for group in ['registry','elastic_registry','axial_registry'] for k,v in header[group].items() if k in names[:42]};assert actual==dict(zip(names[:42],vector[:42])) and header['table_entries']['1000060120']==vector[42:44].tolist()
 assert header['provider']=='genie::FGMBodekRitchie' and header['provider_config']=='Default' and header['lindhard_table_name']=='Default' and not any(header[k] for k in ['resolved_rpa','resolved_coulomb','resolved_pauli','print_debug_data','lindhard_lfg_empty_target'])
 for row,r in zip(rows,rr):
  assert r['probe']==row['probe'] and r['a']==12 and r['z']==6 and r['momentum']==[0,0,0] and r['binding_mode']=='UseNuclearModel' and r['energy']==vector[-1] and r['removal_input']==vector[-2] and r['radius']==1.3 and not r['assume_free'] and r['selected_shift']==0
  assert r['lindhard_kf_initial']==vector[43 if r['probe']>0 else 42] and r['lindhard_kf_final']==vector[42 if r['probe']>0 else 43]
  assert r['angular_status']==0 and r['angular_integral']>0 and np.isfinite(r['angular_integral']) and r['relative_tolerance']==prior['native_tolerance']
  assert abs(r['value']-r['public_bridge'])/max(abs(r['value']),1e-28)<3e-12
 return np.asarray([r['angular_integral'] for r in rr])
checks=[]
for col in range(42,46):
 path=OUT/f'coordinate-{col}.json'
 with slot(f'Stationary Nieves same-topology geometry {col-41}/4 {names[col]}'):
  assert all(sha(p)==h for p,h in files.items())
  if path.exists():check=read(path);assert check['identity']==ident
  else:
   steps=[]
   for fraction in identity['kf_fractions'] if col<44 else identity['other_fractions']:
    h=fraction*scales[col];pair=[]
    for sign in [-1,1]:
     vector=theta.copy();vector[col]+=sign*h;pair.append(native(f'c{col}-h{fraction}-s{sign}',vector))
    fd=(pair[1]-pair[0])/(2*h);error=float(max(abs(fd-jac[:,col])*scales[col]/den));step=dict(step=float(h),native_fd=fd.tolist(),pure_ad=jac[:,col].tolist(),scaled_error=error);save(OUT/f'coordinate-{col}-h{fraction}.json',step);print(dict(key=names[col],fraction=fraction,**step),flush=True);assert error<prior['gradient_gate'];steps.append(step)
   check=dict(identity=ident,key=names[col],column=col,steps=steps);save(path,check)
  checks.append(check);save(OUT/'progress.json',dict(completed=len(checks),checks=checks))
 time.sleep(2)
summary=dict(passed=True,scope=identity['scope'],all_coordinates=46,geometry_columns=4,native_two_step_checks=92,all42_inherited_checks=old_checks,geometry_checks=checks,maximum_native_fd=max(s['scaled_error'] for c in old_checks+checks for s in c['steps']),refinement=read(OLD/'refinement.json'),native_nominal=read(OLD/'nominal.json'),raw_gradients_remain_unqualified=True)
save(OUT/'summary.json',summary);print('Stationary integrated all46 native FD completed',summary['maximum_native_fd'],flush=True)
