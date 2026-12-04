#!/usr/bin/env python3
"""Developing all-selected-control averaged Nieves fixed-state qualification.

Four matched C12/Ar40 signed-muon states. Native debug tensor is defined only
for bound nuclei; this explicitly excludes the uninitialized free branch.
"""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,time
import numpy as np
from validate_nuclear_histogram_quadrature import slot,save
from validate_nuclear_smith_moniz import verify_xml_namespace
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-nieves-averaged-provider';GENIE=Path('/Users/pbarham/opt/genie-dev');sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())
def evaluate(theta,identity):
 import jax.numpy as jnp
 from genie_diff_scanner.models import nuclear_nieves_averaged_provider as m,nuclear_qel_com as com,nuclear_general as n
 keys=identity['keys'][:42];meta=identity['meta'];p=dict(zip(keys,theta[:42]));table={int(k):tuple(v) for k,v in meta['table_entries'].items()};table[1000060120]=tuple(theta[42:44]);table[1000180400]=tuple(theta[44:46]);radius=theta[48];out=[]
 for row in identity['rows']:
  target=n.Target(row['a'],row['z'],row['probe']>0);spec=com.Spec(target,row['probe'],'UseNuclearModel',True);state=com.State(*(jnp.asarray(row[k]) for k in ('momentum','removal_input','nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf')))
  pauli=n.local_fermi_momentum(radius,n.Target(row['a'],row['z'],not target.neutron),hbarc=meta['pauli_hbarc']);shift=theta[47] if row['a']==12 else theta[46]
  out.append(m.differential_at_potential(p,state._replace(pauli_kf=pauli),spec,row['energy'],row['cosine'],row['phi'],radius=radius,potential=0.,relative_q_shift=shift,do_rpa=True,do_coulomb=False,local_branch=False,table=table,hbarc=meta['pauli_hbarc'],gf=meta['gf'],pion_mass=meta['pion_mass'],q2_min=meta['q2_min']))
 return jnp.stack([r.values[0] for r in out]),jnp.stack([r.value_status[0] for r in out])
def pure_worker(out):
 import jax
 jax.config.update('jax_enable_x64',True)
 import jax.numpy as jnp
 i=read(out/'identity.json');assert all(sha(p)==h for p,h in i['files'].items());start=time.monotonic();x=jnp.asarray(i['nominal']);v,status=jax.jit(lambda t:evaluate(t,i))(x);print('Averaged-provider pure values complete; all49 reverse Jacobian',flush=True);jac=jax.jit(jax.jacrev(lambda t:evaluate(t,i)[0]))(x);jax.block_until_ready((v,jac));assert np.isfinite(v).all() and np.isfinite(jac).all() and np.all(np.asarray(status)<=1);save(out/'pure.json',dict(identity=sha(out/'identity.json'),values=np.asarray(v).tolist(),statuses=np.asarray(status).tolist(),jacobian=np.asarray(jac).tolist(),seconds=time.monotonic()-start))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true');ap.add_argument('--pure-worker',action='store_true');ap.add_argument('--nominal-only',action='store_true');ap.add_argument('--reuse-nominal',type=Path);a=ap.parse_args();out=a.output.resolve()
 if a.pure_worker:return pure_worker(out)
 pilot=BASE/'pilot-v1';prior=read(pilot/'identity.json');assert read(pilot/'summary.json')['passed'];assert all(sha(p)==h for p,h in prior['files'].items()) and all(sha(p)==h for p,h in prior['external'].items());verify_xml_namespace(GENIE/'config',prior['external'])
 native_path=pilot/'profile-1/native.jsonl';meta,*rows=map(json.loads,native_path.read_text().splitlines());rows=[r for r in rows if r['a'] in (12,40) and abs(r['probe'])==14];assert len(rows)==4
 from genie_diff_scanner.models import free_weak as w
 keys=tuple(w.cc_parameter_keys());p={k:float(v['value']) for group in ('registry','elastic_registry','axial_registry') for k,v in meta[group].items() if k in keys};assert set(p)==set(keys)
 names=(*keys,'KF@1000060120:p','KF@1000060120:n','KF@1000180400:p','KF@1000180400:n','QvalueShiftDefault','QvalueShift@Pdg=1000060120','radius');x=np.array([p[k] for k in keys]+meta['table_entries']['1000060120']+meta['table_entries']['1000180400']+[.03,.08,1.3]);scales=np.maximum(abs(x),.01)
 build_path=ROOT/'out/reference/nuclear-nieves-averaged-provider-xml-build.json';build=read(build_path);binary=ROOT/'out/reference/nuclear_nieves_averaged_provider_xml';assert sha(binary)==build['binary_sha256'] and all(sha(p)==h for p,h in build['sources'].items())
 paths=[Path(__file__),build_path,native_path,pilot/'summary.json',BASE/'xml-source-v1/observer-bridge.json'];identity=dict(files={**prior['files'],**{str(p):sha(p) for p in paths}},external=prior['external'],build=build,keys=names,nominal=x.tolist(),scales=scales.tolist(),meta=meta,rows=rows,fd_fractions=[1e-4,3e-5],value_gate=3e-11,gradient_gate=3e-6,scope='C12/Ar40 signed-muon E8, fixed momentum(.13,-.08,.2), removal.025,r1.3, cosine.6/phi.9 UseNuclearModel; PrintDebugData/RPA/Pauli on, BR Default Lindhard, global local Pauli, Coulomb off; default shift.03 and C12 exact shift.08. All42 FF/model+four selected table cells+two selected shifts+radius. C12 veto zeros remain explicit; no free/OnShell, potential, moving-state integral or tune promotion.')
 if a.reuse_nominal:
  previous=a.reuse_nominal.resolve();old=read(previous/'identity.json');assert all(old[k]==json.loads(json.dumps(identity[k])) for k in identity if k!='files');assert all(sha(p)==h for p,h in old['files'].items() if p!=str(Path(__file__)));assert old['files'][str(Path(__file__))]==sha(BASE/'inactive-potential-guard-v1/processor-before.py');identity['reused_nominal']=dict(directory=str(previous/'native/nominal'),identity_sha256=sha(previous/'identity.json'),guard_bridge_sha256=sha(BASE/'selector-index-guard-v1/bridge.json'))
 if out.exists():assert a.resume and read(out/'identity.json')==json.loads(json.dumps(identity))
 else:out.mkdir(parents=True);save(out/'identity.json',identity)
 ident=sha(out/'identity.json')
 def native(label,theta):
  d=Path(identity['reused_nominal']['directory']) if label=='nominal' and 'reused_nominal' in identity else out/'native'/label;d.mkdir(parents=True,exist_ok=True);request=d/'request.txt';output=d/'native.jsonl';receipt=d/'receipt.json';content=''.join(' '.join(map(str,[r['probe'],r['a'],r['z'],r['energy'],*r['momentum'],r['removal_input'],float(theta[48]),r['cosine'],r['phi'],r['binding_mode']]))+'\n' for r in rows)
  if request.exists():assert request.read_text()==content
  else:request.write_text(content)
  overrides={key:float(theta[j]) for j,key in enumerate(names[:46]) if theta[j]!=x[j]};overrides[names[47]]=float(theta[47]);command=[str(binary),str(request),str(output),'1','1','VertexGenerator','1.4','1.',f'{theta[46]:.17g}','BR','Default','0']+[f'{k}={v:.17g}' for k,v in sorted(overrides.items())]
  if receipt.exists():r=read(receipt);assert r['command']==command and r['request_sha256']==sha(request) and r['output_sha256']==sha(output) and all(sha(p)==h for p,h in r['images'].items())
  else:
   assert not output.exists();start=time.monotonic()
   with (d/'native.log').open('w') as log:r=subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT,timeout=30)
   r.check_returncode();h=json.loads(output.read_text().splitlines()[0]);save(receipt,dict(command=command,request_sha256=sha(request),output_sha256=sha(output),seconds=time.monotonic()-start,images={p:sha(p) for p in h['loaded_images'] if Path(p).is_file()}))
  h,*data=map(json.loads,output.read_text().splitlines());assert len(data)==4
  actual={k:float(v['value']) for group in ('registry','elastic_registry','axial_registry') for k,v in h[group].items() if k in keys};assert actual==dict(zip(keys,theta[:42]));assert h['table_entries']['1000060120']==theta[42:44].tolist() and h['table_entries']['1000180400']==theta[44:46].tolist()
  assert h['shifter_registry'][names[46]]['value']==theta[46] and h['shifter_registry'][names[47]]['value']==theta[47]
  assert h['resolved_rpa'] and h['resolved_pauli'] and h['print_debug_data'] and not h['resolved_coulomb'] and not h['lindhard_lfg_empty_target'] and h['provider']=='genie::FGMBodekRitchie' and h['provider_config']=='Default' and h['lindhard_table_name']=='Default'
  assert h['pauli_global_provider']=='genie::LocalFGM' and h['pauli_global_config']=='Default' and h['pauli_lfg_empty_target']
  for base,r in zip(rows,data):
   for key in ('probe','a','z','energy','momentum','removal_input','cosine','phi','binding_mode'):assert r[key]==base[key]
   assert not r['assume_free'] and r['radius']==theta[48] and np.isfinite(r['native_vcr']) and r['selected_shift']==theta[47 if r['a']==12 else 46]
   cells=theta[42:44] if r['a']==12 else theta[44:46];assert r['lindhard_kf_initial']==cells[int(r['probe']>0)] and r['lindhard_kf_final']==cells[int(r['probe']<0)]
   assert abs(r['value']-r['public_bridge'])/max(abs(r['value']),1e-28)<3e-12 and np.isfinite(r['value']) and r['value']>=0
  return np.array([r['value'] for r in data])
 with slot('Averaged-provider current observer nominal four states'):
  expected=native('nominal',x);assert np.array_equal(expected,np.array([r['value'] for r in rows]));save(out/'nominal.json',dict(values=expected.tolist(),old_value_bridge_bitexact=True))
 time.sleep(2)
 with slot('Averaged-provider all49 pure fixed-state Jacobian'):
  if not (out/'pure.json').exists():
   with (out/'pure.stdout').open('w') as log:r=subprocess.run([str(ROOT/'.venv/bin/python'),str(Path(__file__)),'--output',str(out),'--pure-worker'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=300)
   r.check_returncode()
  pure=read(out/'pure.json');assert pure['identity']==ident;den=np.maximum(abs(expected),1e-28);value_error=float(max(abs(np.array(pure['values'])-expected)/den));assert value_error<identity['value_gate'];jac=np.array(pure['jacobian']);save(out/'nominal-comparison.json',dict(passed=True,value_error=value_error,coordinates=len(names),states=4))
 if a.nominal_only:print('Averaged-provider nominal/all49 pure pilot checkpointed',flush=True);return
 time.sleep(2);checks=[]
 for col,key in enumerate(names):
  done=out/f'coordinate-{col}.json'
  with slot(f'Averaged-provider native XML/geometry {col+1}/49 {key}'):
   assert all(sha(p)==h for p,h in identity['files'].items())
   if done.exists():c=read(done);assert c['identity']==ident and c['key']==key
   else:
    records=[]
    for frac in identity['fd_fractions']:
     h=frac*scales[col];pair=[]
     for sign in (-1,1):
      theta=x.copy();theta[col]+=sign*h;pair.append(native(f'c{col}-h{frac}-s{sign}',theta))
     fd=(pair[1]-pair[0])/(2*h);error=float(max(abs(fd-jac[:,col])*scales[col]/den));record=dict(step=h,native_fd=fd.tolist(),pure_ad=jac[:,col].tolist(),scaled_error=error);save(out/f'coordinate-{col}-h{frac}.json',dict(identity=ident,key=key,**record));assert error<identity['gradient_gate'];records.append(record)
    c=dict(identity=ident,key=key,column=col,steps=records);save(done,c)
   checks.append(c);save(out/'progress.json',dict(completed=len(checks),checks=checks));print({'coordinate':col+1,'key':key,'error':max(r['scaled_error'] for r in c['steps'])},flush=True)
  time.sleep(2)
 save(out/'summary.json',dict(passed=True,scope=identity['scope'],points=4,coordinates=49,two_step_checks=98,maximum_native_fd=max(s['scaled_error'] for c in checks for s in c['steps']),value_error=value_error,raw_gradients_unqualified=True,checks=checks))
if __name__=='__main__':main()
