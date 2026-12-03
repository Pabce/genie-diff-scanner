#!/usr/bin/env python3
"""Saved-only closure of bounded stationary no-RPA angular values/partials."""
from pathlib import Path
import hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-nieves-stationary';OUT=BASE/'seal-v1';OUT.mkdir(exist_ok=True)
files={};images={};vectors={}
def sha(p):
 p=Path(p);p=p if p.is_absolute() else ROOT/p
 if str(p) not in files:files[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
 return files[str(p)]
def read(p):sha(p);return json.loads(Path(p).read_text())
def verify(mapping):
 for p,h in mapping.items():assert sha(p)==h,p
old=BASE/'derivatives-v1';geo=BASE/'geometry-continuation-v1';proof=BASE/'standalone-v1';pilot=BASE/'pilot-v1'
for folder in (pilot,old,geo,proof):
 i=read(folder/'identity.json');verify(i['files'])
 if 'external' in i:
  verify(i['external']);config=Path('/Users/pbarham/opt/genie-dev/config');expected={p for p in i['external'] if Path(p).suffix=='.xml' and Path(p).is_relative_to(config)};assert expected=={str(p) for p in config.rglob('*.xml') if p.is_file()}
for folder in (pilot,geo,proof):assert read(folder/'summary.json')['passed']
identity=read(old/'identity.json');keys=identity['keys'];nominal=np.asarray(identity['nominal']);scale=np.asarray(identity['scales']);rules=[read(old/f'pure-order{o}.json') for o in identity['orders']];value=np.asarray(rules[-1]['values']);jac=np.asarray(rules[-1]['jacobian']);den=np.maximum(abs(value),1e-28)
refine=read(old/'refinement.json');assert refine['value']==float(np.max(abs(value-np.asarray(rules[0]['values']))/den)) and refine['gradient']==float(np.max(abs(jac-np.asarray(rules[0]['jacobian']))*scale/den[:,None]))
for folder in (pilot,old,geo):
 for rp in sorted(folder.rglob('receipt.json')):
  receipt=read(rp);d=rp.parent;req=d/'request.txt';out=d/'native.jsonl';assert sha(req)==receipt['request_sha256'] and sha(out)==receipt['output_sha256'];verify(receipt['images']);images.update(receipt['images']);cmd=receipt['command'];assert cmd[1:3]==[str(req),str(out)]
  meta,*rows=map(json.loads,out.read_text().splitlines());requested=[line.split() for line in req.read_text().splitlines()];assert len(rows)==len(requested)
  assert meta['provider']==('genie::LocalFGM' if cmd[9]=='LFG' else 'genie::FGMBodekRitchie') and meta['provider_config']=='Default' and meta['lindhard_table_name']==cmd[10] and meta['lindhard_lfg_empty_target']==(cmd[9]=='LFG')
  assert not meta['resolved_rpa'] and not meta['resolved_coulomb'] and not meta['print_debug_data'] and meta['resolved_pauli']==bool(int(cmd[3]))
  assert meta['registry']['FormFactorsAlg']['value']==dict(name='genie::LwlynSmithFFCC',config='Dipole') and meta['ff_registry']['ElasticFormFactorsModel']['value']==dict(name='genie::BBA07ELFormFactorsModel',config='Default') and meta['ff_registry']['AxialFormFactorModel']['value']==dict(name='genie::DipoleAxialFormFactorModel',config='Default')
  for arg in cmd[13:]:
   key,v=arg.split('=');v=float(v)
   if key.startswith('KF@'):
    ion,species=key[3:].split(':');assert meta['table_entries'][ion][species=='n']==v
   else:assert all(meta[g][key]['value']==v for g in ['registry','elastic_registry','axial_registry'] if key in meta[g])
  for row,request in zip(rows,requested):
   actual=[row['probe'],row['a'],row['z'],row['energy'],*row['momentum'],row['removal_input'],row['radius'],row['cosine'],row['phi']];assert actual==list(map(float,request[:-1])) and row['binding_mode']==request[-1] and row['momentum']==[0,0,0] and not row['assume_free'] and row['selected_shift']==0
   assert row['lindhard_kf_initial']==meta['table_entries']['1000060120'][row['probe']>0] and row['lindhard_kf_final']==meta['table_entries']['1000060120'][row['probe']<0]
   assert row['angular_status']==0 and row['angular_integral']>0 and row['relative_tolerance']==float(cmd[12]) and row['angular_panels']==16
   assert abs(row['value']-row['public_bridge'])/max(abs(row['value']),1e-28)<3e-12
   assert max(abs(np.asarray(row['phi_values'])-row['phi_values'][0]))/max(abs(row['phi_values'][0]),1e-28)<3e-12
  vectors[str(d)]=np.asarray([r['angular_integral'] for r in rows])
summary=read(geo/'summary.json');errors=[]
for col in range(46):
 folder=old if col<42 else geo;done=read(folder/f'coordinate-{col}.json');assert done['key']==keys[col] and len(done['steps'])==2
 fractions=identity['fd_fractions'] if col<42 or col>=44 else read(geo/'identity.json')['kf_fractions']
 for fraction,s in zip(fractions,done['steps']):
  h=fraction*scale[col];assert s['step']==h
  pair=[vectors[str(folder/'native'/f'c{col}-h{fraction}-s{sign}')] for sign in [-1,1]];fd=(pair[1]-pair[0])/(2*h);np.testing.assert_array_equal(fd,s['native_fd']);np.testing.assert_array_equal(jac[:,col],s['pure_ad']);error=float(max(abs(fd-jac[:,col])*scale[col]/den));assert error==s['scaled_error']<identity['gradient_gate'];errors.append(error)
assert max(errors)==summary['maximum_native_fd'] and len(errors)==92
nom=read(old/'nominal.json');np.testing.assert_array_equal(nom['native'],vectors[str(old/'native/nominal')]);assert float(max(abs(np.asarray(nom['native'])-value)/den))==nom['agreement']<identity['value_gate']
top=read(geo/'topology.json');assert all(r['active_roots']==b['active_roots'] and r['valid'] and r['nonempty'] and not r['boundary'] for c in top['accepted_stencil_nodes'] for b,r in zip(top['nominal'],c['geometry']))
assert any(r['active_roots']!=b['active_roots'] for c in top['preserved_failed_coarse_KF'] for b,r in zip(top['nominal'],c['geometry']))
failure=read(old/'coordinate-42-h0.0001.json');assert failure['scaled_error']>identity['gradient_gate']
inputs=read(proof/'inputs.json');np.testing.assert_array_equal(inputs['jacobian'],jac);np.testing.assert_array_equal(inputs['native'],nom['native']);np.testing.assert_array_equal(inputs['identity']['nominal'],nominal)
for group in range(2):
 folder=proof/f'group-{group}';r=read(folder/'result.json');receipt=read(folder/'receipt.json');assert r['passed'] and r['python_isolated'] and receipt['returncode']==0 and r['explicit_input_sha256']==sha(proof/'inputs.json') and not any(r[k] for k in ('native_images','native_modules','forbidden_attempts','reference_repository_reads'));verify(r['production_source_hashes'])
 vals=read(folder/'values.json');tangent=np.asarray(read(folder/'jvp.json'));adjoint=np.asarray(read(folder/'vjp.json'));direction=np.linspace(-.2,.2,46)*scale;cot=np.asarray([.7+group*.6]);expected=np.asarray(nom['native'])[group:group+1];norm=np.maximum(abs(expected),1e-28)
 for mode in ('eager','compiled'):assert max(abs(np.asarray(vals[mode])-expected)/norm)<3e-7
 assert max(abs(tangent-jac[group:group+1]@direction)/norm)<2e-9 and max(abs(adjoint-cot@jac[group:group+1])*scale)/sum(norm)<2e-9
 assert abs(tangent@cot-direction@adjoint)/sum(norm)<2e-9
for folder in (pilot,old,geo,proof):
 for p in folder.rglob('*'):
  if p.is_file() and p.suffix in ('.json','.py','.txt','.log'):sha(p)
for p in [BASE/'invalid-precedence-bridge-v1/result.json',BASE.parent/'review-nieves-stationary/source.json',BASE.parent/'review-nieves-stationary/status-resolution.json',BASE.parent/'review-nieves-stationary-support/result.json',BASE.parent/'review-nieves-stationary-ff-composition/result.json',ROOT/'docs/dev/NUCLEAR_NIEVES_STATIONARY_PORT.md',Path(__file__)]:sha(p)
result=dict(passed=True,state='bounded_stationary_no_RPA_angular_integral',native_vectors=len(vectors),native_integral_rows=sum(len(v) for v in vectors.values()),runtime_images=len(images),value_pilot_states=6,XML_states=2,FF_model_coordinates=42,table_coordinates=2,geometry_coordinates=['removal','energy'],all_coordinates=46,native_two_step_checks=92,maximum_native_fd=max(errors),refinement=refine,native_nominal=nom,isolated_groups=2,isolated_coordinates=46,preserved_failed_KF= failure['scaled_error'],scope=summary['scope'],limitations=['Six recorded C12 E2 values and two nominal signed-muon derivative neighborhoods only.','Selected KF cells are inactive in qualified nominal neighborhood; coarse stencil crossing support is retained as failure, not regular derivative evidence.','Active Lindhard-root derivatives, other energies/targets/flavors, RPA/Coulomb/shift/debug/OnShell, owning native Integral and nuclear averaging remain separate.','Raw successful gradients UNQUALIFIED and errors unavailable; seal is an external bounded numerical qualification.'],files=files,no_native_or_JAX_calls=True)
assert len(vectors)==195 and result['native_integral_rows']==386
p=OUT/'seal.json';p.write_text(json.dumps(result,indent=2)+'\n');print({k:v for k,v in result.items() if k!='files'},flush=True)
