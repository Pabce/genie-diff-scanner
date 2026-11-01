#!/usr/bin/env python3
"""Seal bounded Smith–Moniz total evidence using saved data only."""
from pathlib import Path
import hashlib,json,sys,tarfile,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-smith-moniz-total';D=BASE/'derivatives-v4';N=BASE/'native-refinement-v1';S=BASE/'standalone-v2';OUT=BASE/'seal-v1'
files={};images={};vectors={};node_count=0
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def record(p):p=Path(p);files[str(p)]=sha(p);return json.loads(p.read_text())
def verify(mapping):
 for p,h in mapping.items():
  if p in files:assert files[p]==h,p
  else:assert sha(p)==h,p;files[p]=h
def vector(folder):
 global node_count
 folder=Path(folder)
 if str(folder) in vectors:return vectors[str(folder)]
 receipt=record(folder/'native.receipt.json');request=folder/'request.txt';output=folder/'native.jsonl'
 verify({str(request):receipt['request_sha256'],str(output):receipt['output_sha256']});verify(receipt['images']);images.update(receipt['images'])
 assert receipt['command'][1:3]==[str(request),str(output)]
 meta,*rows=map(json.loads,output.read_text().splitlines());requested=[[float(x) for x in line.split()] for line in request.read_text().splitlines()];assert len(rows)==len(requested)
 assert meta['algorithm']=='genie::SmithMonizQELCCPXSec/Dipole' and meta['fermi_table_name']=='SuSA' and not meta['table_fallback_allowed'] and not meta['utility_registry']['RFG-UseParametrization']['value']
 assert meta['registry']['FormFactorsAlg']['value']==dict(name='genie::LwlynSmithFFCC',config='Dipole')
 for keyarg in receipt['command'][3:]:
  key,val=keyarg.rsplit('=',1)
  if key=='FermiMomentumTable':assert val==meta['fermi_table_name']
  elif key.startswith('KF@'):
   ion,sp=key[3:].split(':');assert meta['table_entries'][ion][sp=='n']==float(val)
  else:
   found=[meta[g][key]['value'] for g in ['registry','utility_registry','elastic_registry','axial_registry'] if key in meta[g]]
   assert found and all(v==float(val) for v in found),(key,val)
 for row,req in zip(rows,requested):
  assert [row[k] for k in ['a','z','probe','energy','mode','qorder','nuorder']]==req
  assert row['valid_process'] and not row['owning_native_integral'] and row['measure']=='dQ2_dnu_GeV^-2_per_nucleus'
  assert row['a']==12 and row['z']==6 and row['species_count']==6 and row['resolved_binding_energy']>=0
  assert row['resolved_fermi_momentum']==meta['table_entries']['1000060120'][row['probe']>0]
  nodes=np.asarray(row.pop('nodes'));assert nodes.ndim==2 and nodes.shape[1]==4 and np.isfinite(nodes).all()
  assert abs(nodes[:,2]@nodes[:,3]-row['value'])/abs(row['value'])<5e-14;row['node_count']=len(nodes);node_count+=len(nodes)
 vectors[str(folder)]=(meta,rows);print('Verified native vector',folder.name,'nodes',sum(r['node_count'] for r in rows),flush=True);return meta,rows

def main():
 OUT.mkdir(exist_ok=True);started=time.monotonic();identity=record(D/'identity.json');summary=record(D/'summary.json');assert summary['passed'];verify(identity['files']);verify(identity['external']);verify(identity['build']['sources']);verify({identity['binary']:identity['build']['binary_sha256']})
 config=Path('/Users/pbarham/opt/genie-dev/config');members={p for p in identity['external'] if Path(p).suffix=='.xml' and Path(p).is_relative_to(config)};assert members=={str(p) for p in config.rglob('*.xml') if p.is_file()}
 # Lossless duplicate-output archive. Originals remain locally available; a clean checkout can restore this archive before receipt replay.
 archive=D/'native-outputs.tar.gz';manifest_path=D/'native-outputs-manifest.json';paths=sorted(D.glob('coordinate-*/native.jsonl'))
 if not manifest_path.exists():
  assert not archive.exists();entries={}
  with tarfile.open(archive,'w:gz',compresslevel=1) as tf:
   for p in paths:
    name=str(p.relative_to(D));entries[name]=dict(sha256=sha(p),size=p.stat().st_size);tf.add(p,arcname=name);print('Archived native output',name,flush=True)
  manifest=dict(archive_sha256=sha(archive),entries=entries,raw_outputs_retained_locally=True,restore='tar -xzf native-outputs.tar.gz -C .')
  manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
 manifest=record(manifest_path);verify({str(archive):manifest['archive_sha256']});assert set(manifest['entries'])=={str(p.relative_to(D)) for p in paths}
 with tarfile.open(archive,'r:gz') as tf:
  assert {m.name for m in tf.getmembers()}==set(manifest['entries'])
  for member in tf.getmembers():
   b=tf.extractfile(member).read();e=manifest['entries'][member.name];assert len(b)==e['size'] and hashlib.sha256(b).hexdigest()==e['sha256']==sha(D/member.name)
 # Transportable archive parts stay below common repository blob-size limits.
 parts_path=D/'native-output-parts.json'
 if not parts_path.exists():
  parts=[]
  with archive.open('rb') as stream:
   index=0
   while block:=stream.read(60_000_000):
    part=D/f'native-outputs.tar.gz.part-{index:03}';assert not part.exists();part.write_bytes(block)
    parts.append(dict(path=str(part),sha256=sha(part),size=len(block)));index+=1
  parts_path.write_text(json.dumps(dict(archive=str(archive),archive_sha256=sha(archive),parts=parts,restore='cat native-outputs.tar.gz.part-* > native-outputs.tar.gz; tar -xzf native-outputs.tar.gz'),indent=2)+'\n')
 parts=record(parts_path);assert parts['archive_sha256']==sha(archive);combined=hashlib.sha256()
 for part in parts['parts']:
  verify({part['path']:part['sha256']});data=Path(part['path']).read_bytes();assert len(data)==part['size'];combined.update(data)
 assert combined.hexdigest()==parts['archive_sha256']
 # Historical occupation source is covered by the exact-primal/analytic-JVP bridge, not silently identified with current bytes.
 bridge=record(BASE.parent/'nuclear-smith-moniz/occupation-ad-bridge-v2/result.json');assert bridge['passed'];verify(bridge['files'])
 old=bridge['source_bridge'];historic=record(N/'identity.json')
 for p,h in historic['files'].items():
  if sha(p)==h:verify({p:h})
  else:assert p==old['source'] and h==old['before_sha256'] and sha(p)==old['after_sha256'];verify({old['snapshot']:h})
 value_summary=record(N/'summary.json');assert value_summary['passed'];native_nominal={};nominal_checks=[]
 for probe in [14,-14]:
  values=[]
  for rule in [0,1]:
   folder=N/f'probe{probe}-rule{rule}';comparison=record(folder/'comparison.json');verify(comparison['files']);meta,rows=vector(folder);assert len(rows)==1 and rows[0]['probe']==probe
   node=folder/'nodes.npz';a=np.load(node);error=float(np.max(abs(a['pure']-a['native'][:,3])/np.maximum(abs(a['native'][:,3]),1e-28)))
   assert error==comparison['node_relative']<3e-10
   assert comparison['native']==rows[0]['value'];values.append(rows[0]['value'])
   if rule==1:native_nominal[probe]=rows[0]
  wanted=next(c for c in value_summary['checks'] if c['probe']==probe)
  refinement=abs(values[1]-values[0])/abs(values[1]);assert refinement==wanted['native_refinement']<3e-7;nominal_checks.append(wanted)
 keys=identity['coordinates'];nominal=np.asarray(identity['nominal']);scales=np.maximum(abs(nominal),1e-4);pure={};jac=[];baseline=[];refinement=record(D/'refinement.json')
 for index,probe in enumerate([14,-14]):
  recs=[record(D/f'pure-probe{probe}-rule{rule}.json') for rule in [0,1]]
  for rule,r in enumerate(recs):
   assert r['identity']==sha(D/'identity.json') and r['order']==identity['orders'][rule] and r['value_status']==0 and r['gradient_status']==7
   origin=r['processing_origin'];verify({origin['result']:origin['result_sha256']});original=record(origin['result']);assert all(r[k]==original[k] for k in ['value','jacobian','probe','order','value_status','gradient_status'])
  denominator=abs(recs[1]['value']);vg=abs(recs[1]['value']-recs[0]['value'])/denominator;gg=abs(np.asarray(recs[1]['jacobian'])-np.asarray(recs[0]['jacobian']))*scales/denominator
  assert vg==refinement[index]['value'] and float(max(gg))==refinement[index]['maximum_gradient'];assert vg<identity['value_refinement_gate'] and max(gg)<identity['gradient_gate']
  assert dict(zip(keys,gg))==refinement[index]['per_coordinate'];jac.append(recs[1]['jacobian']);baseline.append(recs[1]['value']);pure[probe]=recs[1]
 jac=np.asarray(jac);baseline=np.asarray(baseline);checks=[]
 for key in identity['direct_native_coordinates']:
  col=keys.index(key);done=record(D/f'coordinate-{col:02}.json');assert done['identity']==sha(D/'identity.json');verify(done['files'])
  for frac,check in zip(identity['steps'],done['checks']):
   step=frac*scales[col];assert step==check['step'] and key==check['key'];pair=[]
   for sign in [-1,1]:
    folder=BASE/'derivative-native-refinement-v1'/f'order2048-h{frac:g}-s{sign}' if key=='kf_p' else D/f'coordinate-{col:02}-h{frac:g}-s{sign}'
    meta,rows=vector(folder);x=nominal.copy();x[col]+=sign*step
    resolved={k:float(v['value']) for group in ['registry','elastic_registry','axial_registry'] for k,v in meta[group].items() if k in keys[:-4]}
    assert all(resolved[k]==x[i] for i,k in enumerate(keys[:-4]))
    for row,probe in zip(rows,[14,-14]):
     assert row['probe']==probe and row['energy']==x[-1] and row['resolved_binding_energy']==x[-2] and row['resolved_fermi_momentum']==x[-4 if probe<0 else -3]
     assert [row['qorder'],row['nuorder']]==[2048,32]
    pair.append(np.asarray([r['value'] for r in rows]))
   fd=(pair[1]-pair[0])/(2*step);np.testing.assert_array_equal(fd,check['native_fd']);np.testing.assert_array_equal(jac[:,col],check['analytic'])
   error=float(np.max(abs(fd-jac[:,col])*scales[col]/abs(baseline)));assert error==check['scaled_error']<identity['gradient_gate'];checks.append(error)
 assert len(checks)==16 and max(checks)==summary['maximum_native_fd']
 isolated=record(S/'summary.json');assert isolated['passed'];verify(isolated['files']);si=record(S/'identity.json');verify(si['files']);fixture=record(S/'inputs.json');assert fixture['nominal']==identity['nominal'] and fixture['keys']==keys[:-4]
 for index,probe in enumerate([14,-14]):
  folder=S/f'probe{probe}';receipt=record(folder/'receipt.json');verify(receipt['files']);assert receipt['returncode']==0 and receipt['identity']==sha(S/'identity.json')
  result=record(folder/'result.json');assert result['passed'] and result['python_isolated'] and result['x64'] and result['explicit_input_sha256']==sha(S/'inputs.json')
  assert all(not result[k] for k in ['native_images','native_modules','reference_repository_reads','forbidden_attempts']);verify({str(ROOT/p):h for p,h in result['production_source_hashes'].items()})
  f=fixture['profiles'][str(probe)];np.testing.assert_array_equal(f['jacobian'],jac[index]);assert f['value']==baseline[index] and f['native_value']==native_nominal[probe]['value']
  value=record(folder/'values.json');jvp=record(folder/'jvp.json');vjp=np.asarray(record(folder/'vjp.json'));direction=np.asarray(jvp['direction']);assert abs(value['eager']-baseline[index])/abs(baseline[index])<3e-11 and abs(value['compiled']-baseline[index])/abs(baseline[index])<3e-11
  assert np.max(abs(vjp-jac[index])*scales)/abs(baseline[index])<2e-9
  assert abs(jvp['tangent']-jac[index]@direction)/abs(baseline[index])<2e-9 and abs(jvp['tangent']-vjp@direction)/abs(baseline[index])<2e-9
 for rel in ['tests-v1/result.json','derivative-native-continuation-v1/bridge.json','derivative-native-refinement-v1/summary.json','derivatives-v3/refinement.json','derivatives-v3/coordinate-42-h0.0001-comparison.json']:
  record(BASE/rel)
 reviews=['review-smith-moniz-total/source.json','review-smith-moniz-total/observer-source.json','review-smith-moniz-total-geometry/source.json','review-smith-moniz-endpoint-geometry/source.json','review-nuclear-smith-moniz-total-ff-composition/result.json','review-nuclear-smith-moniz-total-ff-composition/occupation-resolution.json']
 for rel in reviews:record(BASE.parent/rel)
 files[str(Path(__file__))]=sha(__file__)
 result=dict(passed=True,scope=summary['scope'],native_default_integral_qualified=False,raw_gradient_status='UNQUALIFIED',native_vectors=len(vectors),native_rows=sum(len(v[1]) for v in vectors.values()),native_nodes=node_count,runtime_images=len(images),configuration_XML=len(members),coordinates=46,compositional_FF_model_controls=42,direct_native_coordinates=identity['direct_native_coordinates'],direct_two_step_checks=len(checks),maximum_native_fd=max(checks),maximum_gradient_refinement=summary['maximum_gradient_refinement'],maximum_value_refinement=summary['maximum_value_refinement'],nominal_value_checks=nominal_checks,standalone_groups=2,standalone_coordinates=46,source_review_scope='Conditional finite regular neighborhood; geometry independent of all42 controls, numerical acceptance not globally independent.',native_reference_sensitivity='Failed native1024 FD preserved; native2048 passes unchanged two-step comparisons. The 1024→2048 derivative change is a sensitivity diagnostic, not an additional derivative-convergence certificate.',files=files,no_native_or_JAX_calls=True,seconds=time.monotonic()-started)
 temp=OUT/'seal.json.tmp';temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(OUT/'seal.json');print({k:v for k,v in result.items() if k!='files'},flush=True)
if __name__=='__main__':main()
