#!/usr/bin/env python3
"""Bounded Coulomb center/clamp and lepton-threshold native fixtures."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,time
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_nieves_coulomb as model,nuclear_coulomb as vc,nuclear_qel_com as com,nuclear_general as nuclear,free_weak as w
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from validate_nuclear_histogram_quadrature import slot,save
from validate_nuclear_smith_moniz import verify_xml_namespace
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-nieves';GENIE=Path('/Users/pbarham/opt/genie-dev');sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true');a=ap.parse_args();out=a.output.resolve();pilot=BASE/'coulomb-pilot-v1';assert read(pilot/'summary.json')['passed'];prior=read(pilot/'identity.json');assert all(sha(p)==h for p,h in prior['files'].items());assert all(sha(p)==h for p,h in prior['external'].items());verify_xml_namespace(GENIE/'config',prior['external'])
 header,*base=map(json.loads,(pilot/'profile-2/native.jsonl').read_text().splitlines());base=[r for r in base if r['energy']==8 and r['cosine']==.6 and r['binding_mode']=='OnShell'];assert len(base)==18
 build=prior['build'];binary=ROOT/'out/reference/nuclear_nieves_coulomb';assert sha(binary)==build['binary_sha256'];parameters={k:float(v['value']) for section in ('elastic_registry','axial_registry','registry') for k,v in header[section].items() if k in w.cc_parameter_keys()};keys=tuple(parameters);pv=jnp.array(list(parameters.values()));rule=gauss_legendre(256)
 def request(row,radius):return [row['probe'],row['a'],row['z'],row['energy'],*row['momentum'],row['removal_input'],radius,row['cosine'],row['phi'],row['binding_mode']]
 jobs=[]
 for mode,r0 in (('VertexGenerator',1.4),('Nieves',.7),('Nieves',1.4)):
  rows=[]
  for row in base:
   upper=3*r0*row['a']**(1/3) if mode=='VertexGenerator' else (row['a']**.35+9.25*.54 if row['a']>20 else 20**.5*1.75)
   for radius in (0.,upper*(1-1e-6),upper,upper*(1+1e-6),20.):rows.append(request(row,radius))
  jobs.append(dict(name=mode+'-r0-'+str(r0),mode=mode,r0=r0,scale=1.,rows=rows,kind='center_clamp'))
 for row in base:
  if row['a']!=12:continue
  ml=header['masses'][str(abs(row['probe'])-1)];kinetic=row['lepton'][3]-ml;critical=kinetic/abs(row['native_vcr'])
  for sign in (-1,1):
   for offset in (-1e-4,1e-4):jobs.append(dict(name=f"threshold-{row['probe']}-{sign}-{offset}",mode='VertexGenerator',r0=1.4,scale=sign*critical*(1+offset),rows=[request(row,1.3)],kind='lepton_threshold'))
 sources={**prior['files'],str(Path(__file__)):sha(__file__),str(pilot/'summary.json'):sha(pilot/'summary.json'),str(pilot/'profile-2/native.jsonl'):sha(pilot/'profile-2/native.jsonl')};identity=dict(files=sources,external=prior['external'],jobs=jobs,gate=3e-11,scope='OnShell retained Coulomb, six flavors/C12 Ar Pb center and cutoff clamp, native radius guard, and C12 ±potential lepton-threshold neighborhoods; value-only with exact clamp derivatives unqualified')
 if out.exists():assert a.resume and read(out/'identity.json')==identity
 else:out.mkdir(parents=True);save(out/'identity.json',identity)
 reports=[];evaluators={}
 for i,job in enumerate(jobs):
  folder=out/f'case-{i:02d}';folder.mkdir(exist_ok=True);done=folder/'result.json'
  if done.exists():r=read(done);assert all(sha(p)==h for p,h in r['files'].items());reports.append(r);continue
  request_file=folder/'request.txt';content=''.join(' '.join(map(str,row))+'\n' for row in job['rows'])
  if request_file.exists():assert request_file.read_text()==content
  else:request_file.write_text(content)
  output=folder/'native.jsonl';receipt=folder/'receipt.json';command=[str(binary),str(request_file),str(output),'1','1',job['mode'],str(job['r0']),str(job['scale']),'0.']
  with slot(f'Nieves Coulomb domain {i+1}/{len(jobs)} {job["name"]}'):
   assert all(sha(p)==h for p,h in sources.items())
   if receipt.exists():r=read(receipt);assert r['command']==command and sha(request_file)==r['request_sha256'] and sha(output)==r['output_sha256'];assert all(sha(p)==h for p,h in r['images'].items())
   else:
    assert not output.exists();start=time.monotonic()
    with (folder/'native.log').open('w') as log:r=subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT,timeout=240)
    r.check_returncode();meta=json.loads(output.read_text().splitlines()[0]);save(receipt,dict(command=command,request_sha256=sha(request_file),output_sha256=sha(output),seconds=time.monotonic()-start,images={p:sha(p) for p in meta['loaded_images'] if Path(p).is_file()}))
   meta,*data=map(json.loads,output.read_text().splitlines());assert len(data)==len(job['rows']);assert meta['resolved_r0']==job['r0'] and meta['resolved_scale']==job['scale'] and meta['resolved_rmax_mode']==job['mode'];assert meta['registry']['RPA']['value'] is True and meta['registry']['Coulomb']['value'] is True;assert meta['shifter_registry']['QvalueShiftDefault']['value']==0.
   cp=vc.Parameters(job['r0'],job['scale'],meta['alpha'],meta['pauli_hbarc']);checks=[]
   for row,requested in zip(data,job['rows']):
    assert request(row,row['radius'])==requested and row['assume_free'] and row['selected_shift']==0.
    spec=com.Spec(nuclear.Target(row['a'],row['z'],row['probe']>0),row['probe'],'OnShell',True);state=com.State(*(jnp.asarray(row[k]) for k in ('momentum','removal_input','nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf')));key=(row['a'],row['z'],row['probe'])
    if key not in evaluators:evaluators[key]=jax.jit(lambda p,state,coord,pot,spec=spec:model.differential_at_potential(dict(zip(keys,p)),state,spec,*coord[:3],radius=coord[3],potential=pot,relative_q_shift=0.,do_rpa=True,hbarc=meta['pauli_hbarc']))
    coord=jnp.array([row[k] for k in ('energy','cosine','phi','radius')]);pure_vc=float(vc.potential(cp,spec.target,row['radius'],rule,mode=job['mode']).values[0]);expected=[row['value'],row['potential_projection'][1]['density']];pots=[row['native_vcr'],pure_vc];actual=[]
    for pot,ref in zip(pots,expected):
     value=evaluators[key](pv,state,coord,jnp.asarray(pot));actual.append(float(value.values[0]));status=int(value.value_status[0]);assert status==(Status.UNQUALIFIED if ref<0 else Status.PHYSICAL_ZERO if ref==0 else Status.OK)
    err=max(abs(x-y)/max(abs(y),1e-28) for x,y in zip(actual,expected));bridge=abs(row['public_bridge']-row['value'])/max(abs(row['value']),1e-28);assert bridge<3e-12
    rec=dict(probe=row['probe'],a=row['a'],radius=row['radius'],expected=expected,actual=actual,relative=err,public_bridge_relative=bridge);checks.append(rec)
    if err>=identity['gate']:save(folder/'failure.json',dict(record=rec,native=row));raise AssertionError(rec)
   report=dict(name=job['name'],passed=True,points=len(checks),checks=checks,maximum_relative=max(r['relative'] for r in checks),files={str(p):sha(p) for p in (request_file,output,receipt)});save(done,report);reports.append(report);print({'case':i,'points':len(checks),'maximum_relative':report['maximum_relative']},flush=True)
  time.sleep(2)
 # Nieves cutoff never reads R0: same request rows and native values must match.
 n1=reports[1]['checks'];n2=reports[2]['checks'];assert n1==n2
 save(out/'summary.json',dict(passed=True,scope=identity['scope'],cases=len(reports),points=sum(r['points'] for r in reports),maximum_relative=max(r['maximum_relative'] for r in reports),Nieves_R0_inactive_bitexact=True,gradients_qualified=False))
if __name__=='__main__':main()
