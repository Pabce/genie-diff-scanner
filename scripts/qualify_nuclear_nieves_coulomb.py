#!/usr/bin/env python3
"""All XML and radius partials of the refined-potential fixed-state profile."""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_nieves_coulomb as model,nuclear_coulomb as vc,nuclear_qel_com as com,nuclear_general as nuclear,free_weak as w
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from validate_nuclear_histogram_quadrature import slot,save
from validate_nuclear_smith_moniz import verify_xml_namespace
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-nieves';GENIE=Path('/Users/pbarham/opt/genie-dev')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true');a=ap.parse_args();out=a.output.resolve();pilot=BASE/'coulomb-pilot-v1'
 assert read(pilot/'summary.json')['passed'];prior=read(pilot/'identity.json');assert all(sha(p)==h for p,h in prior['files'].items()) and all(sha(p)==h for p,h in prior['external'].items());verify_xml_namespace(GENIE/'config',prior['external'])
 build=prior['build'];binary=ROOT/'out/reference/nuclear_nieves_coulomb';assert sha(binary)==build['binary_sha256'] and all(sha(p)==h for p,h in build['sources'].items())
 meta,*allrows=[json.loads(line) for line in (pilot/'profile-2/native.jsonl').read_text().splitlines()];rows=[r for r in allrows if r['energy']==8 and r['cosine']==.6];assert len(rows)==36 and sum(r['potential_projection'][1]['density']>0 for r in rows)==30 and sum(r['potential_projection'][1]['density']==0 for r in rows)==6
 parameters={k:float(v['value']) for section in ('elastic_registry','axial_registry','registry') for k,v in meta[section].items() if k in w.cc_parameter_keys()};ffkeys=tuple(parameters);assert len(ffkeys)==42
 parameters.update({'NUCL-R0':meta['resolved_r0'],'CoulombScale':meta['resolved_scale'],'QvalueShiftDefault':meta['shifter_registry']['QvalueShiftDefault']['value'],'QvalueShift@Pdg=1000060120':meta['shifter_registry']['QvalueShift@Pdg=1000060120']['value'],'radius':1.3});keys=tuple(parameters);x=np.array(list(parameters.values()));scales=np.maximum(abs(x),.01)
 sources={**prior['files'],str(Path(__file__)):sha(__file__),str(pilot/'summary.json'):sha(pilot/'summary.json'),str(pilot/'profile-2/native.jsonl'):sha(pilot/'profile-2/native.jsonl')}
 identity=dict(files=sources,external=prior['external'],build=build,parameters=parameters,steps=[1e-4,3e-5],rules=[128,256],value_gate=3e-11,gradient_gate=3e-6,gradient_refinement_gate=3e-9,scope='36 nonnegative C12/Ar40/Pb208 (30 positive,6 open-support zeros) six-flavor E8 cosine.6 fixed states, moving momentum .13/-.08/.2 and UseNuclearModel/OnShell, RPA/Pauli/Coulomb on, VertexGenerator cutoff, exact C12/default Qshift; all46 XML plus radius coordinate; converged potential, not default vcr numerical derivative')
 if out.exists():assert a.resume and read(out/'identity.json')==identity
 else:out.mkdir(parents=True);save(out/'identity.json',identity)
 ident=sha(out/'identity.json');states=[com.State(*(jnp.asarray(r[k]) for k in ('momentum','removal_input','nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf'))) for r in rows]
 def evaluate(v,rule):
  p=dict(zip(keys,v));ff={k:p[k] for k in ffkeys};cp=vc.Parameters(p['NUCL-R0'],p['CoulombScale'],meta['alpha'],meta['pauli_hbarc']);shift={k:p[k] for k in ('QvalueShiftDefault','QvalueShift@Pdg=1000060120')};values=[]
  for r,state in zip(rows,states):
   spec=com.Spec(nuclear.Target(r['a'],r['z'],r['probe']>0),r['probe'],r['binding_mode'],True)
   kfi=nuclear.local_fermi_momentum(p['radius'],spec.target,hbarc=cp.hbarc);kff=nuclear.local_fermi_momentum(p['radius'],nuclear.Target(r['a'],r['z'],r['probe']<0),hbarc=cp.hbarc)
   live_state=state._replace(kf_initial=kfi,kf_final=kff,pauli_kf=kff)
   values.append(model.differential(ff,live_state,spec,r['energy'],r['cosine'],r['phi'],radius=p['radius'],coulomb_parameters=cp,rule=rule,qvalue_parameters=shift,do_rpa=True,gf=meta['gf'],pion_mass=meta['pion_mass'],q2_min=meta['q2_min']).values[0])
  return jnp.stack(values)
 pure=[]
 for order in identity['rules']:
  with slot(f'Nieves Coulomb all47 partials, potential rule {order}'):
   path=out/f'pure-{order}.json'
   if path.exists():record=read(path);assert record['identity']==ident
   else:
    rule=gauss_legendre(order);fn=lambda v:evaluate(v,rule);start=time.monotonic();values=np.asarray(jax.jit(fn)(jnp.asarray(x)));jac=np.asarray(jax.jit(jax.jacfwd(fn))(jnp.asarray(x)));assert np.isfinite(values).all() and np.isfinite(jac).all();record=dict(identity=ident,values=values.tolist(),jacobian=jac.tolist(),seconds=time.monotonic()-start);save(path,record)
   pure.append(record)
  time.sleep(2)
 expected=np.array([r['potential_projection'][1]['density'] for r in rows]);denom=np.maximum(abs(expected),1e-28);values=np.asarray(pure[1]['values']);jac=np.asarray(pure[1]['jacobian']);value_error=float(np.max(abs(values-expected)/denom));refvalue=float(np.max(abs(values-np.asarray(pure[0]['values']))/denom));refgrad=float(np.max(abs(jac-np.asarray(pure[0]['jacobian']))*scales[None,:]/denom[:,None]));save(out/'refinement.json',dict(value_relative=refvalue,scaled_gradient=refgrad,native_value_relative=value_error));assert value_error<identity['value_gate'] and refvalue<identity['gradient_refinement_gate'] and refgrad<identity['gradient_refinement_gate']
 def provenance(m,data,changed):
  p=dict(zip(keys,changed));reg=m['registry'];ff=m['ff_registry'];assert reg['RPA']['value'] is True and reg['Coulomb']['value'] is True and reg['DoPauliBlocking']['value'] is True
  assert m['resolved_rmax_mode']=='VertexGenerator' and m['resolved_r0']==p['NUCL-R0'] and m['resolved_scale']==p['CoulombScale'];assert m['lindhard_lfg_empty_target'] and m['lindhard_table_name']=='inactive'
  assert reg['FormFactorsAlg']['value']==dict(name='genie::LwlynSmithFFCC',config='Dipole') and ff['ElasticFormFactorsModel']['value']==dict(name='genie::BBA07ELFormFactorsModel',config='Default') and ff['AxialFormFactorModel']['value']==dict(name='genie::DipoleAxialFormFactorModel',config='Default')
  resolved={k:float(v['value']) for section in ('elastic_registry','axial_registry','registry') for k,v in m[section].items() if k in ffkeys};assert all(resolved[k]==p[k] for k in ffkeys)
  assert m['shifter_registry']['QvalueShiftDefault']['value']==p['QvalueShiftDefault'] and m['shifter_registry']['QvalueShift@Pdg=1000060120']['value']==p['QvalueShift@Pdg=1000060120']
  for r,base in zip(data,rows):
   for key in ('probe','a','z','energy','momentum','removal_input','cosine','phi','binding_mode'):assert r[key]==base[key]
   assert r['radius']==p['radius'] and r['selected_shift']==p['QvalueShift@Pdg=1000060120' if r['a']==12 else 'QvalueShiftDefault'];assert r['assume_free']==(r['binding_mode']=='OnShell')
   for species,fields in ((r['probe']>0,('kf_initial','lindhard_kf_initial')),(r['probe']<0,('kf_final','lindhard_kf_final','pauli_kf'))):
    kf=float(nuclear.local_fermi_momentum(p['radius'],nuclear.Target(r['a'],r['z'],species),hbarc=m['pauli_hbarc']));assert all(abs(kf-r[field])<2e-15 for field in fields)
   assert all(v['status']==0 for v in r['potential_projection']);coarse,fine=r['potential_projection'];assert abs(coarse['density']-fine['density'])/max(abs(fine['density']),1e-28)<2e-10
   assert abs(r['public_bridge']-r['value'])/max(abs(r['value']),1e-28)<3e-12
 checks=[]
 for i,key in enumerate(keys):
  done=out/f'coordinate-{i:02d}.json'
  if done.exists():r=read(done);assert r['identity']==ident and all(sha(p)==h for p,h in r['files'].items());checks.extend(r['checks']);continue
  with slot(f'Nieves Coulomb native coordinate {i+1}/{len(keys)} {key}'):
   assert all(sha(p)==h for p,h in sources.items());records=[];files=[]
   for fraction in identity['steps']:
    h=fraction*scales[i];pair=[]
    for sign in (-1,1):
     changed=x.copy();changed[i]+=sign*h;p=dict(zip(keys,changed));folder=out/f'coordinate-{i:02d}-h{fraction:g}-s{sign}';folder.mkdir(exist_ok=True);request=folder/'request.txt';output=folder/'native.jsonl';receipt=folder/'receipt.json';content=''.join(' '.join(map(str,(r['probe'],r['a'],r['z'],r['energy'],*r['momentum'],r['removal_input'],p['radius'],r['cosine'],r['phi'],r['binding_mode'])))+'\n' for r in rows)
     if request.exists():assert request.read_text()==content
     else:request.write_text(content)
     command=[str(binary),str(request),str(output),'1','1','VertexGenerator',str(p['NUCL-R0']),str(p['CoulombScale']),str(p['QvalueShiftDefault']),f"QvalueShift@Pdg=1000060120={p['QvalueShift@Pdg=1000060120']}"]
     if key in ffkeys:command.append(f'{key}={p[key]}')
     if receipt.exists():rec=read(receipt);assert rec['command']==command and sha(request)==rec['request_sha256'] and sha(output)==rec['output_sha256'];assert all(sha(p)==v for p,v in rec['images'].items())
     else:
      assert not output.exists();start=time.monotonic()
      with (folder/'native.log').open('w') as log:r=subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT,timeout=240)
      r.check_returncode();m=json.loads(output.read_text().splitlines()[0]);save(receipt,dict(command=command,request_sha256=sha(request),output_sha256=sha(output),seconds=time.monotonic()-start,images={p:sha(p) for p in m['loaded_images'] if Path(p).is_file()}))
     m,*data=map(json.loads,output.read_text().splitlines());assert len(data)==36;provenance(m,data,changed);pair.append(np.array([r['potential_projection'][1]['density'] for r in data]));files.extend((request,output,receipt))
    fd=(pair[1]-pair[0])/(2*h);err=float(np.max(abs(fd-jac[:,i])*scales[i]/denom));record=dict(key=key,step=h,scaled_error=err,native_fd=fd.tolist(),analytic=jac[:,i].tolist());save(out/f'coordinate-{i:02d}-h{fraction:g}-comparison.json',record);assert err<identity['gradient_gate'],record;records.append(record)
   save(done,dict(identity=ident,checks=records,files={str(p):sha(p) for p in files}));checks.extend(records);save(out/'progress.json',dict(completed=i+1,required=len(keys),maximum_scaled_native_fd=max(r['scaled_error'] for r in checks)));print({'key':key,'completed':i+1,'maximum_scaled':max(r['scaled_error'] for r in records)},flush=True)
  time.sleep(2)
 save(out/'summary.json',dict(passed=True,scope=identity['scope'],points=len(rows),XML_coordinates=len(keys)-1,state_coordinates=['radius'],two_step_checks=len(checks),maximum_value_relative=value_error,maximum_scaled_native_fd=max(r['scaled_error'] for r in checks),refinement=dict(value_relative=refvalue,scaled_gradient=refgrad),native_default_vcr_gradient_or_integrals_qualified=False))
if __name__=='__main__':main()
