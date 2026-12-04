#!/usr/bin/env python3
"""Bounded actual-provider Nieves fixed-state values, native-default potential."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,time
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_nieves_averaged_provider as model,nuclear_nieves_fermi as fermi,nuclear_qel_com as com,nuclear_general as nuclear,free_weak as weak
from genie_diff_scanner.core.contracts import Status
from validate_nuclear_histogram_quadrature import slot,save
from validate_nuclear_smith_moniz import verify_xml_namespace
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31';GENIE=Path('/Users/pbarham/opt/genie-dev')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true');args=ap.parse_args();out=args.output.resolve()
 seed=BASE/'nuclear-nieves-averaged/pilot-v1';assert read(seed/'summary.json')['passed'];prior=read(seed/'identity.json')
 assert all(sha(p)==h for p,h in prior['files'].items());external=prior['external'];assert all(sha(p)==h for p,h in external.items());verify_xml_namespace(GENIE/'config',external)
 build_path=ROOT/'out/reference/nuclear-nieves-averaged-provider-build.json';build=read(build_path);binary=ROOT/'out/reference/nuclear_nieves_averaged_provider';assert sha(binary)==build['binary_sha256'] and all(sha(p)==h for p,h in build['sources'].items())
 sources=[Path(__file__),build_path,seed/'summary.json']+[ROOT/'src/genie_diff_scanner/models'/f'{p}.py' for p in ('nuclear_nieves_averaged_provider','nuclear_nieves_averaged','nuclear_nieves_fermi','nuclear_nieves_rpa','nuclear_nieves_tensor','nuclear_nieves','nuclear_qel_com','nuclear_general','free_weak','free_weak_com','elastic_form_factors')]+[ROOT/'src/genie_diff_scanner/core/contracts.py',ROOT/'scripts/validate_nuclear_smith_moniz.py',ROOT/'scripts/validate_nuclear_histogram_quadrature.py']
 profiles=[dict(provider='BR',table='Default',rpa=False,coulomb=False),dict(provider='BR',table='Default',rpa=True,coulomb=False),dict(provider='BR',table='SuSA',rpa=True,coulomb=False),dict(provider='BR',table='SuSA',rpa=True,coulomb=True)]
 rows=[(probe,a,z,8.,.13,-.08,.2,.025,1.3,.6,.9,mode) for a,z in ((12,6),(40,18),(208,82)) for probe in (12,-12,14,-14,16,-16) for mode in ('UseNuclearModel',)]
 identity=json.loads(json.dumps(dict(files={**prior['files'],**{str(p):sha(p) for p in sources}},external=external,build=build,profiles=profiles,rows=rows,value_gate=3e-11,public_bridge_gate=3e-12,kf_readback_absolute_gate=2e-15,scope='Four bound-nucleus averaged-tensor BR/default-SuSA RPA/Coulomb profiles at18fixed C12ArPb E8 states each; native default potential explicit input; no new gradient/initial-state-average/total claim')))
 if out.exists():assert args.resume and read(out/'identity.json')==identity
 else:out.mkdir(parents=True);save(out/'identity.json',identity)
 ident=sha(out/'identity.json');checks=[]
 for index,profile in enumerate(profiles):
  folder=out/f'profile-{index}';folder.mkdir(exist_ok=True);request=folder/'request.txt';output=folder/'native.jsonl';receipt=folder/'receipt.json'
  content=''.join(' '.join(map(str,row))+'\n' for row in rows)
  if request.exists():assert request.read_text()==content
  else:request.write_text(content)
  command=[str(binary),str(request),str(output),'1',str(int(profile['rpa'])),'VertexGenerator','1.4','1.','.03',profile['provider'],profile['table'],str(int(profile['coulomb'])),'QvalueShift@Pdg=1000060120=.08']
  with slot('Nieves actual-provider native '+str(index)):
   assert all(sha(p)==h for p,h in identity['files'].items())
   if receipt.exists():
    r=read(receipt);assert r['command']==command and sha(request)==r['request_sha256'] and sha(output)==r['output_sha256'] and all(sha(p)==h for p,h in r['images'].items())
   else:
    assert not output.exists();start=time.monotonic()
    with (folder/'native.log').open('w') as log:run=subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT,timeout=180)
    run.check_returncode();meta=json.loads(output.read_text().splitlines()[0]);save(receipt,dict(command=command,request_sha256=sha(request),output_sha256=sha(output),seconds=time.monotonic()-start,images={p:sha(p) for p in meta['loaded_images'] if Path(p).is_file()}))
  time.sleep(2)
  meta,*native_rows=map(json.loads,output.read_text().splitlines());assert len(native_rows)==len(rows)
  assert meta['provider']=='genie::FGMBodekRitchie' and meta['provider_config']=='Default' and not meta['lindhard_lfg_empty_target'] and meta['lindhard_table_name']==profile['table']
  assert meta['resolved_coulomb']==profile['coulomb'] and meta['resolved_rpa']==profile['rpa'] and meta['resolved_pauli'] and meta['print_debug_data']
  assert meta['registry']['FormFactorsAlg']['value']==dict(name='genie::LwlynSmithFFCC',config='Dipole')
  assert meta['ff_registry']['ElasticFormFactorsModel']['value']==dict(name='genie::BBA07ELFormFactorsModel',config='Default') and meta['ff_registry']['AxialFormFactorModel']['value']==dict(name='genie::DipoleAxialFormFactorModel',config='Default')
  parameters={k:float(v['value']) for group in ('registry','elastic_registry','axial_registry') for k,v in meta[group].items() if k in weak.cc_parameter_keys()};assert set(parameters)==set(weak.cc_parameter_keys());keys=tuple(parameters);pv=jnp.asarray(list(parameters.values()));table={int(k):jnp.asarray(v) for k,v in meta['table_entries'].items()}
  for group in range(3):
   done=folder/f'group-{group}.json'
   if done.exists():
    record=read(done);assert record['identity']==ident and record['native_sha256']==sha(output) and record['maximum_relative']<identity['value_gate'];checks.extend(record['checks']);continue
   with slot(f'Nieves actual-provider pure profile{index} group{group}'):
    assert all(sha(p)==h for p,h in identity['files'].items());results=[];start=time.monotonic()
    for j in range(6*group,6*(group+1)):
     row=native_rows[j];requested=rows[j]
     assert [row['probe'],row['a'],row['z'],row['energy'],*row['momentum'],row['removal_input'],row['radius'],row['cosine'],row['phi'],row['binding_mode']]==list(requested)
     assert row['assume_free']==(row['binding_mode']=='OnShell') and row['selected_shift']==(.08 if row['a']==12 else .03)
     spec=com.Spec(nuclear.Target(row['a'],row['z'],row['probe']>0),row['probe'],row['binding_mode'],True)
     resolved=fermi.resolve(spec.target,row['radius'],local_branch=False,hbarc=meta['pauli_hbarc'],table=table)
     assert abs(float(resolved.kf_initial)-row['lindhard_kf_initial'])<identity['kf_readback_absolute_gate'] and abs(float(resolved.kf_final)-row['lindhard_kf_final'])<identity['kf_readback_absolute_gate']
     bridge=abs(row['public_bridge']-row['value'])/max(abs(row['value']),1e-28);assert bridge<identity['public_bridge_gate']
     state=com.State(*(jnp.asarray(row[k]) for k in ('momentum','removal_input','nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf')))
     fn=jax.jit(lambda p,state,coord,potential,shift:model.differential_at_potential(dict(zip(keys,p)),state,spec,*coord[:3],radius=coord[3],potential=potential,relative_q_shift=shift,do_rpa=profile['rpa'],do_coulomb=profile['coulomb'],local_branch=False,table=table,hbarc=meta['pauli_hbarc'],gf=meta['gf'],pion_mass=meta['pion_mass'],q2_min=meta['q2_min']))
     prediction=fn(pv,state,jnp.asarray([row[k] for k in ('energy','cosine','phi','radius')]),jnp.asarray(row['native_vcr']),jnp.asarray(row['selected_shift']))
     actual=float(prediction.values[0]);status=int(prediction.value_status[0]);expected=row['value'];expected_status=Status.UNQUALIFIED if expected<0 else Status.PHYSICAL_ZERO if expected==0 else Status.OK
     error=abs(actual-expected)/max(abs(expected),1e-28);r=dict(index=j,native=expected,pure=actual,relative=error,status=status,public_bridge=bridge);results.append(r)
     if not np.isfinite(actual) or status!=expected_status or error>=identity['value_gate']:
      save(folder/f'failure-{j}.json',dict(result=r,row=row));raise AssertionError(r)
    record=dict(identity=ident,native_sha256=sha(output),checks=results,maximum_relative=max(r['relative'] for r in results),seconds=time.monotonic()-start);save(done,record);checks.extend(results);print({'profile':index,'group':group,'maximum_relative':record['maximum_relative']},flush=True)
   time.sleep(2)
 save(out/'summary.json',dict(passed=True,scope=identity['scope'],profiles=len(profiles),points=len(checks),maximum_relative=max(r['relative'] for r in checks),gradients_or_integrals_qualified=False))
if __name__=='__main__':main()
